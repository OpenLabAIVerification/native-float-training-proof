//! Approved private FP32 master -> BF16 RNE -> standard E4M3FN conversion.
//!
//! This is one bounded edge of the frozen compiled CPU component, not proof of
//! its forward/backward/optimizer execution or of JAXlib's native binary. Unit
//! scale and |master|<=0.5 are fixed rules, not prover-selected approximations.
//! The caller authenticates the expected statement, including its three roots.
//! The verifier reconstructs all equations and port maps itself. Privacy retains
//! the existing native PCS/masked-GKR/private-LogUp composition assumptions.
use super::{argument, arithmetic, fp32_graph};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::adamw_ssa::{self, fp8_conversion as cast, Program};
use crate::hash_pcs::LigeroCommitment;
use sha2::{Digest, Sha256};
use zkml_verifier::wire::{self, Reader, WireError};

/// SHA-256 of sorted compact CPU_REFERENCE.json (not of its pretty-printed file).
/// Changing this constant alone does not approve different conversion equations.
pub const CPU_PROFILE: [u8; 32] = [
    0x14, 0x14, 0x77, 0xe1, 0xfc, 0xfb, 0x68, 0xa4, 0x28, 0x33, 0x8a, 0x1e, 0xaa, 0x33, 0xfd, 0xee,
    0x66, 0xe2, 0x42, 0x8f, 0xf1, 0xee, 0xa7, 0x0c, 0x0e, 0x09, 0x7f, 0xb6, 0x4b, 0xe5, 0x0e, 0x22,
];
/// Admit the full512-coordinate tensor in one packet. This expands batching
/// only: equations, CPU_PROFILE, root geometry and security parameters are
/// unchanged. Partial slices remain available for component regression tests.
pub const MAX_WORDS: usize = 512;
pub const LAYER_WEIGHTS: usize = 512;
pub const MAX_STATEMENT_BYTES: usize = 256;
// Explicitly bounded below the generic backend's 8GiB allowance. Native
// authenticated LogUp packets are large even for a few committed coordinates.
pub const MAX_PROOF_BYTES: usize = 2 << 30;
pub const ROLES: [&str; 3] = [
    "raw-fp32-master",
    "bf16-expanded-word",
    "standard-e4m3fn-code",
];
const STATEMENT_MAGIC: &[u8; 8] = b"PFCVST01";
const PROOF_MAGIC: &[u8; 8] = b"PFCVPR01";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Scope {
    pub profile: [u8; 32],
    pub run: [u8; 32],
    /// Public position of this ordered slice in the16x32 weight tensor. A
    /// partial slice needs additional provenance against a complete tensor;
    /// a full-tensor scope commits directly to all512 ordered encodings.
    pub first_coordinate: usize,
    pub count: usize,
}
impl Scope {
    /// Canonical complete conversion scope for the frozen16x32 weight tensor.
    /// This covers its conversions only, not the layer's GEMM or optimizer.
    pub fn full_tensor(run: [u8; 32]) -> Self {
        Self {
            profile: CPU_PROFILE,
            run,
            first_coordinate: 0,
            count: LAYER_WEIGHTS,
        }
    }

    pub fn validate(&self) -> Result<(), Error> {
        if self.profile != CPU_PROFILE {
            return Err(Error::Profile);
        }
        if !(1..=MAX_WORDS).contains(&self.count)
            || self
                .first_coordinate
                .checked_add(self.count)
                .is_none_or(|n| n > LAYER_WEIGHTS)
        {
            return Err(Error::Shape);
        }
        Ok(())
    }

    /// Require complete ordered coverage; an admitted partial slice is not a
    /// substitute for the full tensor's conversion claim.
    pub fn validate_full_tensor(&self) -> Result<(), Error> {
        self.validate()?;
        if self.first_coordinate != 0 || self.count != LAYER_WEIGHTS {
            return Err(Error::Shape);
        }
        Ok(())
    }
}

#[derive(Clone)]
pub struct Statement {
    pub scope: Scope,
    /// Roots in ROLES order. Each commits to ordered integer ENCODINGS, not
    /// field-valued approximations of the floats. Unused storage must be zero.
    pub roots: [Root; 3],
}
pub type Proof = argument::Proof;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Profile,
    Shape,
    Root,
    Circuit,
    Proof,
}

impl Statement {
    pub fn validate(&self) -> Result<(), Error> {
        self.scope.validate()?;
        for (i, root) in self.roots.iter().enumerate() {
            pcs::geometry(root).map_err(|_| Error::Root)?;
            if root.variables != pcs::MIN_VARIABLES
                || self.roots[..i]
                    .iter()
                    .any(|r| r.commitment.root == root.commitment.root)
            {
                return Err(Error::Root);
            }
        }
        Ok(())
    }

    /// All three roots are the canonical full512-word vectors in ROLES order,
    /// with zero storage padding as checked by the ordinary boundary joins.
    pub fn validate_full_tensor(&self) -> Result<(), Error> {
        self.scope.validate_full_tensor()?;
        self.validate()
    }
}

pub struct Compiled {
    pub circuit: arithmetic::Circuit,
    pub groups: Vec<(String, Vec<usize>)>,
    /// Private witness helpers; never part of the public statement/receipt.
    pub bf16_words: Vec<u32>,
    pub fp8_codes: Vec<u8>,
}

/// Public structural/resource dimensions of an already compiled conversion.
/// This is a preflight diagnostic, not approval of a caller-supplied program
/// and not a prediction of proof time or peak resident memory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Preflight {
    pub count: usize,
    pub wires: usize,
    pub linear_gates: usize,
    pub multiplication_gates: usize,
    pub byte_queries: usize,
    pub arithmetic_chunks: usize,
    pub trace_variables: usize,
    pub operand_read_cells: usize,
    pub port_variables: usize,
    pub port_cells: usize,
    pub boundary_groups: usize,
    pub maximum_boundary_joint_roots: usize,
    pub port_openings: usize,
}

/// Derive dimensions from actual gates and canonical port planning without
/// creating commitments, proof messages or large operand/read vectors.
pub fn preflight(compiled: &Compiled) -> Result<Preflight, Error> {
    use super::step_layout as layout;
    use crate::adamw_ssa_gkr as kernel;

    let count = compiled.bf16_words.len();
    if !(1..=MAX_WORDS).contains(&count) || compiled.fp8_codes.len() != count {
        return Err(Error::Shape);
    }
    let program = &compiled.circuit.program;
    let groups =
        argument::approved_groups(program, &compiled.groups).map_err(|_| Error::Circuit)?;
    let ports = layout::plan(program.wires, &groups).map_err(|_| Error::Circuit)?;
    let chunks = argument::program_chunks(program).map_err(|_| Error::Circuit)?;
    let trace_variables = chunks
        .iter()
        .map(kernel::trace_variables)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| Error::Circuit)?
        .into_iter()
        .max()
        .ok_or(Error::Circuit)?;
    let operand_read_cells = 1usize
        .checked_shl((trace_variables + 3) as u32)
        .ok_or(Error::Circuit)?;
    if operand_read_cells > 1usize << crate::adamw_wire_logup::MAX_VARIABLES {
        return Err(Error::Circuit);
    }
    let maximum_boundary_joint_roots = (0..layout::batch_count(&ports)
        .map_err(|_| Error::Circuit)?)
        .map(|batch| layout::joint_root_count(&ports, batch))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| Error::Circuit)?
        .into_iter()
        .max()
        .ok_or(Error::Circuit)?;
    Ok(Preflight {
        count,
        wires: program.wires,
        linear_gates: program.linear.len(),
        multiplication_gates: program.mul.len(),
        byte_queries: program.byte_queries.len(),
        arithmetic_chunks: chunks.len(),
        trace_variables,
        operand_read_cells,
        port_variables: ports.variables,
        port_cells: ports.final_wires,
        boundary_groups: groups.len(),
        maximum_boundary_joint_roots,
        port_openings: layout::port_openings(&ports).map_err(|_| Error::Circuit)?,
    })
}

pub fn compile(masters: &[u32]) -> Result<Compiled, Error> {
    if !(1..=MAX_WORDS).contains(&masters.len()) {
        return Err(Error::Shape);
    }
    let mut graph = fp32_graph::Graph::new(masters.len());
    graph.outputs = (0..masters.len()).map(|i| graph.bf16_cast(i)).collect();
    let compiled = graph.compile(masters).map_err(|_| Error::Circuit)?;
    let bf16_words = compiled
        .output_words
        .iter()
        .map(|w| {
            use ark_ff::PrimeField;
            compiled.circuit.witness[w.raw].into_bigint().0[0] as u32
        })
        .collect::<Vec<_>>();
    let input_words = compiled.input_words;
    let output_words = compiled.output_words;
    let mut circuit = adamw_ssa::Circuit {
        witness: compiled.circuit.witness,
        program: compiled.circuit.program,
        inputs: input_words.clone(),
        outputs: output_words.clone(),
    };
    let mut codes = Vec::with_capacity(masters.len());
    let mut code_wires = Vec::with_capacity(masters.len());
    for (input, output) in input_words.iter().zip(&output_words) {
        cast::constrain_abs_at_most_half(&mut circuit, input).map_err(|_| Error::Circuit)?;
        use ark_ff::PrimeField;
        let raw = circuit.witness[output.raw].into_bigint().0[0] as u32;
        let code = cast::e4m3fn_rne(raw).map_err(|_| Error::Circuit)?;
        code_wires.push(
            cast::append_e4m3fn(&mut circuit, output, code)
                .map_err(|_| Error::Circuit)?
                .raw,
        );
        codes.push(code);
    }
    let groups = vec![
        (ROLES[0].into(), input_words.iter().map(|w| w.raw).collect()),
        (
            ROLES[1].into(),
            output_words.iter().map(|w| w.raw).collect(),
        ),
        (ROLES[2].into(), code_wires),
    ];
    let circuit = arithmetic::Circuit {
        witness: circuit.witness,
        program: circuit.program,
    };
    circuit.check().map_err(|_| Error::Circuit)?;
    argument::program_chunks(&circuit.program).map_err(|_| Error::Circuit)?;
    Ok(Compiled {
        circuit,
        groups,
        bf16_words,
        fp8_codes: codes,
    })
}

/// Only public count selects topology. Dummy private zeros are discarded.
pub fn approved(scope: &Scope) -> Result<(Program, Vec<(String, Vec<usize>)>), Error> {
    scope.validate()?;
    let compiled = compile(&vec![0; scope.count])?;
    Ok((compiled.circuit.program, compiled.groups))
}

pub fn context(st: &Statement) -> Result<Vec<u8>, Error> {
    st.validate()?;
    let mut hash = Sha256::new();
    hash.update(b"COMPILED-CPU-PRIVATE-FP32-BF16-E4M3FN-CONVERSION-v1\0");
    hash.update(statement_to_bytes(st));
    Ok(hash.finalize().to_vec())
}

/// The supplied statement must be the auditor's approved claim, not an
/// unauthenticated manifest treated as approval. No equations arrive in a proof.
pub fn verify(expected: &Statement, proof: &Proof) -> Result<(), Error> {
    let context = context(expected)?;
    let (program, groups) = approved(&expected.scope)?;
    argument::verify(&program, &groups, &expected.roots, &context, proof).map_err(|_| Error::Proof)
}

/// Verify all512 conversions under the auditor's approved full-tensor roots.
/// Reject partial scopes before invoking the unchanged arithmetic verifier.
/// No subset-root joins are needed: these three roots directly commit to the
/// complete ordered master, BF16-word and FP8-code vectors, respectively.
pub fn verify_full_tensor(expected: &Statement, proof: &Proof) -> Result<(), Error> {
    expected.validate_full_tensor()?;
    verify(expected, proof)
}

pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = STATEMENT_MAGIC.to_vec();
    wire::put_arr32(&mut out, &st.scope.profile);
    wire::put_arr32(&mut out, &st.scope.run);
    wire::put_usize(&mut out, st.scope.first_coordinate);
    wire::put_usize(&mut out, st.scope.count);
    for root in &st.roots {
        wire::put_usize(&mut out, root.variables);
        wire::put_bool(&mut out, root.commitment.hide);
        wire::put_arr32(&mut out, &root.commitment.root);
    }
    out
}
pub fn statement_from_bytes(bytes: &[u8]) -> Result<Statement, WireError> {
    if bytes.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != STATEMENT_MAGIC {
        return Err(WireError::BadFraming);
    }
    let scope = Scope {
        profile: r.arr32()?,
        run: r.arr32()?,
        first_coordinate: r.usize()?,
        count: r.usize()?,
    };
    let mut roots = Vec::with_capacity(3);
    for _ in 0..3 {
        let variables = r.usize()?;
        let hide = r.bool()?;
        let digest = r.arr32()?;
        roots.push(Root {
            variables,
            commitment: LigeroCommitment::with_hiding(digest, hide),
        });
    }
    r.finish()?;
    let st = Statement {
        scope,
        roots: roots.try_into().map_err(|_| WireError::BadLength)?,
    };
    st.validate().map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}
pub fn proof_to_bytes(proof: &Proof) -> Vec<u8> {
    let mut out = PROOF_MAGIC.to_vec();
    wire::put_bytes(&mut out, &argument::proof_to_bytes(proof));
    out
}
pub fn proof_from_bytes(bytes: &[u8]) -> Result<Proof, WireError> {
    if bytes.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != PROOF_MAGIC {
        return Err(WireError::BadFraming);
    }
    let len = r.read_len()?;
    let proof = argument::proof_from_bytes(r.take(len)?)?;
    r.finish()?;
    Ok(proof)
}
