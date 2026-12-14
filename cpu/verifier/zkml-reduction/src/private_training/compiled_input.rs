//! Approved input quantization for the frozen CPU linear component.
//!
//! Proves 256 raw BF16 inputs -> standard E4M3FN at unit scale. Raw 16-bit
//! encodings are expanded exactly inside the circuit; inputs obey |x|<=4.
//! All three committed compute scales are constrained to BF16 +1. The incoming
//! BF16/E5M2 seed is the public constant in compiled_layer, never a private port.
//! This one stage does not prove the forward dot, loss, backward or AdamW.
use super::{argument, arithmetic, compiled_layer as layer};
use crate::adamw_native_private_pcs::Root;
use crate::adamw_ssa::{self as ssa, fp8_conversion as fp8, Program, WordWires};
use crate::goldilocks::Goldilocks as B;
use ark_ff::One;
use sha2::{Digest, Sha256};

pub const INPUT_WORDS: usize = layer::M * layer::K;
pub const SCALE_WORDS: usize = 3;
pub const UNIT_SCALE_BF16: u16 = 0x3f80;
const INPUT_BOUND_BF16: u16 = 0x4080; // Positive BF16 four.
pub const ROLES: [layer::Role; 3] = [
    layer::Role::InputBf16,
    layer::Role::ComputeScalesBf16,
    layer::Role::InputE4m3fn,
];

pub struct Compiled {
    pub circuit: arithmetic::Circuit,
    pub groups: Vec<(String, Vec<usize>)>,
    /// Private witness helper, not part of a public statement or proof receipt.
    pub codes: Vec<u8>,
}
pub type Proof = argument::Proof;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Circuit,
    Statement,
    Proof,
}

fn bit(circuit: &mut arithmetic::Circuit, value: bool) -> usize {
    let wire = circuit.alloc(B::from(u64::from(value)));
    circuit.assert_product(
        vec![(wire, B::one())],
        vec![(wire, B::one()), (0, -B::one())],
        vec![],
    );
    wire
}

/// Compile the fixed approved topology. Private values determine witness bits,
/// slacks and code hints only; they never select equations or index maps.
pub fn compile(input: &[u16], scales: &[u16]) -> Result<Compiled, Error> {
    if input.len() != INPUT_WORDS || scales.len() != SCALE_WORDS {
        return Err(Error::Shape);
    }
    let mut circuit = arithmetic::Circuit::new();
    let input_wires = input
        .iter()
        .map(|&raw| circuit.alloc(B::from(raw as u64)))
        .collect::<Vec<_>>();
    let scale_wires = scales
        .iter()
        .map(|&raw| circuit.alloc(B::from(raw as u64)))
        .collect::<Vec<_>>();
    for &wire in &scale_wires {
        circuit.assert_zero(vec![
            (wire, B::one()),
            (0, -B::from(UNIT_SCALE_BF16 as u64)),
        ]);
    }
    let mut expanded = Vec::with_capacity(INPUT_WORDS);
    for (&raw, &raw_wire) in input.iter().zip(&input_wires) {
        let bits =
            std::array::from_fn::<_, 16, _>(|index| bit(&mut circuit, (raw >> index) & 1 != 0));
        let reconstructed = circuit.linear(
            bits.iter()
                .enumerate()
                .map(|(i, &wire)| (wire, B::from(1u64 << i)))
                .collect(),
        );
        circuit.assert_zero(vec![(raw_wire, B::one()), (reconstructed, -B::one())]);
        let expanded_raw = circuit.linear(vec![(raw_wire, B::from(1u64 << 16))]);
        // The represented FP32 word is exactly raw16<<16. Low16 bits are
        // actual zero-wire aliases, high16 are the same constrained BF16 bits.
        expanded.push(WordWires {
            raw: expanded_raw,
            bits: std::array::from_fn(|index| if index < 16 { 1 } else { bits[index - 16] }),
        });

        let magnitude = circuit.linear(
            bits[..15]
                .iter()
                .enumerate()
                .map(|(i, &wire)| (wire, B::from(1u64 << i)))
                .collect(),
        );
        let slack = INPUT_BOUND_BF16.wrapping_sub(raw & 0x7fff);
        let low = circuit.alloc(B::from((slack & 255) as u64));
        let high = circuit.alloc(B::from((slack >> 8) as u64));
        circuit.program.byte_queries.extend([low, high]);
        // magnitude<=32767 and two byte limbs<=65535 make the sum <2^17,
        // far below the field modulus. An out-of-range wrapping slack cannot
        // satisfy this equality. This also excludes all BF16 Inf/NaN words.
        circuit.assert_zero(vec![
            (magnitude, B::one()),
            (low, B::one()),
            (high, B::from(256u64)),
            (0, -B::from(INPUT_BOUND_BF16 as u64)),
        ]);
    }
    // Fail early on the actual domain/scale gates, before allocating the much
    // larger FP8 interval witnesses. Valid values always retain one topology.
    circuit.check().map_err(|_| Error::Circuit)?;
    let mut native = ssa::Circuit {
        witness: circuit.witness,
        program: circuit.program,
        inputs: expanded.clone(),
        outputs: vec![],
    };
    let mut codes = Vec::with_capacity(INPUT_WORDS);
    let mut code_wires = Vec::with_capacity(INPUT_WORDS);
    for (&raw, word) in input.iter().zip(&expanded) {
        let code = fp8::e4m3fn_rne((raw as u32) << 16).map_err(|_| Error::Circuit)?;
        let output = fp8::append_e4m3fn(&mut native, word, code).map_err(|_| Error::Circuit)?;
        code_wires.push(output.raw);
        codes.push(code);
    }
    let circuit = arithmetic::Circuit {
        witness: native.witness,
        program: native.program,
    };
    circuit.check().map_err(|_| Error::Circuit)?;
    argument::program_chunks(&circuit.program).map_err(|_| Error::Circuit)?;
    let groups = [input_wires, scale_wires, code_wires]
        .into_iter()
        .zip(ROLES)
        .map(|(wires, role)| (layer::role_spec(role).name.to_owned(), wires))
        .collect();
    Ok(Compiled {
        circuit,
        groups,
        codes,
    })
}

pub fn approved() -> Result<(Program, Vec<(String, Vec<usize>)>), Error> {
    let compiled = compile(&[0; INPUT_WORDS], &[UNIT_SCALE_BF16; SCALE_WORDS])?;
    Ok((compiled.circuit.program, compiled.groups))
}
pub fn expected_roots(st: &layer::Statement) -> Result<[Root; 3], Error> {
    layer::validate_statement(st).map_err(|_| Error::Statement)?;
    Ok([
        layer::root(st, ROLES[0])
            .map_err(|_| Error::Statement)?
            .clone(),
        layer::root(st, ROLES[1])
            .map_err(|_| Error::Statement)?
            .clone(),
        layer::root(st, ROLES[2])
            .map_err(|_| Error::Statement)?
            .clone(),
    ])
}
pub fn context(st: &layer::Statement) -> Result<Vec<u8>, Error> {
    let envelope = layer::stage_context(st, layer::Stage::InputAndSeedQuantization)
        .map_err(|_| Error::Statement)?;
    let mut hash = Sha256::new();
    hash.update(b"COMPILED-CPU-PRIVATE-BF16-INPUT-E4M3FN-UNIT-SCALES-v1\0");
    hash.update(envelope);
    // These are public fixed constants, not witness hints. Hashing them does
    // not substitute for private arithmetic: there is deliberately no private
    // seed root/port for a prover to choose in this approved stage.
    for raw in layer::fixed_seed_bf16() {
        hash.update(raw.to_le_bytes());
    }
    hash.update(layer::fixed_seed_e5m2());
    Ok(hash.finalize().to_vec())
}
pub fn verify(st: &layer::Statement, proof: &Proof) -> Result<(), Error> {
    let context = context(st)?;
    let roots = expected_roots(st)?;
    let (program, groups) = approved()?;
    argument::verify(&program, &groups, &roots, &context, proof).map_err(|_| Error::Proof)
}
