//! Masked native arithmetic checks for verifier-owned, typed SSA programs.
//!
//! This is not an R1CS reduction: linear and multiplication gates have two
//! explicit kernels. The enclosing argument MUST also authenticate every
//! operand read against `canonical_reads(program)` (and prove byte membership).
//! Privacy is conditional on the native PCS and fresh-mask composition premises.
use crate::adamw_native_private_pcs::{self as pcs, Functional, Root};
use crate::adamw_native_sumcheck::{self as sc, Parameters};
use crate::adamw_ssa::Program;
use crate::goldilocks::{
    Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2, eq_eval, eq_weights, lift,
};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};

pub const DEGREE: usize = 9;
pub const MIN_TRACE_VARIABLES: usize = 1;
pub const MAX_TRACE_VARIABLES: usize = 19;
pub const MASK_COEFFICIENTS: usize = 12;
pub const KERNEL_CONTEXT: &[u8] = b"ADAMW-SSA-GKR-KERNEL-v1";
pub const MASK_CONTEXT: &[u8] = b"ADAMW-SSA-GKR-MASK-v1";
pub const AUTH_CONTEXT: &[u8] = b"ADAMW-SSA-GKR-AUTH-v1";
pub const CONSTANT_CONTEXT: &[u8] = b"ADAMW-SSA-GKR-WIRE-ZERO-v1";

#[derive(Clone)]
pub struct Statement {
    pub shape_sha256: [u8; 32],
    pub context: Vec<u8>,
    pub witness: Root,
    pub operands: Root,
    pub wires: usize,
    pub operations: usize,
}
#[derive(Clone)]
pub struct KernelProof {
    pub algebra: Root,
    pub additive: Root,
    pub mask_sum: E,
    pub mask_sum_open: pcs::Proof,
    pub sumcheck: sc::Proof,
    pub masked_values: [E; 4],
    pub additive_at: E,
    pub terminal_open: pcs::Proof,
}
#[derive(Clone)]
pub struct Proof {
    pub constant: pcs::Proof,
    pub linear: KernelProof,
    pub mul: KernelProof,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Context,
    Commitment,
    Entropy,
    Opening,
    OpeningBudget,
    Sumcheck,
    Terminal,
    DegenerateChallenge,
    Unsatisfied,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Family {
    Linear,
    Mul,
}

pub fn same_root(a: &Root, b: &Root) -> bool {
    a.variables == b.variables
        && a.commitment.hide == b.commitment.hide
        && a.commitment.root == b.commitment.root
}
pub fn trace_variables(program: &Program) -> Result<usize, Error> {
    if !program.shape_ok() {
        return Err(Error::Shape);
    }
    let length = program
        .linear
        .len()
        .max(program.mul.len())
        .max(1 << MIN_TRACE_VARIABLES)
        .checked_next_power_of_two()
        .ok_or(Error::Shape)?;
    let n = length.trailing_zeros() as usize;
    if n > MAX_TRACE_VARIABLES {
        return Err(Error::Shape);
    }
    Ok(n)
}
/// The exact verifier-owned read schedule, including all padding reads.
pub fn canonical_reads(program: &Program) -> Result<Vec<usize>, Error> {
    let length = 1usize << trace_variables(program)?;
    let mut reads = vec![0usize; 8 * length];
    for (i, g) in program.linear.iter().enumerate() {
        reads[i] = g.left;
        reads[length + i] = g.right;
        reads[2 * length + i] = g.out;
    }
    for (i, g) in program.mul.iter().enumerate() {
        reads[4 * length + i] = g.left;
        reads[5 * length + i] = g.right;
        reads[6 * length + i] = g.out;
    }
    Ok(reads)
}
pub fn operand_values(program: &Program, witness: &[B]) -> Result<Vec<B>, Error> {
    if witness.len() != program.wires {
        return Err(Error::Shape);
    }
    Ok(canonical_reads(program)?
        .into_iter()
        .map(|w| witness[w])
        .collect())
}
fn validate_root(root: &Root, variables: usize) -> Result<(), Error> {
    if root.variables != variables || pcs::geometry(root).is_err() {
        return Err(Error::Commitment);
    }
    Ok(())
}
pub fn validate(program: &Program, st: &Statement) -> Result<usize, Error> {
    let n = trace_variables(program)?;
    if st.context.is_empty() || st.context.len() > pcs::MAX_CONTEXT {
        return Err(Error::Context);
    }
    if st.shape_sha256 != program.digest()
        || st.wires != program.wires
        || st.operations
            != program
                .linear
                .len()
                .checked_add(program.mul.len())
                .ok_or(Error::Shape)?
    {
        return Err(Error::Shape);
    }
    let nw = program.wires.max(2).next_power_of_two().trailing_zeros() as usize;
    validate_root(&st.witness, nw.max(pcs::MIN_VARIABLES))?;
    validate_root(&st.operands, (n + 3).max(pcs::MIN_VARIABLES))?;
    if same_root(&st.witness, &st.operands) {
        return Err(Error::Commitment);
    }
    Ok(n)
}
pub fn bind_root(t: &mut Transcript, root: &Root) {
    t.absorb_bytes(&(root.variables as u64).to_le_bytes());
    t.absorb_bytes(&[u8::from(root.commitment.hide)]);
    t.absorb_bytes(&root.commitment.root);
}
pub fn seed(program: &Program, st: &Statement) -> Result<Transcript, Error> {
    let n = validate(program, st)?;
    let mut t = Transcript::new(b"ADAMW-TYPED-SSA-PRIVATE-GKR-v1");
    t.absorb_bytes(&st.shape_sha256);
    for v in [st.wires, st.operations, n, DEGREE, pcs::QUERIES] {
        t.absorb_bytes(&(v as u64).to_le_bytes());
    }
    t.absorb_bytes(&(st.context.len() as u64).to_le_bytes());
    t.absorb_bytes(&st.context);
    t.absorb_bytes(
        b"operand-layout:left,right,out,wire0;linear-then-mul;padding-wire0;constant-wire0=1",
    );
    bind_root(&mut t, &st.witness);
    bind_root(&mut t, &st.operands);
    Ok(t)
}
/// Separate mode for a bounded chunk sharing an independently authenticated
/// witness. This mode intentionally does not repeat the constant-wire opening.
/// The enclosing verifier must establish wire0=1 through the primary chunk and
/// require this statement to name that exact same physical witness root.
pub fn seed_shared_witness(program: &Program, st: &Statement) -> Result<Transcript, Error> {
    let mut t = seed(program, st)?;
    t.absorb_bytes(b"ADAMW-TYPED-SSA-SHARED-WITNESS-CHUNK-v1\0");
    Ok(t)
}
pub fn constant_form(st: &Statement) -> Result<Functional, Error> {
    Ok(masking::mle_form(&st.witness, &[], E::one())?)
}
pub fn coefficients(program: &Program, n: usize) -> [Vec<E>; 3] {
    let length = 1usize << n;
    let mut out = [
        vec![E::one(); length],
        vec![E::zero(); length],
        vec![E::zero(); length],
    ];
    for (i, g) in program.linear.iter().enumerate() {
        out[0][i] = lift(g.ca);
        out[1][i] = lift(g.cb);
        out[2][i] = lift(g.constant);
    }
    out
}
pub fn coefficient_values(program: &Program, point: &[E]) -> [E; 3] {
    let mut ca = E::one();
    let mut cb = E::zero();
    let mut c = E::zero();
    for (i, w) in eq_weights(point)
        .into_iter()
        .enumerate()
        .take(program.linear.len())
    {
        let g = &program.linear[i];
        ca += w * (lift(g.ca) - E::one());
        cb += w * lift(g.cb);
        c += w * lift(g.constant);
    }
    [ca, cb, c]
}
pub fn evaluate(family: Family, values: &[E; 4], coefficients: &[E; 3]) -> E {
    match family {
        Family::Linear => {
            values[2] - coefficients[0] * values[0] - coefficients[1] * values[1] - coefficients[2]
        }
        Family::Mul => values[2] - values[0] * values[1],
    }
}
/// A separable weighted opening of all four columns. Weights [1,k,k²,k³]
/// factor across the two block bits even if the PCS split crosses those bits.
pub fn operand_form(
    st: &Statement,
    family: Family,
    point: &[E],
    k: E,
) -> Result<Functional, Error> {
    if point.len() + 3 > st.operands.variables {
        return Err(Error::Shape);
    }
    let split = pcs::geometry(&st.operands)
        .map_err(|_| Error::Commitment)?
        .1
        .trailing_zeros() as usize;
    let mut factors: Vec<[E; 2]> = point.iter().map(|x| [E::one() - x, *x]).collect();
    factors.push([E::one(), k]);
    factors.push([E::one(), k * k]);
    factors.push(match family {
        Family::Linear => [E::one(), E::zero()],
        Family::Mul => [E::zero(), E::one()],
    });
    factors.resize(st.operands.variables, [E::one(), E::zero()]);
    fn product(f: &[[E; 2]]) -> Vec<E> {
        let mut out = vec![E::one()];
        for v in f {
            let old = out;
            out = Vec::with_capacity(2 * old.len());
            out.extend(old.iter().map(|x| *x * v[0]));
            out.extend(old.iter().map(|x| *x * v[1]));
        }
        out
    }
    Ok(Functional {
        row: product(&factors[split..]),
        column: product(&factors[..split]),
    })
}
pub fn challenges(
    family: Family,
    p: &KernelProof,
    n: usize,
    t: &mut Transcript,
) -> Result<Vec<E>, Error> {
    validate_root(&p.algebra, pcs::MIN_VARIABLES)?;
    validate_root(&p.additive, pcs::MIN_VARIABLES)?;
    if same_root(&p.algebra, &p.additive) {
        return Err(Error::Commitment);
    }
    t.absorb_bytes(match family {
        Family::Linear => b"linear".as_slice(),
        Family::Mul => b"mul".as_slice(),
    });
    bind_root(t, &p.algebra);
    bind_root(t, &p.additive);
    Ok((0..n).map(|_| challenge_goldilocks2(t)).collect())
}
pub fn absorb_terminals(t: &mut Transcript, p: &KernelProof) {
    masking::absorb_claims(t, b"ssa-masked-operands", &p.masked_values);
    masking::absorb_claims(t, b"ssa-additive-at", &[p.additive_at]);
}
pub fn terminal_claim(p: &KernelProof, k: E) -> E {
    p.masked_values
        .iter()
        .rev()
        .fold(p.additive_at, |a, v| a * k + v)
}
pub fn terminal_forms(
    st: &Statement,
    family: Family,
    p: &KernelProof,
    r: &[E],
    k: E,
) -> Result<(Vec<Root>, Vec<Functional>), Error> {
    let mut weights = vec![E::zero(); MASK_COEFFICIENTS];
    let basis = [E::one(), r[0], r[0] * r[0]];
    let mut power = E::one();
    for i in 0..4 {
        for j in 0..3 {
            weights[3 * i + j] = power * masking::z(r[0]) * basis[j];
        }
        power *= k;
    }
    let mut g = masking::additive_basis(r.len(), DEGREE, Some(r))?;
    for v in &mut g {
        *v *= power;
    }
    Ok((
        vec![st.operands.clone(), p.algebra.clone(), p.additive.clone()],
        vec![
            operand_form(st, family, r, k)?,
            masking::coefficient_form(&p.algebra, &weights)?,
            masking::coefficient_form(&p.additive, &g)?,
        ],
    ))
}
pub fn verify_kernel(
    program: &Program,
    st: &Statement,
    family: Family,
    p: &KernelProof,
    t: &mut Transcript,
) -> Result<(), Error> {
    let bundle = pcs::OpeningBundle::default();
    let mut backend =
        pcs::VerifierBackend::new(pcs::OpeningMode::Paths, &bundle).map_err(|_| Error::Opening)?;
    let result = verify_kernel_with_backend(program, st, family, p, t, &mut backend)?;
    backend.finish().map_err(|_| Error::Opening)?;
    Ok(result)
}
pub fn verify_kernel_with_backend(
    program: &Program,
    st: &Statement,
    family: Family,
    p: &KernelProof,
    t: &mut Transcript,

    backend: &mut pcs::VerifierBackend<'_>,
) -> Result<(), Error> {
    let n = trace_variables(program)?;
    let tau = challenges(family, p, n, t)?;
    let f = masking::coefficient_form(&p.additive, &masking::additive_basis(n, DEGREE, None)?)?;
    backend
        .verify(
            &[p.additive.clone()],
            &[f],
            p.mask_sum,
            MASK_CONTEXT,
            &p.mask_sum_open,
            t,
        )
        .map_err(|_| Error::Opening)?;
    let rho = masking::nonzero_challenge(t);
    let out = sc::verify_with_round_evaluator(
        rho * p.mask_sum,
        Parameters {
            variables: n,
            degree: DEGREE,
        },
        KERNEL_CONTEXT,
        &p.sumcheck,
        t,
        backend.sumcheck_evaluator(),
    )
    .map_err(|_| Error::Sumcheck)?;
    if masking::z(out.point[0]).is_zero() {
        return Err(Error::DegenerateChallenge);
    }
    if out.value
        != eq_eval(&tau, &out.point)
            * evaluate(
                family,
                &p.masked_values,
                &coefficient_values(program, &out.point),
            )
            + rho * p.additive_at
    {
        return Err(Error::Terminal);
    }
    absorb_terminals(t, p);
    let k = masking::nonzero_challenge(t);
    let (roots, forms) = terminal_forms(st, family, p, &out.point, k)?;
    backend
        .verify(
            &roots,
            &forms,
            terminal_claim(p, k),
            AUTH_CONTEXT,
            &p.terminal_open,
            t,
        )
        .map_err(|_| Error::Opening)
}
fn distinct_roots(st: &Statement, p: &Proof) -> Result<(), Error> {
    // Key by physical digest, not by a potentially relabelled geometry.
    let roots = [
        &st.witness,
        &st.operands,
        &p.linear.algebra,
        &p.linear.additive,
        &p.mul.algebra,
        &p.mul.additive,
    ];
    for i in 0..roots.len() {
        for j in 0..i {
            if roots[i].commitment.root == roots[j].commitment.root {
                return Err(Error::Commitment);
            }
        }
    }
    Ok(())
}
pub fn verify(program: &Program, st: &Statement, p: &Proof) -> Result<(), Error> {
    let bundle = pcs::OpeningBundle::default();
    let mut backend =
        pcs::VerifierBackend::new(pcs::OpeningMode::Paths, &bundle).map_err(|_| Error::Opening)?;
    let result = verify_with_backend(program, st, p, &mut backend)?;
    backend.finish().map_err(|_| Error::Opening)?;
    Ok(result)
}
pub fn verify_with_backend(
    program: &Program,
    st: &Statement,
    p: &Proof,
    backend: &mut pcs::VerifierBackend<'_>,
) -> Result<(), Error> {
    let mut t = seed(program, st)?;
    distinct_roots(st, p)?;
    backend
        .verify(
            &[st.witness.clone()],
            &[constant_form(st)?],
            E::one(),
            CONSTANT_CONTEXT,
            &p.constant,
            &mut t,
        )
        .map_err(|_| Error::Opening)?;
    verify_kernel_with_backend(program, st, Family::Linear, &p.linear, &mut t, backend)?;
    verify_kernel_with_backend(program, st, Family::Mul, &p.mul, &mut t, backend)
}

/// Verify only this bounded chunk's arithmetic against its verifier-owned
/// schedule. This is NOT a standalone argument: the enclosing composition must
/// bind the same witness as the primary chunk, authenticate its constant wire,
/// and authenticate every operand read with the private indexed-wire argument.
pub fn verify_shared_witness(program: &Program, st: &Statement, p: &Proof) -> Result<(), Error> {
    let bundle = pcs::OpeningBundle::default();
    let mut backend =
        pcs::VerifierBackend::new(pcs::OpeningMode::Paths, &bundle).map_err(|_| Error::Opening)?;
    let result = verify_shared_witness_with_backend(program, st, p, &mut backend)?;
    backend.finish().map_err(|_| Error::Opening)?;
    Ok(result)
}
pub fn verify_shared_witness_with_backend(
    program: &Program,
    st: &Statement,
    p: &Proof,
    backend: &mut pcs::VerifierBackend<'_>,
) -> Result<(), Error> {
    if !p.constant.responses.is_empty() {
        return Err(Error::Opening);
    }
    let mut t = seed_shared_witness(program, st)?;
    distinct_roots(st, p)?;
    verify_kernel_with_backend(program, st, Family::Linear, &p.linear, &mut t, backend)?;
    verify_kernel_with_backend(program, st, Family::Mul, &p.mul, &mut t, backend)
}

/// Common utility-only masks; this active path imports no R1CS module.
pub use crate::adamw_gkr_masking as masking;
impl From<masking::Error> for Error {
    fn from(e: masking::Error) -> Self {
        match e {
            masking::Error::Shape => Self::Shape,
            masking::Error::Commitment => Self::Commitment,
            masking::Error::Opening => Self::Opening,
        }
    }
}

// Bounded, canonical packets. Decoding never selects an approved program.
use crate::adamw_pcs_wire::PcsEncoding;
use crate::proof_codec::{get_e, put_e};
use zkml_verifier::wire::{self, Reader, WireError};
pub const MAX_PROOF_BYTES: usize = 5 * crate::adamw_pcs_wire::MAX_PACKET_BYTES + 16384;
const MAGIC: &[u8; 8] = b"AWSAGK01";
const COMPACT_MAGIC: &[u8; 8] = b"AWSAGK04";
fn proof_magic(encoding: PcsEncoding) -> &'static [u8; 8] {
    match encoding {
        PcsEncoding::LegacyV3 => MAGIC,
        PcsEncoding::CompactV4 => COMPACT_MAGIC,
    }
}
const ST_MAGIC: &[u8; 8] = b"AWSAGS01";
fn put_root(out: &mut Vec<u8>, r: &Root) {
    wire::put_usize(out, r.variables);
    wire::put_bool(out, r.commitment.hide);
    wire::put_arr32(out, &r.commitment.root);
}
fn get_root(r: &mut Reader<'_>) -> Result<Root, WireError> {
    let variables = r.usize()?;
    let hide = r.bool()?;
    let root = r.arr32()?;
    let root = Root {
        variables,
        commitment: crate::hash_pcs::LigeroCommitment::with_hiding(root, hide),
    };
    pcs::geometry(&root).map_err(|_| WireError::NonCanonical)?;
    Ok(root)
}
fn len(r: &mut Reader<'_>, max: usize, stride: usize) -> Result<usize, WireError> {
    let n = r.read_len()?;
    if n > max || n > r.remaining() / stride {
        return Err(WireError::BadLength);
    }
    Ok(n)
}
fn put_open(out: &mut Vec<u8>, p: &pcs::Proof, encoding: PcsEncoding) {
    crate::adamw_logup_gkr::put_joint_with_pcs_encoding(out, p, encoding);
}
fn get_open(
    r: &mut Reader<'_>,
    roots: usize,
    encoding: PcsEncoding,
) -> Result<pcs::Proof, WireError> {
    let n = len(r, crate::adamw_pcs_wire::MAX_PACKET_BYTES, 1)?;
    crate::adamw_pcs_wire::joint_from_bytes_with_encoding(r.take(n)?, roots, encoding)
}
fn put_kernel(out: &mut Vec<u8>, p: &KernelProof) {
    put_kernel_with_pcs_encoding(out, p, PcsEncoding::LegacyV3);
}
fn put_kernel_with_pcs_encoding(out: &mut Vec<u8>, p: &KernelProof, encoding: PcsEncoding) {
    put_root(out, &p.algebra);
    put_root(out, &p.additive);
    put_e(out, p.mask_sum);
    put_open(out, &p.mask_sum_open, encoding);
    wire::put_len(out, p.sumcheck.rounds.len());
    for round in &p.sumcheck.rounds {
        wire::put_len(out, round.len());
        for v in round {
            put_e(out, *v);
        }
    }
    for v in p.masked_values {
        put_e(out, v);
    }
    put_e(out, p.additive_at);
    put_open(out, &p.terminal_open, encoding);
}
fn get_kernel(
    r: &mut Reader<'_>,
    n: usize,
    encoding: PcsEncoding,
) -> Result<KernelProof, WireError> {
    let algebra = get_root(r)?;
    let additive = get_root(r)?;
    validate_root(&algebra, pcs::MIN_VARIABLES).map_err(|_| WireError::NonCanonical)?;
    validate_root(&additive, pcs::MIN_VARIABLES).map_err(|_| WireError::NonCanonical)?;
    let mask_sum = get_e(r)?;
    let mask_sum_open = get_open(r, 1, encoding)?;
    let count = len(r, MAX_TRACE_VARIABLES, 8 + (DEGREE + 1) * 16)?;
    if count != n {
        return Err(WireError::BadLength);
    }
    let mut rounds = Vec::with_capacity(count);
    for _ in 0..count {
        let width = len(r, DEGREE + 1, 16)?;
        if width != DEGREE + 1 {
            return Err(WireError::BadLength);
        }
        rounds.push(
            (0..width)
                .map(|_| get_e(r))
                .collect::<Result<Vec<_>, _>>()?,
        );
    }
    let masked_values = [get_e(r)?, get_e(r)?, get_e(r)?, get_e(r)?];
    let additive_at = get_e(r)?;
    let terminal_open = get_open(r, 3, encoding)?;
    Ok(KernelProof {
        algebra,
        additive,
        mask_sum,
        mask_sum_open,
        sumcheck: sc::Proof { rounds },
        masked_values,
        additive_at,
        terminal_open,
    })
}
fn kernel_legacy_encoded_len(p: &KernelProof) -> Result<usize, WireError> {
    crate::adamw_logup_gkr::sum_legacy_lengths([
        82,
        16,
        8,
        crate::adamw_pcs_wire::joint_legacy_encoded_len(&p.mask_sum_open)?,
        crate::adamw_logup_gkr::sumcheck_legacy_encoded_len(&p.sumcheck)?,
        64,
        16,
        8,
        crate::adamw_pcs_wire::joint_legacy_encoded_len(&p.terminal_open)?,
    ])
}
pub fn legacy_encoded_len(p: &Proof) -> Result<usize, WireError> {
    crate::adamw_logup_gkr::sum_legacy_lengths([
        16,
        crate::adamw_pcs_wire::joint_legacy_encoded_len(&p.constant)?,
        kernel_legacy_encoded_len(&p.linear)?,
        kernel_legacy_encoded_len(&p.mul)?,
    ])
}
pub fn to_bytes(p: &Proof) -> Vec<u8> {
    to_bytes_with_pcs_encoding(p, PcsEncoding::LegacyV3)
}
/// Opt-in compact transport; arithmetic, transcript and proof values are unchanged.
pub fn to_compact_bytes(p: &Proof) -> Vec<u8> {
    to_bytes_with_pcs_encoding(p, PcsEncoding::CompactV4)
}
pub fn to_bytes_with_pcs_encoding(p: &Proof, encoding: PcsEncoding) -> Vec<u8> {
    let mut out = Vec::new();
    append_with_pcs_encoding(&mut out, p, encoding);
    out
}
pub(crate) fn append_with_pcs_encoding(out: &mut Vec<u8>, p: &Proof, encoding: PcsEncoding) {
    out.extend_from_slice(proof_magic(encoding));
    put_open(out, &p.constant, encoding);
    put_kernel_with_pcs_encoding(out, &p.linear, encoding);
    put_kernel_with_pcs_encoding(out, &p.mul, encoding);
}
/// Bounded parser only. `n` must come from the caller's canonical chunk, or be
/// checked against it before verification. This does not approve any program.
/// Both ordinary and shared-witness encodings are parsed; their respective
/// verifiers enforce presence or absence of the constant-wire opening.
pub(crate) fn decode_proof(n: usize, bytes: &[u8]) -> Result<Proof, WireError> {
    decode_proof_with_pcs_encoding(n, bytes, PcsEncoding::LegacyV3)
}
pub(crate) fn decode_proof_with_pcs_encoding(
    n: usize,
    bytes: &[u8],
    encoding: PcsEncoding,
) -> Result<Proof, WireError> {
    if !(MIN_TRACE_VARIABLES..=MAX_TRACE_VARIABLES).contains(&n) || bytes.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != proof_magic(encoding) {
        return Err(WireError::BadFraming);
    }
    let constant_len = len(&mut r, crate::adamw_pcs_wire::MAX_PACKET_BYTES, 1)?;
    let constant_bytes = r.take(constant_len)?;
    let empty = pcs::Proof { responses: vec![] };
    let constant = if constant_bytes
        == crate::adamw_pcs_wire::joint_to_bytes_with_encoding(&empty, encoding)
    {
        empty
    } else {
        // The global PCS decoder deliberately refuses zero expected roots.
        // Only the exact canonical empty field above represents a shared chunk;
        // all ordinary openings retain the established one-root parser.
        crate::adamw_pcs_wire::joint_from_bytes_with_encoding(constant_bytes, 1, encoding)?
    };
    let mut expanded = crate::adamw_logup_gkr::LegacyBudget::new(16, MAX_PROOF_BYTES)?;
    expanded.add(crate::adamw_pcs_wire::joint_legacy_encoded_len(&constant)?)?;
    let linear = get_kernel(&mut r, n, encoding)?;
    expanded.add(kernel_legacy_encoded_len(&linear)?)?;
    let mul = get_kernel(&mut r, n, encoding)?;
    expanded.add(kernel_legacy_encoded_len(&mul)?)?;
    r.finish()?;
    Ok(Proof {
        constant,
        linear,
        mul,
    })
}
pub fn from_bytes(program: &Program, bytes: &[u8]) -> Result<Proof, WireError> {
    from_bytes_with_pcs_encoding(program, bytes, PcsEncoding::LegacyV3)
}
pub fn from_compact_bytes(program: &Program, bytes: &[u8]) -> Result<Proof, WireError> {
    from_bytes_with_pcs_encoding(program, bytes, PcsEncoding::CompactV4)
}
pub fn from_bytes_with_pcs_encoding(
    program: &Program,
    bytes: &[u8],
    encoding: PcsEncoding,
) -> Result<Proof, WireError> {
    let n = trace_variables(program).map_err(|_| WireError::NonCanonical)?;
    let p = decode_proof_with_pcs_encoding(n, bytes, encoding)?;
    // Preserve this established API as the ordinary, constant-authenticating
    // kernel decoder. Shared chunks are decoded by their enclosing argument.
    if p.constant.responses.len() != 1 {
        return Err(WireError::BadLength);
    }
    Ok(p)
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = ST_MAGIC.to_vec();
    wire::put_arr32(&mut out, &st.shape_sha256);
    wire::put_bytes(&mut out, &st.context);
    put_root(&mut out, &st.witness);
    put_root(&mut out, &st.operands);
    wire::put_usize(&mut out, st.wires);
    wire::put_usize(&mut out, st.operations);
    out
}
/// Bounded structural parser, not program approval or proof verification.
pub(crate) fn decode_statement(bytes: &[u8]) -> Result<Statement, WireError> {
    if bytes.len() > pcs::MAX_CONTEXT + 160 {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != ST_MAGIC {
        return Err(WireError::BadFraming);
    }
    let shape_sha256 = r.arr32()?;
    let n = len(&mut r, pcs::MAX_CONTEXT, 1)?;
    let context = r.take(n)?.to_vec();
    let witness = get_root(&mut r)?;
    let operands = get_root(&mut r)?;
    let wires = r.usize()?;
    let operations = r.usize()?;
    r.finish()?;
    let st = Statement {
        shape_sha256,
        context,
        witness,
        operands,
        wires,
        operations,
    };
    if st.wires < 2
        || st.wires > 1usize << pcs::MAX_VARIABLES
        || st.operations > 2usize << MAX_TRACE_VARIABLES
        || st.context.is_empty()
    {
        return Err(WireError::BadLength);
    }
    Ok(st)
}
pub fn statement_from_bytes(program: &Program, bytes: &[u8]) -> Result<Statement, WireError> {
    let st = decode_statement(bytes)?;
    validate(program, &st).map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::adamw_ssa::{LinearGate, MulGate};
    use ark_ff::Field;
    fn program() -> Program {
        Program {
            wires: 4,
            linear: vec![
                LinearGate {
                    left: 0,
                    right: 0,
                    out: 1,
                    ca: B::zero(),
                    cb: B::zero(),
                    constant: B::zero(),
                },
                LinearGate {
                    left: 2,
                    right: 0,
                    out: 3,
                    ca: B::from(2u64),
                    cb: B::zero(),
                    constant: B::one(),
                },
            ],
            mul: vec![MulGate {
                left: 0,
                right: 2,
                out: 2,
            }],
            byte_queries: vec![2],
        }
    }
    fn root(vars: usize, id: u8) -> Root {
        Root {
            variables: vars,
            commitment: crate::hash_pcs::LigeroCommitment::with_hiding([id; 32], true),
        }
    }
    #[test]
    fn canonical_schedule_and_metadata() {
        let p = program();
        let n = trace_variables(&p).unwrap();
        assert_eq!(n, 1);
        let reads = canonical_reads(&p).unwrap();
        assert_eq!(reads.len(), 8 << n);
        assert_eq!(reads[0], 0);
        assert_eq!(reads[1], 2);
        assert_eq!(reads[(2 << n) + 1], 3);
        assert!(reads[3 << n..4 << n].iter().all(|v| *v == 0));
        let st = Statement {
            shape_sha256: p.digest(),
            context: b"test".to_vec(),
            witness: root(15, 1),
            operands: root(15, 2),
            wires: 4,
            operations: 3,
        };
        assert_eq!(validate(&p, &st), Ok(1));
        let mut bad = st.clone();
        bad.shape_sha256[0] ^= 1;
        assert_eq!(validate(&p, &bad), Err(Error::Shape));
        let bytes = statement_to_bytes(&st);
        assert!(statement_from_bytes(&p, &bytes).is_ok());
        let mut trail = bytes;
        trail.push(0);
        assert!(statement_from_bytes(&p, &trail).is_err());
    }
    #[test]
    fn four_column_authentication_is_exact() {
        let p = program();
        let k = E::from(7u64);
        // Exercise block bits below, across, and above the native PCS split.
        // These are functional unit tests, not approved statement templates.
        for n in [1usize, 12, 13, 15, 19] {
            let st = Statement {
                shape_sha256: p.digest(),
                context: b"test".to_vec(),
                witness: root(15, 1),
                operands: root((n + 3).max(15), 2),
                wires: 4,
                operations: 3,
            };
            let point = vec![E::from(3u64); n];
            for family in [Family::Linear, Family::Mul] {
                let f = operand_form(&st, family, &point, k).unwrap();
                let columns = f.column.len();
                for i in [0usize, 1, (1 << n) - 1] {
                    let w: E = point
                        .iter()
                        .enumerate()
                        .map(|(j, r)| if i >> j & 1 == 1 { *r } else { E::one() - r })
                        .product();
                    for block in 0..4 {
                        let offset = if family == Family::Linear { 0 } else { 4 };
                        let index = (offset + block) * (1 << n) + i;
                        assert_eq!(
                            f.row[index / columns] * f.column[index % columns],
                            w * k.pow([block as u64])
                        );
                    }
                }
            }
        }
    }
    #[test]
    fn shared_and_ordinary_packet_decoders_preserve_their_constant_modes() {
        // Codec fixtures only: these synthetic zero messages are NOT proofs.
        fn opening(count: usize) -> pcs::Proof {
            let query = pcs::Query {
                index: 0,
                original: vec![],
                original_path: vec![],
                mask: E::zero(),
                mask_nonce: [0; pcs::MASK_NONCE_BYTES],
                mask_path: vec![],
                code_blind: E::zero(),
                code_blind_nonce: [0; pcs::MASK_NONCE_BYTES],
                code_blind_path: vec![],
            };
            let response = pcs::Response {
                mask_root: [0; 32],
                blended: vec![],
                code_blind_root: [0; 32],
                code_test: vec![],
                queries: vec![query; pcs::QUERIES],
            };
            pcs::Proof {
                responses: vec![response; count],
            }
        }
        fn kernel(n: usize, tag: u8) -> KernelProof {
            KernelProof {
                algebra: root(pcs::MIN_VARIABLES, tag),
                additive: root(pcs::MIN_VARIABLES, tag + 1),
                mask_sum: E::zero(),
                mask_sum_open: opening(1),
                sumcheck: sc::Proof {
                    rounds: vec![vec![E::zero(); DEGREE + 1]; n],
                },
                masked_values: [E::zero(); 4],
                additive_at: E::zero(),
                terminal_open: opening(3),
            }
        }
        let p = program();
        let n = trace_variables(&p).unwrap();
        let mut packet = Proof {
            constant: opening(1),
            linear: kernel(n, 3),
            mul: kernel(n, 5),
        };
        let ordinary = to_bytes(&packet);
        assert_eq!(legacy_encoded_len(&packet).unwrap(), ordinary.len());
        let compact_ordinary = to_compact_bytes(&packet);
        let decoded_compact = from_compact_bytes(&p, &compact_ordinary).unwrap();
        assert_eq!(to_bytes(&decoded_compact), ordinary);
        assert_eq!(to_compact_bytes(&decoded_compact), compact_ordinary);
        assert!(from_bytes(&p, &compact_ordinary).is_err());
        assert!(from_compact_bytes(&p, &ordinary).is_err());
        assert_eq!(to_bytes(&decode_proof(n, &ordinary).unwrap()), ordinary);
        assert_eq!(to_bytes(&from_bytes(&p, &ordinary).unwrap()), ordinary);
        packet.constant = pcs::Proof { responses: vec![] };
        let shared = to_bytes(&packet);
        let compact_shared = to_compact_bytes(&packet);
        let decoded_compact =
            decode_proof_with_pcs_encoding(n, &compact_shared, PcsEncoding::CompactV4).unwrap();
        assert!(decoded_compact.constant.responses.is_empty());
        assert_eq!(to_bytes(&decoded_compact), shared);
        assert!(from_compact_bytes(&p, &compact_shared).is_err());
        let mut mixed_empty = compact_shared.clone();
        // Both canonical empty native encodings are 16 bytes; swapping only
        // their version must not allow a V3 empty field in a compact chunk.
        mixed_empty[23] = b'3';
        assert!(decode_proof_with_pcs_encoding(n, &mixed_empty, PcsEncoding::CompactV4).is_err());
        let decoded = decode_proof(n, &shared).unwrap();
        assert!(decoded.constant.responses.is_empty());
        assert_eq!(to_bytes(&decoded), shared);
        assert!(from_bytes(&p, &shared).is_err());
        let mut malformed_empty = crate::adamw_pcs_wire::joint_to_bytes(&packet.constant);
        malformed_empty.push(0);
        let mut noncanonical = MAGIC.to_vec();
        wire::put_bytes(&mut noncanonical, &malformed_empty);
        put_kernel(&mut noncanonical, &packet.linear);
        put_kernel(&mut noncanonical, &packet.mul);
        assert!(decode_proof(n, &noncanonical).is_err());
    }
    #[test]
    fn structural_statement_decode_does_not_approve_the_program_or_mode() {
        let p = program();
        let mut st = Statement {
            shape_sha256: [9; 32],
            context: b"chunk-test".to_vec(),
            witness: root(15, 1),
            operands: root(15, 2),
            wires: 4,
            operations: 3,
        };
        let bytes = statement_to_bytes(&st);
        assert!(decode_statement(&bytes).is_ok());
        assert!(statement_from_bytes(&p, &bytes).is_err());
        st.shape_sha256 = p.digest();
        assert!(statement_from_bytes(&p, &statement_to_bytes(&st)).is_ok());
        let mut normal = seed(&p, &st).unwrap();
        let mut shared = seed_shared_witness(&p, &st).unwrap();
        assert_ne!(
            challenge_goldilocks2(&mut normal),
            challenge_goldilocks2(&mut shared)
        );
        st.wires = (1usize << pcs::MAX_VARIABLES) + 1;
        assert!(decode_statement(&statement_to_bytes(&st)).is_err());
        assert!(decode_proof(MAX_TRACE_VARIABLES + 1, b"AWSAGK01").is_err());
    }
    #[test]
    fn coefficient_padding_and_kernel_rules() {
        let p = program();
        let c = coefficients(&p, 15);
        assert_eq!(c[0][42], E::one());
        assert_eq!(c[1][42], E::zero());
        assert_eq!(c[2][42], E::zero());
        assert!(
            evaluate(
                Family::Linear,
                &[E::one(); 4],
                &[E::one(), E::zero(), E::zero()]
            )
            .is_zero()
        );
        assert!(evaluate(Family::Mul, &[E::one(); 4], &[E::zero(); 3]).is_zero());
        assert!(from_bytes(&p, b"AWSAGK01").is_err());
    }
}
