//! Pinned CPU linear-layer custom VJP, with all256 dX and512 dW outputs.
//!
//! Public E5M2 seed codes represent P/64, |P|<=16. E4M3FN operands represent
//! U/512, with |X|<=4 and |W|<=0.5. Products and partial sums are therefore
//! exactly representable FP32 multiples of2^-15: |dX|<=2 and |dW|<=8.
//! Multiplying each integer sum by8 reuses the proved forward BF16 RNE
//! intervals on their2^-18 grid, without introducing numerical approximation.
//! All declared rounding and positive-zero behavior is retained.
//!
//! This is the pinned Haliax custom VJP, not the mathematical derivative of
//! discrete FP8 rounding. Native-dot/+0 behavior remains the captured primitive
//! assumption, with the existing conditional PCS/masking/LogUp premises.
use super::{
    argument, arithmetic::Circuit, compiled_forward as forward, compiled_layer as layer,
    step_layout,
};
use crate::adamw_native_private_pcs::Root;
use crate::adamw_ssa::{Program, Wire};
use crate::goldilocks::Goldilocks as B;
use ark_ff::One;
use sha2::{Digest, Sha256};

pub const INPUT_WORDS: usize = layer::M * layer::K;
pub const WEIGHT_WORDS: usize = layer::N * layer::K;
pub const SEED_WORDS: usize = layer::M * layer::N;
const UNIT: u16 = 0x3f80;
pub const ROLES: [layer::Role; 6] = [
    layer::Role::InputE4m3fn,
    layer::Role::WeightE4m3fn,
    layer::Role::ComputeScalesBf16,
    layer::Role::InputGradientBf16,
    layer::Role::LocalWeightGradientBf16,
    layer::Role::WeightGradientFp32,
];
pub struct Compiled {
    pub circuit: Circuit,
    pub groups: Vec<(String, Vec<Wire>)>,
    /// Private witness helpers, not public artifact contents by default.
    pub input_gradient: Vec<u16>,
    pub local_weight_gradient: Vec<u16>,
    pub weight_gradient: Vec<u32>,
    pub integer_dx: Vec<i64>,
    pub integer_dw: Vec<i64>,
}
pub type Proof = argument::Proof;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Seed,
    Circuit,
    Statement,
    Proof,
}
fn coefficient(value: i64) -> B {
    if value < 0 {
        -B::from(value.unsigned_abs())
    } else {
        B::from(value as u64)
    }
}

/// Verifier-owned fixed public seed in units1/64. Validate normal/zero format,
/// exact grid membership and the0.25 magnitude bound before embedding constants
/// into the approved program. No prover-supplied seed or arbitrary dy port.
pub fn fixed_seed_units64() -> Result<[i64; SEED_WORDS], Error> {
    let codes = layer::fixed_seed_e5m2();
    let mut result = [0i64; SEED_WORDS];
    for (index, code) in codes.into_iter().enumerate() {
        let magnitude = code & 127;
        if magnitude == 0 {
            continue;
        }
        let exponent = (magnitude >> 2) & 31;
        if exponent == 0 || exponent == 31 {
            return Err(Error::Seed);
        }
        let numerator = (4 + u64::from(magnitude & 3)) << exponent;
        if numerator % 2048 != 0 || numerator / 2048 > 16 {
            return Err(Error::Seed);
        }
        let units = (numerator / 2048) as i64;
        result[index] = if code & 128 == 0 { units } else { -units };
    }
    Ok(result)
}
fn integer_sums(input: &[u8], weights: &[u8], seed: &[i64; SEED_WORDS]) -> (Vec<i64>, Vec<i64>) {
    let dx = (0..INPUT_WORDS)
        .map(|index| {
            let (row, k) = (index / layer::K, index % layer::K);
            (0..layer::N)
                .map(|n| {
                    seed[row * layer::N + n] * forward::signed_units(weights[n * layer::K + k])
                })
                .sum()
        })
        .collect();
    let dw = (0..WEIGHT_WORDS)
        .map(|index| {
            let (n, k) = (index / layer::K, index % layer::K);
            (0..layer::M)
                .map(|row| {
                    seed[row * layer::N + n] * forward::signed_units(input[row * layer::K + k])
                })
                .sum()
        })
        .collect();
    (dx, dw)
}
fn preflight(circuit: &Circuit, groups: &[(String, Vec<Wire>)]) -> Result<(), Error> {
    for chunk in argument::program_chunks(&circuit.program).map_err(|_| Error::Circuit)? {
        let n = crate::adamw_ssa_gkr::trace_variables(&chunk).map_err(|_| Error::Circuit)?;
        if 1usize
            .checked_shl((n + 3) as u32)
            .is_none_or(|v| v > 1usize << crate::adamw_wire_logup::MAX_VARIABLES)
        {
            return Err(Error::Circuit);
        }
    }
    let all = argument::approved_groups(&circuit.program, groups).map_err(|_| Error::Circuit)?;
    let plan = step_layout::plan(circuit.program.wires, &all).map_err(|_| Error::Circuit)?;
    step_layout::port_openings(&plan).map_err(|_| Error::Circuit)?;
    Ok(())
}
pub fn compile(input: &[u8], weights: &[u8], scales: &[u16]) -> Result<Compiled, Error> {
    if input.len() != INPUT_WORDS || weights.len() != WEIGHT_WORDS || scales.len() != 3 {
        return Err(Error::Shape);
    }
    let seed = fixed_seed_units64()?;
    let (dx, dw) = integer_sums(input, weights, &seed);
    let input_gradient = dx
        .into_iter()
        .map(|sum| forward::bf16_hint(sum * 8))
        .collect::<Vec<_>>();
    let local_weight_gradient = dw
        .into_iter()
        .map(|sum| forward::bf16_hint(sum * 8))
        .collect::<Vec<_>>();
    let weight_gradient = local_weight_gradient
        .iter()
        .map(|&raw| u32::from(raw) << 16)
        .collect::<Vec<_>>();
    compile_claim(
        input,
        weights,
        scales,
        &input_gradient,
        &local_weight_gradient,
        &weight_gradient,
    )
}

/// All three output arrays are witness hints. Wrong transposes, BF16 rounding
/// or FP32 expansions build the same approved equations and must fail them.
pub fn compile_claim(
    input: &[u8],
    weights: &[u8],
    scales: &[u16],
    claimed_input_gradient: &[u16],
    claimed_local_weight_gradient: &[u16],
    claimed_weight_gradient: &[u32],
) -> Result<Compiled, Error> {
    if input.len() != INPUT_WORDS
        || weights.len() != WEIGHT_WORDS
        || scales.len() != 3
        || claimed_input_gradient.len() != INPUT_WORDS
        || claimed_local_weight_gradient.len() != WEIGHT_WORDS
        || claimed_weight_gradient.len() != WEIGHT_WORDS
    {
        return Err(Error::Shape);
    }
    let seed = fixed_seed_units64()?;
    let mut circuit = Circuit::new();
    let inputs = input
        .iter()
        .map(|&v| circuit.alloc(B::from(v as u64)))
        .collect::<Vec<_>>();
    let masters = weights
        .iter()
        .map(|&v| circuit.alloc(B::from(v as u64)))
        .collect::<Vec<_>>();
    let scales = scales
        .iter()
        .map(|&v| circuit.alloc(B::from(v as u64)))
        .collect::<Vec<_>>();
    for &wire in &scales {
        circuit.assert_zero(vec![(wire, B::one()), (0, -B::from(UNIT as u64))]);
    }
    let x = input
        .iter()
        .zip(&inputs)
        .map(|(&code, &wire)| forward::decode(&mut circuit, wire, code, 0x48))
        .collect::<Vec<_>>();
    let w = weights
        .iter()
        .zip(&masters)
        .map(|(&code, &wire)| forward::decode(&mut circuit, wire, code, 0x30))
        .collect::<Vec<_>>();
    circuit.check().map_err(|_| Error::Circuit)?;
    let (integer_dx, integer_dw) = integer_sums(input, weights, &seed);
    let mut dx = Vec::with_capacity(INPUT_WORDS);
    for index in 0..INPUT_WORDS {
        let (row, k) = (index / layer::K, index % layer::K);
        let sum = circuit.linear(
            (0..layer::N)
                .map(|n| (w[n * layer::K + k], coefficient(seed[row * layer::N + n])))
                .collect(),
        );
        let scaled = circuit.linear(vec![(sum, B::from(8u64))]);
        dx.push(forward::output_interval(
            &mut circuit,
            scaled,
            integer_dx[index] * 8,
            claimed_input_gradient[index],
        ));
    }
    let mut dw = Vec::with_capacity(WEIGHT_WORDS);
    let mut stored = Vec::with_capacity(WEIGHT_WORDS);
    for index in 0..WEIGHT_WORDS {
        let (n, k) = (index / layer::K, index % layer::K);
        let sum = circuit.linear(
            (0..layer::M)
                .map(|row| (x[row * layer::K + k], coefficient(seed[row * layer::N + n])))
                .collect(),
        );
        let scaled = circuit.linear(vec![(sum, B::from(8u64))]);
        let local = forward::output_interval(
            &mut circuit,
            scaled,
            integer_dw[index] * 8,
            claimed_local_weight_gradient[index],
        );
        dw.push(local);
        let raw = circuit.alloc(B::from(claimed_weight_gradient[index]));
        circuit.assert_zero(vec![(raw, B::one()), (local, -B::from(65536u64))]);
        stored.push(raw);
    }
    let groups = [inputs, masters, scales, dx, dw, stored]
        .into_iter()
        .zip(ROLES)
        .map(|(wires, role)| (layer::role_spec(role).name.to_owned(), wires))
        .collect::<Vec<_>>();
    circuit.check().map_err(|_| Error::Circuit)?;
    preflight(&circuit, &groups)?;
    Ok(Compiled {
        circuit,
        groups,
        input_gradient: claimed_input_gradient.to_vec(),
        local_weight_gradient: claimed_local_weight_gradient.to_vec(),
        weight_gradient: claimed_weight_gradient.to_vec(),
        integer_dx,
        integer_dw,
    })
}
pub fn approved() -> Result<(Program, Vec<(String, Vec<Wire>)>), Error> {
    let c = compile(&[0; INPUT_WORDS], &[0; WEIGHT_WORDS], &[UNIT; 3])?;
    Ok((c.circuit.program, c.groups))
}
pub fn expected_roots(st: &layer::Statement) -> Result<[Root; 6], Error> {
    layer::validate_statement(st).map_err(|_| Error::Statement)?;
    let roots = ROLES
        .into_iter()
        .map(|role| layer::root(st, role).cloned().map_err(|_| Error::Statement))
        .collect::<Result<Vec<_>, _>>()?;
    roots.try_into().map_err(|_| Error::Statement)
}
pub fn context(st: &layer::Statement) -> Result<Vec<u8>, Error> {
    let envelope =
        layer::stage_context(st, layer::Stage::CustomBackward).map_err(|_| Error::Statement)?;
    let seed = fixed_seed_units64()?;
    let mut hash = Sha256::new();
    hash.update(b"COMPILED-CPU-PRIVATE-LINEAR-CUSTOM-VJP-E5M2-GRID2^-15-BF16-RNE-v1\0");
    hash.update(envelope);
    for raw in layer::fixed_seed_bf16() {
        hash.update(raw.to_le_bytes());
    }
    hash.update(layer::fixed_seed_e5m2());
    for value in seed {
        hash.update(value.to_le_bytes());
    }
    Ok(hash.finalize().to_vec())
}
pub fn verify(st: &layer::Statement, proof: &Proof) -> Result<(), Error> {
    let context = context(st)?;
    let roots = expected_roots(st)?;
    let (program, groups) = approved()?;
    argument::verify(&program, &groups, &roots, &context, proof).map_err(|_| Error::Proof)
}
