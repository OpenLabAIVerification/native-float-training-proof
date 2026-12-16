//! Lookup argument: proves that a committed `values` vector and its
//! committed `outputs` vector are pointwise consistent with a public
//! table (e.g. a ReLU truth table, or later an exp table for softmax),
//! without the verifier seeing `values`/`outputs` in full.
//!
//! Scope note: this is a simplified M0 construction, not the succinct
//! hiding logUp/Lasso-style argument planned for M2. The prover openly
//! reveals, for each witness index, *which* table entry it maps to (a
//! `perm: Vec<usize>` of table indices). This is consistent with the
//! rest of this prototype's PCS, which is already documented as sound-
//! but-not-hiding: we're validating the commit/prove/verify plumbing
//! here, not attempting zero-knowledge or asymptotic succinctness yet.
//!
//! Given the revealed mapping, soundness reduces to checking two
//! random-linear-combination identities:
//!   sum_i beta^i * values[i]  == sum_i beta^i * table.inputs[perm[i]]
//!   sum_i gamma^i * outputs[i] == sum_i gamma^i * table.outputs[perm[i]]
//! The right-hand sides are directly computable by the verifier (table is
//! public, perm is revealed); the left-hand sides are bound to the actual
//! committed `values`/`outputs` via our existing sumcheck+PCS machinery
//! (reusing the "sum of a committed vector" trick: sumcheck against a
//! second, verifier-computable factor -- the vector of challenge powers).

use crate::bf16::Bf16;
use crate::fp8::Fp8;
use crate::pcs::{self, EvalProof, MatrixCommitment, PcsError, PcsParams};
use crate::sumcheck::{self, SumcheckError, SumcheckProof};
use crate::transcript::Transcript;
use ark_ec::CurveGroup;
use ark_ff::{BigInteger, PrimeField};
use ark_poly::DenseMultilinearExtension;
use rayon::prelude::*;
use std::collections::HashMap;

// **The VERIFIER half of this module lives in `zkml_reduction::lookup`**
// (TCB_SPLIT_MAP.md §5.2 step 2): `verify_chained`, `ChainedLookupProof`,
// `LookupError`, `evaluate_mle`, the post-reveal point derivation — and
// `Table`, which is `S` and had to cross with them. The chained argument IS
// "the outputs are what the PUBLIC table says", so a table the auditor does not
// hold is a table the prover chose.
//
// Re-exported, so `crate::lookup::Table` and friends still resolve at every
// call site and no transcript byte moves. The table constructors, the specs,
// `table_perm`, `table_index`, `prove_chained` and the BN254-era committed
// `prove`/`verify` stayed here with the prover.
pub use zkml_reduction::lookup::*;

/// A ReLU table over the centered-representation domain -range..=range
/// (non-negative v -> F::from(v); negative v -> -F::from(-v)), matching
/// the signed-integer-in-a-prime-field convention this prototype will
/// reuse for quantized values from M1 onward.
pub fn relu_table<F: PrimeField>(range: i64) -> Table<F> {
    let mut inputs = Vec::new();
    let mut outputs = Vec::new();
    for v in -range..=range {
        let f = if v >= 0 { F::from(v as u64) } else { -F::from((-v) as u64) };
        inputs.push(f);
        outputs.push(if v >= 0 { f } else { F::zero() });
    }
    Table { inputs, outputs }
}

/// A GELU table over the full FP8 alphabet, same construction as
/// `exp_table`: inputs are requantized to FP8 before the nonlinearity
/// (the pipeline's standard accumulate-wide/cast-back step), so 256
/// entries cover every possible input, and outputs are requantized FP8.
/// Uses the exact GELU (x * Phi(x) via erf) -- baked into the public
/// table at construction, so no runtime libm determinism concern.
pub fn gelu_table<F: PrimeField>() -> Table<F> {
    fn erf(x: f64) -> f64 {
        // Abramowitz & Stegun 7.1.26, |error| <= 1.5e-7 -- far below
        // FP8's output resolution, and deterministic given fixed f64 ops.
        let sign = if x < 0.0 { -1.0 } else { 1.0 };
        let x = x.abs();
        let t = 1.0 / (1.0 + 0.3275911 * x);
        let y = 1.0
            - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592)
                * t
                * (-x * x).exp();
        sign * y
    }
    let mut inputs = Vec::with_capacity(256);
    let mut outputs = Vec::with_capacity(256);
    for sign in [false, true] {
        for exp in 0u8..=15 {
            for mantissa in 0u8..=7 {
                let fp8 = Fp8 { sign, exp, mantissa };
                let x = fp8.dequantize();
                let gelu = x * 0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2));
                inputs.push(fp8.to_field::<F>());
                outputs.push(Fp8::quantize(gelu).to_field::<F>());
            }
        }
    }
    Table { inputs, outputs }
}

/// SiLU (x * sigmoid(x), a.k.a. swish) over the full FP8 alphabet --
/// the SwiGLU gate nonlinearity for Llama-family MLPs. Same
/// construction as `gelu_table`: inputs are the 256 FP8 values,
/// outputs are FP8-requantized.
pub fn silu_table<F: PrimeField>() -> Table<F> {
    let mut inputs = Vec::with_capacity(256);
    let mut outputs = Vec::with_capacity(256);
    for sign in [false, true] {
        for exp in 0u8..=15 {
            for mantissa in 0u8..=7 {
                let fp8 = Fp8 { sign, exp, mantissa };
                let x = fp8.dequantize();
                let silu = x / (1.0 + (-x).exp());
                inputs.push(fp8.to_field::<F>());
                outputs.push(Fp8::quantize(silu).to_field::<F>());
            }
        }
    }
    Table { inputs, outputs }
}

/// GELU table for the mixed-precision (BF16-activation) pipeline: covers the
/// ENTIRE BF16 alphabet (2 signs x 255 exponents x 128 mantissas = 65280
/// entries), so any BF16 up-projection output is always present -- built once
/// and reused across every layer/step. Uses `gelu_new` (the tanh
/// approximation, HF GPT-2's default `activation_function`), matching
/// `python/fp8_sim.py`'s `gelu_new` exactly so the proven activation
/// reproduces the parity target. Outputs are requantized to BF16.
///
/// f64 handles extremes gracefully: for very large |x|, x^3 -> +-inf, the
/// tanh argument -> +-inf, tanh -> +-1, so gelu_new(x) -> x (x>0) or 0 (x<0);
/// no NaN, no clamping needed.
pub fn gelu_new_table<F: PrimeField>() -> Table<F> {
    fn gelu_new(x: f64) -> f64 {
        const C: f64 = 0.7978845608028654; // sqrt(2/pi)
        0.5 * x * (1.0 + (C * (x + 0.044715 * x * x * x)).tanh())
    }
    let mut inputs = Vec::with_capacity(65280);
    let mut outputs = Vec::with_capacity(65280);
    for sign in [false, true] {
        for exp in 0u8..=254 {
            for mantissa in 0u8..=127 {
                let b = Bf16 { sign, exp, mantissa };
                let x = b.dequantize();
                inputs.push(b.to_field::<F>());
                outputs.push(Bf16::quantize(gelu_new(x)).to_field::<F>());
            }
        }
    }
    Table { inputs, outputs }
}

/// SiLU (x * sigmoid(x)) over the ENTIRE BF16 alphabet, for the
/// mixed-precision Llama stream (SwiGLU gate on BF16 activations) --
/// same construction as `gelu_new_table`. f64 handles extremes: for
/// large |x|, sigmoid saturates to 1 (x>0) or 0 (x<0), so silu(x) -> x
/// or -0; no NaN, no clamping needed.
pub fn silu_bf16_table<F: PrimeField>() -> Table<F> {
    let mut inputs = Vec::with_capacity(65280);
    let mut outputs = Vec::with_capacity(65280);
    for sign in [false, true] {
        for exp in 0u8..=254 {
            for mantissa in 0u8..=127 {
                let b = Bf16 { sign, exp, mantissa };
                let x = b.dequantize();
                inputs.push(b.to_field::<F>());
                outputs.push(Bf16::quantize(x / (1.0 + (-x).exp())).to_field::<F>());
            }
        }
    }
    Table { inputs, outputs }
}

/// Turn any of this module's PUBLIC table constructors into the pointwise spec a
/// verifier holds a proof-supplied table to. See [`silu_bf16_spec`] for the full
/// argument; this is the shared machinery.
fn spec_of_public_table<F: PrimeField>(table: Table<F>) -> impl Fn(F) -> F {
    let index = table_index(&table.inputs);
    move |v: F| {
        index
            .get(&v)
            .map(|&j| table.outputs[j])
            .unwrap_or_else(|| F::from(0xDEAD_BEEF_DEAD_BEEFu64))
    }
}

/// The public pointwise spec of [`gelu_table`] — the 256-entry fp8-alphabet
/// GELU of the legacy GPT-2-shaped block (`block::verify`, reachable from
/// `examples/transformer_demo.rs`). Finding #9's third site.
pub fn gelu_fp8_spec<F: PrimeField>() -> impl Fn(F) -> F {
    spec_of_public_table(gelu_table::<F>())
}

/// The public pointwise spec of [`silu_table`] — the 256-entry fp8-alphabet
/// SiLU of the legacy SwiGLU block (`block::verify_swiglu_mlp`).
pub fn silu_fp8_spec<F: PrimeField>() -> impl Fn(F) -> F {
    spec_of_public_table(silu_table::<F>())
}

/// **THE PUBLIC POINTWISE SPEC of [`silu_bf16_table`]** — the derivation an
/// auditor of the legacy BN254 decode path runs instead of trusting the array.
///
/// `archive:verifier-boundary` finding #9: `lookup::verify` and `verify_chained`
/// consume `table` unchecked and never absorb it — they *define* the activation
/// as `table.outputs[perm[.]]` with only a perm range-check — and
/// `examples/llama_demo.rs` hands the SAME object to prover and verifier, so
/// nothing in tree would notice a forgery. The table is nonetheless a closed
/// form (every bf16 bit pattern, mapped through `x/(1+e^-x)` and requantized),
/// so it is derivable, and the fix is to derive it.
///
/// It is returned as a POINTWISE closure rather than as an array so it plugs
/// into the same `check_table_spec` the Goldilocks family uses. A pointwise map
/// over field elements is only well defined because it is built from the table
/// itself: the field embedding of a bf16 is `+-m * 2^k` at the value's OWN
/// exponent, not at a fixed frac, so it is not injective enough to decode
/// arithmetically — which is exactly why `stark::mlp::ext::faithful_silu_spec`
/// pins a frac and this one cannot. An input outside the alphabet gets a
/// nothing-up-my-sleeve constant, i.e. it is rejected.
///
/// COST, stated: one 65 280-entry table build (65 k `exp()` calls plus a hash
/// index) per construction, and `check_table_spec` then walks the same 65 280
/// entries. Build it ONCE per verify and pass the reference down; at ~1-3 ms
/// that is noise against a BN254 block verify.
pub fn silu_bf16_spec<F: PrimeField>() -> impl Fn(F) -> F {
    spec_of_public_table(silu_bf16_table::<F>())
}

/// **Does `table` implement its public pointwise `spec`?** The BN254-family twin
/// of `stark::attn::ext::check_table_spec` / `stark::mlp::base::check_table_spec`.
///
/// Two obligations, not three: equal non-zero lengths, and
/// `outputs[j] == spec(inputs[j])` for every j.
///
/// **Why the sortedness clause is absent, and why dropping it costs nothing.**
/// In the Goldilocks twins "inputs strictly increasing" is what makes the table a
/// FUNCTION — no duplicate input carrying two different outputs, the hole the
/// post-reveal point move in this module deliberately leaves open. Under a SPEC
/// that obligation is already discharged: every output is pinned to `spec` of its
/// own input, so two rows with the same input necessarily carry the same output.
/// Sortedness is the substitute you need when there is no spec, not an extra
/// check on top of one.
///
/// It has to be absent here, twice over. The legacy BF16-stream tables are built
/// in BIT-PATTERN order ([`silu_bf16_table`]: all the positives, then all the
/// negatives, whose canonical field representatives are `p - x` and therefore
/// huge), so they are not ascending; and `+0`/`-0` embed to the same field
/// element, so they are not even distinct. The honest production table fails
/// both stricter clauses and satisfies this one.
///
/// It does NOT constrain WHICH inputs are in the table, and does not need to: the
/// gathered values are chained onward to a committed anchor, so a table over a
/// wrong alphabet fails to gather them.
pub fn table_implements_spec<F: PrimeField>(table: &Table<F>, spec: &dyn Fn(F) -> F) -> bool {
    if table.inputs.is_empty() || table.inputs.len() != table.outputs.len() {
        return false;
    }
    table.inputs.iter().zip(&table.outputs).all(|(&i, &o)| spec(i) == o)
}

/// An exp table (for softmax) covering the *entire* FP8 alphabet -- 2 signs
/// x 16 exponents x 8 mantissas = 256 entries. Unlike zkLLM's zkAttn, which
/// needs shift-invariance/digit-decomposition tricks to bound an otherwise
/// unbounded floating-point domain, FP8's domain is already small enough
/// to tabulate exhaustively: there is no "out of range" input to worry
/// about, because every possible FP8 bit pattern is covered up front. The
/// output of exp() is itself requantized to FP8 (`Fp8::quantize`), so a
/// softmax's subsequent sum/normalize step consumes ordinary FP8 values --
/// this is the same table-swap the M0 doc comment anticipated: the lookup
/// *argument* itself (below) needed zero changes, only a new `Table`.
pub fn exp_table<F: PrimeField>() -> Table<F> {
    let mut inputs = Vec::with_capacity(256);
    let mut outputs = Vec::with_capacity(256);
    for sign in [false, true] {
        for exp in 0u8..=15 {
            for mantissa in 0u8..=7 {
                let fp8 = Fp8 { sign, exp, mantissa };
                inputs.push(fp8.to_field::<F>());
                outputs.push(Fp8::quantize(fp8.dequantize().exp()).to_field::<F>());
            }
        }
    }
    Table { inputs, outputs }
}

fn powers<F: PrimeField>(base: F, n: usize) -> Vec<F> {
    let mut v = Vec::with_capacity(n);
    let mut cur = F::one();
    for _ in 0..n {
        v.push(cur);
        cur *= base;
    }
    v
}

#[derive(Clone, Debug)]
pub struct LookupProof<F: PrimeField> {
    pub perm: Vec<usize>,
    pub values_sumcheck: SumcheckProof<F>,
    pub values_final_eval: F,
    pub values_eval_proof: EvalProof<F>,
    pub outputs_sumcheck: SumcheckProof<F>,
    pub outputs_final_eval: F,
    pub outputs_eval_proof: EvalProof<F>,
}

fn find_in_table<F: PrimeField>(table_inputs: &[F], value: F) -> Option<usize> {
    table_inputs.iter().position(|t| *t == value)
}

/// O(1)-per-lookup index of a table's inputs, keyed by the field element.
/// Built once per `prove` call so computing `perm` is O(N) rather than
/// O(N * table_size) -- essential for the full 65k-entry BF16 GELU table.
/// Assumes distinct table inputs (true for all tables here); on a duplicate
/// input the first index wins, matching `find_in_table`'s `position`.
///
/// **The key is the ELEMENT, not `into_bigint().to_bytes_le()`.** That was a
/// heap-allocated `Vec<u8>` per table entry AND per probe — one malloc/free per
/// element on a 2^25-element gather, plus SipHash over a pointer-chased buffer.
/// `Fp`'s `Hash`/`Eq` are over the same canonical Montgomery limbs the bytes
/// were an encoding of, so the map is the same map and `perm` is unchanged
/// (`table_perm_is_unchanged_by_the_key_type`).
///
/// ponytail: still SipHash over a HashMap. The open-addressed multiply-shift
/// `LimbIndex` in `committed_cast_logup` is 10-20x this and is the upgrade path
/// if `arg.lookup_perm` ever shows up hot again — it needs a first-wins variant
/// (it is last-wins) and a key for multi-limb fields before it can move here.
fn table_index<F: PrimeField>(table_inputs: &[F]) -> HashMap<F, usize> {
    let mut map = HashMap::with_capacity(table_inputs.len());
    for (i, t) in table_inputs.iter().enumerate() {
        map.entry(*t).or_insert(i);
    }
    map
}

/// `values`/`outputs` length must be a power of two (`n_vars` variables).
/// Commitments may be matrix-shaped; openings use each commitment's own
/// row/column split. Both commitments are absorbed into the transcript
/// BEFORE the beta/gamma challenges are drawn -- without this, a prover
/// could pick the committed vectors adaptively after seeing the
/// challenges (the same Fiat-Shamir gap fixed earlier in matmul.rs and
/// reduce.rs; as originally written this argument only inherited its
/// binding from whatever happened to be absorbed earlier in a larger
/// composition).
pub fn prove<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    values: &[F],
    outputs: &[F],
    table: &Table<F>,
    n_vars: usize,
    values_commitment: &MatrixCommitment<G>,
    outputs_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> LookupProof<F> {
    assert_eq!(values.len(), 1usize << n_vars);
    assert_eq!(outputs.len(), values.len());
    assert_eq!(n_vars, values_commitment.n_row + values_commitment.n_col);
    assert_eq!(n_vars, outputs_commitment.n_row + outputs_commitment.n_col);

    // The same gather `table_perm` is; it was transcribed by hand twice.
    let perm = table_perm(values, table);

    pcs::absorb_commitment(transcript, values_commitment);
    pcs::absorb_commitment(transcript, outputs_commitment);
    absorb_perm(transcript, &perm, table.inputs.len());

    let beta: F = transcript.challenge_field_element();
    let gamma: F = transcript.challenge_field_element();

    let beta_powers = powers(beta, values.len());
    let gamma_powers = powers(gamma, values.len());

    let values_mle = DenseMultilinearExtension::from_evaluations_slice(n_vars, values);
    let beta_mle = DenseMultilinearExtension::from_evaluations_vec(n_vars, beta_powers);
    let (_sum, values_sumcheck, v_point, values_final_eval, _beta_final) =
        sumcheck::prove(&values_mle, &beta_mle, transcript);
    let (v_check, values_eval_proof) =
        pcs::open(values, values_commitment.n_row, values_commitment.n_col, &v_point);
    debug_assert_eq!(v_check, values_final_eval);

    let outputs_mle = DenseMultilinearExtension::from_evaluations_slice(n_vars, outputs);
    let gamma_mle = DenseMultilinearExtension::from_evaluations_vec(n_vars, gamma_powers);
    let (_sum2, outputs_sumcheck, o_point, outputs_final_eval, _gamma_final) =
        sumcheck::prove(&outputs_mle, &gamma_mle, transcript);
    let (o_check, outputs_eval_proof) =
        pcs::open(outputs, outputs_commitment.n_row, outputs_commitment.n_col, &o_point);
    debug_assert_eq!(o_check, outputs_final_eval);

    LookupProof {
        perm,
        values_sumcheck,
        values_final_eval,
        values_eval_proof,
        outputs_sumcheck,
        outputs_final_eval,
        outputs_eval_proof,
    }
}

pub fn verify<G: CurveGroup>(
    values_commitment: &MatrixCommitment<G>,
    values_params: &PcsParams<G>,
    outputs_commitment: &MatrixCommitment<G>,
    outputs_params: &PcsParams<G>,
    table: &Table<G::ScalarField>,
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &LookupProof<G::ScalarField>,
) -> Result<(), LookupError> {
    // RT8, `fix-one-grep-for-siblings`: the range check below was here and the
    // LENGTH check was not, so `powers(beta, proof.perm.len())` built an MLE of
    // the wrong size and ark panicked inside `from_evaluations_vec` — the
    // truncated-proof crash class. The `_ext` sibling
    // (`zkml_reduction::lookup::verify_chained`) has carried this exact guard
    // all along; this BN254-era arm never got it.
    if proof.perm.len() != (1usize << n_vars) {
        return Err(LookupError::PermIndexOutOfRange);
    }
    if proof.perm.iter().any(|&p| p >= table.inputs.len()) {
        return Err(LookupError::PermIndexOutOfRange);
    }

    pcs::absorb_commitment(transcript, values_commitment);
    pcs::absorb_commitment(transcript, outputs_commitment);
    absorb_perm(transcript, &proof.perm, table.inputs.len());
    let beta: G::ScalarField = transcript.challenge_field_element();
    let gamma: G::ScalarField = transcript.challenge_field_element();

    let beta_powers = powers(beta, proof.perm.len());
    let gamma_powers = powers(gamma, proof.perm.len());

    // Verifier-computable right-hand sides: public table + revealed perm.
    let rhs_values: G::ScalarField = proof
        .perm
        .iter()
        .zip(beta_powers.iter())
        .map(|(&p, w)| table.inputs[p] * w)
        .sum();
    let rhs_outputs: G::ScalarField = proof
        .perm
        .iter()
        .zip(gamma_powers.iter())
        .map(|(&p, w)| table.outputs[p] * w)
        .sum();

    // Bind sum_i beta^i * values[i] to the committed `values` via sumcheck+PCS.
    let beta_mle = DenseMultilinearExtension::from_evaluations_vec(n_vars, beta_powers);
    let (v_point, v_expected) =
        sumcheck::verify(rhs_values, n_vars, &proof.values_sumcheck, transcript).map_err(LookupError::ValuesSumcheck)?;
    let beta_at_point = evaluate_mle(&beta_mle, &v_point);
    if v_expected != proof.values_final_eval * beta_at_point {
        return Err(LookupError::ValuesFinalEvalMismatch);
    }
    pcs::verify(values_params, values_commitment, &v_point, proof.values_final_eval, &proof.values_eval_proof)
        .map_err(LookupError::ValuesPcs)?;

    // Same for outputs.
    let gamma_mle = DenseMultilinearExtension::from_evaluations_vec(n_vars, gamma_powers);
    let (o_point, o_expected) =
        sumcheck::verify(rhs_outputs, n_vars, &proof.outputs_sumcheck, transcript).map_err(LookupError::OutputsSumcheck)?;
    let gamma_at_point = evaluate_mle(&gamma_mle, &o_point);
    if o_expected != proof.outputs_final_eval * gamma_at_point {
        return Err(LookupError::OutputsFinalEvalMismatch);
    }
    pcs::verify(outputs_params, outputs_commitment, &o_point, proof.outputs_final_eval, &proof.outputs_eval_proof)
        .map_err(LookupError::OutputsPcs)?;

    Ok(())
}

// --- commit-nothing chaining (COMMIT_NOTHING_GKR_DESIGN.md phase 1) ---
//
// In the MLP, silu = lookup(gate): `values` = gate (chains to the gate
// matmul), `outputs` = silu(gate) (chains from the hadamard). Both are
// virtual. With `perm` revealed and the table public, BOTH vectors are fully
// determined (values[i]=table.inputs[perm[i]], outputs[i]=table.outputs[
// perm[i]]) -- so, like cast, there is nothing to beta-bind: check the
// downstream outputs-claim against the recomputed outputs MLE, and return the
// values-claim = recomputed values MLE.
//
// SOUNDNESS, AND A CORRECTION TO WHAT THIS COMMENT USED TO SAY. It used to end
// "... at the same point. Soundness: the perm range-check keeps the gather
// valid, and the gate matmul binds the recomputed values at the (random) claim
// point to the real gate output -- a fake perm fails there w.h.p." That last
// clause was FALSE, and it is the same defect the chained casts had (see
// `cast`'s module doc): the claim point is the CALLER'S, i.e. one the prover
// already knows when it chooses `perm`, so "w.h.p." does not apply -- the prover
// is not guessing, it is SOLVING.
//
// Concretely, a lying prover:
//   1. picks the forged output vector it wants (the payload -- e.g. one
//      activation swung from a saturated 0 to a large value);
//   2. lets the HONEST downstream derive the out-claim, hence the point `p`,
//      from that forged output. `p` is now fixed and known;
//   3. repairs the input side by moving other entries WITHIN a table
//      output-class (rows sharing an output value). Those moves change
//      `values` but not `outputs`, so `p` stays valid, and the only obligation
//      left is one GF(p²) equation
//          Σᵢ eq(p,i)·(inputs[perm[i]] − inputs[true[i]]) = 0
//      whose unknowns are the class members.
// Unlike the cast's saturation band this is NOT an underdetermined linear
// system -- each unknown ranges over a discrete set of table rows, not a
// ~2⁶⁴-wide interval, so there is no closed-form solve. It is a short-vector
// problem, and lattice reduction solves it in milliseconds whenever a class
// holds a dense range of inputs, which the saturating tail of any fixed-point
// activation table does (silu(x)→0⁻, relu(x)=0 for every x<0, ...).
// `chained_lookup_output_forgery_is_executable` BUILDS one such forgery: an
// output that is not the table image of the true inputs, handed upstream with
// an input claim bit-identical to the honest one.
//
// THE FIX (both here and in `stark::attn::ext::prove/verify_lookup_chained_ext`,
// the extension pair the whole-model proofs actually run): emit the values-claim
// at a point squeezed from the transcript AFTER `perm` is absorbed
// (`cast::post_reveal_point` over `cast::absorb_claims_ext`, the identical
// helpers the chained casts use, so the two reveal-based arguments cannot
// drift). `perm` is then fixed before the point exists and Schwartz–Zippel pins
// the whole gathered vector. Gate:
// `chained_lookup_must_reject_the_class_swap_forgery`.

use crate::matmul::EvalClaim;

/// The permutation that gathers each value from the (public) table: `perm[i]`
/// is the table-input row equal to `values[i]`. Public helper so the STARK-bet
/// extension spine (`stark::attn::ext`) can build the same chained-lookup
/// reduction without duplicating the table-index logic.
pub fn table_perm<F: PrimeField>(values: &[F], table: &Table<F>) -> Vec<usize> {
    // KEYED, because it was not. This is O(N) with an N of `s·d_ff` = 2^25 per
    // MLP block at seq 4096, it sits immediately above `arg.lookup_absorb`, and
    // it was landing in the UNKEYED RESIDUE — so the box profile has never
    // costed it. The probe is also embarrassingly parallel and was serial.
    let _g = crate::profile::scope_cpu("arg.lookup_perm");
    let index = table_index(&table.inputs);
    values
        .par_iter()
        .map(|v| *index.get(v).expect("value not present in lookup table"))
        .collect()
}

/// Consume the outputs (silu) claim; return the values (gate) claim, at the
/// POST-REVEAL point (see the section comment above).
pub fn prove_chained<F: PrimeField>(
    values: &[F],
    outputs: &[F],
    table: &Table<F>,
    n_vars: usize,
    out_claim: &EvalClaim<F>,
    transcript: &mut Transcript,
) -> (EvalClaim<F>, ChainedLookupProof) {
    assert_eq!(values.len(), 1usize << n_vars);
    assert_eq!(outputs.len(), values.len());
    assert_eq!(out_claim.point.len(), n_vars, "outputs claim arity mismatch");

    // The same gather `table_perm` is; it was transcribed by hand twice.
    let perm = table_perm(values, table);
    absorb_perm(transcript, &perm, table.inputs.len());
    let rho = post_reveal_lookup_point_generic(transcript, out_claim, n_vars);

    let outputs_mle = DenseMultilinearExtension::from_evaluations_slice(n_vars, outputs);
    debug_assert_eq!(evaluate_mle(&outputs_mle, &out_claim.point), out_claim.value, "outputs claim mismatch");
    let values_mle = DenseMultilinearExtension::from_evaluations_slice(n_vars, values);
    let v_value = evaluate_mle(&values_mle, &rho);

    (EvalClaim { point: rho, value: v_value }, ChainedLookupProof { perm })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pcs::setup;
    use ark_bn254::{Fr, G1Projective};
    use ark_std::test_rng;

    /// Literal transcription of the pre-2026-08-26 gather: a
    /// `HashMap<Vec<u8>, usize>` keyed by `into_bigint().to_bytes_le()`, one
    /// heap allocation per table entry AND per probe, scanned serially.
    fn legacy_table_perm<F: PrimeField>(values: &[F], table: &Table<F>) -> Vec<usize> {
        let mut index: HashMap<Vec<u8>, usize> = HashMap::with_capacity(table.inputs.len());
        for (i, t) in table.inputs.iter().enumerate() {
            index.entry(t.into_bigint().to_bytes_le()).or_insert(i);
        }
        values
            .iter()
            .map(|v| {
                *index
                    .get(&v.into_bigint().to_bytes_le())
                    .expect("value not present in lookup table")
            })
            .collect()
    }

    /// **THE GATE for re-keying `table_index`.** `perm` is REVEALED — it goes
    /// straight into the Fiat–Shamir image — so keying the map by the field
    /// element instead of its canonical bytes, and probing in parallel, must
    /// return the identical vector. Checked on a table with DUPLICATE inputs
    /// (first index must still win, as `find_in_table`'s `position` does) and on
    /// a non-uniform, non-identity gather, over both a 1-limb and a 4-limb field.
    #[test]
    fn table_perm_is_unchanged_by_the_key_type() {
        fn check<F: PrimeField>(tag: &str) {
            // 40 distinct inputs, then 8 DUPLICATES of earlier ones appended, so
            // first-wins is observable: a last-wins map returns the later index.
            let mut inputs: Vec<F> = (0..40u64).map(|i| F::from(i * 7 + 3)).collect();
            for k in 0..8u64 {
                inputs.push(F::from(k * 7 + 3));
            }
            let outputs: Vec<F> =
                inputs.iter().map(|v| *v * F::from(5u64) + F::from(1u64)).collect();
            let table = Table { inputs: inputs.clone(), outputs };
            // A non-uniform, non-identity gather that revisits entries out of
            // order — an identity gather could not see a mis-keyed probe.
            let values: Vec<F> = (0..4096usize)
                .map(|i| inputs[(i.wrapping_mul(2_654_435_761) ^ (i >> 2)) % 40])
                .collect();
            let got = table_perm(&values, &table);
            assert_eq!(
                got,
                legacy_table_perm(&values, &table),
                "{tag}: re-keying table_index moved the revealed perm"
            );
            // …and first-wins is actually exercised: no index may land in the
            // duplicate tail, which is where a last-wins map would put them.
            assert!(got.iter().all(|&j| j < 40), "{tag}: a duplicate entry won");
        }
        check::<crate::goldilocks::Goldilocks>("goldilocks");
        check::<Fr>("bn254");
    }

    /// **`arg.lookup_perm` before/after, alternating in-process.** The gather
    /// that sits immediately above `arg.lookup_absorb` and was never keyed, at
    /// the live per-layer shape (`s·d_ff` = 2^25 at seq 4096) and at the live
    /// dedup-table sizes.
    ///
    /// `cargo test --release --lib table_perm_ab -- --ignored --nocapture`
    #[test]
    #[ignore = "bench"]
    fn table_perm_ab() {
        use crate::goldilocks::Goldilocks as F;
        const LOG_N: usize = 25;
        const REPS: usize = 3;
        let n = 1usize << LOG_N;
        println!("\n--- table_perm A/B, 2^{LOG_N} gathers ---");
        for log_t in [8usize, 12, 20, 25] {
            let tl = 1usize << log_t;
            let inputs: Vec<F> = (0..tl as u64).map(|i| F::from(i * 2 + 1)).collect();
            let outputs = inputs.clone();
            let table = Table { inputs: inputs.clone(), outputs };
            let values: Vec<F> =
                (0..n).map(|i| inputs[i.wrapping_mul(2_654_435_761) % tl]).collect();
            let mut best = [f64::MAX; 2];
            let mut cpu = [0.0f64; 2];
            let mut want: Option<Vec<usize>> = None;
            for _ in 0..REPS {
                for arm in 0..2 {
                    let c0 = crate::profile::process_cpu_secs().unwrap_or(0.0);
                    let s = std::time::Instant::now();
                    let p = if arm == 0 {
                        legacy_table_perm(&values, &table)
                    } else {
                        table_perm(&values, &table)
                    };
                    let d = s.elapsed().as_secs_f64();
                    let dc = crate::profile::process_cpu_secs().unwrap_or(0.0) - c0;
                    match &want {
                        None => want = Some(p),
                        Some(w) => assert_eq!(*w, p, "arm {arm} moved the perm"),
                    }
                    if d < best[arm] {
                        best[arm] = d;
                        cpu[arm] = dc;
                    }
                }
            }
            let load = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
            println!(
                "  |table|=2^{log_t:<2}  OLD {:>7.0} ms / {:>5.2} core-s   NEW {:>7.0} ms / \
                 {:>5.2} core-s   -> wall {:.2}x  core-s {:.2}x   loadavg {}",
                best[0] * 1e3,
                cpu[0],
                best[1] * 1e3,
                cpu[1],
                best[0] / best[1],
                cpu[0] / cpu[1].max(1e-9),
                load.split_whitespace().next().unwrap_or("?")
            );
        }
    }

    fn build_and_prove(values: Vec<Fr>) -> (
        Vec<Fr>,
        Table<Fr>,
        usize,
        PcsParams<G1Projective>,
        MatrixCommitment<G1Projective>,
        PcsParams<G1Projective>,
        MatrixCommitment<G1Projective>,
        LookupProof<Fr>,
    ) {
        let n_vars = values.len().trailing_zeros() as usize;
        let table = relu_table::<Fr>(8);
        let outputs: Vec<Fr> = values
            .iter()
            .map(|v| {
                let idx = find_in_table(&table.inputs, *v).unwrap();
                table.outputs[idx]
            })
            .collect();

        let mut rng = test_rng();
        let values_params = setup::<G1Projective, _>(n_vars, &mut rng);
        let outputs_params = setup::<G1Projective, _>(n_vars, &mut rng);
        let values_commitment = pcs::commit(&values_params, &values, 0, n_vars);
        let outputs_commitment = pcs::commit(&outputs_params, &outputs, 0, n_vars);

        let mut prover_transcript = Transcript::new(b"lookup-test");
        let proof =
            prove(&values, &outputs, &table, n_vars, &values_commitment, &outputs_commitment, &mut prover_transcript);

        (outputs, table, n_vars, values_params, values_commitment, outputs_params, outputs_commitment, proof)
    }

    #[test]
    fn chained_lookup_reduces_outputs_claim_to_values_claim() {
        use ark_ff::UniformRand;
        let table = relu_table::<Fr>(8);
        let n_vars = 3;
        let values: Vec<Fr> = (0..(1usize << n_vars)).map(|i| table.inputs[(i * 7) % table.inputs.len()]).collect();
        let outputs: Vec<Fr> = values
            .iter()
            .map(|v| table.outputs[find_in_table(&table.inputs, *v).unwrap()])
            .collect();

        let mut rng = test_rng();
        let point: Vec<Fr> = (0..n_vars).map(|_| Fr::rand(&mut rng)).collect();
        let out_value = evaluate_mle(&DenseMultilinearExtension::from_evaluations_vec(n_vars, outputs.clone()), &point);
        let out_claim = EvalClaim { point: point.clone(), value: out_value };

        let mut pt = Transcript::new(b"chained-lookup");
        let (v_claim, proof) = prove_chained(&values, &outputs, &table, n_vars, &out_claim, &mut pt);

        let mut vt = Transcript::new(b"chained-lookup");
        let v = verify_chained(&out_claim, &table, n_vars, &mut vt, &proof).expect("chained lookup must verify");
        assert_eq!((v.point.clone(), v.value), (v_claim.point, v_claim.value));
        // The values-claim is TRUE for the real gate tensor (completeness) — at
        // the POST-REVEAL point, not the caller's (that point move is the
        // binding step; see the section comment above `prove_chained` and
        // `chained_lookup_must_reject_the_class_swap_forgery`).
        assert_ne!(v.point, point, "values-claim must be emitted at the post-reveal point");
        let expect_v = evaluate_mle(&DenseMultilinearExtension::from_evaluations_vec(n_vars, values), &v.point);
        assert_eq!(v.value, expect_v, "values-claim must equal the gate MLE at the emitted point");

        let bad = EvalClaim { point, value: out_value + Fr::from(1u64) };
        let mut vt2 = Transcript::new(b"chained-lookup");
        assert!(verify_chained(&bad, &table, n_vars, &mut vt2, &proof).is_err());
    }

    #[test]
    fn silu_table_matches_reference_values() {
        let table = silu_table::<ark_bn254::Fr>();
        assert_eq!(table.inputs.len(), 256);
        // Spot-check the defining identity on a few FP8 points: the
        // table output must equal fp8(x * sigmoid(x)) exactly.
        for x in [-4.0f64, -1.0, -0.5, 0.0, 0.5, 1.0, 4.0, 200.0] {
            let q = Fp8::quantize(x);
            let xq = q.dequantize();
            let expect = Fp8::quantize(xq / (1.0 + (-xq).exp())).to_field::<ark_bn254::Fr>();
            let idx = table.inputs.iter().position(|t| *t == q.to_field::<ark_bn254::Fr>()).expect("in table");
            assert_eq!(table.outputs[idx], expect, "SiLU({xq})");
        }
    }

    #[test]
    fn silu_bf16_table_covers_bf16_and_matches_reference() {
        let table = silu_bf16_table::<ark_bn254::Fr>();
        assert_eq!(table.inputs.len(), 65280);
        for x in [-30.0f64, -4.0, -1.0, -0.03, 0.0, 0.03, 1.0, 4.0, 30.0, 1e30] {
            let b = Bf16::quantize(x);
            let xb = b.dequantize();
            let expect = Bf16::quantize(xb / (1.0 + (-xb).exp())).to_field::<ark_bn254::Fr>();
            let idx = table.inputs.iter().position(|t| *t == b.to_field::<ark_bn254::Fr>()).expect("in table");
            assert_eq!(table.outputs[idx], expect, "silu_bf16({xb})");
        }
    }

    #[test]
    fn honest_relu_lookup_verifies() {
        // Mix of negative and non-negative values within the table's range.
        let values = vec![Fr::from(3u64), -Fr::from(2u64), Fr::from(0u64), -Fr::from(5u64)];
        let (_outputs, table, n_vars, values_params, values_commitment, outputs_params, outputs_commitment, proof) =
            build_and_prove(values);

        let mut verifier_transcript = Transcript::new(b"lookup-test");
        let result = verify(
            &values_commitment,
            &values_params,
            &outputs_commitment,
            &outputs_params,
            &table,
            n_vars,
            &mut verifier_transcript,
            &proof,
        );
        assert!(result.is_ok(), "honest lookup proof must verify: {result:?}");
    }

    #[test]
    fn tampered_perm_pointing_to_wrong_table_entry_is_rejected() {
        let values = vec![Fr::from(3u64), -Fr::from(2u64), Fr::from(0u64), -Fr::from(5u64)];
        let (_outputs, table, n_vars, values_params, values_commitment, outputs_params, outputs_commitment, mut proof) =
            build_and_prove(values);

        // Redirect the first index's claimed table entry to a different one.
        proof.perm[0] = (proof.perm[0] + 1) % table.inputs.len();

        let mut verifier_transcript = Transcript::new(b"lookup-test");
        let result = verify(
            &values_commitment,
            &values_params,
            &outputs_commitment,
            &outputs_params,
            &table,
            n_vars,
            &mut verifier_transcript,
            &proof,
        );
        assert!(result.is_err(), "tampered perm must be rejected");
    }

    #[test]
    fn out_of_range_perm_index_is_rejected() {
        let values = vec![Fr::from(3u64), -Fr::from(2u64), Fr::from(0u64), -Fr::from(5u64)];
        let (_outputs, table, n_vars, values_params, values_commitment, outputs_params, outputs_commitment, mut proof) =
            build_and_prove(values);

        proof.perm[0] = table.inputs.len() + 5;

        let mut verifier_transcript = Transcript::new(b"lookup-test");
        let result = verify(
            &values_commitment,
            &values_params,
            &outputs_commitment,
            &outputs_params,
            &table,
            n_vars,
            &mut verifier_transcript,
            &proof,
        );
        assert_eq!(result, Err(LookupError::PermIndexOutOfRange));
    }

    #[test]
    fn tampered_outputs_commitment_is_rejected() {
        let values = vec![Fr::from(3u64), -Fr::from(2u64), Fr::from(0u64), -Fr::from(5u64)];
        let (_outputs, table, n_vars, values_params, values_commitment, outputs_params, _outputs_commitment, proof) =
            build_and_prove(values);

        // Commit to a different outputs vector than what was actually
        // proven (simulates the prover trying to claim a fabricated
        // ReLU output for a committed input).
        let wrong_outputs = vec![Fr::from(3u64), Fr::from(2u64), Fr::from(1u64), Fr::from(5u64)];
        let wrong_outputs_commitment = pcs::commit(&outputs_params, &wrong_outputs, 0, n_vars);

        let mut verifier_transcript = Transcript::new(b"lookup-test");
        let result = verify(
            &values_commitment,
            &values_params,
            &wrong_outputs_commitment,
            &outputs_params,
            &table,
            n_vars,
            &mut verifier_transcript,
            &proof,
        );
        assert!(result.is_err(), "mismatched outputs commitment must be rejected");
    }

    #[test]
    #[should_panic(expected = "value not present in lookup table")]
    fn value_outside_table_range_cannot_be_proven() {
        let table = relu_table::<Fr>(8);
        let out_of_range = vec![Fr::from(100u64), Fr::from(0u64), Fr::from(0u64), Fr::from(0u64)];
        let mut transcript = Transcript::new(b"lookup-test");
        let outputs = out_of_range.clone();
        let mut rng = test_rng();
        let params = setup::<G1Projective, _>(2, &mut rng);
        let commitment = pcs::commit(&params, &out_of_range, 0, 2);
        prove(&out_of_range, &outputs, &table, 2, &commitment, &commitment.clone(), &mut transcript);
    }

    #[test]
    fn exp_table_covers_every_fp8_bit_pattern_exactly_once_per_sign_exp_mantissa() {
        let table = exp_table::<Fr>();
        assert_eq!(table.inputs.len(), 256);
        assert_eq!(table.outputs.len(), 256);

        // Spot-check a few concrete entries against an independent exp()
        // + requantize computation, rather than trusting the same code
        // path that built the table.
        let one = crate::fp8::Fp8::quantize(1.0);
        let idx = find_in_table(&table.inputs, one.to_field::<Fr>()).expect("1.0 must be in the table");
        let expected_exp_one = crate::fp8::Fp8::quantize(1.0f64.exp()).to_field::<Fr>();
        assert_eq!(table.outputs[idx], expected_exp_one);

        let neg_two = crate::fp8::Fp8::quantize(-2.0);
        let idx = find_in_table(&table.inputs, neg_two.to_field::<Fr>()).expect("-2.0 must be in the table");
        let expected_exp_neg_two = crate::fp8::Fp8::quantize((-2.0f64).exp()).to_field::<Fr>();
        assert_eq!(table.outputs[idx], expected_exp_neg_two);
    }

    #[test]
    fn gelu_table_spot_checks_against_known_values() {
        let table = gelu_table::<Fr>();
        assert_eq!(table.inputs.len(), 256);

        // GELU(0) = 0; GELU(3) ~ 2.9960 (quantizes to fp8(3.0));
        // GELU(-3) ~ -0.0040 (tiny negative).
        let zero = crate::fp8::Fp8::quantize(0.0);
        let idx = find_in_table(&table.inputs, zero.to_field::<Fr>()).unwrap();
        assert_eq!(table.outputs[idx], crate::fp8::Fp8::quantize(0.0).to_field::<Fr>());

        let three = crate::fp8::Fp8::quantize(3.0);
        let idx = find_in_table(&table.inputs, three.to_field::<Fr>()).unwrap();
        assert_eq!(table.outputs[idx], crate::fp8::Fp8::quantize(2.9959930).to_field::<Fr>());

        let neg_three = crate::fp8::Fp8::quantize(-3.0);
        let idx = find_in_table(&table.inputs, neg_three.to_field::<Fr>()).unwrap();
        assert_eq!(table.outputs[idx], crate::fp8::Fp8::quantize(-0.0040069).to_field::<Fr>());
    }

    #[test]
    fn gelu_new_table_covers_bf16_and_matches_tanh_formula() {
        let table = gelu_new_table::<Fr>();
        assert_eq!(table.inputs.len(), 65280); // 2 * 255 * 128
        // gelu_new(0)=0; gelu_new(1) ~ 0.8412; gelu_new(-1) ~ -0.1588.
        let check = |x: f64, want: f64| {
            let b = Bf16::quantize(x);
            let idx = find_in_table(&table.inputs, b.to_field::<Fr>()).unwrap();
            assert_eq!(table.outputs[idx], Bf16::quantize(want).to_field::<Fr>());
        };
        let gnew = |x: f64| 0.5 * x * (1.0 + (0.7978845608028654 * (x + 0.044715 * x * x * x)).tanh());
        check(0.0, 0.0);
        check(1.0, gnew(1.0));
        check(-1.0, gnew(-1.0));
    }

    #[test]
    fn gelu_new_lookup_verifies_through_the_argument() {
        // BF16 up-projection-like values through the full-alphabet GELU table.
        let table = gelu_new_table::<Fr>();
        let index = table_index(&table.inputs);
        let xs = [0.5f64, -0.5, 2.0, -2.0, 0.1, -3.0, 1.25, 0.0];
        let values: Vec<Fr> = xs.iter().map(|x| Bf16::quantize(*x).to_field()).collect();
        let outputs: Vec<Fr> = values
            .iter()
            .map(|v| table.outputs[index[&v]])
            .collect();
        let n_vars = 3;
        let mut rng = test_rng();
        let vp = setup::<G1Projective, _>(n_vars, &mut rng);
        let op = setup::<G1Projective, _>(n_vars, &mut rng);
        let vc = pcs::commit(&vp, &values, 0, n_vars);
        let oc = pcs::commit(&op, &outputs, 0, n_vars);
        let mut pt = Transcript::new(b"gelu-new");
        let proof = prove(&values, &outputs, &table, n_vars, &vc, &oc, &mut pt);
        let mut vt = Transcript::new(b"gelu-new");
        assert!(verify(&vc, &vp, &oc, &op, &table, n_vars, &mut vt, &proof).is_ok());
    }

    #[test]
    fn exp_lookup_verifies_through_the_unmodified_argument() {
        // Same generic prove()/verify() used for ReLU in M0, now given the
        // exp table instead -- zero changes to the lookup argument itself,
        // exactly as the M0 doc comment anticipated. This is the M2
        // "wire it into the pipeline" deliverable for softmax's exp step.
        let table = exp_table::<Fr>();

        // Pick a handful of concrete FP8 values (attention-logit-like
        // small numbers) and their exact table-consistent exp() outputs.
        use crate::fp8::Fp8;
        let raw_values = [0.5, -1.0, 2.0, 0.0];
        let values: Vec<Fr> = raw_values.iter().map(|v| Fp8::quantize(*v).to_field::<Fr>()).collect();
        let outputs: Vec<Fr> = values
            .iter()
            .map(|v| {
                let idx = find_in_table(&table.inputs, *v).unwrap();
                table.outputs[idx]
            })
            .collect();
        let n_vars = 2; // 4 values -> 2^2

        let mut rng = test_rng();
        let values_params = setup::<G1Projective, _>(n_vars, &mut rng);
        let outputs_params = setup::<G1Projective, _>(n_vars, &mut rng);
        let values_commitment = pcs::commit(&values_params, &values, 0, n_vars);
        let outputs_commitment = pcs::commit(&outputs_params, &outputs, 0, n_vars);

        let mut prover_transcript = Transcript::new(b"exp-lookup-test");
        let proof =
            prove(&values, &outputs, &table, n_vars, &values_commitment, &outputs_commitment, &mut prover_transcript);

        let mut verifier_transcript = Transcript::new(b"exp-lookup-test");
        let result = verify(
            &values_commitment,
            &values_params,
            &outputs_commitment,
            &outputs_params,
            &table,
            n_vars,
            &mut verifier_transcript,
            &proof,
        );
        assert!(result.is_ok(), "honest exp lookup proof must verify: {result:?}");
    }
}

// ---------------------------------------------------------------------------
// EXECUTED ATTACK on the chained (perm-reveal) lookup, and the gate for the
// post-reveal-point fix. See the section comment above `prove_chained` for the
// prose; this is the machinery.
//
// Run against `stark::attn::ext::verify_lookup_chained_ext` — the EXTENSION pair
// the whole-model proofs (host `stark::mlp::ext` / `stark::mlp::backward_ext` and
// the resident `resident::reduce::lookup_reduce`) actually call — because that is
// the live surface; `lookup::verify_chained` has the identical structure and
// took the identical fix.
// ---------------------------------------------------------------------------
#[cfg(test)]
mod chained_lookup_forgery {
    use super::Table;
    use crate::goldilocks::Goldilocks;
    use crate::matmul::EvalClaim;
    use crate::stark::attn::ext::prove_lookup_chained_ext;
    // §5.6 row 6: the bare verifier is `pub(crate)` in `zkml-reduction` now; the
    // forgery gates below reach it through its test-only door.
    use zkml_reduction::stark::attn::ext::verify_lookup_chained_ext_unbound_for_test as verify_lookup_chained_ext;
    use crate::sumcheck_ext::eval_base_at_ext;
    use crate::transcript::Transcript;
    use ark_ff::{Field, PrimeField, Zero};

    type B = Goldilocks;
    type E = crate::goldilocks::Ext;

    /// Signed fixed-point integer → field, the convention `relu_table` and every
    /// quantized witness in this repo use.
    fn fe(v: i64) -> B {
        if v >= 0 {
            B::from(v as u64)
        } else {
            -B::from((-v) as u64)
        }
    }

    fn canon(x: B) -> u64 {
        x.into_bigint().0[0]
    }

    const P: i128 = 18_446_744_069_414_584_321;

    /// Centered representative in (−p/2, p/2) — same field element, half the
    /// magnitude, better conditioned for the lattice step.
    fn centered(x: B) -> i128 {
        let v = canon(x) as i128;
        if v > P / 2 {
            v - P
        } else {
            v
        }
    }

    // -- the public table -----------------------------------------------------

    /// A faithful fixed-point SiLU table over a CONTIGUOUS integer domain: input
    /// `v` means `v·2⁻ᶠʳᵃᶜ`, output is `round(silu(v·2⁻ᶠʳᵃᶜ)·2^frac_out)`. This is
    /// exactly the shape of the tables the MLP path uses
    /// (`resident::mlp::sound::silu_table_for`, `stark::mlp::faithful_ext::forward`,
    /// and `lookup::relu_table`): a range-checked activation domain mapped
    /// through the public numeric spec.
    ///
    /// What the attack needs from it is nothing exotic — only that SiLU
    /// SATURATES, so a long contiguous run of inputs shares the output 0. Every
    /// fixed-point activation table has that tail (relu's is literally half the
    /// table).
    fn silu_fixed_table(lo: i64, hi: i64, frac: i32, frac_out: i32) -> Table<B> {
        let s_in = 2f64.powi(frac);
        let s_out = 2f64.powi(frac_out);
        let mut inputs = Vec::with_capacity((hi - lo + 1) as usize);
        let mut outputs = Vec::with_capacity((hi - lo + 1) as usize);
        for v in lo..=hi {
            let x = v as f64 / s_in;
            let silu = x / (1.0 + (-x).exp());
            inputs.push(fe(v));
            outputs.push(fe((silu * s_out).round() as i64));
        }
        Table { inputs, outputs }
    }

    /// The maximal contiguous run of inputs, at the negative (saturating) end,
    /// that all map to output 0 — the table's output-CLASS the forger works in.
    fn zero_class(lo: i64, hi: i64, table: &Table<B>) -> (i64, i64) {
        let idx = |v: i64| (v - lo) as usize;
        let mut top = lo;
        let mut v = lo;
        while v <= hi && table.outputs[idx(v)].is_zero() {
            top = v;
            v += 1;
        }
        (lo, top)
    }

    // -- eq weights -----------------------------------------------------------

    /// `eq(point, i)` for every `i`, computed through the verifier's OWN
    /// evaluation routine on indicator vectors, so the forger solves against
    /// exactly the equation the verifier checks.
    fn eq_weights(n: usize, point: &[E]) -> Vec<E> {
        (0..n)
            .map(|i| {
                let mut ind = vec![B::zero(); n];
                ind[i] = B::from(1u64);
                eval_base_at_ext(&ind, point)
            })
            .collect()
    }

    // -- lattice machinery ----------------------------------------------------

    /// Gram–Schmidt of an integer basis in f64. Row operations elsewhere are
    /// exact `i128`, so the LATTICE is never wrong — only reduction quality
    /// depends on this.
    #[allow(clippy::type_complexity)]
    fn gso(basis: &[Vec<i128>]) -> (Vec<Vec<f64>>, Vec<f64>, Vec<Vec<f64>>) {
        let n = basis.len();
        let d = basis[0].len();
        let mut bs = vec![vec![0f64; d]; n];
        let mut mu = vec![vec![0f64; n]; n];
        let mut bb = vec![0f64; n];
        for i in 0..n {
            for t in 0..d {
                bs[i][t] = basis[i][t] as f64;
            }
            for j in 0..i {
                if bb[j] == 0.0 {
                    continue;
                }
                let mut s = 0f64;
                for t in 0..d {
                    s += (basis[i][t] as f64) * bs[j][t];
                }
                mu[i][j] = s / bb[j];
                for t in 0..d {
                    bs[i][t] -= mu[i][j] * bs[j][t];
                }
            }
            mu[i][i] = 1.0;
            bb[i] = bs[i].iter().map(|x| x * x).sum();
        }
        (mu, bb, bs)
    }

    fn red(basis: &mut [Vec<i128>], mu: &mut [Vec<f64>], k: usize, l: usize) {
        let q = mu[k][l].round();
        if q == 0.0 {
            return;
        }
        let qi = q as i128;
        let d = basis[0].len();
        for t in 0..d {
            basis[k][t] -= qi * basis[l][t];
        }
        for i in 0..=l {
            mu[k][i] -= q * mu[l][i];
        }
    }

    /// Textbook LLL (δ = 0.99) over the prefix `basis[..len]`.
    fn lll_prefix(basis: &mut [Vec<i128>]) {
        let n = basis.len();
        let mut k = 1usize;
        let mut guard = 0usize;
        while k < n && guard < 200_000 {
            guard += 1;
            let (mut mu, bb, _) = gso(basis);
            red(basis, &mut mu, k, k - 1);
            if bb[k] >= (0.99 - mu[k][k - 1] * mu[k][k - 1]) * bb[k - 1] {
                for l in (0..k.saturating_sub(1)).rev() {
                    red(basis, &mut mu, k, l);
                }
                k += 1;
            } else {
                basis.swap(k, k - 1);
                k = if k >= 2 { k - 1 } else { 1 };
            }
        }
    }

    /// INCREMENTAL LLL: insert one generator at a time and re-reduce the prefix.
    /// Deterministic, polynomial, milliseconds at these dimensions — this is the
    /// whole "search" the forgery costs. Incremental rather than one-shot purely
    /// for numerical hygiene: every new field-size row meets an already-short
    /// prefix, so the f64 Gram–Schmidt never has to reduce 2⁶⁴-scale vectors
    /// against each other. (Row operations are exact `i128` throughout, so a
    /// numerically poor reduction could only make the forgery FAIL to be found,
    /// never make it wrong.)
    fn lll(basis: &mut Vec<Vec<i128>>) {
        let all = std::mem::take(basis);
        for row in all {
            basis.push(row);
            lll_prefix(basis);
        }
        lll_prefix(basis);
    }

    /// Babai nearest-plane: subtract a lattice vector from `target`, leaving a
    /// small representative of the same coset. Exact in `i128`, so the coset is
    /// preserved whatever the f64 does.
    fn babai(basis: &[Vec<i128>], target: &mut [i128]) {
        let (_, bb, bs) = gso(basis);
        let d = basis[0].len();
        for i in (0..basis.len()).rev() {
            if bb[i] == 0.0 {
                continue;
            }
            let mut s = 0f64;
            for t in 0..d {
                s += (target[t] as f64) * bs[i][t];
            }
            let c = (s / bb[i]).round();
            if c != 0.0 {
                let ci = c as i128;
                for t in 0..d {
                    target[t] -= ci * basis[i][t];
                }
            }
        }
    }

    // -- the forgery ----------------------------------------------------------

    pub(super) struct LookupForgery {
        pub table: Table<B>,
        pub n_vars: usize,
        /// The TRUE gather the honest prover would reveal.
        pub true_values: Vec<B>,
        pub true_outputs: Vec<B>,
        /// The forged reveal, and the vectors the verifier recomputes from it.
        pub forged: super::ChainedLookupProof,
        pub forged_values: Vec<B>,
        pub forged_outputs: Vec<B>,
        /// The out-claim an HONEST downstream produces from the FORGED output,
        /// at the point that same downstream squeezed from it.
        pub forged_out_claim: EvalClaim<E>,
        pub honest_out_claim: EvalClaim<E>,
    }

    /// Build the class-swap forgery.
    ///
    /// The lying prover is internally self-consistent at every step:
    ///   1. it picks the payload — one activation swung from a saturated 0 to a
    ///      large value — and thereby fixes the whole forged OUTPUT vector;
    ///   2. it lets the honest downstream consume that output and squeeze the
    ///      out-claim point `p` from it (modelled here by absorbing the forged
    ///      output into a transcript and squeezing). `p` is now determined by
    ///      the lie, not chosen by the forger;
    ///   3. it repairs the input side using only moves WITHIN the table's
    ///      output-0 class, which leave the output — hence step 2, hence `p` —
    ///      untouched. Solving `Σ eq(p,i)·δᵢ = −eq(p,payload)·δ_payload` over
    ///      GF(p²) for small integer `δ` is one Babai call on an LLL-reduced
    ///      kernel lattice.
    /// The result gathers a DIFFERENT output from a DIFFERENT input vector while
    /// its input-claim at `p` is bit-identical to the honest prover's.
    pub(super) fn build_class_swap_forgery() -> LookupForgery {
        let (lo, hi) = (-65_536i64, 4_096i64);
        let (frac, frac_out) = (12i32, 12i32);
        let table = silu_fixed_table(lo, hi, frac, frac_out);
        let idx = |v: i64| (v - lo) as usize;
        let (cls_lo, cls_hi) = zero_class(lo, hi, &table);
        let half = (cls_hi - cls_lo) / 2;
        assert!(half > 2_000, "the saturating class must be a real range (got {})", cls_hi - cls_lo);
        let center = cls_lo + half;

        let n_vars = 6usize;
        let n = 1usize << n_vars;
        // 10 free positions per coordinate is far more than the lattice needs; the rest
        // of the tensor is untouched, so the forgery is LOCAL.
        let m = 10 * crate::goldilocks::EXT_DEGREE;
        let payload = 0usize;
        let fixup: Vec<usize> = (1..=m).collect();

        // TRUE witness: the payload entry and the repair entries sit in the
        // saturating tail (output 0); everything else is ordinary.
        let mut true_v: Vec<i64> = (0..n).map(|i| ((i as i64 * 37) % 3_000) - 1_500).collect();
        true_v[payload] = center;
        for (j, &i) in fixup.iter().enumerate() {
            true_v[i] = center + 3 * j as i64;
        }
        let true_values: Vec<B> = true_v.iter().map(|&v| fe(v)).collect();
        let true_outputs: Vec<B> = true_v.iter().map(|&v| table.outputs[idx(v)]).collect();

        // 1. THE PAYLOAD. A saturated-to-zero activation becomes a large one.
        let payload_to = 2_048i64; // silu(0.5)·2^12 ≈ 1275, nothing like 0
        let mut forged_v = true_v.clone();
        forged_v[payload] = payload_to;
        let forged_outputs_payload: Vec<B> = forged_v.iter().map(|&v| table.outputs[idx(v)]).collect();
        assert_ne!(forged_outputs_payload[payload], true_outputs[payload], "payload must move the output");

        // 2. The HONEST downstream squeezes the out-claim point from that output.
        let mut down = Transcript::new(b"lookup-forgery-downstream");
        down.absorb_field_elements(&forged_outputs_payload);
        let point: Vec<E> = (0..n_vars).map(|_| crate::goldilocks::challenge_goldilocks2(&mut down)).collect();

        // 3. THE REPAIR. One GF(p²) equation, solved by lattice reduction.
        let eq = eq_weights(n, &point);
        let d_payload = fe(payload_to) - fe(true_v[payload]);
        let target = -(eq[payload] * crate::goldilocks::lift(d_payload));
        const K: usize = crate::goldilocks::EXT_DEGREE;
        let tco = crate::goldilocks::ext_coords(&target);
        let t_vec: Vec<i128> = tco.iter().map(|&x| canon(x) as i128).collect();
        let coef: Vec<[B; K]> = fixup.iter().map(|&i| crate::goldilocks::ext_coords(&eq[i])).collect();

        // 3a. A particular solution, using the first K repair slots (Gauss-Jordan
        //     on the KxK pivot: one row per coordinate of `Σ eqᵢ·δᵢ = target`).
        //     Its entries are field-size; the lattice shrinks them.
        let mut mi: Vec<Vec<B>> =
            (0..K).map(|r| (0..K).map(|c| coef[c][r]).chain((0..K).map(|c| B::from((c == r) as u64))).collect()).collect();
        for c in 0..K {
            let piv = (c..K).find(|&k| !mi[k][c].is_zero()).expect("the KxK pivot must be invertible");
            mi.swap(c, piv);
            let inv = mi[c][c].inverse().unwrap();
            mi[c].iter_mut().for_each(|x| *x *= inv);
            let pr = mi[c].clone();
            for k in 0..K {
                let f = mi[k][c];
                if k != c && !f.is_zero() {
                    mi[k].iter_mut().zip(&pr).for_each(|(x, &y)| *x -= f * y);
                }
            }
        }
        let solvek = |r: [B; K]| -> [B; K] {
            std::array::from_fn(|c| (0..K).fold(B::zero(), |acc, k| acc + mi[c][K + k] * r[k]))
        };
        let x = solvek(tco);
        let mut delta: Vec<i128> = vec![0; m];
        for c in 0..K {
            delta[c] = centered(x[c]);
        }

        // 3b. Basis of the kernel lattice {δ : Σ coefᵢδᵢ ≡ 0 (mod p), per coordinate}:
        //     p·e_c for the K pivots, and one vector per remaining coordinate.
        let mut basis: Vec<Vec<i128>> = Vec::with_capacity(m);
        for c in 0..K {
            let mut e = vec![0i128; m];
            e[c] = P;
            basis.push(e);
        }
        for j in K..m {
            let y = solvek(std::array::from_fn(|r| -coef[j][r]));
            let mut row = vec![0i128; m];
            for c in 0..K {
                row[c] = centered(y[c]);
            }
            row[j] = 1;
            basis.push(row);
        }
        // Exact modular check in u128 (P < 2⁶⁴, so a·δ mod P never overflows).
        let pu = P as u128;
        let check = |v: &[i128]| -> Vec<i128> {
            let mut sums = vec![0u128; K];
            for j in 0..m {
                let d = v[j].rem_euclid(P) as u128;
                for r in 0..K {
                    sums[r] = (sums[r] + (canon(coef[j][r]) as u128) * d) % pu;
                }
            }
            sums.into_iter().map(|x| x as i128).collect()
        };
        assert_eq!(check(&delta), t_vec, "the particular solution must be exact before reduction");
        for row in &basis {
            assert_eq!(check(row), vec![0; K], "every basis row must lie in the kernel lattice");
        }
        lll(&mut basis);
        babai(&basis, &mut delta);
        babai(&basis, &mut delta);

        // The repair is EXACT — check it the way the verifier's arithmetic will.
        assert_eq!(check(&delta), t_vec, "the reduced repair must still satisfy all K equations");

        // 3c. Land it: every repaired entry must stay inside the output-0 class,
        //     which is what keeps the forged OUTPUT (and hence `point`) fixed.
        for (j, &i) in fixup.iter().enumerate() {
            let nv = true_v[i] + delta[j] as i64;
            assert!(
                (cls_lo..=cls_hi).contains(&nv),
                "repair δ={} left the saturating class (slot {j}); the class is {} wide",
                delta[j],
                cls_hi - cls_lo
            );
            forged_v[i] = nv;
        }
        assert!(delta.iter().any(|&d| d != 0), "the repair must actually move something");

        let forged_values: Vec<B> = forged_v.iter().map(|&v| fe(v)).collect();
        let forged_outputs: Vec<B> = forged_v.iter().map(|&v| table.outputs[idx(v)]).collect();
        assert_eq!(forged_outputs, forged_outputs_payload, "the repair must not disturb the output");

        let perm: Vec<usize> = forged_v.iter().map(|&v| idx(v)).collect();
        let forged_out_claim = EvalClaim { value: eval_base_at_ext(&forged_outputs, &point), point: point.clone() };
        let honest_out_claim = EvalClaim { value: eval_base_at_ext(&true_outputs, &point), point };

        LookupForgery {
            table,
            n_vars,
            true_values,
            true_outputs,
            forged: super::ChainedLookupProof { perm },
            forged_values,
            forged_outputs,
            forged_out_claim,
            honest_out_claim,
        }
    }

    /// EXECUTED ATTACK, ANATOMY. Every piece of the forgery still works: the
    /// reveal is a well-formed perm into the public table, it passes the
    /// verifier's range check and its own out-claim tie, it gathers an OUTPUT
    /// that is not the table image of the true inputs, and — the whole point —
    /// the input claim it would hand upstream AT THE CALLER'S POINT is
    /// BIT-IDENTICAL to the honest prover's.
    ///
    /// So nothing but the post-reveal point can claim credit for the fix: no
    /// tightening of the range check, the table, or the out-claim tie touches
    /// any of this.
    #[test]
    fn chained_lookup_output_forgery_is_executable() {
        let f = build_class_swap_forgery();

        // It is a different gather, of a different input vector ...
        assert_ne!(f.forged_values, f.true_values, "the forged reveal gathers different INPUTS");
        assert_ne!(f.forged_outputs, f.true_outputs, "... and a different OUTPUT");
        assert_ne!(
            f.forged_out_claim.value, f.honest_out_claim.value,
            "the output tensor genuinely differs (its MLE moved)"
        );

        // ... yet at the point the forger solved against, its input claim is the
        // honest one, to the bit. THIS is the forgery: upstream proves the TRUE
        // tensor and cannot tell.
        let p = &f.forged_out_claim.point;
        assert_eq!(
            eval_base_at_ext(&f.forged_values, p),
            eval_base_at_ext(&f.true_values, p),
            "the forged input claim at the caller's point must equal the honest one"
        );

        // And the reveal is still accepted by the verifier's format+tie layer.
        let mut vt = Transcript::new(b"lookup-forgery");
        verify_lookup_chained_ext(&f.forged_out_claim, f.n_vars, &f.table, &mut vt, &f.forged)
            .expect("the forged perm passes the range check and the out-claim tie");
    }

    /// THE GATE for the post-reveal-point fix. The property a binding
    /// reveal-based lookup must have: the claim it hands upstream must NOT be
    /// satisfiable by the true input tensor, so the chain rejects.
    ///
    /// It failed for as long as `verify_lookup_chained_ext` emitted at
    /// `out_claim.point` — exactly what the forger solved against. Restore
    /// `rho = out_claim.point.clone()` there and this test fails on the
    /// `assert_ne!`.
    #[test]
    fn chained_lookup_must_reject_the_class_swap_forgery() {
        let f = build_class_swap_forgery();
        let mut vt = Transcript::new(b"lookup-forgery-gate");
        let got = verify_lookup_chained_ext(&f.forged_out_claim, f.n_vars, &f.table, &mut vt, &f.forged)
            .expect("the reveal is still well-formed");
        // PRECONDITION (bit-exact at every k): the forgery is real, so the
        // refusals below are reached by a true forgery and not a vacuous one.
        assert_ne!(f.forged_values, f.true_values, "the forged reveal gathers different INPUTS");
        assert_ne!(f.forged_outputs, f.true_outputs, "... and a different OUTPUT");
        let p = &f.forged_out_claim.point;
        assert_eq!(
            eval_base_at_ext(&f.forged_values, p),
            eval_base_at_ext(&f.true_values, p),
            "the forged input claim at the caller's point must equal the honest one"
        );
        assert_ne!(got.point, f.forged_out_claim.point, "the input claim must be at the POST-REVEAL point");
        assert_ne!(
            got.value,
            eval_base_at_ext(&f.true_values, &got.point),
            "a forged reveal must emit a claim the TRUE input does NOT satisfy => upstream rejects"
        );
    }

    /// COMPLETENESS, at the same shape: the honest prover's emitted claim is
    /// true for the real input tensor, prover and verifier agree on the point,
    /// and that point is transcript-derived rather than the caller's.
    #[test]
    fn chained_lookup_honest_claim_is_true_at_the_post_reveal_point() {
        let f = build_class_swap_forgery();
        let mut pt = Transcript::new(b"lookup-honest");
        let (claim, proof) = prove_lookup_chained_ext(
            &f.true_values,
            f.n_vars,
            &f.table,
            &f.honest_out_claim,
            &mut pt,
        );
        assert_eq!(
            claim.value,
            eval_base_at_ext(&f.true_values, &claim.point),
            "the honest claim must be true for the real input (completeness)"
        );
        assert_ne!(claim.point, f.honest_out_claim.point, "emitted point is squeezed, not inherited");
        let mut vt = Transcript::new(b"lookup-honest");
        let got = verify_lookup_chained_ext(&f.honest_out_claim, f.n_vars, &f.table, &mut vt, &proof)
            .expect("honest lookup verifies");
        assert_eq!((got.point, got.value), (claim.point, claim.value), "prover and verifier mirror");
    }
}
