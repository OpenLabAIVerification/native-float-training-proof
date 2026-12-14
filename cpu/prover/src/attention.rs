//! **THE ATTENTION CONFIG AND ITS SCALE CONSTANTS**, plus the curve-free
//! single-head witness that is this module's reference model.
//!
//! Until 2026-08-06 this was also the BN254/Hyrax single-head attention
//! ARGUMENT (`prove`/`verify`/`AttentionProof`, ~400 LOC). That argument was
//! production-dead -- `DEAD_CODE_CENSUS.md` §3 measured 20/20 of its entry
//! points unreachable from the root set -- and it was deleted with the rest of
//! the base-generic family. What remains is what live code actually imports:
//!
//!   * [`AttentionConfig`] -- consumed by `stark::attn::faithful_ext`,
//!     `stark::attn::decode_ext`, `resident::attn::sound`, `resident::attn::block`,
//!     `resident::model::faithful_inference`, `resident::model::faithful`, `stark::forward`,
//!     and (via `wide_exp_tables_spec`) by the RESIDENT verifier, which
//!     RECOMPUTES `exp_cfg` rather than reading it off a proof. That is why the
//!     `out_frac_bits` gate below is a cross-family invariant and not a style
//!     check.
//!   * [`CAUSAL_MASK_MAGNITUDE_LOG2`] -- the public causal-mask magnitude, read
//!     by five modules.
//!   * Re-exports of `FP8_PRODUCT_FRAC_BITS` / `fp8_wide_frac` /
//!     `ATTN_EXP_OUT_FRAC_BITS`, all three DEFINED in `zkml-reduction` and
//!     re-exported here so every old path still resolves.
//!   * [`witness`] -- the head's witness chain S -> scaled+masked scores ->
//!     softmax digits -> P8 -> O -> O8, field-generic and CURVE-FREE. It is
//!     kept as the module's census-bucket-(C) reference model: it is what the
//!     two differential gates below run against, and it needs no PCS.
//!
//! The witness chain it computes:
//!
//!   S  = Q * Kt              exact wide accumulation
//!   S' = S / sqrt(d)         head_dim is a power of 4, so 1/sqrt(d) = 2^-h is
//!                            an exact dyadic and needs no rounding
//!   S'' = S' + mask          causal mask: a PUBLIC constant matrix, added
//!                            homomorphically; its magnitude is chosen so the
//!                            wide-exp tables map masked entries to EXACTLY 0
//!   P  = softmax(S'')        wide-exp digits per row
//!   P8 = fp8(P)              deterministic public derivation from the digits
//!   O  = P8 * V
//!   O8 = fp8(O)
//!
//! Layout: K is committed pre-transposed (Kt: dim x seq); Q, V are seq x dim.

use crate::fp8::Fp8;
use crate::matmul::{self, Matrix};
use crate::wide_exp::{self, WideExpTables};
use ark_ff::PrimeField;

// **MOVED to `zkml_reduction::scale`** — `FP8_PRODUCT_FRAC_BITS` and
// `fp8_wide_frac` are SCALE ALGEBRA, and `stark::mlp::ext`'s verifier half reads
// them, so they belong with the rest of the ledger in the auditor's crate.
// Re-exported here, one definition, every old path unchanged.
pub use zkml_reduction::scale::{fp8_wide_frac, FP8_PRODUCT_FRAC_BITS};

/// Fixed-point scale of the attention softmax's exp OUTPUTS (`exp ≤ 2^this`).
///
/// # Why 20 and not `wide_exp`'s default 30 — the uniqueness-cap budget
///
/// A common factor on every `exp` cancels against the `Σexp` denominator, so
/// this is an arbitrary-but-PUBLIC scale as far as the *values* go. It is not
/// arbitrary as far as the *field* goes. The softmax division-requant
/// (`stark::requant_ext`) must satisfy its per-element uniqueness cap
///
/// ```text
///   2·|q|·D_row + D_row < p          (p = 2^64 − 2^32 + 1)
/// ```
///
/// and `D_row = Σ_j exp_j ≲ seq·2^ATTN_EXP_OUT_FRAC_BITS`, while
/// `|q| = |attn|·2^attn_frac` does NOT depend on this constant. So the cap's
/// left-hand side moves ONE-FOR-ONE with this number: every bit taken off here
/// is a bit of field headroom bought, and it costs softmax FRACTIONAL precision
/// only.
///
/// THE MEASUREMENT that fixes the value (`full_zkp_training@fc272c72:cpu/bench_logs/m0v3_box/`, real
/// Llama-3.2-1B, `scripts/real_checkpoint_preflight.sh small`, seq 4):
///
/// ```text
///   |q|·D_row ≈ 2^64  against a 2^63 budget           →  1 bit OVER at seq 4
///   seq 32 (the headline shape) adds log2(32/4) = 3   →  4 bits OVER
/// ```
///
/// (Cross-check from the same session's OTHER wall: the `attn head num (AV·Wo)`
/// reveal needed 63 mantissa bits against 62 at seq 32. That buffer is
/// `|attn|·D·2^num_frac`, i.e. the cap's left-hand side minus
/// `up = attn_frac − num_frac`; 67 − 63 = 4 = the measured `up`. The two
/// independent readings agree, and BOTH are `D`-proportional, so this one
/// constant clears both.)
///
/// 30 → 20 sheds **10 bits**: 7 bits of margin at seq 4, 6 at seq 32, and the
/// cap is not reached again until seq ≈ 2048. The precision paid is the exp
/// table's quantum, `2^-20` relative to a row's maximum — 12 bits finer than
/// the fp8 e4m3 grid (~2^-8 relative) that the forward this proves actually
/// runs on, and the smallest representable probability moves from `e^-20.8` to
/// `e^-13.9 ≈ 9·10^-7`, still orders of magnitude below one fp8 ulp of any
/// value it could weight.
///
/// 20 is not a new number: `stark::layer_ext`/`stark::attn::base` (the CPU host twins)
/// picked it for exactly this cap and have carried it since. `AttentionConfig`
/// — the config the whole RESIDENT chain derives from
/// (`resident::attn::sound::wide_exp_tables_spec`) — was the sibling the fix never
/// reached, which is why the wall showed up on the box and not in CI. The three
/// are now ONE constant, re-exported, so the divergence cannot recur.
pub use zkml_reduction::stark::layer_ext::ATTN_EXP_OUT_FRAC_BITS;

#[derive(Clone, Copy, Debug)]
pub struct AttentionConfig {
    /// KV sequence length (columns of S, rows of K/V) = 2^n_seq_vars. For the
    /// full/prefill path this equals the query length; for a KV-cached decode
    /// step it is the (padded) cache capacity.
    pub n_seq_vars: usize,
    /// Query sequence length (rows of Q/S/O) = 2^n_qseq_vars. Equals n_seq_vars
    /// for the symmetric (full-sequence) path; for an incremental decode step
    /// it is the number of NEW query rows (typically 1 -> n_qseq_vars = 0),
    /// attended against the whole cached K/V.
    pub n_qseq_vars: usize,
    /// Absolute position of query row 0, used to place the causal mask: query
    /// row i (absolute position q_base + i) may attend key j iff j <= q_base+i.
    /// 0 for the full path; = cached length for an incremental step.
    pub q_base: usize,
    /// Must be even: head_dim = 2^n_dim_vars a power of 4, so that
    /// 1/sqrt(head_dim) = 2^-(n_dim_vars/2) is exact.
    pub n_dim_vars: usize,
    /// Causal (GPT-style) masking: positions j > i get a large negative
    /// constant added to their scaled score, chosen so the wide-exp
    /// tables map them to probability EXACTLY 0. The mask is a PUBLIC
    /// constant matrix: both sides derive its values and commitment
    /// independently, and the masked-score commitment is a pure
    /// homomorphic addition -- causality costs no new proof machinery.
    pub causal: bool,
    pub exp_cfg: wide_exp::WideExpConfig,
}

// **MOVED to `zkml_reduction::stark::layer_ext`** — the causal-mask magnitude is
// what `resident::attn::sound::causal_mask_spec` rebuilds the PUBLIC mask from on
// the verify side, so it is a constant the auditor reads, and it crossed for the
// same reason `ATTN_EXP_OUT_FRAC_BITS` did.
pub use zkml_reduction::stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2;

impl AttentionConfig {
    pub fn new(n_seq_vars: usize, n_dim_vars: usize) -> Self {
        Self::with_causal(n_seq_vars, n_dim_vars, false)
    }

    pub fn with_causal(n_seq_vars: usize, n_dim_vars: usize, causal: bool) -> Self {
        // ONE definition, in the auditor's crate: `resident::attn::sound::
        // wide_exp_tables_spec` is the verifier RECOMPUTING these tables and
        // refusing the prover's, so a second copy of the derivation here would
        // be exactly the divergence that check exists to detect.
        let exp_cfg = zkml_reduction::stark::layer_ext::attn_exp_cfg(n_dim_vars);
        // Symmetric (full-sequence) path: query length == KV length, base 0.
        Self { n_seq_vars, n_qseq_vars: n_seq_vars, q_base: 0, n_dim_vars, causal, exp_cfg }
    }

    /// Incremental (KV-cached decode) config: `n_qseq_vars` NEW query rows at
    /// absolute base position `q_base`, attended against a (padded) cache of
    /// `2^n_kv_vars` keys/values. Always causal. The score/exp table sizing
    /// depends only on head_dim, so it matches the full path.
    pub fn incremental(n_qseq_vars: usize, n_kv_vars: usize, n_dim_vars: usize, q_base: usize) -> Self {
        let mut cfg = Self::with_causal(n_kv_vars, n_dim_vars, true);
        cfg.n_qseq_vars = n_qseq_vars;
        cfg.q_base = q_base;
        cfg
    }

    fn inv_sqrt_d_log2(&self) -> u32 {
        (self.n_dim_vars as u32) / 2
    }

    /// The public causal-mask matrix at the scaled-score scale: for query row
    /// i (absolute position q_base + i) and key column j, 0 iff j <= q_base+i,
    /// else -2^CAUSAL_MASK_MAGNITUDE_LOG2. Shape: 2^n_qseq_vars x 2^n_seq_vars.
    fn causal_mask_evals<F: PrimeField>(&self) -> Vec<F> {
        let qseq = 1usize << self.n_qseq_vars;
        let kv = 1usize << self.n_seq_vars;
        let m = F::from(2u64).pow([CAUSAL_MASK_MAGNITUDE_LOG2 as u64]);
        let mut evals = Vec::with_capacity(qseq * kv);
        for i in 0..qseq {
            let pos = self.q_base + i;
            for j in 0..kv {
                evals.push(if j <= pos { F::zero() } else { -m });
            }
        }
        evals
    }
}

/// integer tables (converted through correctly-rounded f64 ops only),
/// rowwise normalization, FP8 cast. Both sides call this identically.
fn p8_from_digit_rows<'a, F: PrimeField>(
    digit_rows: impl Iterator<Item = &'a Vec<Vec<u64>>>,
    tables: &WideExpTables<F>,
    n_qseq_vars: usize,
    n_kv_vars: usize,
) -> Matrix<F> {
    let qseq = 1usize << n_qseq_vars;
    let kv = 1usize << n_kv_vars;
    let mut evals = Vec::with_capacity(qseq * kv);
    for digits in digit_rows {
        let exps: Vec<f64> = digits.iter().map(|row| tables.exp_f64_from_digits(row)).collect();
        let denom: f64 = exps.iter().sum();
        for e in exps {
            evals.push(Fp8::quantize(e / denom).to_field::<F>());
        }
    }
    Matrix::new(evals, n_qseq_vars, n_kv_vars)
}

/// The full attention witness for one head: every tensor the argument
/// commits, computable WITHOUT the transcript (all challenge-independent).
/// A caller may compute witnesses for many heads in parallel and batch
/// their commitments (lever #3); `prove_with_witness` then replays the
/// argument in the original transcript order.
pub struct AttentionWitness<F: PrimeField> {
    pub s: Matrix<F>,
    pub p8: Matrix<F>,
    pub o: Matrix<F>,
    pub o8_fp8: Vec<Fp8>,
    pub o8_evals: Vec<F>,
}

/// The witness-side cast: FP8-quantize each wide value. Deterministic public
/// spec; no verifier runs it (the production casts check the integer rounding
/// relation, `cast::rounding_ok`, instead).
///
/// **Moved here from `src/requantize.rs` on 2026-08-12**, which was deleted with
/// the rest of the BN254 base-generic family (`DEAD_CODE_CENSUS.md` §3). That
/// module's `prove`/`verify` pair was production-dead; this nine-line function
/// was the ONLY thing in it any other module called, and [`witness`] below is
/// the only caller. Gate: `requantize_values_matches_f64_quantization`, ported
/// with it.
fn requantize_values<F: PrimeField>(wide_values: &[F], frac_bits: u32) -> Vec<Fp8> {
    wide_values
        .iter()
        .map(|v| {
            let (sign, mag) = crate::wide::decompose_exact_dyadic(*v, frac_bits, 64)
                .expect("wide value not an exact dyadic at the declared frac_bits");
            Fp8::quantize_dyadic(sign, mag, -(frac_bits as i32))
        })
        .collect()
}

/// Computes the head's witness chain: S = Q*Kt, scaled+masked scores,
/// per-row softmax digits (identical to what `wide_exp::prove` derives),
/// P8, O = P8*V, O8 = fp8(O).
pub fn witness<F: PrimeField>(
    cfg: &AttentionConfig,
    tables: &WideExpTables<F>,
    q: &Matrix<F>,
    kt: &Matrix<F>,
    v: &Matrix<F>,
) -> AttentionWitness<F> {
    let qseq = 1usize << cfg.n_qseq_vars;
    let kv = 1usize << cfg.n_seq_vars;
    let s = crate::profile::timed("attn.wit", || matmul::matmul(q, kt));

    let h = cfg.inv_sqrt_d_log2();
    let inv_scale = crate::wide::pow2::<F>(-(h as i32));
    let mut scaled_evals: Vec<F> = s.evals.iter().map(|x| *x * inv_scale).collect();
    if cfg.causal {
        for (val, m) in scaled_evals.iter_mut().zip(cfg.causal_mask_evals::<F>().iter()) {
            *val += m;
        }
    }

    let (p8, o, o8_fp8, o8_evals) = crate::profile::timed("attn.wit", || {
        let digit_rows: Vec<Vec<Vec<u64>>> = (0..qseq)
            .map(|i| wide_exp::score_digits(&scaled_evals[i * kv..(i + 1) * kv], &cfg.exp_cfg).1)
            .collect();
        let p8 = p8_from_digit_rows(digit_rows.iter(), tables, cfg.n_qseq_vars, cfg.n_seq_vars);
        let o = matmul::matmul(&p8, v);
        let o8_fp8 = requantize_values(&o.evals, FP8_PRODUCT_FRAC_BITS);
        let o8_evals: Vec<F> = o8_fp8.iter().map(|x| x.to_field()).collect();
        (p8, o, o8_fp8, o8_evals)
    });

    AttentionWitness { s, p8, o, o8_fp8, o8_evals }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks;
    use ark_ff::{Field, UniformRand};
    use ark_std::rand::Rng;
    use ark_std::test_rng;

    type F = Goldilocks;

    /// An fp8-quantized random matrix and its exact f64 values.
    fn fp8_matrix<R: Rng>(n_row_vars: usize, n_col_vars: usize, scale: f64, rng: &mut R) -> (Matrix<F>, Vec<f64>) {
        let n = 1usize << (n_row_vars + n_col_vars);
        let mut evals = Vec::with_capacity(n);
        let mut reals = Vec::with_capacity(n);
        for _ in 0..n {
            let x = (f64::rand(rng) - 0.5) * scale;
            let q = Fp8::quantize(x);
            reals.push(q.dequantize());
            evals.push(q.to_field::<F>());
        }
        (Matrix::new(evals, n_row_vars, n_col_vars), reals)
    }

    /// **PORTED 2026-08-12 from the deleted `requantize.rs`**
    /// (`honest_requantization_verifies_and_matches_f64_quantization`). Only the
    /// half of that test that survives the file is kept: that
    /// [`requantize_values`] — the `decompose_exact_dyadic` ∘ `quantize_dyadic`
    /// COMPOSITION — agrees with quantizing the f64 value directly, saturates at
    /// the FP8 max, and round-trips an exactly-representable value. The other
    /// half drove `requantize::{prove,verify}`, which went with them.
    ///
    /// The rest of that module's gates were checked for orphaned properties
    /// before deletion and all three have live siblings:
    /// `revealed_absorb_matches_per_entry` →
    /// `zkml_reduction::transcript::tests::absorb_records_matches_hand_rolled_encodings`;
    /// `non_canonical_magnitude_alias_is_rejected_over_goldilocks` →
    /// `cast.rs`'s "THE GATE for the canonical-magnitude fix" and
    /// `zkml_reduction::field_bound::tests::bound_admits_rejects_the_non_canonical_alias`;
    /// the two forged-reveal tests were about a verifier that no longer exists.
    #[test]
    fn requantize_values_matches_f64_quantization() {
        const FRAC: u32 = 16;
        // ordinary, negative, exactly representable, and one beyond FP8 max.
        let raw: [i64; 4] = [91_022, -13_500, 3 << 16, 40_000_000];
        let wide_values: Vec<F> = raw
            .iter()
            .map(|m| crate::wide::fixed_point_to_field(*m < 0, m.unsigned_abs(), FRAC))
            .collect();

        let got = requantize_values(&wide_values, FRAC);
        for (m, q) in raw.iter().zip(got.iter()) {
            assert_eq!(*q, Fp8::quantize(*m as f64 / 2f64.powi(FRAC as i32)), "m={m}");
        }
        assert_eq!(got[3], Fp8 { sign: false, exp: 15, mantissa: 7 }, "must saturate at FP8 max");
        assert_eq!(got[2].dequantize(), 3.0, "exactly representable must round-trip");
    }

    /// **PORTED, CURVE-FREE, from the deleted
    /// `incremental_attention_matches_full_causal_row`.** That test drove the
    /// BN254 `prove` twice; the property it asserted is about the WITNESS
    /// arithmetic, not the proof, so it now runs against [`witness`] over
    /// Goldilocks and survives the family's deletion intact.
    ///
    /// A KV-cached decode step -- one NEW query row at absolute position 3,
    /// attended against the full (seq = 4) cached K/V -- must reproduce EXACTLY
    /// the last row of full causal attention. Same arithmetic, computed as a
    /// 1 x kv row instead of the whole seq x seq matrix.
    #[test]
    fn incremental_attention_matches_full_causal_row() {
        let mut rng = test_rng();
        let full_cfg = AttentionConfig::with_causal(2, 2, true);
        let tables = WideExpTables::<F>::new(full_cfg.exp_cfg);
        let (q, _) = fp8_matrix(2, 2, 3.0, &mut rng);
        let (kt, _) = fp8_matrix(2, 2, 3.0, &mut rng);
        let (v, _) = fp8_matrix(2, 2, 3.0, &mut rng);

        let full = witness(&full_cfg, &tables, &q, &kt, &v);

        // Incremental: query = row 3 of Q (1 x dim), q_base = 3, kv = 4.
        let dim = 4usize;
        let inc_cfg = AttentionConfig::incremental(0, 2, 2, 3);
        let q_row = Matrix::new(q.evals[3 * dim..4 * dim].to_vec(), 0, 2);
        let inc = witness(&inc_cfg, &tables, &q_row, &kt, &v);

        assert_eq!(
            inc.o8_evals,
            full.o8_evals[3 * dim..4 * dim].to_vec(),
            "the decode step's O8 must be bit-identical to the full path's row 3"
        );
        assert_eq!(inc.o8_fp8, full.o8_fp8[3 * dim..4 * dim].to_vec(), "…on the fp8 grid too");
        // And the softmax row itself, not just the output after the PV matmul.
        let kv = 4usize;
        assert_eq!(
            inc.p8.evals,
            full.p8.evals[3 * kv..4 * kv].to_vec(),
            "the decode step's attention weights must equal the full path's row 3"
        );
    }

    /// **PORTED, CURVE-FREE, from the deleted
    /// `causal_attention_verifies_and_masked_probs_are_exactly_zero`.** The
    /// `verifies` half went with the BN254 argument; the half that matters --
    /// and the reason [`CAUSAL_MASK_MAGNITUDE_LOG2`] has the value it has --
    /// is about the witness and is kept.
    ///
    /// Masked (strict upper-triangle) attention weights must be EXACTLY zero,
    /// not merely small: the mask magnitude is chosen so the wide-exp digit
    /// tables round `exp(-2^14)` to 0 at `ATTN_EXP_OUT_FRAC_BITS`. If they were
    /// only small, causality would be a numerical accident.
    #[test]
    fn causal_masked_attention_weights_are_exactly_zero() {
        let mut rng = test_rng();
        let cfg = AttentionConfig::with_causal(2, 2, true);
        let tables = WideExpTables::<F>::new(cfg.exp_cfg);
        let (q, _) = fp8_matrix(2, 2, 3.0, &mut rng);
        let (kt, _) = fp8_matrix(2, 2, 3.0, &mut rng);
        let (v, _) = fp8_matrix(2, 2, 3.0, &mut rng);

        let w = witness(&cfg, &tables, &q, &kt, &v);
        let seq = 4usize;
        let mut nonzero_below = 0usize;
        for i in 0..seq {
            for j in 0..seq {
                let p = w.p8.evals[i * seq + j];
                if j > i {
                    assert_eq!(p, F::from(0u64), "masked weight P8[{i}][{j}] must be EXACTLY zero");
                } else if p != F::from(0u64) {
                    nonzero_below += 1;
                }
            }
        }
        // Not vacuous: the unmasked triangle must actually carry weight.
        assert!(nonzero_below >= seq, "only {nonzero_below} nonzero unmasked weights — fixture is degenerate");

        // Differential: with `causal: false` the SAME inputs put weight in the
        // upper triangle, so the zeros above are the mask and not the data.
        let open = AttentionConfig::with_causal(2, 2, false);
        let w_open = witness(&open, &WideExpTables::<F>::new(open.exp_cfg), &q, &kt, &v);
        let upper_nonzero =
            (0..seq).flat_map(|i| (i + 1..seq).map(move |j| (i, j))).filter(|(i, j)| w_open.p8.evals[i * seq + j] != F::from(0u64)).count();
        assert!(upper_nonzero > 0, "differential: the non-causal config must put weight above the diagonal");
    }

    /// THE MARGIN in [`CAUSAL_MASK_MAGNITUDE_LOG2`], measured rather than
    /// assumed — the gate the test above does NOT provide.
    ///
    /// Found by mutation while porting these two tests out of the BN254 family:
    /// dropping the constant from 14 to 3 leaves
    /// `causal_masked_attention_weights_are_exactly_zero` GREEN, so that test
    /// pins the mask's EXISTENCE but not its size. Sweeping k = 1..8 on the same
    /// fixture puts the boundary at **k = 3**: k ∈ {1, 2} leak nonzero weight
    /// above the diagonal, k ≥ 3 do not.
    ///
    /// 14 is therefore a margin choice, not a boundary, and this records the
    /// margin as a number a future change has to keep — plus the opposite
    /// direction the module doc also depends on: the mask must not be so large
    /// that the delta overflows the digit decomposition's budget.
    #[test]
    fn the_causal_mask_magnitude_keeps_real_margin_over_the_zeroing_threshold() {
        // Does mask magnitude 2^k drive every above-diagonal weight to zero?
        fn zeroes_at(k: u32) -> bool {
            let mut rng = test_rng();
            let cfg = AttentionConfig::with_causal(2, 2, true);
            let tables = WideExpTables::<F>::new(cfg.exp_cfg);
            let (q, _) = fp8_matrix(2, 2, 3.0, &mut rng);
            let (kt, _) = fp8_matrix(2, 2, 3.0, &mut rng);
            // Replay `witness`'s score path with an OVERRIDDEN mask magnitude.
            let seq = 4usize;
            let s = matmul::matmul(&q, &kt);
            let inv = crate::wide::pow2::<F>(-(cfg.inv_sqrt_d_log2() as i32));
            let m = F::from(2u64).pow([k as u64]);
            let mut scaled: Vec<F> = s.evals.iter().map(|x| *x * inv).collect();
            for i in 0..seq {
                for j in (i + 1)..seq {
                    scaled[i * seq + j] -= m;
                }
            }
            let rows: Vec<Vec<Vec<u64>>> =
                (0..seq).map(|i| wide_exp::score_digits(&scaled[i * seq..(i + 1) * seq], &cfg.exp_cfg).1).collect();
            let p8 = p8_from_digit_rows(rows.iter(), &tables, 2, 2);
            (0..seq).all(|i| ((i + 1)..seq).all(|j| p8.evals[i * seq + j] == F::from(0u64)))
        }

        let threshold = (1u32..=CAUSAL_MASK_MAGNITUDE_LOG2).find(|&k| zeroes_at(k)).expect("some k must zero");
        println!(
            "[MASK] zeroing threshold k = {threshold}; in use = {CAUSAL_MASK_MAGNITUDE_LOG2} ⇒ {} bits of margin",
            CAUSAL_MASK_MAGNITUDE_LOG2 - threshold
        );
        assert!(threshold > 1 && !zeroes_at(threshold - 1), "the sweep must bracket the threshold, or it is theatre");
        assert!(
            CAUSAL_MASK_MAGNITUDE_LOG2 >= threshold + 8,
            "CAUSAL_MASK_MAGNITUDE_LOG2 = {CAUSAL_MASK_MAGNITUDE_LOG2} leaves only {} bits over the measured \
             zeroing threshold {threshold}; scores grow with seq and head_dim, so keep >= 8",
            CAUSAL_MASK_MAGNITUDE_LOG2 - threshold
        );
        // …and not so large that the mask blows the digit budget: the masked
        // delta must fit in `num_digits * digit_bits` at the scaled-score scale.
        let wide_cfg = AttentionConfig::with_causal(11, 6, true);
        let budget = wide_cfg.exp_cfg.num_digits as u32 * wide_cfg.exp_cfg.digit_bits as u32;
        let need = CAUSAL_MASK_MAGNITUDE_LOG2 + wide_cfg.exp_cfg.frac_bits;
        assert!(need < budget, "mask delta needs {need} bits at seq 2048 / d_head 64, digit budget is {budget}");
    }

    /// One definition, three paths. `AttentionConfig` (the resident chain's
    /// source, via `resident::attn::sound::wide_exp_tables_spec`) sat at 30 while
    /// the CPU host twins sat at 20 *for this exact reason*, and the real
    /// checkpoint walked into the cap the twins' comment describes.
    #[test]
    fn attn_exp_out_frac_bits_is_one_constant_on_every_path() {
        assert_eq!(crate::stark::attn::base::ATTN_EXP_OUT_FRAC_BITS, ATTN_EXP_OUT_FRAC_BITS);
        assert_eq!(crate::stark::layer_ext::ATTN_EXP_OUT_FRAC_BITS, ATTN_EXP_OUT_FRAC_BITS);
        for (ns, nd) in [(2usize, 6usize), (5, 6), (5, 7 - 1), (11, 6)] {
            let cfg = AttentionConfig::with_causal(ns, nd, true);
            assert_eq!(
                cfg.exp_cfg.out_frac_bits, ATTN_EXP_OUT_FRAC_BITS,
                "AttentionConfig is what the RESIDENT verifier recomputes; it must not \
                 drift back to wide_exp's default 30"
            );
            let inc = AttentionConfig::incremental(0, ns, nd, 1);
            assert_eq!(inc.exp_cfg.out_frac_bits, ATTN_EXP_OUT_FRAC_BITS, "decode path too");
        }
    }

    /// THE BUDGET, in the arithmetic that sizes the constant.
    ///
    /// Box measurement (`full_zkp_training@12c5badc:bench_logs/m0v3_box/10_gate_real_small.log`, real
    /// Llama-3.2-1B, `real_checkpoint_preflight.sh small`, seq 4, the OLD
    /// `out_frac_bits = 30`): the uniqueness cap failed by ~1 bit, i.e.
    /// `|q|·D_row ≈ 2^64` against a `p/2 ≈ 2^63` budget. `|q| = |attn|·2^attn_frac`
    /// does not depend on this constant and `D ≲ seq·2^out_frac_bits` does, so the
    /// deficit moves one-for-one with both `log2(seq)` and this constant.
    ///
    /// This gate replays that arithmetic at the shapes that matter and demands
    /// real margin — so a future scale change that eats it fails in CI, in
    /// milliseconds, instead of on a box after a 14-second checkpoint load.
    #[test]
    fn attn_exp_out_frac_bits_clears_the_requant_uniqueness_cap() {
        use crate::stark::requant_ext::{MAX_OUT_FRAC, Q_INT_BITS};
        // `|q|·D` at the OLD constant and seq 4, as measured. Everything below is
        // this one number rescaled by (seq) and (2^-Δout_frac_bits).
        const MEASURED_QD_BITS_AT_SEQ4_F30: f64 = 64.0;
        // p/2, the honest-prover budget for |q|·D (the +D/2 term is negligible).
        // p = 2^64 − 2^32 + 1, the Goldilocks modulus the requant's cap is stated in.
        let budget = ((18_446_744_069_414_584_321f64) / 2.0).log2();
        let shed = 30.0 - ATTN_EXP_OUT_FRAC_BITS as f64;
        for (name, seq) in [("preflight small", 4u32), ("headline L=16", 32), ("long ctx", 2048)] {
            let need = MEASURED_QD_BITS_AT_SEQ4_F30 + (seq as f64 / 4.0).log2() - shed;
            let margin = budget - need;
            println!(
                "[CAP] {name}: seq {seq}, out_frac_bits {ATTN_EXP_OUT_FRAC_BITS} \
                 ⇒ |q|·D ~2^{need:.0} vs budget 2^{budget:.0} ⇒ {margin:.0} bits margin"
            );
            if seq <= 32 {
                assert!(
                    margin >= 4.0,
                    "{name}: only {margin:.1} bits under the requant uniqueness cap \
                     (need ≥ 4). Lower `ATTN_EXP_OUT_FRAC_BITS`."
                );
            }
        }
        // At the OLD 30 the headline shape is genuinely over — the gate is not
        // vacuous, it is measuring a wall that existed.
        let old_need = MEASURED_QD_BITS_AT_SEQ4_F30 + (32.0f64 / 4.0).log2();
        assert!(old_need > budget, "out_frac_bits = 30 must be OVER at seq 32, or this gate is theatre");
        // And the exp scale must stay inside the requant's own out_frac ceiling.
        assert!(ATTN_EXP_OUT_FRAC_BITS < MAX_OUT_FRAC + Q_INT_BITS);
    }

    /// THE COST, measured: what lowering the exp scale from 30 to
    /// `ATTN_EXP_OUT_FRAC_BITS` does to the attention output itself.
    ///
    /// The proven forward's VALUES change — coarser softmax probabilities — which
    /// is acceptable under run-what-you-prove only if the pipeline stays
    /// deterministic and the effect is measured rather than assumed. It is
    /// measured here against the yardstick that matters: **one fp8 ulp of the
    /// output**, since `V` and `Wo` are fp8 operands and the attention output is
    /// consumed on that grid. Anything below that is invisible to the forward
    /// being attested.
    #[test]
    fn attn_exp_out_frac_reduction_costs_far_less_than_one_fp8_ulp() {
        type G = crate::goldilocks::Goldilocks;
        let mut rng = test_rng();
        let (n_s_vars, n_dim_vars) = (5usize, 6usize); // seq 32, d_head 64
        let (s, dh) = (1usize << n_s_vars, 1usize << n_dim_vars);
        let cfg_new = AttentionConfig::with_causal(n_s_vars, n_dim_vars, true);
        let frac = cfg_new.exp_cfg.frac_bits;

        // Scaled scores on their own dyadic grid, spread over a realistic ±12
        // nats (enough that the exp table's dynamic range is actually exercised),
        // plus the causal mask, exactly as the forward builds them.
        // A field element carries the REAL value; `frac` says what integer it
        // decodes to. (Encoding the integer directly would inflate every delta by
        // 2^frac and make the softmax vacuously one-hot — the exact degeneracy
        // `assert_softmax_degeneracy_is_data_explained` exists to catch.)
        let unit = crate::wide::pow2::<G>(-(frac as i32));
        let mask_off = -(1i128 << CAUSAL_MASK_MAGNITUDE_LOG2) << frac;
        let scaled: Vec<G> = (0..s * s)
            .map(|i| {
                let (r, c) = (i / s, i % s);
                let x = ((i64::from(u16::rand(&mut rng)) as f64) / 65535.0 - 0.5) * 24.0;
                let mut z = (x * 2f64.powi(frac as i32)).round() as i128;
                if c > r {
                    z += mask_off;
                }
                unit * if z >= 0 { G::from(z as u64) } else { -G::from((-z) as u64) }
            })
            .collect();
        // fp8 values (the V·Wo operand grid the output actually lands on).
        let v_reals: Vec<f64> =
            (0..s * dh).map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 4.0).dequantize()).collect();

        // softmax·V at a given exp scale, in exact rational arithmetic.
        let out_at = |bits: u32| -> Vec<f64> {
            let cfg = wide_exp::WideExpConfig { out_frac_bits: bits, ..cfg_new.exp_cfg };
            let tables = WideExpTables::<G>::new(cfg);
            let mut out = vec![0f64; s * dh];
            for r in 0..s {
                let (_m, digits) = wide_exp::score_digits(&scaled[r * s..(r + 1) * s], &cfg);
                let exps: Vec<u64> = digits.iter().map(|d| tables.exp_fixed_from_digits(d)).collect();
                let denom: f64 = exps.iter().map(|&e| e as f64).sum();
                assert!(denom > 0.0, "a row denominator must never be zero at bits {bits}");
                for c in 0..dh {
                    out[r * dh + c] =
                        (0..s).map(|j| exps[j] as f64 * v_reals[j * dh + c]).sum::<f64>() / denom;
                }
            }
            out
        };
        let old = out_at(30);
        let new = out_at(ATTN_EXP_OUT_FRAC_BITS);
        // The softmax must not be vacuously one-hot, or the delta below is zero
        // for the wrong reason. (It was, on the first draft of this fixture.)
        {
            let cfg = wide_exp::WideExpConfig { out_frac_bits: ATTN_EXP_OUT_FRAC_BITS, ..cfg_new.exp_cfg };
            let tables = WideExpTables::<G>::new(cfg);
            let (_m, digits) = wide_exp::score_digits(&scaled[(s - 1) * s..s * s], &cfg);
            let live = digits.iter().filter(|d| tables.exp_fixed_from_digits(d) != 0).count();
            assert!(live >= s / 4, "last row has only {live}/{s} live exp entries — fixture is degenerate");
        }
        let (mut max_abs, mut max_delta, mut worst) = (0f64, 0f64, 0usize);
        for i in 0..s * dh {
            max_abs = max_abs.max(old[i].abs());
            if (new[i] - old[i]).abs() > max_delta {
                max_delta = (new[i] - old[i]).abs();
                worst = i;
            }
        }
        // One fp8 ulp AT THE OUTPUT SCALE: e4m3 carries 3 explicit mantissa bits,
        // so the grid step near a value of magnitude `max_abs` is `max_abs/2^4`.
        let fp8_ulp = max_abs / 16.0;
        println!(
            "[DELTA] out_frac_bits 30 -> {ATTN_EXP_OUT_FRAC_BITS}: max|Δattn| = {max_delta:.3e} \
             (cell {worst}, |attn|max {max_abs:.4}) = {:.3e} of one fp8 ulp ({fp8_ulp:.3e})",
            max_delta / fp8_ulp
        );
        assert!(
            max_delta < fp8_ulp / 1000.0,
            "the exp-scale reduction moved the attention output by {max_delta:.3e}, which is \
             {:.4} of one fp8 ulp ({fp8_ulp:.3e}) — too coarse to call invisible to the \
             fp8 forward being attested",
            max_delta / fp8_ulp
        );
        // …and it is DETERMINISTIC: the same scale twice is bit-identical.
        assert_eq!(out_at(ATTN_EXP_OUT_FRAC_BITS), new, "the requant pipeline must be deterministic");
    }
}
