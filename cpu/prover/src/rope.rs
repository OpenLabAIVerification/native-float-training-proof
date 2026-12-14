//! RoPE (rotary position embedding) argument.
//!
//! RoPE rotates each adjacent column pair (2i, 2i+1) of X (seq x dim,
//! FP8) by a position-dependent public angle:
//!   y[p, 2i]   = x[p, 2i]   * cos(a_pi) - x[p, 2i+1] * sin(a_pi)
//!   y[p, 2i+1] = x[p, 2i+1] * cos(a_pi) + x[p, 2i]   * sin(a_pi)
//! with a_pi = (q_base + p) * theta^(-2i/d).
//!
//! Written as matrices this is Y = C (x) X + S (x) X~, where
//!   - C, S are PUBLIC matrices (FP8-quantized cos / +-sin, the sign
//!     pattern folded into S), and
//!   - X~ is X with each adjacent column pair SWAPPED.
//! Each term is a triple-product sumcheck (eq * public * committed) at a
//! random tau, exactly like the Hadamard argument; the verifier
//! evaluates C and S itself. The swap needs no committed X~: since the
//! swap toggles the lowest column variable, X~(b0, rest) =
//! (1-b0) * X(1, rest) + b0 * X(0, rest), so X~'s final evaluation binds
//! via TWO openings of the already-committed X.
//!
//! All values are FP8 field embeddings; products are exact dyadics at
//! FP8_PRODUCT_FRAC_BITS, so Y sits at the same wide scale as attention
//! scores (requantize to FP8 downstream, as with every other product).

use crate::matmul::Matrix;
use crate::pcs::{self, EvalProof, MatrixCommitment, PcsError, PcsParams};
use crate::sumcheck::{self, Sumcheck3Proof, SumcheckError};
use crate::transcript::Transcript;
use ark_ec::CurveGroup;
use ark_ff::{One, PrimeField};
use ark_poly::{DenseMultilinearExtension, Polynomial};

// **MOVED to `zkml_reduction::rope`** — `RopeTableFormat`, `Llama3RopeScaling`
// and `RopeConfig` with its whole inherent impl (TCB_SPLIT_MAP.md §9.7: the
// step-8 critical path names `rope::RopeConfig`, measured ZERO out-edges).
//
// It is a PUBLIC BLOCK CONSTANT the auditor RECOMPUTES the RoPE tables from
// (`resident::model::sound::validate_exponent_rows`), so it is a statement type.
// Every method is `S` — `tables`, `table_frac_bits`, `inv_freq` and the two
// constructors are the shared spec — so there was no impl-block tax: the type
// moved whole and nothing had to be split off behind a trait.
//
// Re-exported here so `crate::rope::RopeConfig` keeps resolving at its 37 call
// sites.
pub use zkml_reduction::rope::{Llama3RopeScaling, RopeConfig, RopeTableFormat};

/// X with each adjacent column pair swapped (public permutation).
pub fn swap_pairs<F: PrimeField>(x: &Matrix<F>) -> Matrix<F> {
    let cols = 1usize << x.n_col_vars;
    let mut evals = Vec::with_capacity(x.evals.len());
    for row in x.evals.chunks(cols) {
        for pair in row.chunks(2) {
            evals.push(pair[1]);
            evals.push(pair[0]);
        }
    }
    Matrix::new(evals, x.n_row_vars, x.n_col_vars)
}

/// Witness: Y = C (x) X + S (x) X~ (exact, in-field). Output is a wide
/// dyadic at FP8_PRODUCT_FRAC_BITS.
pub fn rope_apply<F: PrimeField>(cfg: &RopeConfig, x: &Matrix<F>) -> Matrix<F> {
    let (c, s) = cfg.tables::<F>();
    rope_apply_tables(&c, &s, x)
}

/// [`rope_apply`] from tables handed in rather than derived from a config.
///
/// This is `rope_apply`'s body; `rope_apply` is `tables()` followed by this. It
/// exists because the ROTATION IS THE TABLES: nothing downstream of here can
/// tell a (C, S) pair that came from a `RopeConfig` from one that did not, which
/// is exactly why the verifier must derive them rather than be handed them (red
/// team round 10). The forward seams that a red-team test drives with a forged
/// pair route through here.
pub fn rope_apply_tables<F: PrimeField>(c: &Matrix<F>, s: &Matrix<F>, x: &Matrix<F>) -> Matrix<F> {
    let xt = swap_pairs(x);
    let evals: Vec<F> = c
        .evals
        .iter()
        .zip(x.evals.iter())
        .zip(s.evals.iter().zip(xt.evals.iter()))
        .map(|((ci, xi), (si, xti))| *ci * xi + *si * xti)
        .collect();
    Matrix::new(evals, x.n_row_vars, x.n_col_vars)
}

/// The scale Y sits at (both FP8 factors contribute their frac bits).
pub use zkml_reduction::rope::ROPE_OUT_FRAC_BITS;

#[derive(Clone, Debug)]
pub struct RopeProof<F: PrimeField> {
    /// (C (x) X)(tau) and (S (x) X~)(tau); Y(tau) must equal their sum.
    pub s1: F,
    pub s2: F,
    pub sumcheck_c: Sumcheck3Proof<F>,
    pub sumcheck_s: Sumcheck3Proof<F>,
    pub y_eval_proof: EvalProof<F>,
    pub x_final: F,
    pub x_eval_proof: EvalProof<F>,
    /// X~ at r2 binds through X at (0, rest) and (1, rest).
    pub x_at_0: F,
    pub x_at_0_proof: EvalProof<F>,
    pub x_at_1: F,
    pub x_at_1_proof: EvalProof<F>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum RopeError {
    SumcheckC(SumcheckError),
    SumcheckS(SumcheckError),
    FinalEvalC,
    FinalEvalS,
    YPcs(PcsError),
    XPcs(PcsError),
}

pub fn prove<F: PrimeField, G: CurveGroup<ScalarField = F>>(
    cfg: &RopeConfig,
    x: &Matrix<F>,
    y: &Matrix<F>,
    x_commitment: &MatrixCommitment<G>,
    y_commitment: &MatrixCommitment<G>,
    transcript: &mut Transcript,
) -> RopeProof<F> {
    let num_vars = x.n_row_vars + x.n_col_vars;
    let (c, s) = cfg.tables::<F>();
    let xt = swap_pairs(x);

    pcs::absorb_commitment(transcript, x_commitment);
    pcs::absorb_commitment(transcript, y_commitment);
    let tau: Vec<F> = (0..num_vars).map(|_| transcript.challenge_field_element()).collect();
    let eq_mle = DenseMultilinearExtension::from_evaluations_vec(num_vars, pcs::eq_evals(&tau));

    let (s1, sumcheck_c, r1, _eq1, _c1, x_final) = sumcheck::prove3(&eq_mle, &c.mle(), &x.mle(), transcript);
    let (s2, sumcheck_s, r2, _eq2, _s2f, _xt_final) = sumcheck::prove3(&eq_mle, &s.mle(), &xt.mle(), transcript);
    // NOTE: s1/s2 need no separate transcript absorption -- they are the
    // [0]+[1] sums of each sumcheck's first (absorbed) round polynomial.

    let (y_eval, y_eval_proof) = pcs::open(&y.evals, y.n_row_vars, y.n_col_vars, &tau);
    debug_assert_eq!(y_eval, s1 + s2, "Y must actually be RoPE(X) for an honest prover");

    let (x_check, x_eval_proof) = pcs::open(&x.evals, x.n_row_vars, x.n_col_vars, &r1);
    debug_assert_eq!(x_check, x_final);

    // X~(r2) = (1 - r2[0]) * X(1, rest) + r2[0] * X(0, rest).
    let rest = &r2[1..];
    let point_0: Vec<F> = std::iter::once(F::zero()).chain(rest.iter().cloned()).collect();
    let point_1: Vec<F> = std::iter::once(F::one()).chain(rest.iter().cloned()).collect();
    let (x_at_0, x_at_0_proof) = pcs::open(&x.evals, x.n_row_vars, x.n_col_vars, &point_0);
    let (x_at_1, x_at_1_proof) = pcs::open(&x.evals, x.n_row_vars, x.n_col_vars, &point_1);
    debug_assert_eq!((F::one() - r2[0]) * x_at_1 + r2[0] * x_at_0, _xt_final);

    RopeProof {
        s1,
        s2,
        sumcheck_c,
        sumcheck_s,
        y_eval_proof,
        x_final,
        x_eval_proof,
        x_at_0,
        x_at_0_proof,
        x_at_1,
        x_at_1_proof,
    }
}

/// X and Y share a shape, hence one generator set. The verifier rebuilds
/// the public C/S tables and evaluates their MLEs itself.
pub fn verify<G: CurveGroup>(
    cfg: &RopeConfig,
    x_commitment: &MatrixCommitment<G>,
    y_commitment: &MatrixCommitment<G>,
    params: &PcsParams<G>,
    transcript: &mut Transcript,
    proof: &RopeProof<G::ScalarField>,
) -> Result<(), RopeError> {
    type F<G> = <G as ark_ec::PrimeGroup>::ScalarField;
    let num_vars = x_commitment.n_row + x_commitment.n_col;
    let (c, s) = cfg.tables::<F<G>>();

    pcs::absorb_commitment(transcript, x_commitment);
    pcs::absorb_commitment(transcript, y_commitment);
    let tau: Vec<F<G>> = (0..num_vars).map(|_| transcript.challenge_field_element()).collect();

    let (r1, expected_c) =
        sumcheck::verify3(proof.s1, num_vars, &proof.sumcheck_c, transcript).map_err(RopeError::SumcheckC)?;
    let (r2, expected_s) =
        sumcheck::verify3(proof.s2, num_vars, &proof.sumcheck_s, transcript).map_err(RopeError::SumcheckS)?;

    if expected_c != eq_at(&tau, &r1) * c.mle().evaluate(&r1) * proof.x_final {
        return Err(RopeError::FinalEvalC);
    }
    let xt_at_r2 = (F::<G>::one() - r2[0]) * proof.x_at_1 + r2[0] * proof.x_at_0;
    if expected_s != eq_at(&tau, &r2) * s.mle().evaluate(&r2) * xt_at_r2 {
        return Err(RopeError::FinalEvalS);
    }

    pcs::verify(params, y_commitment, &tau, proof.s1 + proof.s2, &proof.y_eval_proof).map_err(RopeError::YPcs)?;
    pcs::verify(params, x_commitment, &r1, proof.x_final, &proof.x_eval_proof).map_err(RopeError::XPcs)?;

    let rest = &r2[1..];
    let point_0: Vec<F<G>> = std::iter::once(F::<G>::zero()).chain(rest.iter().cloned()).collect();
    let point_1: Vec<F<G>> = std::iter::once(F::<G>::one()).chain(rest.iter().cloned()).collect();
    pcs::verify(params, x_commitment, &point_0, proof.x_at_0, &proof.x_at_0_proof).map_err(RopeError::XPcs)?;
    pcs::verify(params, x_commitment, &point_1, proof.x_at_1, &proof.x_at_1_proof).map_err(RopeError::XPcs)?;

    Ok(())
}

// eq(tau, r) — ONE body for the whole repo now:
// `zkml_reduction::goldilocks::eq_eval`. See its doc for why the nine copies
// merge bit-identically even though this one DOES contract an axis.
use crate::goldilocks::eq_eval as eq_at;

use ark_ff::Zero;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fp8::Fp8;
    use crate::pcs::setup;
    use crate::wide;
    use ark_bn254::{Fr, G1Projective};
    use ark_ff::UniformRand;
    use ark_std::rand::Rng;
    use ark_std::test_rng;

    fn fp8_matrix(n_row_vars: usize, n_col_vars: usize, rng: &mut impl Rng) -> (Matrix<Fr>, Vec<f64>) {
        let len = 1usize << (n_row_vars + n_col_vars);
        let mut evals = Vec::with_capacity(len);
        let mut reals = Vec::with_capacity(len);
        for _ in 0..len {
            let q = Fp8::quantize((f64::rand(rng) - 0.5) * 4.0);
            evals.push(q.to_field::<Fr>());
            reals.push(q.dequantize());
        }
        (Matrix::new(evals, n_row_vars, n_col_vars), reals)
    }

    #[test]
    fn rope_witness_matches_f64_reference_with_quantized_tables() {
        // Exact equality against an f64 reference that uses the SAME
        // FP8-quantized cos/sin: every product/sum is a dyadic well
        // within f64's exact range.
        let cfg = RopeConfig::llama(2, 2, 3);
        let mut rng = test_rng();
        let (x, x_reals) = fp8_matrix(2, 2, &mut rng);
        let y = rope_apply(&cfg, &x);

        let (rows, dim) = (4usize, 4usize);
        for p in 0..rows {
            let pos = (cfg.q_base + p) as f64;
            for i in 0..dim / 2 {
                let angle = pos * cfg.inv_freq(i, dim);
                let (cos_q, sin_q) = (Fp8::quantize(angle.cos()).dequantize(), Fp8::quantize(angle.sin()).dequantize());
                let neg_sin_q = Fp8::quantize(-angle.sin()).dequantize();
                let (x0, x1) = (x_reals[p * dim + 2 * i], x_reals[p * dim + 2 * i + 1]);
                let expect_even = x0 * cos_q + x1 * neg_sin_q;
                let expect_odd = x1 * cos_q + x0 * sin_q;
                for (col, expect) in [(2 * i, expect_even), (2 * i + 1, expect_odd)] {
                    let got = y.get(p, col);
                    let (sign, mag) = wide::decompose_exact_dyadic(got, ROPE_OUT_FRAC_BITS, 64)
                        .expect("RoPE output must be an exact dyadic");
                    let got_f = (mag as f64) * 2f64.powi(-(ROPE_OUT_FRAC_BITS as i32)) * if sign { -1.0 } else { 1.0 };
                    assert_eq!(got_f, expect, "row {p} col {col}");
                }
            }
        }
    }

    // ── GPU-residency gate: the kernel-shaped RoPE apply ───────────────────
    //
    // The device kernel (`cuda/rope_apply.cu`, FFI `rope_apply_gpu`) runs one
    // thread per element k = row*cols + j over base-Goldilocks canonical u64
    // operands, computing y[k] = C[k]·X[k] + S[k]·X[row*cols + (j^1)] with
    // gl_mul/gl_add. The ONLY non-obvious structural claim vs the CPU witness
    // `rope_apply` (which materializes X̃ = swap_pairs(X)) is that the adjacent-
    // pair swap is a toggle of the lowest COLUMN bit, i.e. index j ↦ j^1 within a
    // row. C and S are PUBLIC (trig baked into the build-once tables — the only
    // float is at table build, host-side); the applied op is pure field
    // multiply-add, so it ports bit-exact. This model IS that per-thread
    // computation; the gate pins it to `rope_apply` byte-for-byte over Goldilocks.
    // (The device gl_mul/gl_add themselves are gated bit-exact vs arkworks in the
    // goldilocks_ntt suite; here we pin the op STRUCTURE + swap indexing.)
    fn rope_apply_kernel_model(
        c: &[crate::goldilocks::Goldilocks],
        s: &[crate::goldilocks::Goldilocks],
        x: &[crate::goldilocks::Goldilocks],
        rows: usize,
        cols: usize,
    ) -> Vec<crate::goldilocks::Goldilocks> {
        let mut y = vec![crate::goldilocks::Goldilocks::zero(); rows * cols];
        for row in 0..rows {
            for j in 0..cols {
                let k = row * cols + j;
                let swapped = row * cols + (j ^ 1); // adjacent-pair swap = toggle lowest col bit
                y[k] = c[k] * x[k] + s[k] * x[swapped];
            }
        }
        y
    }

    #[test]
    fn rope_apply_kernel_model_matches_cpu_bit_for_bit() {
        use crate::goldilocks::Goldilocks;
        // Cover both table formats and a nonzero q_base (decode step).
        for cfg in [
            RopeConfig::llama(3, 2, 0),
            RopeConfig::llama(2, 3, 7),
            RopeConfig::llama_bf16(3, 3, 5),
        ] {
            let rows = 1usize << cfg.n_seq_vars;
            let cols = 1usize << cfg.n_dim_vars;
            let mut rng = test_rng();

            // FP8-embedded X in Goldilocks (matches the resident witness operands).
            let len = rows * cols;
            let x_evals: Vec<Goldilocks> =
                (0..len).map(|_| Fp8::quantize((f64::rand(&mut rng) - 0.5) * 4.0).to_field::<Goldilocks>()).collect();
            let x = Matrix::new(x_evals.clone(), cfg.n_seq_vars, cfg.n_dim_vars);

            // CPU oracle witness.
            let y_oracle = rope_apply(&cfg, &x);

            // Kernel-shaped: same public C/S, XOR-swap indexing, field multiply-add.
            let (c, s) = cfg.tables::<Goldilocks>();
            let y_model = rope_apply_kernel_model(&c.evals, &s.evals, &x_evals, rows, cols);

            assert_eq!(y_model, y_oracle.evals, "kernel-shaped RoPE apply must equal rope_apply byte-for-byte");
        }
    }

    #[test]
    fn honest_rope_proof_verifies() {
        let cfg = RopeConfig::llama(2, 2, 0);
        let mut rng = test_rng();
        let (x, _) = fp8_matrix(2, 2, &mut rng);
        let y = rope_apply(&cfg, &x);
        let params = setup::<G1Projective, _>(2, &mut rng);
        let x_commitment = pcs::commit(&params, &x.evals, 2, 2);
        let y_commitment = pcs::commit(&params, &y.evals, 2, 2);

        let mut pt = Transcript::new(b"rope-test");
        let proof = prove(&cfg, &x, &y, &x_commitment, &y_commitment, &mut pt);
        let mut vt = Transcript::new(b"rope-test");
        assert!(verify(&cfg, &x_commitment, &y_commitment, &params, &mut vt, &proof).is_ok());
    }

    #[test]
    fn tampered_y_is_rejected() {
        let cfg = RopeConfig::llama(2, 2, 0);
        let mut rng = test_rng();
        // The adversarial object is the claimed Y COMMITMENT (one entry
        // off); the proof itself comes from the honest witness -- feeding
        // a tampered y to prove() would just trip its debug_assert
        // witness sanity checks in debug builds.
        let (x, _) = fp8_matrix(2, 2, &mut rng);
        let y = rope_apply(&cfg, &x);
        let mut wrong_y = y.evals.clone();
        wrong_y[3] += Fr::from(1u64);
        let params = setup::<G1Projective, _>(2, &mut rng);
        let x_commitment = pcs::commit(&params, &x.evals, 2, 2);
        let y_commitment = pcs::commit(&params, &wrong_y, 2, 2);

        let mut pt = Transcript::new(b"rope-test");
        let proof = prove(&cfg, &x, &y, &x_commitment, &y_commitment, &mut pt);
        let mut vt = Transcript::new(b"rope-test");
        assert!(verify(&cfg, &x_commitment, &y_commitment, &params, &mut vt, &proof).is_err());
    }

    #[test]
    fn forged_swap_evaluations_are_rejected() {
        // The swap-binding is the novel part: forging x_at_0/x_at_1 (the
        // two openings that reconstruct X~(r2)) must fail.
        let cfg = RopeConfig::llama(2, 2, 0);
        let mut rng = test_rng();
        let (x, _) = fp8_matrix(2, 2, &mut rng);
        let y = rope_apply(&cfg, &x);
        let params = setup::<G1Projective, _>(2, &mut rng);
        let x_commitment = pcs::commit(&params, &x.evals, 2, 2);
        let y_commitment = pcs::commit(&params, &y.evals, 2, 2);

        let mut pt = Transcript::new(b"rope-test");
        let mut proof = prove(&cfg, &x, &y, &x_commitment, &y_commitment, &mut pt);
        proof.x_at_0 += Fr::from(1u64);
        let mut vt = Transcript::new(b"rope-test");
        assert!(verify(&cfg, &x_commitment, &y_commitment, &params, &mut vt, &proof).is_err());
    }

    #[test]
    fn bf16_table_rope_proves_verifies_and_beats_fp8_precision() {
        // Mixed-precision stream: BF16 cos/sin tables. Proof machinery is
        // identical; the verifier must use the same table format (an FP8
        // verifier config must reject a BF16 proof).
        let cfg = RopeConfig::llama_bf16(2, 2, 3);
        let mut rng = test_rng();
        let (x, x_reals) = fp8_matrix(2, 2, &mut rng);
        let y = rope_apply(&cfg, &x);
        let params = setup::<G1Projective, _>(2, &mut rng);
        let x_commitment = pcs::commit(&params, &x.evals, 2, 2);
        let y_commitment = pcs::commit(&params, &y.evals, 2, 2);

        let mut pt = Transcript::new(b"rope-test");
        let proof = prove(&cfg, &x, &y, &x_commitment, &y_commitment, &mut pt);
        let mut vt = Transcript::new(b"rope-test");
        assert!(verify(&cfg, &x_commitment, &y_commitment, &params, &mut vt, &proof).is_ok());

        // Format binding: FP8-table verifier rejects the BF16-table proof.
        let fp8_cfg = RopeConfig::llama(2, 2, 3);
        let mut vt2 = Transcript::new(b"rope-test");
        assert!(verify(&fp8_cfg, &x_commitment, &y_commitment, &params, &mut vt2, &proof).is_err());

        // Precision: BF16 rotations track true cos/sin much tighter than
        // FP8 (8-bit vs 3-bit mantissa). Check the output stays within
        // BF16-grade relative error of the UNQUANTIZED rotation.
        let frac = cfg.table_frac_bits() + 9; // table frac + FP8 input frac
        let (rows, dim) = (4usize, 4usize);
        for p in 0..rows {
            let pos = (cfg.q_base + p) as f64;
            for i in 0..dim / 2 {
                let angle = pos * cfg.inv_freq(i, dim);
                let (x0, x1) = (x_reals[p * dim + 2 * i], x_reals[p * dim + 2 * i + 1]);
                let expect_even = x0 * angle.cos() - x1 * angle.sin();
                let expect_odd = x1 * angle.cos() + x0 * angle.sin();
                for (col, expect) in [(2 * i, expect_even), (2 * i + 1, expect_odd)] {
                    let got = y.get(p, col);
                    let (sign, mag) =
                        wide::decompose_exact_dyadic(got, frac, 128).expect("exact dyadic at table+input frac");
                    let got_f = (mag as f64) * 2f64.powi(-(frac as i32)) * if sign { -1.0 } else { 1.0 };
                    assert!(
                        (got_f - expect).abs() <= 0.01 * (1.0 + expect.abs()),
                        "row {p} col {col}: {got_f} vs {expect}"
                    );
                }
            }
        }
    }

    #[test]
    fn wrong_q_base_is_rejected() {
        // A decode-step proof must be bound to its position: verifying
        // against a different q_base (different public tables) fails.
        let cfg = RopeConfig::llama(2, 2, 5);
        let mut rng = test_rng();
        let (x, _) = fp8_matrix(2, 2, &mut rng);
        let y = rope_apply(&cfg, &x);
        let params = setup::<G1Projective, _>(2, &mut rng);
        let x_commitment = pcs::commit(&params, &x.evals, 2, 2);
        let y_commitment = pcs::commit(&params, &y.evals, 2, 2);

        let mut pt = Transcript::new(b"rope-test");
        let proof = prove(&cfg, &x, &y, &x_commitment, &y_commitment, &mut pt);
        let wrong = RopeConfig::llama(2, 2, 6);
        let mut vt = Transcript::new(b"rope-test");
        assert!(verify(&wrong, &x_commitment, &y_commitment, &params, &mut vt, &proof).is_err());
    }
}
