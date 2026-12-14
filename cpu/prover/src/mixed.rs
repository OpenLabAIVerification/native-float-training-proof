//! **THE MIXED-PRECISION PROJECTION: config, operand and witness.**
//!
//!   out = to_Tout( (A_bf16 -> fp8) @ (W fp8) * 2^-(s_a+s_w) + bias )
//!
//! -- the shape behind every linear layer (Q/K/V/output/gate/up/down and the
//! LM head), mirroring the mixed-mode `gemm` in
//! `full_zkp_training@5a96b5bc:cpu/python/fp8_sim.py`: the two
//! matmul OPERANDS in FP8 (industry-standard mixed precision), everything else
//! in BF16. Weights arrive already FP8 (pre-scaled by 2^s_w at load).
//!
//! Until 2026-08-06 this module also held the BN254/Hyrax ARGUMENT for that
//! shape (`prove_operand` / `verify_operand` / `prove_projection` /
//! `verify_projection`, the `ProjectionProof` / `ProjectionBody` /
//! `OperandCastProof` / `ProjectionError` types, and 3 tests -- ~410 LOC). It
//! was deleted with the rest of the base-generic family. The argument lives in
//! `stark::mlp::ext` / `stark::attn::faithful_ext` / `stark::mlp::faithful_ext`
//! (Goldilocks) and `resident::mlp::ops` / `resident::attn::ops` (resident), all of
//! which already consumed the pieces below rather than the proof types.
//!
//! WHAT REMAINS is exactly what live code imports -- 30-odd call sites across
//! 14 modules and 5 benches:
//!
//!   * [`RESCALE_TARGET`] -- the fp8 operand target (E4M3 max is 480; 256 keeps
//!     the precise mid-range). Read by every rescale call site in the tree.
//!   * [`CastOperand`] -- the SHARED operand-cast witness. Sharing is the point:
//!     all q/k/v heads of a block read the same normed stream and gate/up read
//!     the same MLP input, so casting once instead of once per projection
//!     removes the dominant redundancy in a multi-head block.
//!   * [`ProjectionConfig`], [`ProjectionWitness`], [`projection_witness`] --
//!     the witness half, field-generic and CURVE-FREE.
//!   * [`bias_frac_bits`] -- a BF16 bias can be finer than the fp8 product, so
//!     the wide frac has to widen to fit it.

use crate::attention::FP8_PRODUCT_FRAC_BITS;
use crate::bf16::Bf16;
use crate::cast;
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;
use crate::matmul::{self, Matrix};
use ark_ff::PrimeField;

/// FP8-rescale target: put each operand's max magnitude near this before
/// quantizing, to use FP8's precise mid-range (E4M3 max is 480).
pub const RESCALE_TARGET: f64 = 256.0;

/// Prover-side witness of an operand cast (BF16 stream -> FP8): the FP8
/// values plus their field expansion, SHAREABLE across every projection
/// that consumes the same input matrix (all q/k/v heads of a block read
/// the same normed stream; gate/up read the same MLP input). Casting and
/// committing once instead of once per projection removes the dominant
/// redundancy in a multi-head block.
pub struct CastOperand<F: PrimeField> {
    pub s_a: i32,
    pub fp8: Vec<Fp8>,
    pub mat: Matrix<F>,
}

/// Finest frac bits needed to represent a BF16 vector exactly (max -k over
/// nonzero entries).
pub fn bias_frac_bits(bias: &[Bf16]) -> u32 {
    bias.iter()
        .map(|b| {
            let (_, m, k) = b.dyadic();
            if m != 0 && k < 0 { (-k) as u32 } else { 0 }
        })
        .max()
        .unwrap_or(0)
}

/// 2^e in the field for any (possibly negative) integer exponent.
fn pow2<F: PrimeField>(e: i32) -> F {
    crate::wide::pow2(e)
}

/// Config for one projection. Widths are in log2 (variables).
#[derive(Clone, Copy, Debug)]
pub struct ProjectionConfig {
    pub n_row_vars: usize, // sequence positions
    pub n_k_vars: usize,   // contraction (input) dimension
    pub n_out_vars: usize, // output dimension
    pub s_w: i32,          // weight's static pow2 scale (public, from load)
}

impl ProjectionConfig {
    /// Exact-dyadic frac bits of the unscaled wide product+bias, given the
    /// operand scale s_a chosen at prove time.
    fn wide_frac_bits(&self, s_a: i32) -> u32 {
        let f = FP8_PRODUCT_FRAC_BITS as i32 + s_a + self.s_w;
        assert!(f >= 0, "wide frac bits went negative (scales too large): {f}");
        f as u32
    }
}

/// The witness half of one projection: everything committed downstream
/// of the operand cast, computable without the transcript. Lets callers
/// hoist per-head witness compute into a parallel pass and batch the
/// p/out commitments across heads (lever #3).
pub struct ProjectionWitness<F: PrimeField, Tout: Dyadic> {
    pub p: Matrix<F>,
    pub wide_evals: Vec<F>,
    pub out: Vec<Tout>,
    pub frac: u32,
}

pub fn projection_witness<F: PrimeField, Tout: Dyadic + Send + Sync>(
    cfg: &ProjectionConfig,
    operand: &CastOperand<F>,
    w_fp8: &[Fp8],
    bias: Option<&[Bf16]>,
) -> ProjectionWitness<F, Tout> {
    let seq = 1usize << cfg.n_row_vars;
    let outd = 1usize << cfg.n_out_vars;
    let s_a = operand.s_a;
    assert_eq!(operand.mat.evals.len(), seq << cfg.n_k_vars);
    assert_eq!(w_fp8.len(), 1usize << (cfg.n_k_vars + cfg.n_out_vars));

    let p = crate::profile::timed("wit.matmul", || {
        matmul::matmul_fp8_weight_witness(&operand.mat, w_fp8, cfg.n_k_vars, cfg.n_out_vars)
    });

    let inv = pow2::<F>(-(s_a + cfg.s_w));
    let mut wide_evals: Vec<F> = p.evals.iter().map(|v| *v * inv).collect();
    if let Some(bias_vals) = bias {
        for i in 0..seq {
            for j in 0..outd {
                wide_evals[i * outd + j] += bias_vals[j].to_field::<F>();
            }
        }
    }
    // The bias (BF16) can be finer than the product, so widen the frac to fit.
    let frac = match bias {
        Some(bias_vals) => cfg.wide_frac_bits(s_a).max(bias_frac_bits(bias_vals)),
        None => cfg.wide_frac_bits(s_a),
    };
    let out: Vec<Tout> = crate::profile::timed("wit.cast", || cast::cast_values(&wide_evals, frac));
    ProjectionWitness { p, wide_evals, out, frac }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    type F = Goldilocks;

    /// Load-time weight quantization: pick a pow2 scale from the weight's max,
    /// store `FP8(w * 2^s_w)`. What every loader in the tree does.
    fn quantize_weight(w_real: &[f64]) -> (i32, Vec<Fp8>) {
        let max = w_real.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        let s_w = if max == 0.0 { 0 } else { (RESCALE_TARGET / max).log2().floor() as i32 };
        (s_w, w_real.iter().map(|v| Fp8::quantize(*v * 2f64.powi(s_w))).collect())
    }

    /// Build the shared operand cast the way `cast::rescale_values` does.
    fn operand(a_bf16: &[Bf16], n_row_vars: usize, n_k_vars: usize) -> CastOperand<F> {
        let (s_a, fp8): (i32, Vec<Fp8>) = cast::rescale_values(a_bf16, RESCALE_TARGET);
        let mat = Matrix::new(fp8.iter().map(|q| q.to_field::<F>()).collect(), n_row_vars, n_k_vars);
        CastOperand { s_a, fp8, mat }
    }

    /// **PORTED, CURVE-FREE, from the deleted
    /// `honest_projection_verifies_and_tracks_f64_reference`.** The `verifies`
    /// half went with the BN254 argument. The f64 REFERENCE half is a property
    /// of [`projection_witness`], which survives, and without this port the
    /// surviving witness half would have no test in this module at all.
    #[test]
    fn projection_witness_tracks_an_f64_reference() {
        let (nr, nk, no) = (2usize, 3usize, 2usize);
        let (seq, ind, outd) = (1usize << nr, 1usize << nk, 1usize << no);
        let mut rng = test_rng();

        // BF16 activations ~O(1) (RMSNorm-like), small weights ~0.05, bias ~0.1.
        let a_real: Vec<f64> = (0..seq * ind).map(|_| (f64::rand(&mut rng) - 0.5) * 2.0).collect();
        let a_bf16: Vec<Bf16> = a_real.iter().map(|x| Bf16::quantize(*x)).collect();
        let w_real: Vec<f64> = (0..ind * outd).map(|_| (f64::rand(&mut rng) - 0.5) * 0.1).collect();
        let (s_w, w_fp8) = quantize_weight(&w_real);
        let bias_real: Vec<f64> = (0..outd).map(|_| (f64::rand(&mut rng) - 0.5) * 0.2).collect();
        let bias_bf16: Vec<Bf16> = bias_real.iter().map(|x| Bf16::quantize(*x)).collect();

        let cfg = ProjectionConfig { n_row_vars: nr, n_k_vars: nk, n_out_vars: no, s_w };
        let op = operand(&a_bf16, nr, nk);
        let wit: ProjectionWitness<F, Bf16> = projection_witness(&cfg, &op, &w_fp8, Some(&bias_bf16));

        for i in 0..seq {
            for j in 0..outd {
                let mut acc = bias_real[j];
                for k in 0..ind {
                    acc += a_real[i * ind + k] * w_real[k * outd + j];
                }
                let ours = wit.out[i * outd + j].dequantize();
                assert!((ours - acc).abs() < 0.1 * (1.0 + acc.abs()), "out[{i},{j}]: {ours} vs f64 {acc}");
            }
        }
        assert_eq!(wit.out.len(), seq * outd);
        assert_eq!(wit.wide_evals.len(), seq * outd);
    }

    /// **PORTED from `projection_to_fp8_output_verifies`** — the Q/K/V path,
    /// projecting the BF16 stream straight to FP8 at true scale. Same witness,
    /// different `Tout`, and the generic parameter is the whole point.
    #[test]
    fn projection_witness_to_an_fp8_output_tracks_the_same_reference() {
        let (nr, nk, no) = (2usize, 3usize, 2usize);
        let (seq, ind, outd) = (1usize << nr, 1usize << nk, 1usize << no);
        let mut rng = test_rng();
        let a_real: Vec<f64> = (0..seq * ind).map(|_| (f64::rand(&mut rng) - 0.5) * 2.0).collect();
        let a_bf16: Vec<Bf16> = a_real.iter().map(|x| Bf16::quantize(*x)).collect();
        let w_real: Vec<f64> = (0..ind * outd).map(|_| (f64::rand(&mut rng) - 0.5) * 0.1).collect();
        let (s_w, w_fp8) = quantize_weight(&w_real);

        let cfg = ProjectionConfig { n_row_vars: nr, n_k_vars: nk, n_out_vars: no, s_w };
        let op = operand(&a_bf16, nr, nk);
        let wit: ProjectionWitness<F, Fp8> = projection_witness(&cfg, &op, &w_fp8, None);

        let mut worst = 0.0f64;
        for i in 0..seq {
            for j in 0..outd {
                let mut acc = 0.0;
                for k in 0..ind {
                    acc += a_real[i * ind + k] * w_real[k * outd + j];
                }
                let ours = wit.out[i * outd + j].dequantize();
                worst = worst.max((ours - acc).abs() / (1.0 + acc.abs()));
            }
        }
        assert!(worst < 0.15, "fp8 output drifted {worst} from the f64 reference");
    }

    /// The wide frac has to cover BOTH the fp8 product and a finer BF16 bias.
    /// `projection_witness` takes the max of the two; if it took only the
    /// product's, a bias below `2^-(FP8_PRODUCT_FRAC_BITS + s_a + s_w)` would
    /// be silently truncated by the cast.
    /// Reachability note, found while porting: BF16 flushes below
    /// `2^FTZ_EXP = 2^-14`, so the finest a bias can be is `k = -21`, i.e. 21
    /// frac bits. The product's frac is `FP8_PRODUCT_FRAC_BITS + s_a + s_w`,
    /// which at ordinary activation scales is ~38 — coarser than a bias can
    /// ever be. The widening therefore only bites when `s_a + s_w` is strongly
    /// negative (operands already at target, small weight scale), which is what
    /// this fixture builds: `s_a == 0` and `s_w == -10`.
    #[test]
    fn the_wide_frac_widens_to_admit_a_bias_finer_than_the_product() {
        let (nr, nk, no) = (1usize, 2usize, 1usize);
        // Activations already at the rescale target => s_a == 0.
        let a_bf16: Vec<Bf16> = (0..(1 << (nr + nk))).map(|_| Bf16::quantize(RESCALE_TARGET)).collect();
        let w_fp8: Vec<Fp8> = (0..(1 << (nk + no))).map(|_| Fp8::quantize(2.0)).collect();
        let cfg = ProjectionConfig { n_row_vars: nr, n_k_vars: nk, n_out_vars: no, s_w: -10 };
        let op = operand(&a_bf16, nr, nk);
        assert_eq!(op.s_a, 0, "fixture: the operand must need no rescale");

        let coarse: ProjectionWitness<F, Bf16> = projection_witness(&cfg, &op, &w_fp8, None);
        let product_frac = coarse.frac;
        assert_eq!(product_frac, FP8_PRODUCT_FRAC_BITS - 10, "product frac = FP8_PRODUCT_FRAC_BITS + s_a + s_w");

        // A bias needing MORE frac bits than the product carries, and still a
        // normal BF16 (above the 2^-14 flush floor).
        let tiny = Bf16::quantize(2f64.powi(-(product_frac as i32) - 4));
        assert_ne!(tiny, Bf16::ZERO, "the fixture's bias must not be flushed to zero");
        let bias = vec![tiny; 1 << no];
        assert!(bias_frac_bits(&bias) > product_frac, "fixture: the bias must be the finer of the two");

        let fine: ProjectionWitness<F, Bf16> = projection_witness(&cfg, &op, &w_fp8, Some(&bias));
        assert!(
            fine.frac > product_frac,
            "the wide frac must widen for a finer bias: product {product_frac}, with bias {}",
            fine.frac
        );
        assert_eq!(fine.frac, bias_frac_bits(&bias), "…to exactly the bias's scale, which is the max here");
        assert_ne!(fine.wide_evals[0], coarse.wide_evals[0], "the bias must actually land in the wide value");
    }

    /// `RESCALE_TARGET` parks the operand max near the top of fp8's precise
    /// range. Too low wastes mantissa; above E4M3's 480 it clips.
    #[test]
    fn rescale_target_sits_inside_the_fp8_range() {
        assert!(RESCALE_TARGET > 1.0 && RESCALE_TARGET <= 480.0, "E4M3 max is 480");
        assert_eq!(RESCALE_TARGET, 256.0);
        // A vector rescaled at this target must round-trip through fp8 without
        // saturating: quantize(max * 2^s) stays finite and nonzero.
        let vals: Vec<Bf16> = [1e-3, 0.5, 7.25, -3.0].iter().map(|v| Bf16::quantize(*v)).collect();
        let (s, fp8): (i32, Vec<Fp8>) = cast::rescale_values(&vals, RESCALE_TARGET);
        let mx = fp8.iter().map(|q| q.dequantize().abs()).fold(0.0f64, f64::max);
        assert!(mx > 0.0 && mx <= 480.0, "rescaled max {mx} at s={s} must be a finite in-range fp8");
        assert!(mx >= RESCALE_TARGET / 2.0, "the target should be approached, not undershot: {mx}");
    }
}
