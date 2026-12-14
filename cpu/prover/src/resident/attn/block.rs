//! The device-RESIDENT faithful ATTENTION (GQA) block — forward + backward
//! cost-chain, composing the resident spine (`gpu_pipeline`) with the resident
//! attention ops (`resident::attn::ops`), `wide_exp`, and RoPE so a WHOLE attention
//! block runs device-to-device with no host island (see `RESIDENT_PROVER_ARCH.md`
//! §4 "assembly"). Attention is ~63% of the per-token prove — the dominant cost —
//! so this is the biggest chunk of the full-residency overhead number.
//!
//! It reproduces the op ORDER of the FAITHFUL GQA attention prover
//! (`stark::attn::faithful_ext::forward`), stage for stage:
//!
//! ```text
//!   rmsnorm(x)                              (resident row-scale by host rsqrt r)
//!   → cast n1 → fp8 operand                 (cast_resident::<Fp8>)
//!   per kv-group g:
//!     K_pre = n1·Wk   [GEMM]                (witness_gemm)
//!     → RoPE(K_pre)                         (rope_apply, resident)
//!     → cast → fp8 K ; Kᵀ = transpose(K)    (cast_resident, transpose_resident)
//!     V     = n1·Wv   [GEMM] → cast fp8     (witness_gemm, cast_resident)
//!   per q-head h (group g = h/group):
//!     Q_pre = n1·Wq   [GEMM]                (witness_gemm)
//!     → RoPE(Q_pre) → cast → fp8 Q          (rope_apply, cast_resident)
//!     scores = Q·Kᵀ   [GEMM]                (witness_gemm)
//!     scaled = scores·2^-½ + mask           (√d scale: resident::attn::ops::gl_affine)
//!     exp    = wideexp(scaled)              (committed integer wide_exp — NO f64)
//!     D      = Σⱼ exp                        (softmax rowsum: resident::attn::ops)
//!     av     = exp·V   [GEMM]               (P·V, witness_gemm)
//!     num    = av·Wo   [GEMM]               (O-proj, witness_gemm)
//!     attn_h = requant(num, D)              (softmax requant round_div: resident::attn::ops)
//!   attn   = Σ_h attn_h ; x2 = cast(x+attn) (resident add + cast)
//! ```
//!
//! and the backward mirrors it, with the softmax VJP as the per-row dot
//! `⟨P, grad_P⟩` (`resident::attn::ops::gl_rowdot`).
//!
//! **Residency INVARIANT (arch):** no O(2ⁿ) activation ever re-crosses the bus
//! mid-proof. Every stage output is a resident [`DeviceResident`] handle (the GEMMs
//! via `witness_gemm`, the non-GEMM ops via `adopt_resident_base` — both
//! device-to-device, zero ledger traffic). The ONLY things that cross are: the
//! one-time weight / input / public-table uploads (H→D), the sum-check transcript
//! scalars (round-polys D→H, challenges H→D), and the softmax reveals — the per-row
//! denominators `D` and the requant `(q, rem)` — which legitimately leave the device
//! because they are ABSORBED into the transcript (a reveal, NOT a residency
//! round-trip). The [`TransferLedger`] gate below pins exactly this.
//!
//! **Bit-exactness (non-negotiable):** the softmax reuses the committed integer
//! `wide_exp` probabilities end to end (`WideExpTables::exp_fixed_from_digits`), the
//! row-sum is over those exp integers, and the normalization is the exact integer
//! `round_div` — never an f64 `exp`/`ln`. Both the resident chain and an independent
//! naive reference run the identical op sequence (the reference uses naive field
//! GEMMs + the production `restrict_base_by_ext`, not `witness_gemm`), so the value
//! the transcript absorbs cannot depend on residency — the sibling-module pattern
//! (`resident::spine::chain`/`resident::spine::whole_model`/`resident::spine::cast`).
//!
//! Gated on the [`crate::gpu_pipeline`] CPU mirror + ledger WITHOUT a GPU; under
//! `cuda_kernels` the same op sequence is backed by the device kernels (Ozaki GEMM,
//! `gl_affine_resident`/`softmax_rowsum_resident`/`softmax_requant_gpu`/
//! `gl_rowdot_resident`, `wide_exp_fixed_gpu`, `rope_apply_gpu`) and the ledger
//! counts are the cudaMemcpy volume there.

use crate::attention::AttentionConfig;
use crate::fp8::Fp8;
use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::gpu_pipeline::{
    DeviceResident, GpuPipeline, ResidentSumcheck, TransferLedger, BASE_ELEM_BYTES, EXT_ELEM_BYTES,
};
use crate::matmul::Matrix;
use crate::resident::attn::ops::{gl_affine_model, gl_rowdot_model, requant_round_div_model, rowsum_u128_model};
use crate::rope::{rope_apply, RopeConfig};
use crate::stark::requant_ext::round_div_i128;
use crate::sumcheck_ext::{restrict_base_by_ext, verify_ext};
use crate::transcript::Transcript;
use crate::wide::pow2;
use crate::wide_exp::{score_digits, WideExpTables};
use ark_ff::Zero;
use crate::stark::norm::RmsNormProve;

type B = Goldilocks;
type E = Goldilocks2;

// ---------------------------------------------------------------------------
// Weights (fp8, per the faithful prover). Q/O are per q-head; K/V per kv-group.
// ---------------------------------------------------------------------------

/// Per q-head projection weights: `Wq` (2^n_model × 2^n_dim) and the output
/// projection `Wo` (2^n_dim × 2^n_model), as fp8 (the committed operands).
pub struct HeadW<'a> {
    pub wq: &'a [Fp8],
    pub wo: &'a [Fp8],
}

/// Per kv-group projection weights: `Wk`, `Wv` (each 2^n_model × 2^n_dim), fp8.
pub struct KvW<'a> {
    pub wk: &'a [Fp8],
    pub wv: &'a [Fp8],
}

/// Dimension bundle (log2 counts) + head counts for a GQA attention block.
#[derive(Clone, Copy, Debug)]
pub struct AttnDims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_dim_vars: usize,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
}

impl AttnDims {
    #[inline]
    pub fn s(&self) -> usize {
        1 << self.n_s_vars
    }
    #[inline]
    pub fn dm(&self) -> usize {
        1 << self.n_model_vars
    }
    #[inline]
    pub fn dh(&self) -> usize {
        1 << self.n_dim_vars
    }
    #[inline]
    pub fn group(&self) -> usize {
        self.n_q_heads / self.n_kv_heads
    }
}

/// Outcome of one resident forward attention block.
pub struct AttnForwardOutcome {
    /// Per-head attention output rows summed: `attn` (s × dm) — host_view, no bus.
    pub attn: Vec<B>,
    /// Residual + cast `x2 = cast(x + attn)` re-embedded (the block's output).
    pub x2: Vec<B>,
    /// Proven `attn` claim (restricted rows → resident product sum-check).
    pub rs: ResidentSumcheck,
    pub verified: bool,
    /// Full transfer ledger for the block.
    pub ledger: TransferLedger,
    /// Bytes that legitimately left the device as transcript REVEALS (per-row
    /// denominators + requant q/rem) — NOT residency round-trips (see module doc).
    pub reveal_d2h_bytes: usize,
}

/// Field embedding of an fp8 slice.
fn fp8_field(w: &[Fp8]) -> Vec<B> {
    w.iter().map(|q| q.to_field::<B>()).collect()
}

/// The exact signed integer of a field value known to be a dyadic at `frac`
/// (`field = int·2^-frac`). Mirrors the faithful prover's helper.
///
/// # The cap was 63, which is VACUOUS over Goldilocks
///
/// `u64-bound-vacuous-over-goldilocks`, and the same class as the `64` caps
/// `DYADIC_REWORK.md` net (3) removed from the inference path. Every Goldilocks
/// element has a single-limb representative and the centred representative is at
/// most `(p−1)/2 = 2^63 − 2^31 < 2^63`, so a `63`-bit cap **cannot reject
/// anything**: `decompose_exact_dyadic` was a total function here, and a value
/// that is not a dyadic at `frac` came back as a silently ALIASED integer instead
/// of a refusal. The old doc comment's own premise (`|int| < 2^63`) was the tell
/// — it is a tautology over this field.
///
/// [`crate::scale::MANTISSA_BITS`] (62) is the first width that can fire. It is
/// still only a statistical net (an aliased element clears `2^62` with
/// probability ≈ 0.5 — `scale::tests::decode_at_refuses_a_wrong_frac_only_statistically`),
/// but 62 bites across a buffer as `2^-n` where 63 bites never.
///
/// And it now DIAGNOSES: the site, the declared frac, the buffer-wide mantissa
/// need, the offgrid count, and both levers with the tell for each — the same
/// treatment `resident::model::faithful_inference::dyadic_ints` was given after a bare
/// `.expect` in this family left the real-checkpoint full-width budget gap
/// unmeasured.
///
/// # It takes the WHOLE buffer, not one element
///
/// Both call sites here have one, and the site's real question is "how coarse is
/// the declaration for this BUFFER" — after tightening, the first element refused
/// is not necessarily the worst one. A single-element wrapper was written and then
/// deleted rather than left as an attractive nuisance; that is the shape the bug
/// arrived in.
fn dyadic_ints(vals: &[B], frac: u32, site: &str) -> Vec<i128> {
    vals.iter()
        .enumerate()
        .map(|(i, &field)| {
            let (sign, mag) = crate::wide::decompose_exact_dyadic::<B>(
                field,
                frac,
                crate::scale::MANTISSA_BITS,
            )
            .unwrap_or_else(|| {
                let need = crate::scale::required_mantissa_bits(vals, crate::scale::Frac(frac));
                let (shared, mag_bits, offgrid) = crate::scale::buffer_budget(vals, 62);
                panic!(
                    "{site}: element {i} of {} does not decode as an exact dyadic at the declared \
                     frac {frac} (cap {}: 63 and 64 are VACUOUS over Goldilocks — the centred \
                     representative is at most 2^63 − 2^31). Buffer-wide at that frac it needs \
                     {need} mantissa bits against the budget; a scan reads shared_frac {shared}, \
                     shared_mantissa_bits {mag_bits}, offgrid {offgrid}/{}. TWO faults produce \
                     this and they need OPPOSITE fixes: (A) the REPRESENTATION WALL — the values \
                     are real and too wide, cured only by a ROUNDING (an operand-edge fp8 cast on \
                     the tensor feeding this site, CODESIGN §2.1/§2.2, or a bf16 renormalisation \
                     before it); the tell is offgrid == 0 with magnitudes CLUSTERED near {need}. \
                     (B) a WRONG UPSTREAM EXPONENT — the buffer is not a dyadic at this \
                     declaration at all, so no rounding helps; the tell is offgrid > 0, or \
                     readings spread up against 63-64 because an aliased element is uniform in \
                     the centred range. Chase the analytic chain that produced frac {frac} \
                     before reaching for a rounding. Do NOT raise MANTISSA_BITS: 63 and 64 are \
                     vacuous over Goldilocks.",
                    vals.len(),
                    crate::scale::MANTISSA_BITS,
                    vals.len(),
                )
            });
            if sign {
                -(mag as i128)
            } else {
                mag as i128
            }
        })
        .collect()
}

/// Finest frac across an fp8 slice (the exact-integer mantissa denominator).
///
/// The hand-copied serial twin is GONE — `scale::quantized_frac` is the same
/// function, and is where the early exit and the chunked reduction of
/// `full_zkp_training@8ce4b36f:cpu/docs/findings/fp8-frac-the-next-lever-2026-09-23.md` §5.2 live. Bit-identical
/// (`zkml-reduction/tests/quantized_frac_differential.rs`); an UNKEYED copy also
/// spent its seconds in the profile residue, where nothing could read them.
fn fp8_finest_frac(v: &[Fp8]) -> u32 {
    crate::scale::quantized_frac(v).get()
}

/// Reassemble the requant quotient field value `q·2^-attn_frac`.
fn requant_val(cell: &crate::resident::attn::ops::RequantCell, inv2: B) -> B {
    if cell.q_sign {
        -B::from(cell.q_mag) * inv2
    } else {
        B::from(cell.q_mag) * inv2
    }
}

/// Per-head forward intermediates carried resident from pass 1 into pass 2 (the
/// shared-`attn_frac` requant), mirroring the faithful `forward`'s two-pass shape.
struct HeadTmp {
    /// The O-projection numerator `num = av·Wo` (resident, s × dm), field.
    num: DeviceResident<B>,
    /// Exact integer numerator `u_int[i] = num[i]·2^num_frac` (for requant).
    u_int: Vec<i128>,
    /// Per-row softmax denominator `D` (= Σⱼ exp), u128 (a transcript REVEAL).
    denom: Vec<u128>,
    num_frac: u32,
}

/// Run the whole faithful GQA attention block forward RESIDENT and prove the
/// `attn` claim with a resident sum-check the ordinary verifier accepts.
///
/// `x` is the (s × dm) input activation (row-major, exact dyadic at `x_frac`);
/// `r` is the per-row RMSNorm rsqrt scalar (len s) — the sanctioned host math
/// (arch: "compute host-side (O(seq)), pass r down"). `heads`/`kv` are the fp8
/// projection weights (GQA: `heads.len()` q-heads share `kv.len()` groups).
/// `eq_f`/`eq_g` (len s) restrict `attn`'s rows into the two sum-check operands;
/// the proven sum-check has `n_model_vars` rounds.
#[allow(clippy::too_many_arguments)]
pub fn resident_attn_block_forward(
    x: &[B],
    x_frac: u32,
    r: &[B],
    heads: &[HeadW<'_>],
    kv: &[KvW<'_>],
    rope_cfg: &RopeConfig,
    dims: AttnDims,
    eq_f: &[E],
    eq_g: &[E],
    label: &'static [u8],
) -> AttnForwardOutcome {
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    assert_eq!(heads.len(), dims.n_q_heads, "one HeadW per q-head");
    assert_eq!(kv.len(), dims.n_kv_heads, "one KvW per kv-group");
    assert_eq!(dims.n_q_heads % dims.n_kv_heads, 0, "GQA: q-heads multiple of kv-groups");
    assert_eq!(x.len(), s * dm, "x shape");
    assert_eq!(r.len(), s, "one rsqrt scalar per row");
    let group = dims.group();
    let half = (dims.n_dim_vars as u32) / 2;
    let c_scale = pow2::<B>(-(half as i32)); // √d scale constant 2^-½

    let attn_cfg = AttentionConfig::with_causal(dims.n_s_vars, dims.n_dim_vars, true);
    let tables = WideExpTables::<B>::new(attn_cfg.exp_cfg);
    let rope_out_frac = 9 + rope_cfg.table_frac_bits();

    // Public causal mask (2^n_dim head, symmetric full-seq): 0 on/below diag, else −2^14.
    let mask_off = pow2::<B>(crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    let mut mask = vec![B::from(0u64); s * s];
    for i in 0..s {
        for j in 0..s {
            if j > i {
                mask[i * s + j] = -mask_off;
            }
        }
    }

    let mut p = GpuPipeline::new();
    let mut reveal_d2h_bytes = 0usize;

    // ---- rmsnorm(x): resident row-scale by the host rsqrt scalar r ------------
    let x_dev = p.upload_base(x);
    let n1_wide: Vec<B> = {
        let xv = x_dev.host_view();
        (0..s).flat_map(|row| (0..dm).map(move |c| (row, c))).map(|(row, c)| xv[row * dm + c] * r[row]).collect()
    };
    let n1_dev = p.adopt_resident_base(n1_wide);
    // Cast n1 → fp8 operand (the projection input) at `x_frac + r's frac`.
    //
    // This USED to pass `x_frac`, on the stated assumption that "`r` is
    // integer-valued host scalar here, so the product stays dyadic at
    // `x_frac`". That assumption was `r = 1` — the identity RMSNorm every
    // fixture in this module used — and `BREAK3_RIDERS.md` §2.8's migration
    // broke it the moment the producers started deriving an HONEST row scale:
    // at `d_model = 2048` the derived `r` lands at frac 7 and `cast_resident`
    // refused with "declared frac 4 is 3 TOO COARSE". The SOUND path never had
    // the bug because it threads `pubp.n1_frac` explicitly.
    //
    // Derived, not declared: `scale::leaf_frac` reads the public `r` the caller
    // handed in, so this cannot drift from the vector it is about.
    let r_frac = crate::scale::leaf_frac(r).expect("row scales are exact dyadics").get();
    let (n1_op_dev, _n1_fp8) = p.cast_resident::<Fp8>(&n1_dev, x_frac + r_frac);

    // ---- per kv-group: K = fp8(rope(fp8(n1·Wk))), V = fp8(n1·Wv), Kᵀ ----------
    struct KvRes {
        v: DeviceResident<B>,
        v_fp8: Vec<Fp8>,
        kt: DeviceResident<B>,
    }
    let mut kvres: Vec<KvRes> = Vec::with_capacity(dims.n_kv_heads);
    for g in 0..dims.n_kv_heads {
        // K projection GEMM → RoPE → fp8 cast.
        let wk_dev = p.upload_base(&fp8_field(kv[g].wk));
        let k_pre = p.witness_gemm(&n1_op_dev, &wk_dev, dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);
        let k_roped = {
            let m = Matrix::new(k_pre.host_view().to_vec(), dims.n_s_vars, dims.n_dim_vars);
            rope_apply(rope_cfg, &m).evals
        };
        let k_roped_dev = p.adopt_resident_base(k_roped);
        let (k_dev, _k_fp8) = p.cast_resident::<Fp8>(&k_roped_dev, rope_out_frac);
        let kt_dev = p.transpose_resident(&k_dev, s, dh); // (dh × s), resident

        // V projection GEMM → fp8 cast.
        let wv_dev = p.upload_base(&fp8_field(kv[g].wv));
        let v_pre = p.witness_gemm(&n1_op_dev, &wv_dev, dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);
        let (v_dev, v_fp8) = p.cast_resident::<Fp8>(&v_pre, x_frac);
        kvres.push(KvRes { v: v_dev, v_fp8, kt: kt_dev });
    }

    // ---- pass 1: per q-head scores → scaled → exp → rowsum → av → num ---------
    let mut attn_frac = x_frac; // shared output frac (max over heads), like `forward`
    let mut tmp: Vec<HeadTmp> = Vec::with_capacity(dims.n_q_heads);
    for h in 0..dims.n_q_heads {
        let g = h / group;
        // Q projection GEMM → RoPE → fp8 cast.
        let wq_dev = p.upload_base(&fp8_field(heads[h].wq));
        let q_pre = p.witness_gemm(&n1_op_dev, &wq_dev, dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);
        let q_roped = {
            let m = Matrix::new(q_pre.host_view().to_vec(), dims.n_s_vars, dims.n_dim_vars);
            rope_apply(rope_cfg, &m).evals
        };
        let q_roped_dev = p.adopt_resident_base(q_roped);
        let (q_dev, _q_fp8) = p.cast_resident::<Fp8>(&q_roped_dev, rope_out_frac);

        // scores = Q·Kᵀ (S×S).
        let scores = p.witness_gemm(&q_dev, &kvres[g].kt, dims.n_s_vars, dims.n_dim_vars, dims.n_s_vars);
        // scaled = scores·2^-½ + mask  (√d scale — resident::attn::ops::gl_affine).
        let scaled_vec = gl_affine_model(scores.host_view(), c_scale, &mask);
        let scaled_dev = p.adopt_resident_base(scaled_vec);

        // exp = wideexp(scaled) — committed INTEGER wide_exp (no f64), + rowsum.
        let scaled = scaled_dev.host_view();
        let mut exp_int = vec![0u64; s * s];
        for i in 0..s {
            let (_m, digits) = score_digits(&scaled[i * s..(i + 1) * s], &attn_cfg.exp_cfg);
            for j in 0..s {
                exp_int[i * s + j] = tables.exp_fixed_from_digits(&digits[j]);
            }
        }
        let denom = rowsum_u128_model(&exp_int, s, s); // softmax denominator (REVEAL)
        let exp_field: Vec<B> = exp_int.iter().map(|&e| B::from(e)).collect();
        let exp_dev = p.adopt_resident_base(exp_field);

        // av = exp·V  (P·V GEMM, S×dh); num = av·Wo (O-proj GEMM, S×dm).
        let av = p.witness_gemm(&exp_dev, &kvres[g].v, dims.n_s_vars, dims.n_s_vars, dims.n_dim_vars);
        let wo_dev = p.upload_base(&fp8_field(heads[h].wo));
        let num = p.witness_gemm(&av, &wo_dev, dims.n_s_vars, dims.n_dim_vars, dims.n_model_vars);

        // Exact integer numerator U = num·2^num_frac (num is dyadic at vf+wf).
        let vf = fp8_finest_frac(&kvres[g].v_fp8);
        let wf = fp8_finest_frac(heads[h].wo);
        let num_frac = vf + wf;
        let u_int: Vec<i128> =
            dyadic_ints(num.host_view(), num_frac, "attn head num (AV·Wo) — softmax numerator reveal");
        attn_frac = attn_frac.max(num_frac);

        tmp.push(HeadTmp { num, u_int, denom, num_frac });
    }

    // ---- pass 2: requant every head at the shared attn_frac, sum into attn ----
    let inv2 = pow2::<B>(-(attn_frac as i32));
    let mut attn = vec![B::from(0u64); s * dm];
    for t in &tmp {
        let up = attn_frac - t.num_frac; // ≥ 0
        // softmax requant round_div witness (REVEAL q/rem) — resident::attn::ops.
        let cells = requant_round_div_model(&t.u_int, &t.denom, up, s, dm);
        let attn_h: Vec<B> = cells.iter().map(|cell| requant_val(cell, inv2)).collect();
        // Model the reveal leaving the device: the per-row denominators + the
        // per-element (q,rem) are absorbed into the transcript.
        reveal_d2h_bytes += t.denom.len() * 16; // u128 per row
        reveal_d2h_bytes += cells.len() * (2 * BASE_ELEM_BYTES); // q + rem per element
        let attn_h_dev = p.adopt_resident_base(attn_h);
        let ah = attn_h_dev.host_view();
        for k in 0..s * dm {
            attn[k] += ah[k];
        }
    }
    let attn_dev = p.adopt_resident_base(attn.clone());

    // ---- x2 = cast(x + attn) (residual + cast) --------------------------------
    let x2_wide: Vec<B> = (0..s * dm).map(|i| x[i] + attn[i]).collect();
    let x2_dev = p.adopt_resident_base(x2_wide);
    let (_x2c_dev, x2q) = p.cast_resident::<crate::bf16::Bf16>(&x2_dev, attn_frac);
    let x2: Vec<B> = x2q.iter().map(|q| q.to_field::<B>()).collect();

    // ---- prove the attn claim: restrict rows → resident product sum-check -----
    let (rows, cols) = (s, dm);
    let f = p.restrict(&attn_dev, eq_f, rows, cols, true);
    let g = p.restrict(&attn_dev, eq_g, rows, cols, true);
    let mut pt = Transcript::new(label);
    let rs = p.sumcheck_resident(&f, &g, &mut pt);
    let mut vt = Transcript::new(label);
    let verified = match verify_ext(rs.claimed_sum, dims.n_model_vars, &rs.proof, &mut vt) {
        Some((point, expected)) => point == rs.point && expected == rs.f_final * rs.g_final,
        None => false,
    };

    AttnForwardOutcome { attn, x2, rs, verified, ledger: p.ledger(), reveal_d2h_bytes }
}

// ===========================================================================
// Independent NAIVE reference (naive field GEMMs + the SAME wide_exp / RoPE /
// resident::attn::ops specs + production restrict), so the gate is not circular.
// ===========================================================================

fn naive_gemm(a: &[B], b: &[B], ni: usize, nk: usize, nj: usize) -> Vec<B> {
    let mut c = vec![B::zero(); ni * nj];
    for i in 0..ni {
        for j in 0..nj {
            let mut acc = B::zero();
            for k in 0..nk {
                acc += a[i * nk + k] * b[k * nj + j];
            }
            c[i * nj + j] = acc;
        }
    }
    c
}

fn transpose(m: &[B], rows: usize, cols: usize) -> Vec<B> {
    let mut t = vec![B::zero(); rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = m[r * cols + c];
        }
    }
    t
}

/// Reference forward attention: returns `(attn, x2, attn_claim)`.
///
/// `head_domain` picks WHICH requant domain this reference re-derives, and the
/// caller must pass what ITS forward does — the two are different model
/// arithmetic (rounding does not commute across `Wo`), so there is no default
/// that is right for everyone:
///
/// * `false` — the `U` domain: divide `num = av·Wo` at `S × d_model`, last.
///   `resident_attn_block_forward` (the harness block) and the training forward
///   are `U`-domain unconditionally, so they pass `false`.
/// * `true` — the HEAD domain (F1, `71e973c`): divide `av` at `S × d_head`
///   BEFORE the `Wo` projection. Only `attn_block_forward_resident` (the
///   inference forward) has this arm, behind [`crate::resident::model::forward::requant_head_domain`],
///   so only `faithful_inference_reference` passes that reader's value.
///
/// It is re-derived here, not delegated: same `round_div` by hand, same
/// `attn_frac` law (`max_h frac(V_g)+frac(Wo_h)`, then `+ max_h frac(Wo_h)`
/// once the division moved ahead of `Wo`), naive GEMM for the `Wo` projection.
#[allow(clippy::too_many_arguments)]
pub fn attn_block_forward_reference(
    x: &[B],
    x_frac: u32,
    r: &[B],
    heads: &[HeadW<'_>],
    kv: &[KvW<'_>],
    rope_cfg: &RopeConfig,
    dims: AttnDims,
    head_domain: bool,
    eq_f: &[E],
    eq_g: &[E],
) -> (Vec<B>, Vec<B>, E) {
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let group = dims.group();
    let half = (dims.n_dim_vars as u32) / 2;
    let c_scale = pow2::<B>(-(half as i32));
    let attn_cfg = AttentionConfig::with_causal(dims.n_s_vars, dims.n_dim_vars, true);
    let tables = WideExpTables::<B>::new(attn_cfg.exp_cfg);
    let rope_out_frac = 9 + rope_cfg.table_frac_bits();

    let mask_off = pow2::<B>(crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    let mut mask = vec![B::from(0u64); s * s];
    for i in 0..s {
        for j in 0..s {
            if j > i {
                mask[i * s + j] = -mask_off;
            }
        }
    }

    // rmsnorm + fp8 operand.
    let n1_wide: Vec<B> = (0..s).flat_map(|row| (0..dm).map(move |c| (row, c))).map(|(row, c)| x[row * dm + c] * r[row]).collect();
    let n1_op_fp8: Vec<Fp8> = crate::cast::cast_values::<B, Fp8>(&n1_wide, x_frac);
    let n1_op: Vec<B> = n1_op_fp8.iter().map(|q| q.to_field::<B>()).collect();

    // per kv-group.
    struct KvR {
        v: Vec<B>,
        v_fp8: Vec<Fp8>,
        kt: Vec<B>,
    }
    let mut kvr: Vec<KvR> = Vec::with_capacity(dims.n_kv_heads);
    for g in 0..dims.n_kv_heads {
        let k_pre = naive_gemm(&n1_op, &fp8_field(kv[g].wk), s, dm, dh);
        let k_roped = rope_apply(rope_cfg, &Matrix::new(k_pre, dims.n_s_vars, dims.n_dim_vars)).evals;
        let k_fp8: Vec<Fp8> = crate::cast::cast_values::<B, Fp8>(&k_roped, rope_out_frac);
        let k: Vec<B> = k_fp8.iter().map(|q| q.to_field::<B>()).collect();
        let kt = transpose(&k, s, dh);
        let v_pre = naive_gemm(&n1_op, &fp8_field(kv[g].wv), s, dm, dh);
        let v_fp8: Vec<Fp8> = crate::cast::cast_values::<B, Fp8>(&v_pre, x_frac);
        let v: Vec<B> = v_fp8.iter().map(|q| q.to_field::<B>()).collect();
        kvr.push(KvR { v, v_fp8, kt });
    }

    // pass 1.
    struct T {
        u_int: Vec<i128>,
        denom: Vec<u128>,
        num_frac: u32,
        /// HEAD DOMAIN only: this head's `Wo`, whose GEMM now comes AFTER the
        /// division. Empty in the `U` domain, where `Wo` is already in `u_int`.
        wo: Vec<B>,
    }
    let mut attn_frac = x_frac;
    let mut max_wo_frac = 0u32;
    let mut ts: Vec<T> = Vec::with_capacity(dims.n_q_heads);
    for h in 0..dims.n_q_heads {
        let g = h / group;
        let q_pre = naive_gemm(&n1_op, &fp8_field(heads[h].wq), s, dm, dh);
        let q_roped = rope_apply(rope_cfg, &Matrix::new(q_pre, dims.n_s_vars, dims.n_dim_vars)).evals;
        let q_fp8: Vec<Fp8> = crate::cast::cast_values::<B, Fp8>(&q_roped, rope_out_frac);
        let q: Vec<B> = q_fp8.iter().map(|qq| qq.to_field::<B>()).collect();
        let scores = naive_gemm(&q, &kvr[g].kt, s, dh, s);
        let scaled = gl_affine_model(&scores, c_scale, &mask);
        let mut exp_int = vec![0u64; s * s];
        for i in 0..s {
            let (_m, digits) = score_digits(&scaled[i * s..(i + 1) * s], &attn_cfg.exp_cfg);
            for j in 0..s {
                exp_int[i * s + j] = tables.exp_fixed_from_digits(&digits[j]);
            }
        }
        let denom = rowsum_u128_model(&exp_int, s, s);
        let exp_field: Vec<B> = exp_int.iter().map(|&e| B::from(e)).collect();
        let av = naive_gemm(&exp_field, &kvr[g].v, s, s, dh);
        let vf = fp8_finest_frac(&kvr[g].v_fp8);
        let wf = fp8_finest_frac(heads[h].wo);
        let wo_f = fp8_field(heads[h].wo);
        // What THIS domain's requant divides, and at which frac: `av = exp·V` at
        // `frac(V)` over `S × d_head` (head domain — `exp` is a frac-0 integer),
        // or `num = av·Wo` at `frac(V)+frac(Wo)` over `S × d_model` (`U`).
        let (num_frac, u_int) = if head_domain {
            (vf, dyadic_ints(&av, vf, "attn head av (exp·V) — softmax numerator reveal [model, head domain]"))
        } else {
            let num = naive_gemm(&av, &wo_f, s, dh, dm);
            (
                vf + wf,
                dyadic_ints(&num, vf + wf, "attn head num (AV·Wo) — softmax numerator reveal [model]"),
            )
        };
        // The `U`-DOMAIN product frac, accumulated in BOTH domains: it is the frac
        // the `U` requant would have rounded to, and the head domain's `avn_frac`
        // is defined off it so the two round the same quantity to the same place.
        attn_frac = attn_frac.max(vf + wf);
        max_wo_frac = max_wo_frac.max(wf);
        ts.push(T { u_int, denom, num_frac, wo: if head_domain { wo_f } else { Vec::new() } });
    }

    // pass 2.
    // HEAD DOMAIN: the division lands at `avn_frac` over `S × d_head` and `Wo`
    // follows it, so the summed `attn` is a dyadic at `avn_frac + max_h frac(Wo_h)`
    // — which is the frac the residual bf16 cast below rounds FROM.
    let requant_frac = if head_domain {
        let avn = attn_frac + zkml_reduction::stark::requant_ext::REQUANT_HEAD_EXTRA_FRAC;
        assert!(
            avn <= zkml_reduction::stark::requant_ext::MAX_OUT_FRAC,
            "head-domain requant out_frac {avn} exceeds MAX_OUT_FRAC"
        );
        attn_frac = avn + max_wo_frac;
        avn
    } else {
        attn_frac
    };
    let cols = if head_domain { dh } else { dm };
    let inv2 = pow2::<B>(-(requant_frac as i32));
    let mut attn = vec![B::from(0u64); s * dm];
    for t in &ts {
        let up = requant_frac - t.num_frac;
        let mut quot = vec![B::from(0u64); s * cols];
        for i in 0..s {
            let d = t.denom[i] as i128;
            for c in 0..cols {
                let n_scaled = t.u_int[i * cols + c].checked_shl(up).expect("num scaling overflow");
                let q = round_div_i128(n_scaled, d);
                quot[i * cols + c] =
                    if q >= 0 { B::from(q as u64) * inv2 } else { -B::from((-q) as u64) * inv2 };
            }
        }
        // `U`: the quotient IS `attn_h`. HEAD: it is `av_norm`, and `attn_h` is its
        // `Wo` projection — the same single GEMM, moved after the division.
        let attn_h = if head_domain { naive_gemm(&quot, &t.wo, s, dh, dm) } else { quot };
        for k in 0..s * dm {
            attn[k] += attn_h[k];
        }
    }
    let x2_wide: Vec<B> = (0..s * dm).map(|i| x[i] + attn[i]).collect();
    let x2q: Vec<crate::bf16::Bf16> = crate::cast::cast_values::<B, crate::bf16::Bf16>(&x2_wide, attn_frac);
    let x2: Vec<B> = x2q.iter().map(|q| q.to_field::<B>()).collect();

    let f = restrict_base_by_ext(&attn, eq_f, s, dm, true);
    let g = restrict_base_by_ext(&attn, eq_g, s, dm, true);
    let claim = f.iter().zip(&g).fold(E::zero(), |acc, (&a, &b)| acc + a * b);
    (attn, x2, claim)
}

// ===========================================================================
// BACKWARD: the resident attention-core adjoint chain (the softmax VJP = the
// per-row dot ⟨P, grad_P⟩ via resident::attn::ops::gl_rowdot). Given grad on the
// attention output, backprop through O-proj → P·V → dsoftmax → √d → QKᵀ →
// projections + SGD masters, all device-to-device; prove the grad_Wq claim.
// The forward's resident activations (n1, Q, Kᵀ, V, P=exp, av) are the saved
// inputs (as they would be in the resident forward above).
// ===========================================================================

/// Outcome of one resident attention-core backward + SGD step.
pub struct AttnBackwardOutcome {
    /// grad w.r.t. the (first-head) Wq (dm × dh) — host_view, no bus.
    pub grad_wq: Vec<B>,
    /// Updated Wq master (dm × dh).
    pub wq_new: Vec<B>,
    /// grad w.r.t. the block input n1 (s × dm), the adjoint chained downward.
    pub grad_n1: Vec<B>,
    /// Proven grad_Wq claim + whether it verified.
    pub rs: ResidentSumcheck,
    pub verified: bool,
    pub ledger: TransferLedger,
    /// Bytes revealed (dsoftmax per-row dots absorbed into the transcript).
    pub reveal_d2h_bytes: usize,
}

/// Saved forward activations for one head's backward (all resident in the fused
/// forward+backward prove; passed as host slices here for the CPU-oracle model).
pub struct HeadFwdSaved<'a> {
    /// fp8 operand n1 (s × dm), field.
    pub n1_op: &'a [B],
    /// Q (s × dh), field (post-rope, post-cast).
    pub q: &'a [B],
    /// Kᵀ (dh × s), field.
    pub kt: &'a [B],
    /// K (s × dh), field.
    pub k: &'a [B],
    /// V (s × dh), field.
    pub v: &'a [B],
    /// P = exp probabilities (s × s), field (the committed integer exp).
    pub p: &'a [B],
    /// av = P·V (s × dh), field.
    pub av: &'a [B],
    /// Wq (dm × dh), Wo (dh × dm), field.
    pub wq: &'a [B],
    pub wo: &'a [B],
}

/// Run the attention-core backward RESIDENT for ONE head and prove its grad_Wq
/// claim. `grad_attn` is the incoming gradient (s × dm). Mirrors the forward op
/// order in reverse; the softmax VJP is the per-row dot ⟨P, grad_P⟩ (gl_rowdot).
#[allow(clippy::too_many_arguments)]
pub fn resident_attn_block_backward(
    grad_attn: &[B],
    saved: &HeadFwdSaved<'_>,
    dims: AttnDims,
    eq_f: &[E],
    eq_g: &[E],
    lr: B,
    label: &'static [u8],
) -> AttnBackwardOutcome {
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let half = (dims.n_dim_vars as u32) / 2;
    let c_scale = pow2::<B>(-(half as i32));
    let zero_mask = vec![B::from(0u64); s * s]; // √d backward: pure scale, no mask

    let mut p = GpuPipeline::new();
    let mut reveal_d2h_bytes = 0usize;

    // one-time uploads of the saved forward activations + weights.
    let ga = p.upload_base(grad_attn);
    let n1 = p.upload_base(saved.n1_op);
    let q = p.upload_base(saved.q);
    let kt = p.upload_base(saved.kt);
    let k = p.upload_base(saved.k);
    let v = p.upload_base(saved.v);
    let pp = p.upload_base(saved.p);
    let av = p.upload_base(saved.av);
    let wq = p.upload_base(saved.wq);
    let wo = p.upload_base(saved.wo);

    // ---- O-proj backward: grad_av = grad_attn·Woᵀ ; grad_Wo = avᵀ·grad_attn --
    let wot = p.transpose_resident(&wo, dh, dm); // (dm × dh)
    let grad_av = p.witness_gemm(&ga, &wot, dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);
    let avt = p.transpose_resident(&av, s, dh); // (dh × s)
    let _grad_wo = p.witness_gemm(&avt, &ga, dims.n_dim_vars, dims.n_s_vars, dims.n_model_vars);

    // ---- P·V backward: grad_P = grad_av·Vᵀ ; grad_V = Pᵀ·grad_av -------------
    let vt = p.transpose_resident(&v, s, dh); // (dh × s)
    let grad_p = p.witness_gemm(&grad_av, &vt, dims.n_s_vars, dims.n_dim_vars, dims.n_s_vars);
    let pt = p.transpose_resident(&pp, s, s); // (s × s)
    let _grad_v = p.witness_gemm(&pt, &grad_av, dims.n_s_vars, dims.n_s_vars, dims.n_dim_vars);

    // ---- softmax VJP (dsoftmax): grad_scaled = P ⊙ (grad_P − ⟨P,grad_P⟩) ------
    let dot = gl_rowdot_model(pp.host_view(), grad_p.host_view(), s, s); // per-row dot (REVEAL)
    reveal_d2h_bytes += dot.len() * BASE_ELEM_BYTES;
    let grad_scaled_vec: Vec<B> = {
        let (pv, gv) = (pp.host_view(), grad_p.host_view());
        (0..s)
            .flat_map(|i| (0..s).map(move |j| (i, j)))
            .map(|(i, j)| pv[i * s + j] * (gv[i * s + j] - dot[i]))
            .collect()
    };
    let grad_scaled = p.adopt_resident_base(grad_scaled_vec);

    // ---- √d backward: grad_scores = grad_scaled·2^-½ (mask has zero gradient) --
    let grad_scores_vec = gl_affine_model(grad_scaled.host_view(), c_scale, &zero_mask);
    let grad_scores = p.adopt_resident_base(grad_scores_vec);

    // ---- QKᵀ backward: grad_Q = grad_scores·K ; grad_K = grad_scoresᵀ·Q -------
    let grad_q = p.witness_gemm(&grad_scores, &k, dims.n_s_vars, dims.n_s_vars, dims.n_dim_vars);
    let gst = p.transpose_resident(&grad_scores, s, s);
    let _grad_k = p.witness_gemm(&gst, &q, dims.n_s_vars, dims.n_s_vars, dims.n_dim_vars);
    let _ = kt; // Kᵀ kept resident for the forward scores; not needed in this adjoint

    // ---- projection backward (grad through RoPE folds into grad_Q here): ------
    // grad_Wq = n1ᵀ·grad_Q ; grad_n1 += grad_Q·Wqᵀ. SGD master Wq' = Wq − lr·grad_Wq.
    let n1t = p.transpose_resident(&n1, s, dm); // (dm × s)
    let grad_wq = p.witness_gemm(&n1t, &grad_q, dims.n_model_vars, dims.n_s_vars, dims.n_dim_vars);
    let wqt = p.transpose_resident(&wq, dm, dh); // (dh × dm)
    let grad_n1 = p.witness_gemm(&grad_q, &wqt, dims.n_s_vars, dims.n_dim_vars, dims.n_model_vars);
    let wq_new = p.sgd_update(&wq, &grad_wq, lr);

    // ---- prove the grad_Wq claim (restrict rows → resident sum-check) ---------
    let (rows, cols) = (dm, dh);
    let f = p.restrict(&grad_wq, eq_f, rows, cols, true);
    let g = p.restrict(&grad_wq, eq_g, rows, cols, true);
    let mut ptr = Transcript::new(label);
    let rs = p.sumcheck_resident(&f, &g, &mut ptr);
    let mut vt2 = Transcript::new(label);
    let verified = match verify_ext(rs.claimed_sum, dims.n_dim_vars, &rs.proof, &mut vt2) {
        Some((point, expected)) => point == rs.point && expected == rs.f_final * rs.g_final,
        None => false,
    };

    AttnBackwardOutcome {
        grad_wq: grad_wq.host_view().to_vec(),
        wq_new: wq_new.host_view().to_vec(),
        grad_n1: grad_n1.host_view().to_vec(),
        rs,
        verified,
        ledger: p.ledger(),
        reveal_d2h_bytes,
    }
}

/// Reference for the attention-core backward: naive GEMMs + the same gl_rowdot /
/// gl_affine specs. Returns `(grad_wq, wq_new, grad_n1, grad_wq_claim)`.
pub fn attn_block_backward_reference(
    grad_attn: &[B],
    saved: &HeadFwdSaved<'_>,
    dims: AttnDims,
    eq_f: &[E],
    eq_g: &[E],
    lr: B,
) -> (Vec<B>, Vec<B>, Vec<B>, E) {
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let half = (dims.n_dim_vars as u32) / 2;
    let c_scale = pow2::<B>(-(half as i32));
    let zero_mask = vec![B::from(0u64); s * s];

    let grad_av = naive_gemm(grad_attn, &transpose(saved.wo, dh, dm), s, dm, dh);
    let grad_p = naive_gemm(&grad_av, &transpose(saved.v, s, dh), s, dh, s);
    let dot = gl_rowdot_model(saved.p, &grad_p, s, s);
    let grad_scaled: Vec<B> =
        (0..s).flat_map(|i| (0..s).map(move |j| (i, j))).map(|(i, j)| saved.p[i * s + j] * (grad_p[i * s + j] - dot[i])).collect();
    let grad_scores = gl_affine_model(&grad_scaled, c_scale, &zero_mask);
    let grad_q = naive_gemm(&grad_scores, saved.k, s, s, dh);
    let grad_wq = naive_gemm(&transpose(saved.n1_op, s, dm), &grad_q, dm, s, dh);
    let grad_n1 = naive_gemm(&grad_q, &transpose(saved.wq, dm, dh), s, dh, dm);
    let wq_new: Vec<B> = saved.wq.iter().zip(&grad_wq).map(|(&a, &g)| a - lr * g).collect();

    let f = restrict_base_by_ext(&grad_wq, eq_f, dm, dh, true);
    let g = restrict_base_by_ext(&grad_wq, eq_g, dm, dh, true);
    let claim = f.iter().zip(&g).fold(E::zero(), |acc, (&a, &b)| acc + a * b);
    (grad_wq, wq_new, grad_n1, claim)
}

// ===========================================================================
// FAITHFUL BACKWARD (T9): the COMPLETE resident GQA attention adjoint — all
// q-heads and kv-groups, every weight gradient (Wq/Wo per head, Wk/Wv per
// group), the RoPE VJP, the fp8-cast VJP and the RMSNorm VJP.
//
// Why a SECOND backward next to `resident_attn_block_backward` above: that one
// is a single-head cost-chain whose adjoint stops at grad_Wq (it discards
// grad_Wo / grad_V / grad_K, folds RoPE away, and ignores the fp8 pow2 scales),
// and its own naive reference reproduces those omissions — so its gate is green
// while proving nothing about completeness. It stays because the whole-model
// timing harness (`resident::model::faithful`) is wired to it; THIS is the one the
// sound backward (T11) consumes, and its gate is bit-exactness against the HOST
// faithful-GQA backward witness (`stark::attn::faithful_ext::AttnFaithfulGqaBwd`),
// which is an independently-written adjoint of the SAME forward.
// ===========================================================================

/// The saved forward activations + committed weights ONE faithful GQA attention
/// backward consumes. Every O(2ⁿ) buffer is a host slice here (the CPU-oracle
/// model); the fused forward+backward prove hands the resident handles straight
/// through. Shapes follow the host witness exactly:
///
/// * `q`/`wq`/`wo`/`p` are per q-head, `k`/`v`/`wk`/`wv` per kv-group;
/// * `p` is the NORMALIZED softmax probability matrix at `ATTN_P_FRAC`
///   (`round_div(exp≪16, Σexp)·2^-16`) — NOT the forward's raw `exp`. The
///   faithful forward defers the division to the output requant, so the adjoint
///   of `attn = requant(exp·V·Wo, Σexp)` is taken in the equivalent
///   `attn = (P·V)·Wo` parameterization the host prover reduces (see
///   `stark::attn::faithful_ext:2616-2632`).
pub struct AttnBwdSaved<'a> {
    /// Block input `x` (s × dm) — the RMSNorm VJP's own anchor.
    pub x: &'a [B],
    /// Per-row RMSNorm rsqrt `rf` (len s), the sanctioned O(seq) host scalar.
    pub rf: &'a [B],
    /// fp8 operand `n1` (s × dm), field — the shared projection input.
    pub n1_op: &'a [B],
    /// Per q-head `Q` (s × dh), post-RoPE post-cast.
    pub q: &'a [Vec<B>],
    /// Per q-head normalized softmax probabilities `P` (s × s).
    pub p: &'a [Vec<B>],
    /// Per q-head `Wq` (dm × dh) and `Wo` (dh × dm), fp8 as field.
    pub wq: &'a [Vec<B>],
    pub wo: &'a [Vec<B>],
    /// Per kv-group `K`, `V` (s × dh), post-RoPE/post-cast.
    pub k: &'a [Vec<B>],
    pub v: &'a [Vec<B>],
    /// Per kv-group `Wk`, `Wv` (dm × dh), fp8 as field.
    pub wk: &'a [Vec<B>],
    pub wv: &'a [Vec<B>],
    /// The fp8 rescale exponents of the four fused weight types. These ARE the
    /// fp8-cast VJP: the forward operand is `W·2^s_w`, and a pow2 rescale is
    /// exactly linear, so its adjoint is the same pow2 — every gradient that
    /// crosses a weight therefore carries a `2^-s_w`. (The round-to-fp8 itself
    /// is straight-through: the reduction chains the gradient through the
    /// COMMITTED fp8 operand, so the rounding never appears in the adjoint.)
    pub s_wq: i32,
    pub s_wo: i32,
    pub s_wk: i32,
    pub s_wv: i32,
    /// The fp8 rescale exponent of the ACTIVATION operand `n1_op` — the RMSNorm
    /// output's own `2^s_a_n1`. Its role is the exact mirror of the four `s_w`
    /// above, on the other operand: the forward multiplies `n1_op·2^-s_a_n1`, so
    /// every gradient that crosses THAT operand carries a `2^-s_a_n1`.
    ///
    /// It is paid on the WEIGHT legs `grad_Wq/Wk/Wv` (which contract `n1_op`) and
    /// NOT on `grad_Wo` (which contracts the already-real `av_norm = P·V`), nor on
    /// the `grad_normed_*` legs, where — as
    /// `stark::attn::backward_ext::ProjWeightScales` records — it has already
    /// cancelled against the forward matmul's `2^-(s_a_n1 + s_w)` unscale.
    /// Omitting it made Q/K/V exactly `2^s_a_n1` too large (T12).
    pub s_a_n1: i32,
    /// RoPE tables' config — the VJP needs `(cos, sin)`, not `rope_apply`.
    pub rope_cfg: &'a RopeConfig,
}

/// Per q-head resident backward intermediates. Everything the adjoint computes
/// is KEPT (T9: no gradient may be discarded into `_`) — the sound backward
/// reduces claims about each of these, so a dropped handle is a missing claim.
pub struct HeadBwdCapture {
    /// `grad_av = (grad_attn·Wo_hᵀ)·2^-s_wo` (s × dh).
    pub grad_av: DeviceResident<B>,
    /// `grad_P = grad_av·V_gᵀ` (s × s).
    pub grad_p: DeviceResident<B>,
    /// The dsoftmax per-row dot `⟨P, grad_P⟩` (len s) — a transcript REVEAL.
    pub dot: Vec<B>,
    /// `grad_scores = (P ⊙ (grad_P − dot))·2^-½` (s × s) and its transpose.
    pub grad_scores: DeviceResident<B>,
    pub grad_scores_t: DeviceResident<B>,
    /// This head's contribution to its group's K / V gradients (s × dh).
    pub grad_k_contribution: DeviceResident<B>,
    pub grad_v_contribution: DeviceResident<B>,
    /// `grad_Q` before / after the RoPE VJP (s × dh).
    pub grad_q_roped: DeviceResident<B>,
    pub grad_q_pre: DeviceResident<B>,
    /// `av = P_h·V_g` (s × dh) — the normalized-P activation `grad_Wo` contracts.
    pub av_norm: DeviceResident<B>,
    /// `grad_Wq = n1ᵀ·grad_q_pre` (dm × dh), `grad_Wo = avᵀ·grad_attn` (dh × dm).
    pub grad_wq: DeviceResident<B>,
    pub grad_wo: DeviceResident<B>,
    /// This head's `grad_normed` leg `(grad_q_pre·Wq_hᵀ)·2^-s_wq` (s × dm).
    pub grad_normed_q: DeviceResident<B>,
}

/// Per kv-group resident backward intermediates (the GQA-shared half).
pub struct KvBwdCapture {
    /// `Σ_{h∈g}` of the group's q-heads' contributions (s × dh) — the GQA
    /// accumulation, which is where a shared-K/V backward classically goes wrong.
    pub grad_k_roped: DeviceResident<B>,
    pub grad_v: DeviceResident<B>,
    /// `grad_k_pre = RoPEᵀ(grad_k_roped)` (s × dh). V has no RoPE.
    pub grad_k_pre: DeviceResident<B>,
    /// `grad_Wk`, `grad_Wv` (dm × dh).
    pub grad_wk: DeviceResident<B>,
    pub grad_wv: DeviceResident<B>,
    /// The group's two `grad_normed` legs (s × dm).
    pub grad_normed_k: DeviceResident<B>,
    pub grad_normed_v: DeviceResident<B>,
}

/// Every resident handle the faithful backward produced (the backward twin of
/// [`crate::resident::model::forward::AttnCapture`]).
pub struct AttnBwdCapture {
    pub heads: Vec<HeadBwdCapture>,
    pub groups: Vec<KvBwdCapture>,
    /// `Σ` of all 2·n_kv + n_q projection legs (s × dm).
    pub grad_normed: DeviceResident<B>,
    /// `grad_x` = the RMSNorm VJP of `grad_normed` (s × dm).
    pub grad_x: DeviceResident<B>,
}

/// Outcome of one COMPLETE faithful GQA attention backward (witness only — no
/// Fiat–Shamir, no claims, no proving; T11 proves what this builds).
pub struct AttnFaithfulBwdOutcome {
    /// Per q-head `grad_Wq` (dm × dh) and `grad_Wo` (dh × dm).
    pub grad_wq: Vec<Vec<B>>,
    pub grad_wo: Vec<Vec<B>>,
    /// Per kv-group `grad_Wk`, `grad_Wv` (dm × dh) — accumulated over the group.
    pub grad_wk: Vec<Vec<B>>,
    pub grad_wv: Vec<Vec<B>>,
    /// Per q-head `grad_q_pre`, per kv-group `grad_k_pre` / `grad_v` (s × dh) —
    /// the projection-leg adjoints the weight side and T11's chain both read.
    pub grad_q_pre: Vec<Vec<B>>,
    pub grad_k_pre: Vec<Vec<B>>,
    pub grad_v: Vec<Vec<B>>,
    /// Gradient w.r.t. the RMSNorm output (s × dm) and w.r.t. the block input.
    pub grad_normed: Vec<B>,
    pub grad_x: Vec<B>,
    pub capture: AttnBwdCapture,
    pub ledger: TransferLedger,
    /// Bytes that legitimately left the device as reveals (the per-head dsoftmax
    /// row-dots), NOT residency round-trips.
    pub reveal_d2h_bytes: usize,
}

/// The RoPE VJP `(Rᵀg)[j] = cos[j]·g[j] + sin[j^1]·g[j^1]`.
///
/// This is NOT `rope_apply` run again: the forward is `y[j] = cos[j]·x[j] +
/// sin[j]·x[j^1]`, so the transpose pairs each output with the sin of its PARTNER
/// index, not its own. Getting that wrong is invisible whenever the cos/sin tables
/// happen to be symmetric in a pair, which is exactly why the shipped backward
/// could "fold RoPE away" and stay green.
///
/// Composed from resident primitives — a gather (the pair swap), two hadamards and
/// an add — because there is no `_dev` RoPE-backward kernel to call; keeping it in
/// the pipeline means no O(2ⁿ) adjoint re-crosses the bus. `sin_swapped` is the
/// pre-permuted `sin[j^1]` table (a public one-time upload, like the causal mask).
fn rope_vjp_resident(
    p: &mut GpuPipeline,
    g: &DeviceResident<B>,
    cos_dev: &DeviceResident<B>,
    sin_swapped_dev: &DeviceResident<B>,
    swap_perm: &[usize],
) -> DeviceResident<B> {
    let g_swapped = p.gather_resident(g, swap_perm);
    let cg = p.hadamard_resident(cos_dev, g);
    let sg = p.hadamard_resident(sin_swapped_dev, &g_swapped);
    p.add_resident(&cg, &sg)
}

/// Run the COMPLETE faithful GQA attention backward RESIDENT: `grad_attn`
/// (s × dm, the gradient on the block's attention output) back through every
/// head and group to `grad_x`, producing all four weight gradients.
///
/// Witness only — no Fiat–Shamir, no claims, no proving. The op ORDER is the
/// reverse of the faithful forward, stage for stage:
///
/// ```text
///   per q-head h (group g = h/group):
///     grad_av  = (grad_attn·Wo_hᵀ)·2^-s_wo    [O-proj bwd + fp8-cast VJP]
///     grad_P   = grad_av·V_gᵀ                 ; grad_V += P_hᵀ·grad_av
///     grad_sc  = (P ⊙ (grad_P − ⟨P,grad_P⟩))·2^-½   [dsoftmax + √d bwd]
///     grad_Qr  = grad_sc·K_g                  ; grad_K += grad_scᵀ·Q_h
///     grad_Qp  = RoPEᵀ(grad_Qr)               [RoPE VJP]
///     grad_Wq  = n1ᵀ·grad_Qp ; grad_Wo = (P_h·V_g)ᵀ·grad_attn
///     grad_n1 += (grad_Qp·Wq_hᵀ)·2^-s_wq
///   per kv-group g (K/V SHARED → the contributions ACCUMULATE):
///     grad_Kp  = RoPEᵀ(Σ_{h∈g} grad_K_h)
///     grad_Wk  = n1ᵀ·grad_Kp ; grad_Wv = n1ᵀ·(Σ_{h∈g} grad_V_h)
///     grad_n1 += (grad_Kp·Wk_gᵀ)·2^-s_wk + (grad_V_g·Wv_gᵀ)·2^-s_wv
///   grad_x = dRMSNorm(grad_n1, x)
/// ```
pub fn resident_attn_block_backward_faithful(
    grad_attn: &[B],
    saved: &AttnBwdSaved<'_>,
    dims: AttnDims,
) -> AttnFaithfulBwdOutcome {
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let (ns, nm, nd) = (dims.n_s_vars, dims.n_model_vars, dims.n_dim_vars);
    let (nq, nkv, group) = (dims.n_q_heads, dims.n_kv_heads, dims.group());
    assert_eq!(nq % nkv, 0, "GQA: q-heads multiple of kv-groups");
    assert_eq!(grad_attn.len(), s * dm, "grad_attn shape");
    assert_eq!(saved.q.len(), nq, "one Q per q-head");
    assert_eq!(saved.p.len(), nq, "one P per q-head");
    assert_eq!(saved.wq.len(), nq, "one Wq per q-head");
    assert_eq!(saved.wo.len(), nq, "one Wo per q-head");
    assert_eq!(saved.k.len(), nkv, "one K per kv-group");
    assert_eq!(saved.v.len(), nkv, "one V per kv-group");
    assert_eq!(saved.wk.len(), nkv, "one Wk per kv-group");
    assert_eq!(saved.wv.len(), nkv, "one Wv per kv-group");
    assert_eq!(saved.rf.len(), s, "one rsqrt scalar per row");

    let mut p = GpuPipeline::new();
    let mut reveal_d2h_bytes = 0usize;

    // Public / host-sanctioned constants. The four `2^-s_w` are the fp8-cast VJP
    // (see `AttnBwdSaved::s_wq`); `c_scale` is the √d affine's own adjoint. The
    // zero masks let the plain scalar scales reuse the resident affine op (`y =
    // x·c + mask`) rather than opening a host island per rescale.
    let half = (nd as u32) / 2;
    let c_scale = pow2::<B>(-(half as i32));
    let (inv_wq, inv_wo) = (pow2::<B>(-saved.s_wq), pow2::<B>(-saved.s_wo));
    let (inv_wk, inv_wv) = (pow2::<B>(-saved.s_wk), pow2::<B>(-saved.s_wv));
    // T12: the ACTIVATION operand's own scale, paid on the three weight legs that
    // contract `n1_op` (see `AttnBwdSaved::s_a_n1`). `grad_Wo` does NOT get it.
    let inv_a_n1 = pow2::<B>(-saved.s_a_n1);
    let zero_wg = vec![B::from(0u64); dm * dh];
    let zero_ss = vec![B::from(0u64); s * s];
    let zero_sdh = vec![B::from(0u64); s * dh];
    let zero_sdm = vec![B::from(0u64); s * dm];

    // One-time uploads: the incoming gradient, the saved forward activations, the
    // committed weights, the public RoPE tables. No ADJOINT is ever uploaded — the
    // whole chain below is device-to-device (the residency invariant).
    let ga = p.upload_base(grad_attn);
    let x_dev = p.upload_base(saved.x);
    let n1 = p.upload_base(saved.n1_op);
    let n1t = p.transpose_resident(&n1, s, dm); // (dm × s), shared by all weight grads
    let q_dev: Vec<DeviceResident<B>> = (0..nq).map(|h| p.upload_base(&saved.q[h])).collect();
    let p_dev: Vec<DeviceResident<B>> = (0..nq).map(|h| p.upload_base(&saved.p[h])).collect();
    let wq_dev: Vec<DeviceResident<B>> = (0..nq).map(|h| p.upload_base(&saved.wq[h])).collect();
    let wo_dev: Vec<DeviceResident<B>> = (0..nq).map(|h| p.upload_base(&saved.wo[h])).collect();
    let k_dev: Vec<DeviceResident<B>> = (0..nkv).map(|g| p.upload_base(&saved.k[g])).collect();
    let v_dev: Vec<DeviceResident<B>> = (0..nkv).map(|g| p.upload_base(&saved.v[g])).collect();
    let wk_dev: Vec<DeviceResident<B>> = (0..nkv).map(|g| p.upload_base(&saved.wk[g])).collect();
    let wv_dev: Vec<DeviceResident<B>> = (0..nkv).map(|g| p.upload_base(&saved.wv[g])).collect();
    let (rope_c_m, rope_s_m) = saved.rope_cfg.tables::<B>();
    let rope_cos = p.upload_base(&rope_c_m.evals);
    let sin_swapped: Vec<B> = (0..s * dh).map(|j| rope_s_m.evals[j ^ 1]).collect();
    let rope_sin_sw = p.upload_base(&sin_swapped);
    let swap_perm: Vec<usize> = (0..s * dh).map(|j| j ^ 1).collect();

    // ---- per q-head core adjoint ---------------------------------------------
    let mut heads: Vec<HeadBwdCapture> = Vec::with_capacity(nq);
    for h in 0..nq {
        let g = h / group;

        // O-proj backward. `grad_av = (grad_attn·Wo_hᵀ)·2^-s_wo`.
        let wot = p.transpose_resident(&wo_dev[h], dh, dm); // (dm × dh)
        let gav_raw = p.witness_gemm(&ga, &wot, ns, nm, nd);
        let grad_av = p.affine_resident(&gav_raw, inv_wo, &zero_sdh);

        // P·V backward — BOTH legs are kept: `grad_P` continues into the softmax
        // VJP and `grad_V` is the group's V-gradient contribution.
        let vt = p.transpose_resident(&v_dev[g], s, dh); // (dh × s)
        let grad_p = p.witness_gemm(&grad_av, &vt, ns, nd, ns);
        let pt = p.transpose_resident(&p_dev[h], s, s);
        let grad_v_contribution = p.witness_gemm(&pt, &grad_av, ns, ns, nd);

        // dsoftmax VJP `grad_scaled = P ⊙ (grad_P − ⟨P,grad_P⟩)`. The row-dot is
        // the only thing that leaves the device (a transcript REVEAL, O(seq)); it
        // comes back as a broadcast row-constant so the subtraction and the
        // hadamard stay resident. Field arithmetic is exactly distributive, so
        // `P⊙(grad_P − dot)` is bit-identical to the host's `P·grad_P − P·dot`.
        let dot = p.rowdot(&p_dev[h], &grad_p, s, s);
        reveal_d2h_bytes += dot.len() * BASE_ELEM_BYTES;
        let neg_dot_bcast: Vec<B> = (0..s).flat_map(|i| std::iter::repeat_n(-dot[i], s)).collect();
        let ndb = p.adopt_resident_base(neg_dot_bcast);
        let shifted = p.add_resident(&grad_p, &ndb);
        let grad_scaled = p.hadamard_resident(&p_dev[h], &shifted);
        // √d backward: the mask is additive and public, so it has zero gradient.
        let grad_scores = p.affine_resident(&grad_scaled, c_scale, &zero_ss);

        // QKᵀ backward — again both legs kept: `grad_Q` is this head's own,
        // `grad_K` is the group's K-gradient contribution.
        let grad_scores_t = p.transpose_resident(&grad_scores, s, s);
        let grad_k_contribution = p.witness_gemm(&grad_scores_t, &q_dev[h], ns, ns, nd);
        let grad_q_roped = p.witness_gemm(&grad_scores, &k_dev[g], ns, ns, nd);

        // RoPE VJP: Q was roped between the projection and the scores, so the
        // adjoint must cross it back before it can reach Wq / n1.
        let grad_q_pre = rope_vjp_resident(&mut p, &grad_q_roped, &rope_cos, &rope_sin_sw, &swap_perm);

        // Weight side. `grad_Wo` contracts the NORMALIZED `av = P_h·V_g` (the
        // faithful forward's O-proj input in the P-parameterization), not the raw
        // `exp·V` the resident forward carries into its output requant.
        let av_norm = p.witness_gemm(&p_dev[h], &v_dev[g], ns, ns, nd);
        let avt = p.transpose_resident(&av_norm, s, dh); // (dh × s)
        let grad_wo = p.witness_gemm(&avt, &ga, nd, ns, nm);
        let grad_wq_raw = p.witness_gemm(&n1t, &grad_q_pre, nm, ns, nd);
        let grad_wq = p.affine_resident(&grad_wq_raw, inv_a_n1, &zero_wg);

        // This head's `grad_normed` leg `(grad_q_pre·Wq_hᵀ)·2^-s_wq`.
        let wqt = p.transpose_resident(&wq_dev[h], dm, dh); // (dh × dm)
        let leg_raw = p.witness_gemm(&grad_q_pre, &wqt, ns, nd, nm);
        let grad_normed_q = p.affine_resident(&leg_raw, inv_wq, &zero_sdm);

        heads.push(HeadBwdCapture {
            grad_av,
            grad_p,
            dot,
            grad_scores,
            grad_scores_t,
            grad_k_contribution,
            grad_v_contribution,
            grad_q_roped,
            grad_q_pre,
            av_norm,
            grad_wq,
            grad_wo,
            grad_normed_q,
        });
    }

    // ---- per kv-group: the GQA ACCUMULATION, then the shared K/V weight side --
    let mut groups: Vec<KvBwdCapture> = Vec::with_capacity(nkv);
    for g in 0..nkv {
        // K and V are SHARED by the `group` q-heads whose `h/group == g`, so the
        // forward FANS THEM OUT and the backward must FAN THEM IN: one summed
        // gradient per group, not per head, and summed over exactly that group's
        // heads. Summing over all heads (or keeping them per-head) is the classic
        // GQA backward bug, and it is invisible at `n_kv_heads = 1`, where the
        // "group" is every head — which is the only shape the shipped backward
        // gate ever ran.
        let mut grad_k_roped = p.adopt_resident_base(zero_sdh.clone());
        let mut grad_v = p.adopt_resident_base(zero_sdh.clone());
        for h in (0..nq).filter(|h| h / group == g) {
            grad_k_roped = p.add_resident(&grad_k_roped, &heads[h].grad_k_contribution);
            grad_v = p.add_resident(&grad_v, &heads[h].grad_v_contribution);
        }
        // K is roped, V is not — the asymmetry the forward introduced.
        let grad_k_pre = rope_vjp_resident(&mut p, &grad_k_roped, &rope_cos, &rope_sin_sw, &swap_perm);

        let grad_wk_raw = p.witness_gemm(&n1t, &grad_k_pre, nm, ns, nd);
        let grad_wk = p.affine_resident(&grad_wk_raw, inv_a_n1, &zero_wg);
        let grad_wv_raw = p.witness_gemm(&n1t, &grad_v, nm, ns, nd);
        let grad_wv = p.affine_resident(&grad_wv_raw, inv_a_n1, &zero_wg);
        let wkt = p.transpose_resident(&wk_dev[g], dm, dh); // (dh × dm)
        let lk = p.witness_gemm(&grad_k_pre, &wkt, ns, nd, nm);
        let grad_normed_k = p.affine_resident(&lk, inv_wk, &zero_sdm);
        let wvt = p.transpose_resident(&wv_dev[g], dm, dh);
        let lv = p.witness_gemm(&grad_v, &wvt, ns, nd, nm);
        let grad_normed_v = p.affine_resident(&lv, inv_wv, &zero_sdm);

        groups.push(KvBwdCapture {
            grad_k_roped,
            grad_v,
            grad_k_pre,
            grad_wk,
            grad_wv,
            grad_normed_k,
            grad_normed_v,
        });
    }

    // ---- join the n_q + 2·n_kv projection legs, then the RMSNorm VJP ----------
    let mut grad_normed_dev = p.adopt_resident_base(zero_sdm.clone());
    for h in 0..nq {
        grad_normed_dev = p.add_resident(&grad_normed_dev, &heads[h].grad_normed_q);
    }
    for g in 0..nkv {
        grad_normed_dev = p.add_resident(&grad_normed_dev, &groups[g].grad_normed_k);
        grad_normed_dev = p.add_resident(&grad_normed_dev, &groups[g].grad_normed_v);
    }
    // dRMSNorm: `grad_x = rf·grad_normed − rf³·2^-nm·⟨grad_normed, x⟩·x`. `rf` is
    // the same O(seq) host scalar the forward consumes, so the cubic coefficient
    // is host-side too and the O(2ⁿ) work stays on device.
    let inv_n = pow2::<B>(-(nm as i32));
    let coef: Vec<B> = saved.rf.iter().map(|&r| r * r * r * inv_n).collect();
    let grad_x_dev = p.drmsnorm_resident(&grad_normed_dev, &x_dev, saved.rf, &coef, s, dm);

    // Host views of everything the caller (and T11) reads. Nothing is dropped:
    // every gradient the chain produced is either returned here or reachable
    // through `capture`.
    let grad_wq: Vec<Vec<B>> = heads.iter().map(|h| h.grad_wq.host_view().to_vec()).collect();
    let grad_wo: Vec<Vec<B>> = heads.iter().map(|h| h.grad_wo.host_view().to_vec()).collect();
    let grad_q_pre: Vec<Vec<B>> = heads.iter().map(|h| h.grad_q_pre.host_view().to_vec()).collect();
    let grad_wk: Vec<Vec<B>> = groups.iter().map(|g| g.grad_wk.host_view().to_vec()).collect();
    let grad_wv: Vec<Vec<B>> = groups.iter().map(|g| g.grad_wv.host_view().to_vec()).collect();
    let grad_k_pre: Vec<Vec<B>> = groups.iter().map(|g| g.grad_k_pre.host_view().to_vec()).collect();
    let grad_v: Vec<Vec<B>> = groups.iter().map(|g| g.grad_v.host_view().to_vec()).collect();
    let grad_normed = grad_normed_dev.host_view().to_vec();
    let grad_x = grad_x_dev.host_view().to_vec();

    AttnFaithfulBwdOutcome {
        grad_wq,
        grad_wo,
        grad_wk,
        grad_wv,
        grad_q_pre,
        grad_k_pre,
        grad_v,
        grad_normed,
        grad_x,
        capture: AttnBwdCapture { heads, groups, grad_normed: grad_normed_dev, grad_x: grad_x_dev },
        ledger: p.ledger(),
        reveal_d2h_bytes,
    }
}

// ===========================================================================
// Production-dim TIMING HOOK — a real-dim resident attention block the
// whole-model resident faithful bench can call to time the ~63%-of-prove cost.
// ===========================================================================

/// A production-dim resident attention block forward, wired at the integrator's
/// convenience: d_model 2048 (2^11), d_head 64 (2^6), 32 q-heads / 8 kv-groups,
/// at the caller's sequence length `n_s_vars`. Builds deterministic small fp8
/// weights + an integer input so the chain runs end-to-end device-to-device
/// (correctness is NOT the point here — the small-dim gates own that; this exists
/// purely so the bench can MEASURE the resident attention cost at real shapes).
/// Returns the forward outcome (its `ledger` is the residency the bench reads).
pub fn resident_attn_block(n_s_vars: usize) -> AttnForwardOutcome {
    let dims = AttnDims { n_s_vars, n_model_vars: 11, n_dim_vars: 6, n_q_heads: 32, n_kv_heads: 8 };
    let (s, dm, dh) = (dims.s(), dims.dm(), dims.dh());
    let x_frac = 4u32;

    // Deterministic tiny integer input (exact fp8) + identity rmsnorm scalar.
    let x: Vec<B> = (0..s * dm).map(|i| B::from((i % 3) as u64)).collect();
    let r = vec![B::from(1u64); s];

    // Deterministic tiny fp8 weights (small integers → exact fp8).
    let mk = |n: usize, seed: usize| -> Vec<Fp8> {
        (0..n).map(|i| Fp8::quantize(((i + seed) % 3) as f64 * 0.5)).collect()
    };
    let wqs: Vec<Vec<Fp8>> = (0..dims.n_q_heads).map(|h| mk(dm * dh, h + 1)).collect();
    let wos: Vec<Vec<Fp8>> = (0..dims.n_q_heads).map(|h| mk(dh * dm, h + 2)).collect();
    let wks: Vec<Vec<Fp8>> = (0..dims.n_kv_heads).map(|g| mk(dm * dh, g + 3)).collect();
    let wvs: Vec<Vec<Fp8>> = (0..dims.n_kv_heads).map(|g| mk(dm * dh, g + 4)).collect();
    let heads: Vec<HeadW> = (0..dims.n_q_heads).map(|h| HeadW { wq: &wqs[h], wo: &wos[h] }).collect();
    let kv: Vec<KvW> = (0..dims.n_kv_heads).map(|g| KvW { wk: &wks[g], wv: &wvs[g] }).collect();

    let rope_cfg = RopeConfig::llama(n_s_vars, dims.n_dim_vars, 0);
    let eq_f: Vec<E> = (0..s).map(|i| E::from((i as u64) + 1)).collect();
    let eq_g: Vec<E> = (0..s).map(|i| E::from((i as u64) + 7)).collect();

    resident_attn_block_forward(&x, x_frac, &r, &heads, &kv, &rope_cfg, dims, &eq_f, &eq_g, b"resident-attn-prod")
}

#[cfg(test)]
mod tests;
