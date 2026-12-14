//! GPU-residency: attention's NON-SPINE, non-GEMM witness ops — the pure-Rust
//! kernel models + default-build CPU-oracle gates.
//!
//! The faithful attention prove chain (`stark/attn/faithful_ext.rs`) is dominated
//! by its GEMM spine (QKᵀ, expV, the four projections) and the exp table-recombine
//! (`wide_exp.rs`, already ported: `wide_exp_fixed_gpu`). AROUND those sit four
//! small non-GEMM witness ops that must ALSO run on-device or they become CPU
//! islands that break residency (arch INVARIANT: no O(2ⁿ) buffer re-crosses the
//! bus mid-proof; every non-GEMM op must be on-GPU bit-exact):
//!
//! 1. **√d scale** — `scaled = scores·2^-½ + mask` (Goldilocks affine).
//! 2. **softmax rowsum** — per-row `Σⱼ exp_int` (the denominator `D`), u128.
//! 3. **softmax requant** — per-element `round_div` witness `(q, rem)` that
//!    normalizes the attention numerator to probabilities (integer, bit-exact).
//! 4. **dsoftmax rowdot** — per-row `⟨p, grad_p⟩` (the softmax-VJP dot, Goldilocks).
//!
//! Every op is pure integer / Goldilocks-field arithmetic — **NO float**. The
//! softmax path reuses the *committed integer* `wide_exp` probabilities end to end:
//! exp = `wide_exp_fixed_gpu` (u128 table recombine), the sum here is over those
//! exp integers, and the division is the exact integer `round_div` (never an f64
//! `exp`/`ln` — that would be the 2nd float island the arch "Open risks" warns of).
//!
//! This module is the executable SPEC: each `*_model` fn is the device kernel's
//! per-thread computation written in Rust, gated byte-for-byte against the existing
//! CPU impl. The device `.cu` (`cuda/resident_attn_ops.cu`) mirrors these models;
//! the FFI wrappers + box round-trip gates live in `gpu_ntt.rs` (append-only). The
//! wrappers take/return device buffers so softmax chains device-to-device with the
//! resident spine + RoPE (see `gpu_ntt::gl_affine_dev` etc.).

use crate::goldilocks::Goldilocks;
use crate::wide;

type B = Goldilocks;

/// √d scale, kernel-shaped: `y[k] = x[k]·c + mask[k]` over Goldilocks, one thread
/// per element. `c` is the scalar field constant `2^-½` (= `pow2(-half)`), computed
/// host-side (no transcendental on device). IS the forward's
/// `scaled = scores·2^-½ + mask` (stark/attn/faithful_ext.rs), element for element.
pub fn gl_affine_model(x: &[B], c: B, mask: &[B]) -> Vec<B> {
    debug_assert_eq!(x.len(), mask.len());
    x.iter().zip(mask).map(|(&xi, &mi)| xi * c + mi).collect()
}

/// softmax rowsum, kernel-shaped: per-row `Σ_c exp[r*cols+c]` accumulated in u128,
/// one thread per row. IS the forward's `sum_exp_raw[i] += e as u128`. The exp
/// integers are the fixed-point `wide_exp` numerators (`exp_fixed_from_digits`), so
/// this is the committed-integer softmax denominator with no float.
///
/// This is also the one choke point where the exp INTEGERS are all in hand, so
/// the `[CAP] live-exp` flush report hangs off it (off unless `ZKML_PROFILE` /
/// `ZKML_FRAC_TRACE`; the returned sums are untouched either way). Caveat for
/// whoever reads a box log: the timing-only device row-sum
/// (`GpuPipeline::softmax_rowsum`) never comes through here, so that path prints
/// no live-exp line.
#[track_caller]
pub fn rowsum_u128_model(exp: &[u64], rows: usize, cols: usize) -> Vec<u128> {
    debug_assert_eq!(exp.len(), rows * cols);
    crate::stark::requant_ext::report_live_exp_fraction(
        crate::stark::requant_ext::cap_trace_on(),
        &std::panic::Location::caller().to_string(),
        exp,
        rows,
        cols,
    );
    // PAR over ROWS: each row's u128 sum is independent, and the inner order is
    // untouched — so this stays bit-identical to the serial oracle the tests below
    // pin it against (which deliberately remains serial).
    use rayon::prelude::*;
    (0..rows).into_par_iter().map(|r| (0..cols).map(|c| exp[r * cols + c] as u128).sum()).collect()
}

/// One requant output element's revealed witness: the quotient `q` (sign + u64
/// magnitude) and the remainder `rem` (sign + u64 magnitude). Field `q` is
/// `fixed_point_to_field(q_sign, q_mag, 0)`; the device returns exactly these.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RequantCell {
    pub q_sign: bool,
    pub q_mag: u64,
    pub rem_sign: bool,
    pub rem_mag: u64,
}

/// softmax requant, kernel-shaped: per output element (row `r = i/cols`),
/// `n_scaled = N[i] << up`, `q = round(n_scaled / D_r)`, `rem = n_scaled − q·D_r`,
/// via the exact integer `round_div_i128` — which ties TOWARD zero, i.e. when
/// `2·rem == ±D_r` the quotient is the one of smaller magnitude. (This doc said
/// "away from zero" and was wrong; `stark::requant_ext::round_div_i128` is the
/// normative statement, and note it is NOT `f64::round`, which ties away.) One thread per
/// element. IS the witness loop of `prove_softmax_requant_matrix_ext`
/// (stark/requant_ext.rs): `q`/`rem` are REVEALED (absorbed), so this removes the
/// per-element host `round_div`, keeping the softmax normalization off the CPU and
/// bit-exact (no f64 division). `numerator_int[i]` is the exact signed i128
/// numerator `N`; `d_int[r]` the per-row denominator `D_r > 0`.
pub fn requant_round_div_model(
    numerator_int: &[i128],
    d_int: &[u128],
    up: u32,
    rows: usize,
    cols: usize,
) -> Vec<RequantCell> {
    requant_round_div_bounded(numerator_int, d_int, up, rows, cols, None)
}

/// `|av|` bound of the head-domain requant (log2): `av` below 2^50 and a shift
/// below 64 keep `av * 2^up` under 2^114, inside the device twin's 128 bits.
pub const REQUANT_AV_LOG2: u32 = 50;
/// The head-domain shift bound: `up` below this.
pub const REQUANT_MAX_UP: u32 = 64;

/// Names the first bound a requant input breaks, or `None`. `av_log2` is the
/// head-domain bound on `|n|` (`None`: only the no-overflow rule of i128).
pub fn requant_refusal(n: i128, d: u128, up: u32, av_log2: Option<u32>) -> Option<&'static str> {
    if d == 0 || d >= 1u128 << 62 {
        return Some("requant refused: row sum is 0 or at least 2^62");
    }
    match av_log2 {
        Some(b) => {
            if up >= REQUANT_MAX_UP {
                return Some("requant refused: shift at least 64");
            }
            if n.unsigned_abs() >= 1u128 << b {
                return Some("requant refused: |av| at least 2^50");
            }
        }
        None => {
            if up >= 127 || n.unsigned_abs() >= 1u128 << (126 - up) {
                return Some("requant refused: numerator times 2^up overflows i128");
            }
        }
    }
    None
}

/// [`requant_round_div_model`] with the head-domain bound (`Some(log2)`).
pub fn requant_round_div_bounded(
    numerator_int: &[i128],
    d_int: &[u128],
    up: u32,
    rows: usize,
    cols: usize,
    av_log2: Option<u32>,
) -> Vec<RequantCell> {
    debug_assert_eq!(numerator_int.len(), rows * cols);
    debug_assert_eq!(d_int.len(), rows);
    // PAR: a pure elementwise integer division over O(H·s^2) (`res.requant`,
    // 16.0 s at the box's L=4 seq 4096, linear in L). Indexed range -> `collect`
    // preserves order; every cell depends only on its own index.
    use rayon::prelude::*;
    (0..rows * cols)
        .into_par_iter()
        .map(|i| {
            let d = d_int[i / cols];
            if let Some(m) = requant_refusal(numerator_int[i], d, up, av_log2) {
                panic!("{m}");
            }
            let di = d as i128;
            let n_scaled = numerator_int[i] << up;
            let qc = crate::stark::requant_ext::round_div_i128(n_scaled, di);
            let r = n_scaled - qc * di;
            if qc.unsigned_abs() >> 64 != 0 {
                panic!("requant refused: |q| at least 2^64");
            }
            RequantCell {
                q_sign: qc < 0,
                q_mag: qc.unsigned_abs() as u64,
                rem_sign: r < 0,
                rem_mag: r.unsigned_abs() as u64,
            }
        })
        .collect()
}

/// Reassemble the field quotient a `RequantCell` reveals: `q = (-1)^sign · mag`
/// (frac 0), the value the requant prover pushes as `SoftmaxRequantProofExt::q`.
pub fn requant_q_field(cell: &RequantCell) -> B {
    wide::fixed_point_to_field::<B>(cell.q_sign, cell.q_mag, 0)
}

/// dsoftmax rowdot, kernel-shaped: per-row `Σ_c p[r,c]·grad_p[r,c]` over Goldilocks,
/// one thread per row. IS the `dot` witness of `prove_dsoftmax_matrix_ext`
/// (stark/train/ext.rs) — the softmax-backward per-row inner product that is
/// revealed and bound. Pure base-field multiply-accumulate.
pub fn gl_rowdot_model(p: &[B], gp: &[B], rows: usize, cols: usize) -> Vec<B> {
    debug_assert_eq!(p.len(), rows * cols);
    debug_assert_eq!(gp.len(), rows * cols);
    (0..rows).map(|r| (0..cols).map(|c| p[r * cols + c] * gp[r * cols + c]).sum()).collect()
}

/// Split a signed i128 into the (lo, hi) u64 halves of its two's-complement bit
/// pattern — the FFI packing the device kernel reconstructs (`(__int128)((u128)hi<<64|lo)`).
pub fn i128_to_lo_hi(v: i128) -> (u64, u64) {
    let u = v as u128;
    (u as u64, (u >> 64) as u64)
}

/// Split a u128 into (lo, hi) u64 — the FFI packing for the requant denominator.
pub fn u128_to_lo_hi(v: u128) -> (u64, u64) {
    (v as u64, (v >> 64) as u64)
}

#[cfg(test)]
mod tests;
