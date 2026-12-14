//! Ozaki-I (integer-slice scheme) for OFF-GRID backward GRADIENTS: exact int8-limb GEMM for operands
//! that decline the small-integer grid.
//!
//! ## The problem this module solves
//!
//! `ozaki_int8::ozaki_int8_gemm` accelerates the witness GEMM on int8 tensor cores
//! by splitting each operand into balanced base-256 limbs — but ONLY when BOTH
//! operands pass `matmul::to_small_ints`, i.e. every entry reads as a small
//! signed integer `m` on a common `2^-s` grid. The forward pass keeps operands
//! there by re-casting each matmul output to fp8/bf16. The BACKWARD pass does
//! not: gradients accumulate products/sums across the contraction without an
//! intervening cast, so their integer numerators grow past the `2^62 = p/4`
//! sign-disjoint window `to_small_ints` needs (see `BACKWARD_OFFGRID_NOTES.md`).
//! Those operands then fall back to the generic field GEMM (`matmul_field`) and
//! cannot run on tensor cores. On real Llama-3.2-1B this is ~69% of the
//! attention backward.
//!
//! ## The escape the notes missed
//!
//! `BACKWARD_OFFGRID_NOTES.md` reasons entirely inside the *signed small-integer*
//! framework: it asks whether the gradient can be read as `±m · 2^-s` with `m`
//! small, and correctly concludes no (the sign is ambiguous past `p/4`, and the
//! numerator is ~63 bits at every scale). But the GEMM does not need a
//! *semantically-signed* small integer — it needs ANY exact integer image of the
//! field element under the ring homomorphism `Z -> F`. Every Goldilocks element
//! `g` has a unique **balanced residue** `g' in (-p/2, p/2]` with `g' ≡ g (mod
//! p)`, and `|g'| ≤ p/2 < 0.5·256^9`, so `g'` decomposes into a BOUNDED number
//! of balanced base-256 int8 limbs — exactly as Ozaki-I wants. Because the
//! recombination happens in the field (`lift(g') = g`), the sign ambiguity that
//! blocks `to_small_ints` is irrelevant: `g'` is only ever an intermediate
//! integer whose field image is `g`.
//!
//! So the off-grid backward gradient GEMM IS tensor-core-able and bit-identical
//! to `matmul_field`. The whole cost is the **slice count**: a full-width
//! Goldilocks residue needs up to 9 balanced int8 limbs (vs 1 for an fp8-sized
//! value), so a gradient×activation GEMM costs `9 · l_b` int8 limb-GEMMs where
//! `l_b` (the on-grid side) is 1–3. That is the number this module measures.
//!
//! ## Relationship to `ozaki_int8`
//!
//! This is a strict generalization of `ozaki_int8_gemm`. `ozaki_int8_gemm` bails to the
//! field path the moment either operand declines `to_small_ints`. Here, a
//! declining operand instead uses its balanced-residue limbs (more limbs, scale
//! `0`), keeping it on the int8 path. On-grid operands still use their compact
//! small-int + `2^-s` form, so the forward case is unchanged and 1-slice.
//! Bit-identical to `matmul_field` by the same ring-homomorphism argument.
//!
//! `src/ozaki_int8.rs` is owned by a parallel branch; nothing here edits it.
//!
//! # BOX RUNBOOK — the int8 limb-GEMM backend (cuBLAS vs the naive WMMA kernel)
//!
//! **The finding this measures.** `res.witness_gemm` is the largest witness leaf,
//! and its GEMM was three private copies of one naive WMMA kernel: one warp per
//! 16×16 output tile, no `__shared__`, A and B reloaded from GLOBAL memory on
//! every k-step. Measured at L=4 seq 4096 it ran the layer GEMMs at `2.46e11`
//! limb-MAC/s — **0.025% of H100 dense int8 peak, ~4000× off** — against a
//! limb-count factor of only 9.5×. It is now ONE entry (`zkml_ozaki_i8_gemm`,
//! cuda/ozaki_int8_gemm.cu) backed by `cublasGemmEx`, with that kernel demoted to
//! the fallback and to the A/B arm.
//!
//! ```text
//! # 0. PRE-FLIGHT — the CONTAINER's limits, not the host's (cost a session, 3×).
//! cat /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max
//! nvidia-smi --query-gpu=name,memory.total --format=csv
//! nvcc --version                       # cuBLAS ships with this toolkit; nothing to install
//!
//! export CARGO_TARGET_DIR="$PWD/target/wmma"
//! export ZKML_CUDA_ARCH=sm_120         # the card in front of you; sm_120 needs CUDA >= 12.8
//!
//! # 1. CORRECTNESS FIRST, on silicon. --test-threads=1: the GPU suite is
//! #    multithread-unsafe. The ungated laptop gate for the same contract is
//! #    `the_device_gemm_layout_is_the_row_major_product_in_both_b_layouts`.
//! cargo test --release --features cuda_kernels --lib -- --test-threads=1 ozaki
//!
//! # 2. THE A/B. Same binary, same shape, ONE env var. Alternate the arms.
//! #    The binary is `resident_sound_inference_bench` — the same one
//! #    `BOX_RUNBOOK_V2` §12.2/§12.3 measure this leaf with. NOT
//! #    `zkml_prove_to_file`: that one builds a SYNTHETIC toy checkpoint, reads
//! #    `ZKML_FF_VARS` (not `ZKML_D_FF_VARS`) and reads no `ZKML_CKPT` at all, so
//! #    this stanza used to run at d_ff=2^3 with a 4-entry vocabulary — a toy
//! #    shape wearing the reference shape's env block, and no unembedding worth
//! #    measuring. (It cost a box session. `env_var_names_in_docs_are_read_by_
//! #    something` in `zkml-reduction/src/runtime.rs` now fails on the spelling
//! #    half of that class.)
//! DIMS="ZKML_D_MODEL_VARS=11 ZKML_D_FF_VARS=13 ZKML_HEAD_VARS=6 \
//!       ZKML_Q_HEADS=32 ZKML_KV_HEADS=8 ZKML_VOCAB_VARS=17"
//! for rep in 1 2 3; do
//!   for arm in 0 1; do
//!     env $DIMS ZKML_LAYERS=16 ZKML_SEQ_VARS=12 ZKML_PROFILE=1 ZKML_CKPT=1 \
//!       ZKML_OZAKI_CUBLAS=$arm ZKML_OZAKI_STATS=1 \
//!       ZKML_LLAMA_ZKLL=/workspace/llama32-1b.zkll \
//!       cargo run --release --features cuda_kernels \
//!       --example resident_sound_inference_bench 2>&1 | tee /tmp/wmma-$arm-$rep.log
//!   done
//! done
//! ```
//!
//! **What to watch, in order:**
//!
//! * `res.witness_gemm` in the `ZKML_PROFILE=1` leaf table. `cublas=1` minus
//!   `cublas=0` IS the GEMM's share of the leaf — the split this branch could not
//!   derive on a laptop, and the number the ceiling below is waiting on.
//! * **`[zkml] cublasGemmEx(int8) status=…` on stderr.** Printed once. It means
//!   cuBLAS refused the call, cuBLAS is now off for the whole process, and the
//!   `cublas=1` arm is a second copy of the `cublas=0` arm. Non-negotiable to
//!   check: otherwise the headline silently becomes a null result.
//! * The dispatch census for `res.witness_gemm`. `launch_failed` there is now
//!   REAL: [`crate::gpu_dispatch::Probe::attempt_fallback`] stops the host-rebuild
//!   arm overwriting the fused arm's failure with `Device`, which is how a nulled
//!   GEMM read as 100% device residency.
//! * **A `host` line with no matching `dev` line under `ZKML_OZAKI_STATS=1` means
//!   the arm nulled and the "GEMM" ran on the CPU.** That instrumentation IS here
//!   ([`stats_enabled`], [`report_gemm_limbs`], emitted from
//!   `gpu_pipeline::witness_gemm_scaled` tagged `host` and from
//!   `gpu_ntt::ozaki_gemm_recombine_resident_dev` tagged `dev`). This bullet used
//!   to say it lived on branch `int8-0826` commit `428380c` and "NOT here"; that
//!   was written before the rebase. `428380c` is not an ancestor of
//!   `share-inference` and never will be — it was replayed as `a456a33`
//!   (**identical `git patch-id`**), which is. Do not conclude from a failed
//!   `git merge-base --is-ancestor 428380c` that the fix is missing; check the
//!   CODE, or the limb table below, which is the behavioural form of the same
//!   question.
//! * GPU memory. The fused resident entry used to `cudaMalloc` all `l_a·l_b` int32
//!   planes at once — `Mp·Np·l_a·l_b·4`, 154.6 GB at the seq-4096 unembedding with
//!   72 limb pairs and still 32.2 GB at 15 — which failed, nulled the arm, and
//!   dropped the "GEMM" onto the host. The pair loop is now CHUNKED
//!   (`ZKML_OZAKI_CHUNK`, unset = a 2 GiB plane budget), so peak is
//!   `dA + dB + chunk·Mp·Np·4 + m·n·8` and the OOM cliff is a bandwidth cost.
//!   Sweep `ZKML_OZAKI_CHUNK=1,2,4` if the leaf looks bandwidth-bound.
//!
//! **The ceiling [D], to be shot at.** Peak here is the sibling's denominator,
//! `9.84e14` limb-MAC/s (H100 dense int8, MAC = 1 op). The leaf is `213 s` [D] at
//! L=16 seq 4096 after the 72→15 limb-pair fix, of which an unknown fraction `X`
//! is the GEMM kernel itself:
//!
//! | cuBLAS fraction of peak | vs 0.025% | the GEMM term `X·213 s` becomes |
//! |---|---|---|
//! | 20% | 800× | `X·0.27 s` |
//! | 40% | 1600× | `X·0.13 s` |
//! | 60% | 2400× | `X·0.09 s` |
//!
//! So under ANY plausible fraction the GEMM term VANISHES and the leaf collapses
//! to `(1−X)·213 s` — the operand decompose (residue + limb split), the recombine
//! and the allocations. Those are bandwidth-bound elementwise passes; the largest
//! is the recombine's `n_pairs·Mp·Np·4` read, ≈64 GB per layer at 15 pairs on the
//! attention scores, ≈0.3 s over 16 layers at 3 TB/s. **The prediction is
//! `res.witness_gemm` → single-digit seconds, and the honest form of it is "the
//! leaf becomes its non-GEMM half, plus ~0.2 s".** Step 2's A/B measures `X`
//! directly, which is why it is the whole runbook.
//!
//! Two shapes that will NOT reach those fractions, worth reading separately if the
//! `gemm.host.ns` histogram is available: the per-head attention GEMMs (`K = 64`,
//! four k-tiles — memory-bound), and any op small enough for the per-pair cuBLAS
//! launch (~5 µs × `l_a·l_b`) to show.
//!
//! **If cuBLAS underperforms:** the next lever is the layout, and half of it is
//! already built. The fused resident arm stages its B planes K-major
//! (`transpose = 1`) so BOTH operands are K-major — the IMMA "TN" form. The two
//! HOST-plane entries (`zkml_ozaki_int8_gemm_batched`,
//! `zkml_ozaki_gemm_recombine_dev`) still pass `b_col_major = 0`, because their
//! planes arrive row-major from the CPU and a device transpose was not worth
//! guessing at. If the two dev arms diverge in efficiency, that is the reason and
//! a device transpose is the fix.

use crate::matmul::{to_small_ints, Matrix};
use ark_ff::PrimeField;
use rayon::prelude::*;

/// True when `ZKML_OZAKI_GRAD` is set — routes the OFF-GRID field GEMM
/// (`matmul::matmul_field`, where the backward gradient matmuls land) through
/// [`ozaki_grad_gemm`], i.e. onto the int8-limb tensor-core path instead of the
/// generic field engine. Bit-identical to `matmul_field` by the ring-homomorphism
/// argument, so the whole model stays argmax==HF / SGD-exact; the GPU inner GEMM
/// is a further opt-in behind `ZKML_OZAKI_GPU` + a CUDA feature. Default off, so
/// the standard path is provably unchanged. The routing is additionally guarded
/// on a ≤64-bit field (Goldilocks) — the balanced-residue decomposition assumes
/// the residue fits i128, so a wide field (e.g. bn254 in the Hyrax tests) never
/// routes even when the flag is set.
pub fn grad_route_enabled() -> bool {
    crate::runtime::flag("ZKML_OZAKI_GRAD")
}

/// True when `ZKML_OZAKI_SCALES` is set — threads the KNOWN operand scale into
/// the two FORWARD witness GEMMs that still pass `None`, so their int8-limb
/// decomposition collapses instead of falling back to the balanced residue.
///
/// # What this is, and why it cannot change a proof
///
/// [`decompose_operand_scaled`] derives its limb count from the DATA
/// (`balanced_limb_count_exact(max_abs)`) *after* applying the scale, and the
/// recombine unconditionally unscales by `2^-(s_a+s_b)`. Both branches are exact
/// integer images under `Z -> F`, so — as that function's own doc-comment states
/// — the recombination is bit-identical to `matmul_field` *regardless of which
/// path each operand took*. **The scale is therefore a PERFORMANCE HINT, not a
/// correctness parameter**: a wrong `s` costs limbs and nothing else (too large
/// and `x·2^s` wraps mod p back to a ~2^62 residue, i.e. exactly the 9 limbs
/// `None` would have used). That is what makes this safe to wire from a laptop
/// that has no GPU to test the device path on.
///
/// # Why it is gated at all, given the above
///
/// Not for soundness — for MEASUREMENT. The win only manifests under
/// `cuda_kernels` on a box (the CPU mirror `matmul_field` ignores scales
/// entirely, so a GPU-free build is byte-identical either way), and the box needs
/// an A/B to attribute it. Default off keeps the standard path provably
/// unchanged.
pub fn forward_scales_enabled() -> bool {
    crate::runtime::flag("ZKML_OZAKI_SCALES")
}

/// True when `ZKML_OZAKI_STATS` is set — every witness GEMM prints one
/// `[OZAKI-STATS]` line with each operand's int8 limb count `l` and the
/// resulting `l_a·l_b` WMMA launch count.
///
/// Pure measurement: nothing it reads feeds a value, a transcript byte or a
/// dispatch decision. It exists because `l_a`/`l_b` were the ONE number in the
/// Ozaki path nobody printed — `gpu_ntt::ozaki_gemm_recombine_resident_dev`
/// binds `out_la`/`out_lb` off the FFI and drops them on the floor — so the
/// launch count driving `res.witness_gemm` was inferred, never read.
///
/// Off ⇒ not one extra scan (the host arm's [`operand_limbs`] call is behind
/// this flag; the device arm only formats integers the kernel already returned).
///
/// # The reading, re-taken on the `share-inference` tip (2026-08-27)
///
/// Laptop, no GPU (so every line is tagged `host`), REAL Llama-3.2-1B
/// checkpoint, REAL widths, `ZKML_LAYERS=1 ZKML_SEQ_VARS=5
/// ZKML_D_MODEL_VARS=11 ZKML_D_FF_VARS=13 ZKML_HEAD_VARS=6 ZKML_Q_HEADS=32
/// ZKML_KV_HEADS=8 ZKML_VOCAB_VARS=17 ZKML_R_FRAC=12`, on
/// `examples/resident_sound_inference_bench`:
///
/// | site | m×k×n | `l_a×l_b`, scales off | `+ ZKML_OZAKI_SCALES=1` |
/// |---|---|---|---|
/// | Q/K/V proj | 32×2048×64 | 2×3 = 6 | 6 |
/// | QKᵀ | 32×64×32 | 2×2 = 4 | 4 |
/// | AV | 32×32×64 | 3×2 = 6 | 6 |
/// | O proj | 32×64×2048 | 9×3 = 27 | 4×3 = **12** |
/// | MLP gate / up | 32×2048×8192 | 3×3 = 9 | 9 |
/// | MLP down | 32×8192×2048 | 4×3 = 12 | 12 |
/// | **unembedding** | 32×2048×131072 | 9×8 = **72** | 5×3 = **15** |
///
/// `fs_prover=38679aad…` and `verified=true` on BOTH arms — which is the gate,
/// not the table: a scale is a performance hint, so the two arms differing in
/// the fingerprint would mean the recombine's unscale is not exact.
///
/// **15, not 27** — i.e. `normed`'s scale is threaded too (`a456a33`, replayed
/// from `int8-0826`'s `428380c`). If the unembedding row of this table ever
/// reads 27 or 72 again, that threading has been lost and the seq-4096 fused
/// arm is back to a `cudaMalloc` no H100 can serve.
pub fn stats_enabled() -> bool {
    crate::runtime::flag("ZKML_OZAKI_STATS")
}

/// `(l, bits)` for one operand under scale policy `scale`: the int8 limb count
/// [`decompose_operand_scaled`] would derive, and the widest magnitude's bit
/// length that fixed it. The O(l·n) plane split is skipped — only the max-abs
/// reduction runs — so this is one pass, not `l` passes.
///
/// `bits` is the number the design conversation is actually about: `l =
/// ceil(bits / ~8)`, so an operand narrowed from 29 bits to 8 drops 4 limbs to
/// 1 and the launch count `l_a·l_b` quadratically with it.
pub fn operand_limbs<F: PrimeField>(evals: &[F], scale: Option<u32>) -> (usize, u32) {
    let max_abs: u128 = match scale {
        Some(s) => {
            let mul = crate::wide::pow2::<F>(s as i32);
            evals.par_iter().map(|x| balanced_residue(&(*x * mul)).unsigned_abs()).max()
        }
        None => evals.par_iter().map(|x| balanced_residue(x).unsigned_abs()).max(),
    }
    .unwrap_or(0);
    (balanced_limb_count_exact(max_abs), 128 - max_abs.leading_zeros())
}

/// One `[OZAKI-STATS]` line. `bits_*` is `None` on the device arm, whose kernel
/// returns the limb counts but not the max-abs they came from (that scalar stays
/// on the GPU) — the limb count is the load-bearing half either way.
///
/// `src` distinguishes the three dispatch arms of
/// [`crate::gpu_pipeline::GpuPipeline::witness_gemm_scaled`], because they do
/// NOT agree: the host-rebuild fallback drops `s_a`/`s_b` entirely and re-probes
/// (see [`decompose_operand_auto`]), so its limb count can be 9 where the device
/// arm's is 3 on the very same operand.
#[allow(clippy::too_many_arguments)]
pub fn report_gemm_limbs(
    src: &str,
    m: usize,
    k: usize,
    n: usize,
    s_a: Option<u32>,
    s_b: Option<u32>,
    l_a: usize,
    l_b: usize,
    bits_a: Option<u32>,
    bits_b: Option<u32>,
) {
    let show = |b: Option<u32>| b.map_or_else(|| "-".to_string(), |v| v.to_string());
    eprintln!(
        "[OZAKI-STATS] {src} m={m} k={k} n={n} | s_a={s_a:?} bits_a={} l_a={l_a} \
         | s_b={s_b:?} bits_b={} l_b={l_b} | launches={} limb_macs={}",
        show(bits_a),
        show(bits_b),
        l_a * l_b,
        (l_a * l_b) as u128 * (m as u128) * (k as u128) * (n as u128),
    );
}

/// The balanced residue of a field element: the unique integer `g'` with
/// `g' ≡ x (mod p)` and `-p/2 < g' ≤ p/2`, returned as `i128`.
///
/// For a field whose modulus fits in 127 bits (Goldilocks is 64-bit) the
/// canonical residue `c ∈ [0, p)` fits `i128`, and the balanced form is `c`
/// when `c ≤ p/2` else `c - p` (which is negative, magnitude `< p/2`). Asserts
/// the field is ≤127-bit so `c` and `c - p` are representable.
pub fn balanced_residue<F: PrimeField>(x: &F) -> i128 {
    let c = canonical_u128::<F>(&x.into_bigint());
    let p = canonical_u128::<F>(&F::MODULUS);
    // p ≤ 2^127 so both c and c-p fit i128; c < p so c fits i128 too.
    if c <= p / 2 {
        c as i128
    } else {
        (c as i128) - (p as i128)
    }
}

/// Assemble the low 128 bits of a little-endian `u64`-limb bigint, asserting all
/// higher limbs are zero (i.e. the value — a residue or the modulus — is < 2^128).
fn canonical_u128<F: PrimeField>(bi: &F::BigInt) -> u128 {
    let limbs: &[u64] = bi.as_ref();
    let lo = limbs.first().copied().unwrap_or(0) as u128;
    let hi = limbs.get(1).copied().unwrap_or(0) as u128;
    debug_assert!(
        limbs.iter().skip(2).all(|&l| l == 0),
        "ozaki_grad supports fields ≤128-bit (Goldilocks is 64-bit); wider field has nonzero high limbs"
    );
    lo | (hi << 64)
}

/// Digit count that holds every Goldilocks balanced residue (`|x| <= p/2`).
pub const FIXED_LIMBS_CAP: usize = 9;

#[cfg(test)]
thread_local! {
    static FIXED_LIMBS_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// TEST-ONLY, THREAD-LOCAL override of [`fixed_limbs`] (its env read is cached). RAII.
#[cfg(test)]
pub(crate) struct FixedLimbsOverride(Option<bool>);

#[cfg(test)]
impl FixedLimbsOverride {
    pub(crate) fn set(v: bool) -> Self {
        FixedLimbsOverride(FIXED_LIMBS_OVERRIDE.with(|c| c.replace(Some(v))))
    }
}

#[cfg(test)]
impl Drop for FixedLimbsOverride {
    fn drop(&mut self) {
        FIXED_LIMBS_OVERRIDE.with(|c| c.set(self.0));
    }
}

/// Hiding on (any `ZKML_HIDE` class, profile included) or `ZKML_OZAKI_FIXED`:
/// the device digit GEMMs run on a digit count fixed by public data, so the
/// launch list does not depend on the witness (T-SC1). Zero digit planes
/// change no value.
pub fn fixed_limbs() -> bool {
    #[cfg(test)]
    if let Some(v) = FIXED_LIMBS_OVERRIDE.with(|c| c.get()) {
        return v;
    }
    static F: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *F.get_or_init(|| {
        zkml_reduction::runtime::flag("ZKML_OZAKI_FIXED")
            || zkml_reduction::privacy_profile::var("ZKML_HIDE")
                .map(|v| v.split(',').map(str::trim).any(|t| !t.is_empty() && t != "0"))
                .unwrap_or(false)
    })
}

/// Smallest `L` such that every `|x| ≤ max_abs` is representable in `L` balanced
/// base-256 digits (each in `[-128, 127]`). Unlike `ozaki_int8::balanced_limb_count`
/// this is EXACT at the top of the range: `L` digits cover
/// `[-128·B, 127·B]` with `B = (256^L - 1)/255`, whose positive tip
/// `127·(256^L-1)/255 ≈ 0.498·256^L` is slightly below `256^L/2`. That gap is
/// why a Goldilocks residue (`|g'| ≤ p/2 ≈ 0.5·2^64`) needs 9, not 8, limbs.
pub fn balanced_limb_count_exact(max_abs: u128) -> usize {
    if max_abs == 0 {
        return 1;
    }
    let mut l = 1usize;
    loop {
        // Max magnitude representable by `l` balanced base-256 digits: the
        // most-negative digit is -128, most-positive 127, so the widest
        // magnitude is 128·(256^l - 1)/255 (the negative side is the binding
        // one). Use i128 arithmetic; guard against overflow at large l.
        let span = balanced_span(l);
        if (max_abs as i128) <= span {
            return l;
        }
        l += 1;
    }
}

/// `127·(256^l - 1)/255` as i128 — the largest magnitude guaranteed representable
/// by a balanced base-256 `l`-digit number FOR EITHER SIGN. The range is the
/// asymmetric `[-128·B, +127·B]` with `B = (256^l-1)/255`; the POSITIVE tip
/// `127·B` is the binding limit for "does every `|x| ≤ max_abs` fit", so we key
/// off 127, not 128 (keying off 128 would wrongly admit e.g. `+128` at l=1).
fn balanced_span(l: usize) -> i128 {
    // 256^l - 1 = sum_{i<l} 255·256^i, so 127·(256^l-1)/255 = 127·sum 256^i.
    let mut acc: i128 = 0;
    let mut pow: i128 = 1;
    for _ in 0..l {
        acc += 127 * pow;
        pow = pow.saturating_mul(256);
    }
    acc
}

/// Decompose `x` into exactly `l` balanced base-256 limbs (little-endian), each
/// digit in `[-128, 127]`. Exact: `x == Σ_i out[i] · 256^i`. `l` must be large
/// enough (see `balanced_limb_count_exact`), else the trailing debug-assert trips.
fn to_balanced_limbs_i128(mut x: i128, l: usize) -> Vec<i8> {
    let mut out = Vec::with_capacity(l);
    for _ in 0..l {
        let mut d = x.rem_euclid(256); // 0..=255
        if d >= 128 {
            d -= 256; // map to -128..=127
        }
        out.push(d as i8);
        x = (x - d) / 256; // exact: x ≡ d (mod 256)
    }
    debug_assert_eq!(x, 0, "{l} balanced base-256 limbs insufficient for value");
    out
}

/// The `i`-th balanced base-256 digit of `x` (digit in `[-128, 127]`), without
/// materializing lower limbs.
fn nth_balanced_limb(mut x: i128, i: usize) -> i8 {
    for _ in 0..i {
        let mut d = x.rem_euclid(256);
        if d >= 128 {
            d -= 256;
        }
        x = (x - d) / 256;
    }
    let mut d = x.rem_euclid(256);
    if d >= 128 {
        d -= 256;
    }
    d as i8
}

fn i128_to_field<F: PrimeField>(v: i128) -> F {
    if v >= 0 {
        F::from(v as u128)
    } else {
        -F::from(v.unsigned_abs())
    }
}

/// One operand's int8-limb decomposition for the Ozaki recombination.
struct Operand {
    /// `l` balanced base-256 digit planes, each the length of the operand
    /// (little-endian across planes; `planes[i][k]` is the i-th digit of entry k).
    planes: Vec<Vec<i8>>,
    /// The `2^-scale` factor to divide back out after recombination.
    scale: u32,
    /// Whether the operand declined the small-int grid (used the balanced-residue
    /// path) — the "gradient" case.
    off_grid: bool,
}

impl Operand {
    /// Append zero digit planes up to `l` (the value is unchanged).
    fn pad_to(&mut self, l: usize) {
        let n = self.planes.first().map_or(0, Vec::len);
        while self.planes.len() < l {
            self.planes.push(vec![0i8; n]);
        }
    }

    fn limbs(&self) -> usize {
        self.planes.len()
    }
}

/// Decompose an operand into int8 limb planes given an explicit scale policy.
///
/// - `Some(s)` — an ON-GRID operand (weight / activation) whose values live on a
///   KNOWN `2^-s` dyadic grid. Multiplying by `2^s` yields small signed integers
///   (fp8: `|m| ≤ 480<<9`, bf16 similar), whose balanced residue is the small
///   integer itself → few limbs. The prover ALWAYS knows these scales
///   structurally (fp8 is the fixed `2^-9` grid, bf16/activation scales are
///   tracked), so this is the realistic on-grid path.
/// - `None` — an OFF-GRID operand (gradient) with no recoverable dyadic scale.
///   Uses the balanced residue `g' ∈ (-p/2, p/2]` directly → up to 9 balanced
///   int8 limbs, scale `0` (the residue IS the field value, `lift(g') = g`).
///
/// Both cases are exact integer images under `Z -> F`, so the recombination is
/// bit-identical to `matmul_field` regardless of which path each operand took.
///
/// NOTE (Goldilocks): scale recovery by *probing* (`to_small_ints`) is
/// unreliable on a 64-bit field — a value "fits 62 bits" spuriously ~1/2 the
/// time at any scale, so the probe frequently stops at a spurious `s=0` with
/// full-width integers (measured: fp8 data → max_abs ≈ 2^62 → 8-9 limbs). That
/// is still bit-exact but inflates the slice count, which is why the honest
/// on-grid count comes from the KNOWN scale, not the probe.
fn decompose_operand_scaled<F: PrimeField>(evals: &[F], scale: Option<u32>) -> Operand {
    match scale {
        Some(s) => {
            let mul = crate::wide::pow2::<F>(s as i32);
            let ints: Vec<i128> =
                evals.par_iter().map(|x| balanced_residue(&(*x * mul))).collect();
            let max_abs = ints.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
            let l = balanced_limb_count_exact(max_abs);
            Operand { planes: split_planes_i128(&ints, l), scale: s, off_grid: false }
        }
        None => {
            let res: Vec<i128> = evals.par_iter().map(balanced_residue).collect();
            let max_abs = res.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
            let l = balanced_limb_count_exact(max_abs);
            Operand { planes: split_planes_i128(&res, l), scale: 0, off_grid: true }
        }
    }
}

/// Auto scale policy for the convenience GEMM: use `to_small_ints` when it
/// recovers a grid, else the off-grid balanced-residue path. Bit-exact always,
/// but on Goldilocks the recovered scale may be spurious (see
/// `decompose_operand_scaled`), so slice counts from this path can over-count
/// on-grid operands. Prefer the `_scaled` entry point with known scales for
/// honest slice-count measurement.
fn decompose_operand_auto<F: PrimeField>(evals: &[F]) -> Operand {
    match to_small_ints(evals) {
        Some((ints, max_abs, s)) => {
            let l = balanced_limb_count_exact(max_abs as u128);
            let ints: Vec<i128> = ints.into_iter().map(|v| v as i128).collect();
            Operand { planes: split_planes_i128(&ints, l), scale: s, off_grid: false }
        }
        None => decompose_operand_scaled(evals, None),
    }
}

/// Split a flat integer slice into `l` balanced base-256 digit planes.
fn split_planes_i128(ints: &[i128], l: usize) -> Vec<Vec<i8>> {
    let mut planes = vec![vec![0i8; ints.len()]; l];
    for (i, plane) in planes.iter_mut().enumerate() {
        plane
            .par_iter_mut()
            .zip(ints.par_iter())
            .for_each(|(slot, &x)| *slot = nth_balanced_limb(x, i));
    }
    planes
}

/// Flatten `l` digit planes into ONE contiguous plane-major `i8` buffer
/// (`out[i·n .. (i+1)·n]` is plane `i`), so the whole operand uploads in a single
/// device transfer for the batched limb GEMM. Planes must be equal length.
fn flatten_planes(planes: &[Vec<i8>]) -> Vec<i8> {
    let n = planes.first().map(|p| p.len()).unwrap_or(0);
    let mut out = vec![0i8; planes.len() * n];
    out.par_chunks_mut(n).zip(planes.par_iter()).for_each(|(dst, src)| {
        dst.copy_from_slice(src);
    });
    out
}

/// Router for the OFF-GRID gradient GEMM: run ALL `l_a·l_b` `int8×int8→int32`
/// limb-pair products in one shot, returning the `l_a·l_b` output planes
/// contiguous plane-major (pair `(i,j)` at `(i·l_b + j)·n_i·n_j`).
///
/// Under a CUDA feature (+ size gate) this is ONE `ozaki_int8_gemm_batched`
/// device call: the `l_a` (up to 9, for a full-width gradient) × `l_b` limb
/// planes upload ONCE, the tensor-core GEMMs run back-to-back on one stream, and
/// the whole output downloads with ONE sync — the launch that moves the ~69%-of-
/// attention-backward off-grid gradient GEMM off `matmul_field` (the ~424× CPU
/// tax) onto int8 tensor cores. `ZKML_OZAKI_GPU=0` forces the CPU mirror (A/B
/// calibration); tiny GEMMs (the lib tests) stay on the CPU where launch
/// overhead would dominate. Falls back to the CPU mirror on any CUDA error, so
/// the laptop tests gate exactness bit-for-bit against the device path.
fn limb_gemm_batched(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    n_i: usize,
    n_k: usize,
    n_j: usize,
) -> Vec<i32> {
    limb_gemm_batched_dev(a_planes, l_a, b_planes, l_b, n_i, n_k, n_j)
        .unwrap_or_else(|| limb_gemm_batched_cpu(a_planes, l_a, b_planes, l_b, n_i, n_k, n_j))
}

/// Is the DEVICE arm elected for this shape? `ZKML_OZAKI_GPU=0` forces the CPU
/// mirror (A/B calibration), any other value forces the device, unset falls back
/// to a size gate so tiny GEMMs (the lib tests) stay where launch overhead would
/// dominate. **Unset is therefore a MIXED arm** — always set it explicitly, in
/// both directions (BOX_WORKLIST_OZAKI.md §c).
///
/// Shared by both device arms so the census cannot see one elected and the other
/// not (`fix-one-grep-for-siblings`).
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
fn device_arm_elected(n_i: usize, n_k: usize, n_j: usize) -> bool {
    match std::env::var("ZKML_OZAKI_GPU").ok().as_deref() {
        Some("0") => false,
        Some(_) => true,
        None => n_i * n_k * n_j >= (1 << 15),
    }
}

/// **THE Ozaki device dispatch site**, registered in the residency census as
/// `sub.ozaki.limb_gemm`. `None` = the device arm was not elected, or it was and
/// the launch failed — in which case the FFI return code is now recorded on the
/// probe, printed once, and named in the `ZKML_REQUIRE_RESIDENCY` abort.
///
/// It used to carry the census EXEMPTION marker, on the grounds that
/// the RESIDENT Ozaki caller is the registered `res.witness_gemm` site. That
/// reasoning was wrong in the way that matters: the resident site is not on the
/// `ZKML_OZAKI` / `ZKML_OZAKI_GRAD` code path at all, so those arms had no probe
/// and their silent CPU fall-through was invisible. On 2026-08-17 a whole box
/// session measured the CPU mirror in all five arms because of it.
///
/// The probe is constructed INSIDE the `use_gpu` branch on purpose: reaching the
/// site then means the device arm was elected, so holding it to
/// `ZKML_REQUIRE_RESIDENCY=1` cannot abort a run that never asked for the GPU.
#[allow(unused_variables)]
pub(crate) fn limb_gemm_batched_dev(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    n_i: usize,
    n_k: usize,
    n_j: usize,
) -> Option<Vec<i32>> {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if device_arm_elected(n_i, n_k, n_j) {
            let mut probe = crate::gpu_dispatch::Probe::new("sub.ozaki.limb_gemm");
            match crate::gpu_ntt::ozaki_int8_gemm_batched(
                a_planes, l_a, b_planes, l_b, n_i, n_k, n_j,
            ) {
                Ok(p) => {
                    probe.hit();
                    return Some(p);
                }
                Err(rc) => probe.launch_failed_rc(rc),
            }
        }
    }
    None
}

/// CPU mirror of the batched limb GEMM: the exact host-side reference the WMMA
/// batched device call reproduces bit-for-bit. `a_planes` is `l_a` planes of
/// `n_i×n_k`, `b_planes` is `l_b` planes of `n_k×n_j` (both contiguous
/// plane-major, row-major within a plane); output is `l_a·l_b` planes of `n_i×n_j`
/// plane-major. Each limb-pair accumulates in i64 and asserts it fits the int32
/// tensor-core output.
///
/// **Parallelised over OUTPUT ROWS, not over limb pairs.** It used to be
/// `out.par_chunks_mut(plane)`, which yields `l_a·l_b` chunks — nine of them on
/// a 22-vCPU box, against the thousands `matmul_field`'s `(0..n_i)` gives. That
/// is the whole of the measured "+10% core-seconds for +67% wall" on the grad
/// route (OZAKI_MEASURED.md): the mirror was barely doing more work, it was
/// doing it on a third of the cores. Chunking by `n_j` instead makes the unit of
/// work one output row of one pair — `l_a·l_b·n_i` of them — and `for_each_init`
/// hoists the i64 accumulator out of the inner loop, where it was a heap
/// allocation per row.
pub(crate) fn limb_gemm_batched_cpu(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    n_i: usize,
    n_k: usize,
    n_j: usize,
) -> Vec<i32> {
    let a_sz = n_i * n_k;
    let b_sz = n_k * n_j;
    let mut out = vec![0i32; l_a * l_b * n_i * n_j];
    out.par_chunks_mut(n_j).enumerate().for_each_init(
        || vec![0i64; n_j],
        |row, (idx, slot)| {
            let (pair, ii) = (idx / n_i, idx % n_i);
            let a = &a_planes[(pair / l_b) * a_sz..(pair / l_b + 1) * a_sz];
            let b = &b_planes[(pair % l_b) * b_sz..(pair % l_b + 1) * b_sz];
            row.fill(0);
            for k in 0..n_k {
                let a_ik = a[k + ii * n_k] as i64;
                if a_ik == 0 {
                    continue;
                }
                for (jj, r) in row.iter_mut().enumerate() {
                    *r += a_ik * b[jj + k * n_j] as i64;
                }
            }
            for (jj, &v) in row.iter().enumerate() {
                debug_assert!(
                    v >= i32::MIN as i64 && v <= i32::MAX as i64,
                    "limb-pair accumulation {v} overflows int32 tensor-core output"
                );
                slot[jj] = v as i32;
            }
        },
    );
    out
}

/// The measured cost of one `ozaki_grad_gemm`, for the slice-count economics.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SliceReport {
    /// int8 limbs the `a` operand decomposed into.
    pub l_a: usize,
    /// int8 limbs the `b` operand decomposed into.
    pub l_b: usize,
    /// `a` used the off-grid (balanced-residue / gradient) path.
    pub a_off_grid: bool,
    /// `b` used the off-grid path.
    pub b_off_grid: bool,
    /// Total int8×int8→int32 limb-pair GEMMs = `l_a · l_b`.
    pub limb_gemms: usize,
    /// Largest `|accumulator|` over all limb GEMMs (int32-sufficiency witness).
    /// **`-1` = not measured**: the fused device arm recombines on the GPU, so
    /// the int32 planes never come back to be scanned. Only `ozaki_grad_gemm`
    /// (the production route) takes that arm; `ozaki_grad_gemm_report` and
    /// `_scaled`, the measurement entries, keep the plane path and the witness.
    pub max_abs_accum: i64,
    /// Accumulator bit-width actually needed: `ceil(log2(max_abs_accum))+1`.
    pub accum_bits: u32,
}

/// Exact int8-limb GEMM `C = A·B` (`a` is `n_i×n_k`, `b` is `n_k×n_j`, contraction
/// over `k`) that keeps OFF-GRID gradient operands on the int8 limb path via
/// balanced-residue decomposition instead of falling back to `matmul_field`.
///
/// Bit-identical to `matmul_field` by the ring-homomorphism argument (see module
/// docs): both operands map to exact integer images, the limb-pair products
/// recombine in the field, and the `2^-(s_a+s_b)` unscale is a field identity.
pub fn ozaki_grad_gemm<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Matrix<F> {
    // `true`: the production route may take the FUSED device arm (chunked GEMM +
    // on-device recombine). It gives up the SliceReport's accumulator witness,
    // which is why the two measurement entries below pass `false`.
    gemm_inner(a, decompose_operand_auto(&a.evals), b, decompose_operand_auto(&b.evals), true).0
}

/// Like `ozaki_grad_gemm` but also returns the measured [`SliceReport`]. Uses
/// auto scale detection (see `decompose_operand_auto` caveats on Goldilocks).
pub fn ozaki_grad_gemm_report<F: PrimeField>(
    a: &Matrix<F>,
    b: &Matrix<F>,
) -> (Matrix<F>, SliceReport) {
    gemm_inner(a, decompose_operand_auto(&a.evals), b, decompose_operand_auto(&b.evals), false)
}

/// The honest-measurement GEMM: the caller supplies each operand's KNOWN dyadic
/// scale (`Some(s)` for on-grid weights/activations, `None` for off-grid
/// gradients). This is the realistic prover configuration and gives the true
/// slice count (fp8 activation → 1 limb, gradient → 9 limbs). Bit-identical to
/// `matmul_field`.
pub fn ozaki_grad_gemm_scaled<F: PrimeField>(
    a: &Matrix<F>,
    s_a: Option<u32>,
    b: &Matrix<F>,
    s_b: Option<u32>,
) -> (Matrix<F>, SliceReport) {
    gemm_inner(a, decompose_operand_scaled(&a.evals, s_a), b, decompose_operand_scaled(&b.evals, s_b), false)
}

fn gemm_inner<F: PrimeField>(
    a: &Matrix<F>,
    oa: Operand,
    b: &Matrix<F>,
    ob: Operand,
    fused_device: bool,
) -> (Matrix<F>, SliceReport) {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    let n_i = 1usize << a.n_row_vars;
    let n_k = 1usize << a.n_col_vars;
    let n_j = 1usize << b.n_col_vars;

    let (l_a, l_b) = (oa.limbs(), ob.limbs());

    // ONE batched limb GEMM over all l_a·l_b pairs: on the GPU a single
    // upload/launch/sync (buffers reused across pairs); the CPU mirror produces
    // the SAME plane-major buffer, so exactness gates on the laptop.
    let a_planes = flatten_planes(&oa.planes);
    let b_planes = flatten_planes(&ob.planes);
    let unscale_exp = -((oa.scale + ob.scale) as i32);

    // FUSED DEVICE ARM — fix-one-grep-for-siblings: the grad route runs the SAME
    // `limb_gemm_batched` + host `recombine_planes_cpu` plumbing Ozaki-I does,
    // so it materialises the whole plane block too. Its layer outputs are 16x
    // narrower than the head's, which is why it wins anyway; but its `W' claims`
    // phase was caught at 9 851 MiB in two of three box reps
    // (OZAKI_HEAD_BWD_DECOMP.md §8.2), so it needs the chunking as well.
    if fused_device {
        if let Some(c) = gemm_recombine_planes_dev::<F>(
            &a_planes, l_a, &b_planes, l_b, n_i, n_k, n_j, unscale_exp,
        ) {
            let report = SliceReport {
                l_a,
                l_b,
                a_off_grid: oa.off_grid,
                b_off_grid: ob.off_grid,
                limb_gemms: l_a * l_b,
                max_abs_accum: -1, // not measured: the planes stayed on device
                accum_bits: 0,
            };
            return (Matrix::new(c, a.n_row_vars, b.n_col_vars), report);
        }
    }
    let out = limb_gemm_batched(&a_planes, l_a, &b_planes, l_b, n_i, n_k, n_j);
    let plane = n_i * n_j;
    // The int32-sufficiency witness: max |final accumulator| over all pairs
    // equals the max |output entry| (accumulation is monotone in the CPU/WMMA
    // reference; every output already fits int32 by the limb bound).
    let max_abs_accum = out
        .par_iter()
        .map(|&v| (v as i64).unsigned_abs())
        .max()
        .unwrap_or(0) as i64;

    // C_field = Σ_{i,j} 2^(8(i+j)) · lift(A_i·B_j), then × 2^-(s_a+s_b). This is
    // the SAME field recombine the device kernel (`gpu_ntt::ozaki_gemm_recombine_gpu`)
    // runs; it is factored into `recombine_planes_cpu` so the device path and this
    // host reference share one bit-exact formula (the box caught a sign bug here).
    let c = recombine_planes_cpu::<F>(&out, l_a, l_b, n_i, n_j, unscale_exp);

    let accum_bits = if max_abs_accum == 0 {
        0
    } else {
        (64 - (max_abs_accum as u64).leading_zeros()) + 1 // magnitude bits + sign
    };
    let report = SliceReport {
        l_a,
        l_b,
        a_off_grid: oa.off_grid,
        b_off_grid: ob.off_grid,
        limb_gemms: l_a * l_b,
        max_abs_accum,
        accum_bits,
    };
    (Matrix::new(c, a.n_row_vars, b.n_col_vars), report)
}

// ===========================================================================
// GPU-residency Stage 1 (task long-pole): the recombine INPUTS + the shared
// host recombine oracle, so the on-device Ozaki GEMM+recombine
// (`gpu_ntt::ozaki_gemm_recombine_gpu`) and this host reference are one bit-exact
// formula, and the witness tensor can be produced RESIDENT (no int32→host memcpy).
// ===========================================================================

/// The host recombine — `C_field = (Σ_{i,j} 2^(8(i+j))·lift(planes[i,j])) · 2^unscale_exp`
/// — over the plane-major int32 limb-pair GEMM output (`planes` is `l_a·l_b`
/// planes of `n_i×n_j`, pair `(i,j)` at `(i·l_b + j)·n_i·n_j`). This is EXACTLY
/// the field arithmetic `gpu_ntt::ozaki_gemm_recombine_gpu` performs on device
/// (over Goldilocks); sharing it here keeps the CPU oracle and the device kernel
/// bit-identical. Bit-exact vs `matmul_field` by the ring-homomorphism argument.
///
/// **ONE pass over the output, not `l_a·l_b + 1` of them.** The old shape ran a
/// full parallel read-modify-write sweep of `c` per limb pair and then another
/// for the unscale — up to 82 output-sized sweeps and 82 rayon join barriers
/// where the engine it replaces makes one. Folding `2^unscale_exp` into the
/// per-pair shift is a field identity (`(Σ xₚ·sₚ)·u == Σ xₚ·(sₚ·u)`), and the
/// summation order over pairs is unchanged, so this is bit-for-bit the same
/// value the device recombine produces.
pub(crate) fn recombine_planes_cpu<F: PrimeField>(
    planes: &[i32],
    l_a: usize,
    l_b: usize,
    n_i: usize,
    n_j: usize,
    unscale_exp: i32,
) -> Vec<F> {
    let plane = n_i * n_j;
    debug_assert_eq!(planes.len(), l_a * l_b * plane);
    let shifts = pair_shifts::<F>(l_a, l_b, unscale_exp);
    (0..plane)
        .into_par_iter()
        .map(|idx| {
            let mut acc = F::zero();
            for (p, shift) in shifts.iter().enumerate() {
                acc += i128_to_field::<F>(planes[p * plane + idx] as i128) * shift;
            }
            acc
        })
        .collect()
}

/// `2^(8(i+j) + unscale_exp)` for every limb pair, plane-major (`i` outer).
/// Hoisted out of the hot loop because `wide::pow2` is not free — it was
/// recomputed once per pair per sweep, and it is shared by both recombines.
pub(crate) fn pair_shifts<F: PrimeField>(l_a: usize, l_b: usize, unscale_exp: i32) -> Vec<F> {
    (0..l_a)
        .flat_map(|i| (0..l_b).map(move |j| 8 * (i + j) as i32))
        .map(|e| crate::wide::pow2::<F>(e + unscale_exp))
        .collect()
}

/// The device recombine's INPUTS, built from two operands' limb decompositions:
/// contiguous plane-major int8 buffers + the per-pair shift exponents
/// (`shifts[i·l_b + j] = 8·(i+j)`) + the `2^unscale_exp = 2^-(s_a+s_b)` unscale.
/// This is exactly the argument tuple `gpu_ntt::ozaki_gemm_recombine_gpu` /
/// `ozaki_gemm_recombine_restrict_dev` take, so the resident path builds it once
/// and the int8 GEMM + recombine then run entirely on device.
pub(crate) struct RecombinePlan {
    pub a_planes: Vec<i8>,
    pub l_a: usize,
    pub b_planes: Vec<i8>,
    pub l_b: usize,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    /// `shifts[i·l_b + j] = 8·(i+j)` (the device kernel's per-pair 2^shift exponent).
    pub shifts: Vec<i32>,
    /// `-(s_a + s_b)` — the final `2^` unscale exponent.
    pub unscale_exp: i32,
}

impl RecombinePlan {
    /// The plane-major shift table for `(l_a, l_b)`.
    fn shift_table(l_a: usize, l_b: usize) -> Vec<i32> {
        let mut s = Vec::with_capacity(l_a * l_b);
        for i in 0..l_a {
            for j in 0..l_b {
                s.push(8 * (i + j) as i32);
            }
        }
        s
    }
}

/// Build the [`RecombinePlan`] for `a·b` with AUTO scale detection (the same
/// decomposition `ozaki_grad_gemm` uses): on-grid operands take their compact
/// `2^-s` int form, off-grid operands their balanced-residue limbs. Always
/// succeeds for a ≤64-bit field (Goldilocks); the recombine of its int8 GEMM is
/// bit-identical to `matmul_field`/`ozaki_grad_gemm`.
pub(crate) fn recombine_plan_auto<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> RecombinePlan {
    let mut oa = decompose_operand_auto(&a.evals);
    let mut ob = decompose_operand_auto(&b.evals);
    if fixed_limbs() {
        oa.pad_to(FIXED_LIMBS_CAP);
        ob.pad_to(FIXED_LIMBS_CAP);
    }
    let (l_a, l_b) = (oa.limbs(), ob.limbs());
    RecombinePlan {
        a_planes: flatten_planes(&oa.planes),
        l_a,
        b_planes: flatten_planes(&ob.planes),
        l_b,
        m: 1usize << a.n_row_vars,
        k: 1usize << a.n_col_vars,
        n: 1usize << b.n_col_vars,
        shifts: RecombinePlan::shift_table(l_a, l_b),
        unscale_exp: -((oa.scale + ob.scale) as i32),
    }
}

/// FULL-GPU-RESIDENT witness GEMM (task long-pole). Runs the Ozaki int8 limb
/// GEMM AND the limb-recombine ENTIRELY on device
/// (`gpu_ntt::ozaki_gemm_recombine_gpu`) — the O(l_a·l_b·m·n) int32 planes NEVER
/// memcpy to host and the recombine field-arith runs on device — so the witness
/// tensor is returned as a device-resident [`crate::gpu_ntt::GpuMatrix`] the
/// downstream restrict consumes in place (see
/// `gpu_ntt::ozaki_gemm_recombine_restrict_dev`). Guarded to a ≤64-bit field
/// (the device recombine is Goldilocks-specific). `None` on a wide field or any
/// CUDA error → the caller keeps the CPU path. Bit-exact vs `matmul_field`
/// (gated on the box; the CPU oracle is `recombine_planes_cpu`).
///
/// This is the box-compile draft: it cannot be compiled without `cuda_kernels`
/// (no GPU locally), so its math is gated on the laptop via the shared
/// `recombine_planes_cpu` oracle in `resident::spine::witness` + this module's tests.
#[cfg(feature = "cuda_kernels")]
pub fn ozaki_gemm_recombine_resident<F: PrimeField>(
    a: &Matrix<F>,
    b: &Matrix<F>,
) -> Option<crate::gpu_ntt::GpuMatrix> {
    assert_eq!(a.n_col_vars, b.n_row_vars, "contraction dimension mismatch");
    if F::MODULUS_BIT_SIZE > 64 {
        return None; // device recombine is Goldilocks-only
    }
    let plan = recombine_plan_auto(a, b);
    // ZKML-DISPATCH-UNREGISTERED: as above — the host-matrix recombine, reached from
    // `res.witness_gemm`'s non-resident fallback, which is the probed site.
    crate::gpu_ntt::ozaki_gemm_recombine_gpu(
        &plan.a_planes,
        plan.l_a,
        &plan.b_planes,
        plan.l_b,
        plan.m,
        plan.k,
        plan.n,
        &plan.shifts,
        plan.unscale_exp,
    )
    .ok()
}

/// **THE FUSED Ozaki device arm** — the chunked int8 limb GEMM AND the field
/// recombine on device, from planes the caller has ALREADY decomposed. Returns
/// the recombined `n_i×n_j` witness downloaded as `Vec<F>`; `None` = not
/// elected, wide field, or launch failed.
///
/// Two things it fixes over `limb_gemm_batched_dev` + `recombine_planes_cpu`,
/// both measured at the head backward's `grad_w_unemb` (m=2048, k=512,
/// n=131072, 35 limb pairs — OZAKI_HEAD_BWD_DECOMP.md §4):
///
/// * the `l_a·l_b` int32 planes are never all resident (36.8 GiB), the kernel
///   walks them in chunks and accumulates into one field buffer;
/// * they never cross the bus either — 35 GiB of pageable D2H into a
///   freshly-faulted `vec![0i32; …]`, plus 35 GiB read back by the host
///   recombine, to produce 2 GiB of witness.
///
/// Same census site as the plane-returning arm (`sub.ozaki.limb_gemm`) and the
/// same `ZKML_OZAKI_GPU` election, so `ZKML_REQUIRE_RESIDENCY` still holds it
/// and a failed launch still prints its FFI rc instead of becoming a silent CPU
/// timing. Bit-identical to the CPU mirrors (the chunked accumulation's CPU
/// model is `tests::recombine_planes_chunked_cpu`).
#[allow(unused_variables, clippy::too_many_arguments)]
pub(crate) fn gemm_recombine_planes_dev<F: PrimeField>(
    a_planes: &[i8],
    l_a: usize,
    b_planes: &[i8],
    l_b: usize,
    n_i: usize,
    n_k: usize,
    n_j: usize,
    unscale_exp: i32,
) -> Option<Vec<F>> {
    #[cfg(feature = "cuda_kernels")]
    {
        if F::MODULUS_BIT_SIZE > 64 {
            return None; // the device recombine is Goldilocks-only
        }
        if !device_arm_elected(n_i, n_k, n_j) {
            return None;
        }
        let shifts = RecombinePlan::shift_table(l_a, l_b);
        let mut probe = crate::gpu_dispatch::Probe::new("sub.ozaki.limb_gemm");
        match crate::gpu_ntt::ozaki_gemm_recombine_gpu(
            a_planes, l_a, b_planes, l_b, n_i, n_k, n_j, &shifts, unscale_exp,
        ) {
            Ok(gm) => {
                probe.hit();
                let u = gm.download_u64().ok()?;
                return Some(u.into_iter().map(F::from).collect());
            }
            Err(rc) => probe.launch_failed_rc(rc),
        }
    }
    None
}

/// Resident witness GEMM with a host download (Stage-2 "returns-host-first"
/// validation for the `matmul.rs` chokepoints): the int8 GEMM + recombine run on
/// device via [`ozaki_gemm_recombine_resident`], then the recombined Goldilocks
/// tensor is downloaded and re-embedded as `Matrix<F>`. The TRUE residency win
/// (feeding the resident handle straight into the restrict with no download) is
/// `gpu_ntt::ozaki_gemm_recombine_restrict_dev`, which the integrator threads
/// into the per-layer resident chain. `None` → the caller keeps its CPU path.
#[cfg(feature = "cuda_kernels")]
pub fn gemm_resident<F: PrimeField>(a: &Matrix<F>, b: &Matrix<F>) -> Option<Matrix<F>> {
    let gm = ozaki_gemm_recombine_resident(a, b)?;
    let u = gm.download_u64().ok()?;
    // The device buffer is canonical Goldilocks u64; F is ≤64-bit here (asserted
    // above), so `F::from` is the identity embedding.
    let evals: Vec<F> = u.into_iter().map(F::from).collect();
    Some(Matrix::new(evals, a.n_row_vars, b.n_col_vars))
}

/// Non-CUDA build: no device path, so the resident witness GEMM is a no-op that
/// keeps the caller on the CPU path (default build byte-identical).
#[cfg(not(feature = "cuda_kernels"))]
pub fn gemm_resident<F: PrimeField>(_a: &Matrix<F>, _b: &Matrix<F>) -> Option<Matrix<F>> {
    None
}

// ===========================================================================
// DEVICE-HANDLE-INPUT operand decompose (the residency LINCHPIN).
//
// PROBLEM: `ozaki_gemm_recombine_resident` (above) rebuilds `RecombinePlan` from
// HOST `Matrix<F>` — `recombine_plan_auto` calls `decompose_operand_scaled` /
// `decompose_operand_auto` over `a.evals`/`b.evals`, so the int8 planes are built
// on the CPU and RE-UPLOADED every call. When the operand is ALREADY a resident
// `GpuMatrix` (the prior spine op's output, canonical-u64 Goldilocks), that
// re-upload defeats residency (the INVARIANT: no O(2ⁿ) buffer re-crosses the bus).
//
// FIX: decompose the operand into its int8 balanced-residue limb planes ON DEVICE,
// straight from the resident u64 buffer. The two functions below are the exact
// CPU-oracle MODEL of that on-device decompose (`cuda/ozaki_operand_planes.cu`,
// `gpu_ntt::ozaki_operand_planes_dev`): they consume a flat canonical-u64 buffer
// (a `GpuMatrix`'s contents) with per-element INTEGER ops only — no host `Matrix`,
// no re-upload — and produce planes bit-for-bit identical to what
// `decompose_operand_scaled` (hence `recombine_plan_auto`) builds on host. The
// device kernel is integer/bit-exact BY CONSTRUCTION (same balanced residue, same
// base-256 limbs); these models are the laptop gate (no GPU locally).
// ===========================================================================

/// CPU-ORACLE MODEL of the on-device operand decompose (`gpu_ntt::
/// ozaki_operand_planes_dev` / `cuda/ozaki_operand_planes.cu`). Given a resident
/// operand as its flat canonical-u64 Goldilocks buffer `canon` (`u = to_u64(x)`)
/// and a scale policy, produce the int8 balanced-residue limb planes EXACTLY as
/// `decompose_operand_scaled(&evals, scale)` does — but per-element integer only,
/// starting from the u64 buffer (what the device kernel reads), NEVER from a host
/// `Matrix`. Returns `(flat plane-major i8 planes, l, scale_used, off_grid)`.
///
/// - `Some(s)`: on-grid. The device computes `x·2^s = gl_mul(u, gl_pow2(s))` (a
///   field mul, canonical) then its balanced residue → few limbs, `scale=s`.
///   Mirrored here by `F::from(u) * pow2::<F>(s)` (== `evals[e]·pow2(s)` bit-for-bit).
/// - `None`: off-grid. The balanced residue of `u` directly → up to 9 limbs,
///   `scale=0`.
///
/// The limb count `l = balanced_limb_count_exact(max_abs)` needs the max |residue|,
/// which the device gets from a one-scalar reduction (only that scalar crosses the
/// bus, never the O(2ⁿ) buffer). Bit-for-bit == `flatten_planes(&
/// decompose_operand_scaled(&evals, scale).planes)` whenever `canon[e] = to_u64(evals[e])`.
pub(crate) fn operand_planes_dev_model<F: PrimeField>(
    canon: &[u64],
    scale: Option<u32>,
) -> (Vec<i8>, usize, u32, bool) {
    let (residues, s, off_grid): (Vec<i128>, u32, bool) = match scale {
        Some(s) => {
            let mul = crate::wide::pow2::<F>(s as i32);
            let r = canon.par_iter().map(|&u| balanced_residue(&(F::from(u) * mul))).collect();
            (r, s, false)
        }
        None => {
            let r = canon.par_iter().map(|&u| balanced_residue(&F::from(u))).collect();
            (r, 0, true)
        }
    };
    let max_abs = residues.par_iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    let l = balanced_limb_count_exact(max_abs);
    (flatten_planes(&split_planes_i128(&residues, l)), l, s, off_grid)
}

/// CPU-ORACLE MODEL of the composed device-handle-input GEMM (`gpu_ntt::
/// ozaki_gemm_recombine_resident_dev`): decompose BOTH resident operands to int8
/// planes ON DEVICE ([`operand_planes_dev_model`]), run the existing batched int8
/// limb GEMM ([`limb_gemm_batched_cpu`], the exact WMMA mirror) and the device
/// recombine ([`recombine_planes_cpu`]) — NO host `Matrix` input, NO operand
/// re-upload. `a_canon` is `m×k`, `b_canon` is `k×n`, both canonical-u64
/// Goldilocks row-major; `s_a`/`s_b` are the operands' known dyadic scales
/// (`None` = off-grid). Returns the recombined `m×n` field tensor. Bit-identical
/// to `matmul_field(a,b)` / `ozaki_grad_gemm_scaled(a,s_a,b,s_b)` by the
/// ring-homomorphism argument, so it is a value-preserving drop-in for the
/// host-rebuild `ozaki_gemm_recombine_resident`.
pub(crate) fn resident_dev_gemm_model<F: PrimeField>(
    a_canon: &[u64],
    s_a: Option<u32>,
    b_canon: &[u64],
    s_b: Option<u32>,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<F> {
    debug_assert_eq!(a_canon.len(), m * k);
    debug_assert_eq!(b_canon.len(), k * n);
    let (a_planes, l_a, sc_a, _) = operand_planes_dev_model::<F>(a_canon, s_a);
    let (b_planes, l_b, sc_b, _) = operand_planes_dev_model::<F>(b_canon, s_b);
    let out = limb_gemm_batched_cpu(&a_planes, l_a, &b_planes, l_b, m, k, n);
    let unscale_exp = -((sc_a + sc_b) as i32);
    recombine_planes_cpu::<F>(&out, l_a, l_b, m, n, unscale_exp)
}

/// The COLUMN-MAJOR `cublasGemmEx` contract, written out as arithmetic.
///
/// Not a convenience wrapper — this IS the thing under test. cuBLAS is
/// column-major and our tensors are row-major, so `cuda/ozaki_int8_gemm.cu` asks
/// it for `Cᵀ` with the operands swapped and one of them transposed. That
/// argument permutation is the entire risk surface of moving the limb GEMM onto
/// cuBLAS: the arithmetic (int8→int32, exact, no rounding) cannot differ, only the
/// indexing can. So the model reproduces cuBLAS's indexing, not ours.
///
/// `C(m×n)` column-major, `ldc ≥ m`:
/// `C[i + j·ldc] = Σ_l op(A)[i,l]·op(B)[l,j]`, with `op(A) = Aᵀ` when `transa`.
fn cublas_gemm_ex_i32(
    transa: bool,
    transb: bool,
    m: usize,
    n: usize,
    k: usize,
    a: &[i8],
    lda: usize,
    b: &[i8],
    ldb: usize,
    c: &mut [i32],
    ldc: usize,
) {
    for j in 0..n {
        for i in 0..m {
            let mut acc = 0i64;
            for l in 0..k {
                let av = if transa { a[l + i * lda] } else { a[i + l * lda] } as i64;
                let bv = if transb { b[j + l * ldb] } else { b[l + j * ldb] } as i64;
                acc += av * bv;
            }
            debug_assert!(
                acc >= i32::MIN as i64 && acc <= i32::MAX as i64,
                "limb-pair accumulation {acc} overflows the int32 tensor-core output"
            );
            c[i + j * ldc] = acc as i32;
        }
    }
}

/// **CPU-ORACLE MODEL of the DEVICE GEMM's LAYOUT CONTRACT** — the ungated gate on
/// `cuda/ozaki_int8_gemm.cu`'s `zkml_ozaki_i8_gemm`, which all three Ozaki entries
/// now call.
///
/// The GEMM needs no NUMERICAL gate: signed int8 accumulated into int32 is exact
/// and associative, so any tiling, any backend and any k-order give the
/// bit-identical answer as long as nothing overflows (`|Σ| ≤ 127²·K < 2³¹` for our
/// K). A retiling that changes the value is a LAYOUT bug, not a rounding one —
/// which is why this models the layout and nothing else:
///
/// 1. the host-side pad to a multiple of 16 (`Mp×Kp`, `Kp×Np`, zero fill) — the
///    remainder path, where these bugs actually live;
/// 2. `limb_split_padded_kernel`'s two staging layouts — row-major for A, and
///    COLUMN-major (`transpose = 1`) for B, which is how the fused resident arm
///    puts BOTH operands K-major for the int8 tensor cores' "TN" form;
/// 3. the column-major `cublasGemmEx` argument tuple the `.cu` passes, evaluated
///    by [`cublas_gemm_ex_i32`] under cuBLAS's own indexing.
///
/// Returns the padded `Mp×Np` int32 output ROW-major — byte-for-byte the `dC`
/// plane the recombine reads with `plane_stride = Mp·Np`, `row_stride = Np`.
pub(crate) fn dev_i8_gemm_layout_model(
    a: &[i8],
    b: &[i8],
    m: usize,
    k: usize,
    n: usize,
    b_col_major: bool,
) -> Vec<i32> {
    assert_eq!(a.len(), m * k, "layout model: a shape");
    assert_eq!(b.len(), k * n, "layout model: b shape");
    let round16 = |x: usize| x.div_ceil(16) * 16;
    let (mp, kp, np) = (round16(m), round16(k), round16(n));

    // (1)+(2): the padded, zero-filled staging buffers the split kernel writes.
    let mut da = vec![0i8; mp * kp];
    for r in 0..m {
        for c in 0..k {
            da[r * kp + c] = a[r * k + c]; // transpose = 0
        }
    }
    let mut db = vec![0i8; kp * np];
    for r in 0..k {
        for c in 0..n {
            // transpose = 1 → pos = c·rows_pad + r, i.e. col-major (Kp×Np), ld = Kp.
            db[if b_col_major { c * kp + r } else { r * np + c }] = b[r * n + c];
        }
    }

    // (3): the exact call in `zkml_ozaki_i8_gemm`. cuBLAS computes the column-major
    // (Np×Mp) product, whose buffer IS our row-major (Mp×Np) C with ldc = Np.
    let mut c = vec![0i32; mp * np];
    cublas_gemm_ex_i32(
        /* transa */ b_col_major,
        /* transb */ false,
        /* m */ np,
        /* n */ mp,
        /* k */ kp,
        /* A */ &db,
        /* lda */ if b_col_major { kp } else { np },
        /* B */ &da,
        /* ldb */ kp,
        /* C */ &mut c,
        /* ldc */ np,
    );
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks;
    use crate::matmul::{matmul, matmul_field, matmul_t};
    use ark_ff::{PrimeField, UniformRand};
    use ark_std::{rand::Rng, test_rng};

    type F = Goldilocks;

    /// On-grid small-int matrix `m · 2^-s` (weights / activations regime).
    fn on_grid<R: Rng>(nrv: usize, ncv: usize, bound: i64, s: u32, rng: &mut R) -> Matrix<F> {
        let scale = crate::wide::pow2::<F>(-(s as i32));
        let evals: Vec<F> = (0..(1usize << (nrv + ncv)))
            .map(|_| {
                let v = rng.gen_range(-bound..=bound);
                let f = if v >= 0 { F::from(v as u64) } else { -F::from((-v) as u64) };
                f * scale
            })
            .collect();
        Matrix::new(evals, nrv, ncv)
    }

    /// Off-grid gradient matrix: arbitrary full-width Goldilocks residues. The
    /// notes show real gradients wrap mod p into mid-band residues
    /// indistinguishable from generic field elements, so this is a faithful
    /// stand-in for the true ~63-bit-numerator backward operands. Entry 0 is
    /// pinned to `(p-1)/2` (a near-`p/2` residue) so the worst-case 9-limb
    /// decomposition is deterministically exercised.
    fn off_grid<R: Rng>(nrv: usize, ncv: usize, rng: &mut R) -> Matrix<F> {
        let mut evals: Vec<F> = (0..(1usize << (nrv + ncv))).map(|_| F::rand(rng)).collect();
        // (p-1)/2 > balanced_span(8): forces the 9th limb.
        let p = canonical_u128::<F>(&F::MODULUS);
        evals[0] = F::from((p - 1) / 2);
        Matrix::new(evals, nrv, ncv)
    }

    /// **THE UNGATED CPU MODEL OF THE CHUNKED DEVICE RECOMBINE.**
    ///
    /// `cuda/ozaki_recombine.cu`'s fused entry no longer materialises all `l_a·l_b`
    /// int32 planes: it walks the pair loop in groups of `chunk`, and each group's
    /// recombine kernel runs with `accumulate = 1`, folding into the SAME device
    /// output buffer (zeroed first). That is two pieces of new arithmetic logic —
    /// the accumulate flag and the `d_mult + base` shift-table offset — and neither
    /// can be exercised on a laptop. This reproduces both on the CPU, so the
    /// identity the chunking rests on (field addition is exact, the pair order is
    /// unchanged, therefore chunked == whole) is a test that runs everywhere.
    ///
    /// Bit-identical to `recombine_planes_cpu` for every `chunk >= 1`.
    pub(crate) fn recombine_planes_chunked_cpu<F: PrimeField>(
        planes: &[i32],
        l_a: usize,
        l_b: usize,
        n_i: usize,
        n_j: usize,
        unscale_exp: i32,
        chunk: usize,
    ) -> Vec<F> {
        let plane = n_i * n_j;
        let n_pairs = l_a * l_b;
        let shifts = pair_shifts::<F>(l_a, l_b, unscale_exp);
        let mut out = vec![F::zero(); plane]; // the device's cudaMemset(d_out, 0)
        for base in (0..n_pairs).step_by(chunk.max(1)) {
            let cnt = chunk.max(1).min(n_pairs - base);
            // One kernel launch: pairs [base, base+cnt) against `shifts[base..]`,
            // accumulating into what is already in `out`.
            out.par_iter_mut().enumerate().for_each(|(idx, acc)| {
                for p in 0..cnt {
                    *acc += i128_to_field::<F>(planes[(base + p) * plane + idx] as i128)
                        * shifts[base + p];
                }
            });
        }
        out
    }

    /// **THE UNGATED CPU MODEL OF THE CHUNKED DEVICE RECOMBINE.**
    ///
    /// `zkml_ozaki_gemm_recombine_dev` no longer sizes `dC` for all `l_a·l_b`
    /// limb-pair planes; it walks them in chunks, and each chunk's recombine
    /// kernel runs with `accumulate = 1` against `d_mult + base`. Two pieces of
    /// arithmetic logic — the accumulate flag and the shift-table offset — that
    /// no laptop can execute. `recombine_planes_chunked_cpu` reproduces both,
    /// and this pins it against the whole-block recombine the device path is
    /// gated on, at EVERY chunk size including the ones with a short tail.
    ///
    /// It has to hold at asymmetric limb counts, or a transposed pair index in
    /// the chunk arithmetic is invisible — the trap
    /// `the_fused_cpu_mirror_and_the_batched_mirror_agree…` documents.
    #[test]
    fn the_chunked_recombine_is_bit_identical_to_the_whole_block_recombine() {
        let mut rng = test_rng();
        for &(l_a, l_b, n_i, n_j) in
            &[(5usize, 7usize, 4usize, 3usize), (1, 4, 7, 1), (4, 1, 1, 9), (3, 3, 2, 2)]
        {
            let plane = n_i * n_j;
            let planes: Vec<i32> = (0..l_a * l_b * plane)
                .map(|_| rng.gen_range(i32::MIN / 2..=i32::MAX / 2))
                .collect();
            let unscale_exp = -37i32;
            let want = recombine_planes_cpu::<F>(&planes, l_a, l_b, n_i, n_j, unscale_exp);
            for chunk in 1..=(l_a * l_b + 2) {
                let got =
                    recombine_planes_chunked_cpu::<F>(&planes, l_a, l_b, n_i, n_j, unscale_exp, chunk);
                assert_eq!(got, want, "chunk={chunk} l_a={l_a} l_b={l_b} n_i={n_i} n_j={n_j}");
            }
            // NON-VACUITY: a recombine that ignored its planes would be
            // chunk-invariant too. A different plane block must differ.
            let other: Vec<i32> = planes.iter().map(|v| v.wrapping_add(1)).collect();
            assert_ne!(
                recombine_planes_chunked_cpu::<F>(&other, l_a, l_b, n_i, n_j, unscale_exp, 2),
                want,
                "the recombine is not reading its planes"
            );
        }
    }

    /// The core deliverable: a gradient (off-grid) × activation (on-grid, known
    /// scale) GEMM, via balanced-residue int8 limbs, is BIT-IDENTICAL to the
    /// field GEMM the prover uses today. The gradient side needs 9 limbs; the
    /// fp8 activation side needs 1 → 9 int8 limb-pair GEMMs total.
    #[test]
    fn grad_times_activation_is_bit_identical() {
        let mut rng = test_rng();
        for &(ni, nk, nj) in &[(1, 3, 2), (2, 4, 3), (3, 3, 3), (2, 5, 4)] {
            let grad = off_grid(ni, nk, &mut rng); // a = gradient (off-grid)
            let act = on_grid(nk, nj, 127, 9, &mut rng); // b = fp8-ish activation
            let want = matmul_field(&grad, &act);
            // Gradient: None (no scale). Activation: known fp8 grid scale 9.
            let (got, rep) = ozaki_grad_gemm_scaled(&grad, None, &act, Some(9));
            assert_eq!(got.evals, want.evals, "grad×act ozaki must equal field GEMM");
            assert!(rep.a_off_grid, "gradient side must take the off-grid path");
            assert!(!rep.b_off_grid, "activation side must stay on-grid");
            assert_eq!(rep.l_a, 9, "full-width gradient decomposes into 9 int8 limbs");
            assert_eq!(rep.l_b, 1, "fp8-sized activation at its known scale is 1 limb");
            assert_eq!(rep.limb_gemms, 9, "grad×fp8-act = 9 int8 limb GEMMs");
        }
    }

    /// The batched CPU mirror (the exact host reference the WMMA batched device
    /// call must reproduce) equals an independent naive per-pair int8 GEMM, in
    /// the plane-major layout the recombine indexes. This is the gate test that
    /// pins the batched limb-GEMM layout on the laptop (no nvcc): the device
    /// `ozaki_int8_gemm_batched` returns the SAME buffer, so validating the
    /// mirror validates the GPU path bit-for-bit.
    #[test]
    fn batched_cpu_mirror_matches_naive_per_pair() {
        let mut rng = test_rng();
        for &(l_a, l_b, n_i, n_k, n_j) in &[(9usize, 1, 3, 5, 4), (3, 2, 2, 6, 3), (1, 1, 4, 4, 4)] {
            let a_planes: Vec<i8> = (0..l_a * n_i * n_k).map(|_| rng.gen_range(-128..=127)).collect();
            let b_planes: Vec<i8> = (0..l_b * n_k * n_j).map(|_| rng.gen_range(-128..=127)).collect();
            let got = super::limb_gemm_batched_cpu(&a_planes, l_a, &b_planes, l_b, n_i, n_k, n_j);
            let plane = n_i * n_j;
            let a_sz = n_i * n_k;
            let b_sz = n_k * n_j;
            // Independent reference: naive i64 GEMM of every (i,j) plane pair.
            let mut want = vec![0i32; l_a * l_b * plane];
            for i in 0..l_a {
                for j in 0..l_b {
                    let a = &a_planes[i * a_sz..(i + 1) * a_sz];
                    let b = &b_planes[j * b_sz..(j + 1) * b_sz];
                    let slot = &mut want[(i * l_b + j) * plane..(i * l_b + j + 1) * plane];
                    for ii in 0..n_i {
                        for jj in 0..n_j {
                            let mut acc = 0i64;
                            for k in 0..n_k {
                                acc += a[k + ii * n_k] as i64 * b[jj + k * n_j] as i64;
                            }
                            slot[ii * n_j + jj] = acc as i32;
                        }
                    }
                }
            }
            assert_eq!(got, want, "batched CPU mirror must equal naive per-pair GEMM");
        }
    }

    /// **THE LEAF INSTRUMENT** for the CPU mirror's parallel decomposition.
    ///
    /// The whole-step A/B (`OZAKI_CPU_MIRROR.md`, `bench_logs/ozaki_ab/`) shows
    /// wall DOWN and process core-seconds UP after the row-chunking rewrite,
    /// which is either rayon spin billed as arithmetic or real added work — and
    /// an aggregate cannot tell those apart. This times the leaf ALONE against a
    /// verbatim copy of the old pair-chunked body, so `RAYON_NUM_THREADS=1`
    /// gives the spin-free answer and the default gives the parallel one.
    ///
    /// `cargo test --release --lib -- --ignored --nocapture limb_gemm_batched_cpu_decomposition`
    #[test]
    #[ignore = "timing report, not a gate: the numbers are machine- and \
                RAYON_NUM_THREADS-dependent, so asserting on them would be a flake. \
                Bit-exactness of the same rewrite IS gated, by \
                batched_cpu_mirror_matches_naive_per_pair."]
    fn limb_gemm_batched_cpu_decomposition_report() {
        // A real off-grid gradient shape: 9 limbs against a 3-limb activation.
        let (l_a, l_b, n_i, n_k, n_j) = (9usize, 3usize, 256usize, 128usize, 256usize);
        let mut rng = test_rng();
        let a: Vec<i8> = (0..l_a * n_i * n_k).map(|_| rng.gen_range(-128..=127)).collect();
        let b: Vec<i8> = (0..l_b * n_k * n_j).map(|_| rng.gen_range(-128..=127)).collect();
        let t = |f: &dyn Fn() -> Vec<i32>| {
            let t0 = std::time::Instant::now();
            let v = f();
            (t0.elapsed().as_secs_f64(), v)
        };
        let (t_new, v_new) = t(&|| super::limb_gemm_batched_cpu(&a, l_a, &b, l_b, n_i, n_k, n_j));
        let (t_old, v_old) = t(&|| legacy_pair_chunked(&a, l_a, &b, l_b, n_i, n_k, n_j));
        assert_eq!(v_new, v_old, "the rewrite must be BIT-IDENTICAL to the pair-chunked body");
        println!(
            "  limb_gemm_batched_cpu  l_a={l_a} l_b={l_b} {n_i}x{n_k}x{n_j}  threads={}\n    \
             row-chunked {t_new:.3} s   pair-chunked (old) {t_old:.3} s   speedup {:.2}x",
            rayon::current_num_threads(),
            t_old / t_new
        );
    }

    /// The pre-2026-08-18 body, verbatim: `par_chunks_mut(plane)` yields
    /// `l_a·l_b` chunks (27 here, 9 for the 9x1 gradient shape) and heap-
    /// allocates the i64 accumulator per row. Kept ONLY as the comparison arm.
    fn legacy_pair_chunked(
        a_planes: &[i8],
        l_a: usize,
        b_planes: &[i8],
        l_b: usize,
        n_i: usize,
        n_k: usize,
        n_j: usize,
    ) -> Vec<i32> {
        let (a_sz, b_sz, plane) = (n_i * n_k, n_k * n_j, n_i * n_j);
        let mut out = vec![0i32; l_a * l_b * plane];
        out.par_chunks_mut(plane).enumerate().for_each(|(pair, slot)| {
            let a = &a_planes[(pair / l_b) * a_sz..(pair / l_b + 1) * a_sz];
            let b = &b_planes[(pair % l_b) * b_sz..(pair % l_b + 1) * b_sz];
            for ii in 0..n_i {
                let mut row = vec![0i64; n_j];
                for k in 0..n_k {
                    let a_ik = a[k + ii * n_k] as i64;
                    if a_ik == 0 {
                        continue;
                    }
                    for (jj, r) in row.iter_mut().enumerate() {
                        *r += a_ik * b[jj + k * n_j] as i64;
                    }
                }
                for (jj, v) in row.into_iter().enumerate() {
                    slot[ii * n_j + jj] = v as i32;
                }
            }
        });
        out
    }

    /// The refactor to the ONE-batched-launch path is bit-exact preserving: the
    /// off-grid gradient × activation GEMM through the batched limb GEMM still
    /// equals `matmul_field` AND reports the same 9×1 slice structure — i.e. the
    /// GPU wiring did not change the value or the economics.
    #[test]
    fn batched_path_preserves_value_and_slice_report() {
        let mut rng = test_rng();
        let grad = off_grid(2, 5, &mut rng);
        let act = on_grid(5, 3, 127, 9, &mut rng);
        let want = matmul_field(&grad, &act);
        let (got, rep) = ozaki_grad_gemm_scaled(&grad, None, &act, Some(9));
        assert_eq!(got.evals, want.evals, "batched grad×act must equal field GEMM");
        assert_eq!(rep.l_a, 9);
        assert_eq!(rep.l_b, 1);
        assert_eq!(rep.limb_gemms, 9);
        assert!(rep.accum_bits < 32, "accumulator still fits int32");
    }

    /// RESIDENT-PATH ORACLE GATE (task long-pole): the exact triple the device
    /// resident GEMM runs — `recombine_plan_auto` (build int8 planes + shifts +
    /// unscale) → `limb_gemm_batched_cpu` (the int32 planes the tensor cores emit)
    /// → `recombine_planes_cpu` (the on-device field recombine) — reproduces
    /// `matmul_field` / `ozaki_grad_gemm` BIT-FOR-BIT. This pins that the device
    /// resident witness (`ozaki_gemm_recombine_resident`, box-only) computes the
    /// exact CPU integer-engine value: same planes, same shift table, same unscale.
    #[test]
    fn resident_plan_recombine_matches_field_gemm() {
        let mut rng = test_rng();
        // Mix on-grid×on-grid (forward) and off-grid×on-grid (backward) shapes.
        let cases: &[(Matrix<F>, Matrix<F>)] = &[
            (on_grid(2, 4, 127, 9, &mut rng), on_grid(4, 3, 127, 9, &mut rng)),
            (off_grid(2, 5, &mut rng), on_grid(5, 3, 127, 9, &mut rng)),
            (on_grid(3, 3, 127, 9, &mut rng), off_grid(3, 2, &mut rng)),
        ];
        for (a, b) in cases {
            let plan = recombine_plan_auto(a, b);
            // The int32 limb-pair GEMM planes (bit-exact vs the WMMA device call).
            let out = limb_gemm_batched_cpu(
                &plan.a_planes, plan.l_a, &plan.b_planes, plan.l_b, plan.m, plan.k, plan.n,
            );
            // The on-device recombine formula, computed on host (the oracle).
            let c = recombine_planes_cpu::<F>(&out, plan.l_a, plan.l_b, plan.m, plan.n, plan.unscale_exp);
            assert_eq!(c, matmul_field(a, b).evals, "resident recombine != matmul_field");
            assert_eq!(c, ozaki_grad_gemm(a, b).evals, "resident recombine != ozaki_grad_gemm");
            // Shift table is exactly the device kernel's `shifts[i*l_b+j] = 8*(i+j)`.
            for i in 0..plan.l_a {
                for j in 0..plan.l_b {
                    assert_eq!(plan.shifts[i * plan.l_b + j], 8 * (i + j) as i32);
                }
            }
        }
    }

    /// The auto (probe-based) entry point is ALSO bit-identical — even though on
    /// Goldilocks it over-counts the on-grid side via a spurious scale. This
    /// isolates the "bit-exact" guarantee from the "slice count" question.
    #[test]
    fn auto_path_is_bit_identical_even_when_slice_count_inflates() {
        let mut rng = test_rng();
        let grad = off_grid(2, 4, &mut rng);
        let act = on_grid(4, 3, 127, 9, &mut rng);
        let want = matmul_field(&grad, &act);
        let (got, _rep) = ozaki_grad_gemm_report(&grad, &act);
        assert_eq!(got.evals, want.evals, "auto ozaki_grad must equal field GEMM");
    }

    /// Bit-identical to the PUBLIC `matmul` entry point (not just `matmul_field`)
    /// for an off-grid gradient input — i.e. the exact value the prover computes
    /// today, which for off-grid operands falls back through `matmul` to the
    /// field path.
    #[test]
    fn matches_public_matmul_for_off_grid() {
        let mut rng = test_rng();
        let grad = off_grid(2, 4, &mut rng);
        let act = on_grid(4, 3, 127, 9, &mut rng);
        let want = matmul(&grad, &act);
        let (got, _) = ozaki_grad_gemm_scaled(&grad, None, &act, Some(9));
        assert_eq!(got.evals, want.evals, "must equal the public matmul field fallback");
    }

    /// The dominant off-grid site is `matmul_t(grad, W)` (b stored out×k). Feeding
    /// `ozaki_grad` the transposed b reproduces `matmul_t` exactly for an off-grid
    /// gradient `a` — covering the grad·Woᵀ / grad_pre·Wᵀ backward legs.
    #[test]
    fn matches_matmul_t_for_off_grid_gradient() {
        let mut rng = test_rng();
        // a: gradient (n_i=2 rows, k=8). b: weight (out=4, k=8), on-grid fp8.
        let grad = off_grid(1, 3, &mut rng); // 2×8
        let w = on_grid(2, 3, 127, 9, &mut rng); // 4×8 (out × k)
        let want = matmul_t(&grad, &w); // C[i,f] = Σ_c grad[i,c]·w[f,c]
        // ozaki path: transpose w to (k × out) then contract.
        let w_t = crate::transpose::transpose_evals(&w.evals, w.n_row_vars, w.n_col_vars);
        let w_t = Matrix::new(w_t, w.n_col_vars, w.n_row_vars);
        let (got, rep) = ozaki_grad_gemm_scaled(&grad, None, &w_t, Some(9));
        assert_eq!(got.evals, want.evals, "ozaki_grad(gradᵀ-path) must equal matmul_t");
        assert!(rep.a_off_grid && !rep.b_off_grid);
    }

    /// Both operands off-grid (grad·grad, e.g. grad_av·vᵀ chains): still exact.
    #[test]
    fn grad_times_grad_is_bit_identical() {
        let mut rng = test_rng();
        let a = off_grid(2, 4, &mut rng);
        let b = off_grid(4, 3, &mut rng);
        let want = matmul_field(&a, &b);
        let (got, rep) = ozaki_grad_gemm_scaled(&a, None, &b, None);
        assert_eq!(got.evals, want.evals, "grad×grad ozaki must equal field GEMM");
        assert!(rep.a_off_grid && rep.b_off_grid);
        assert_eq!(rep.l_a, 9);
        assert_eq!(rep.l_b, 9);
        assert_eq!(rep.limb_gemms, 81, "grad×grad worst case = 81 int8 limb GEMMs");
    }

    /// Accumulator-width characterization. Each limb-pair product is `i8·i8`, so
    /// `|A_i[k]·B_j[k]| ≤ 127² = 16129 < 2^14`; a contraction of depth `n_k`
    /// bounds `|accumulator| ≤ n_k·2^14`. For every Llama-3.2-1B contraction
    /// (max `n_k = 8192 = 2^13`, the MLP-down leg) that is `≤ 2^27 << 2^31`, so
    /// int32 accumulation (the tensor-core output width) is exact — the gradient
    /// limbs are still i8, so the accumulator bound is IDENTICAL to the forward
    /// case and does not widen. int64 (or split accumulation) is only needed past
    /// `n_k ≥ 2^17 = 131072`, far beyond any 1B contraction.
    #[test]
    fn accumulator_is_int32_for_all_llama_contractions() {
        let worst_per_pair: u64 = 127 * 127; // < 2^14
        for &n_k_vars in &[11u32 /*2048*/, 13 /*8192*/] {
            let n_k = 1u64 << n_k_vars;
            let worst = worst_per_pair * n_k;
            assert!(worst < (1u64 << 31), "n_k=2^{n_k_vars}: worst accum {worst} must fit int32");
        }
        // The int32 ceiling: first n_k that could overflow.
        let mut n_k = 1u64;
        while worst_per_pair * n_k < (1u64 << 31) {
            n_k <<= 1;
        }
        assert_eq!(n_k, 1 << 18, "int32 overflow first possible at n_k=2^18");
        // ... but the largest 1B contraction is 2^13, five doublings below that.
        assert!((1u64 << 13) < n_k);
    }

    /// Measured accumulator width at a realistic contraction depth: even with a
    /// gradient (9-limb, full-width residues) contracted over n_k=4096, the
    /// measured limb-GEMM accumulator stays well within int32.
    #[test]
    fn measured_accumulator_fits_int32_at_depth() {
        let mut rng = test_rng();
        // n_i=2, n_k=4096 (2^12), n_j=2 — real contraction depth, tiny i/j so
        // the test is cheap (slice count is magnitude-driven, shape-independent).
        let grad = off_grid(1, 12, &mut rng);
        let act = on_grid(12, 1, 127, 9, &mut rng);
        let (_c, rep) = ozaki_grad_gemm_scaled(&grad, None, &act, Some(9));
        assert_eq!(rep.l_a, 9);
        assert_eq!(rep.l_b, 1);
        assert!(rep.accum_bits < 32, "measured accum width {} must fit int32", rep.accum_bits);
        assert!(rep.max_abs_accum < (1i64 << 31));
    }

    /// Report (ignored): slice counts + measured accumulator width for the real
    /// Llama-3.2-1B backward matmul operands (cf. BACKWARD_OFFGRID_NOTES.md).
    /// `cargo test --lib -- --ignored --nocapture ozaki_grad::tests::slice_count_report`.
    #[test]
    #[ignore]
    fn slice_count_report() {
        let mut rng = test_rng();
        println!("\n=== ozaki_grad: off-grid backward GEMM slice counts (Llama-3.2-1B) ===");
        println!("{:<28} {:>5} {:>5} {:>10} {:>10}", "backward matmul", "l_a", "l_b", "limbGEMMs", "accumBits");
        // (name, a-off-grid?, b-off-grid?, b-known-scale, n_k_vars)
        // Depths use small n_i/n_j (slice count is per-entry-magnitude driven).
        let cases: &[(&str, bool, bool, Option<u32>, usize)] = &[
            ("matmul_t.a grad×Woᵀ(fp8)", true, false, Some(9), 11), // K=2048
            ("fp8w_t.a grad×W(fp8)", true, false, Some(9), 13),     // K=8192 (mlp down)
            ("matmul.b nfᵀ×grad_logits", false, true, None, 11),
            ("grad×grad (chained)", true, true, None, 11),
            ("forward fp8 act×wgt (ref)", false, false, Some(9), 13),
        ];
        for &(name, a_off, b_off, b_scale, nk_vars) in cases {
            let a = if a_off { off_grid(1, nk_vars, &mut rng) } else { on_grid(1, nk_vars, 127, 9, &mut rng) };
            let b = if b_off { off_grid(nk_vars, 1, &mut rng) } else { on_grid(nk_vars, 1, 127, 9, &mut rng) };
            let s_a = if a_off { None } else { Some(9) };
            let s_b = if b_off { None } else { b_scale };
            let (_c, rep) = ozaki_grad_gemm_scaled(&a, s_a, &b, s_b);
            println!(
                "{:<28} {:>5} {:>5} {:>10} {:>10}",
                name, rep.l_a, rep.l_b, rep.limb_gemms, rep.accum_bits
            );
        }
        println!("Read: off-grid gradient = 9 int8 limbs (8 for ~99.6% of residues, 9 worst");
        println!("      case). grad×fp8-activation = 9 limb-GEMMs vs forward fp8×fp8 = 1.");
        println!("      Accumulator stays int32 (i8·i8 limbs; n_k ≤ 2^13 ≪ 2^18 ceiling).");
    }

    /// GPU crossover bench for the off-grid gradient GEMM: times the field GEMM
    /// (`matmul_field`, the ~424× CPU tax) against `ozaki_grad_gemm` (batched int8
    /// tensor cores when built `--features cuda_kernels` with `ZKML_OZAKI_GPU=1`)
    /// across growing sequence length, holding a realistic grad×fp8-activation
    /// shape (9×1 = 9 limb-GEMMs). Because the gradient side is 9 slices, the
    /// crossover where the GPU wins sits ~9× higher than the forward fp8 path —
    /// this measures WHERE (prefill / long-context) on the actual box.
    ///
    /// Box: `PATH=/usr/local/cuda/bin:$PATH ZKML_OZAKI_GPU=1 cargo test --release
    ///   --features cuda_kernels --lib -- --ignored --nocapture
    ///   ozaki_grad::tests::grad_gpu_crossover_bench`
    /// (run again with `ZKML_OZAKI_GPU=0` for the CPU-mirror baseline of the same
    /// limb path).
    #[test]
    #[ignore]
    fn grad_gpu_crossover_bench() {
        use std::time::Instant;
        let mut rng = test_rng();
        let n_k_vars = 11usize; // K = 2048 (d_model), the q/k/v/o-proj contraction
        let n_j_vars = 8usize; // out = 256 (kept modest so the CPU field baseline finishes)
        let gpu = std::env::var("ZKML_OZAKI_GPU").ok().filter(|v| v != "0").is_some();
        println!("\n=== ozaki_grad GPU crossover: grad(off-grid,9 limb) × fp8-act(1 limb) ===");
        println!("K=2^{n_k_vars} out=2^{n_j_vars}  ozaki_grad GPU={gpu}");
        println!("{:>8} {:>14} {:>16} {:>10}", "seq", "matmul_field", "ozaki_grad(9limb)", "speedup");
        for seq_vars in [3usize, 5, 7, 9, 10] {
            let grad = off_grid(seq_vars, n_k_vars, &mut rng);
            let act = on_grid(n_k_vars, n_j_vars, 127, 9, &mut rng);
            let t0 = Instant::now();
            let want = matmul_field(&grad, &act);
            let field_ms = t0.elapsed().as_secs_f64() * 1e3;
            let t1 = Instant::now();
            let (got, _rep) = ozaki_grad_gemm_scaled(&grad, None, &act, Some(9));
            let ozaki_ms = t1.elapsed().as_secs_f64() * 1e3;
            assert_eq!(got.evals, want.evals, "crossover bench must stay bit-exact");
            println!(
                "{:>8} {:>12.2}ms {:>14.2}ms {:>9.2}×",
                1usize << seq_vars,
                field_ms,
                ozaki_ms,
                field_ms / ozaki_ms
            );
        }
        println!("Read: speedup >1 = the int8 tensor-core gradient path beats the field GEMM;");
        println!("      the 9-limb gradient pushes that crossover to large seq (prefill).");
    }

    /// On-grid × on-grid (forward regime) at known scales: matches field GEMM AND
    /// stays 1-slice for fp8-sized operands — a strict generalization that does
    /// not regress the forward path.
    #[test]
    fn on_grid_forward_stays_cheap_and_exact() {
        let mut rng = test_rng();
        let a = on_grid(2, 4, 127, 9, &mut rng);
        let b = on_grid(4, 3, 127, 9, &mut rng);
        let want = matmul_field(&a, &b);
        let (got, rep) = ozaki_grad_gemm_scaled(&a, Some(9), &b, Some(9));
        assert_eq!(got.evals, want.evals);
        assert!(!rep.a_off_grid && !rep.b_off_grid);
        assert_eq!(rep.l_a, 1, "fp8-sized on-grid operand is 1 slice");
        assert_eq!(rep.l_b, 1);
        assert_eq!(rep.limb_gemms, 1);
    }

    /// **THE GATE FOR `ZKML_OZAKI_SCALES`** (`forward_scales_enabled`): threading a
    /// known operand scale is a PERFORMANCE HINT, never a correctness parameter.
    ///
    /// Both halves matter and neither is checked anywhere else.
    ///
    /// * **It must be bit-neutral.** The witness IS the statement — one differing
    ///   element changes the transcript — and the wiring this gates flips two live
    ///   forward GEMMs (the unembedding, and the per-head `AV·Wo`) from `None` to
    ///   `Some(s)`. The product must not move. It must not move even for a scale
    ///   that is WRONG, because nothing downstream validates the hint: too large
    ///   and `x·2^s` simply wraps mod p back to a full-width residue.
    /// * **It must actually buy something.** The win only manifests on a box under
    ///   `cuda_kernels` (the CPU mirror ignores scales entirely), so a laptop can
    ///   never observe it as time. The limb count is the observable that stands in
    ///   for it — and without this assert, a wiring that silently kept 9 limbs
    ///   would look exactly like a wiring that worked.
    ///
    /// The operand is deliberately a DYADIC (`m·2^-s`), not a small integer: that
    /// is what the unembedding and `av` are, and it is precisely the case where
    /// `None` is catastrophic — the balanced residue of `m·2^-s` is a full ~2^62
    /// field element, so an operand that is morally 8 bits wide decomposes to the
    /// worst-case 9 int8 limbs.
    #[test]
    fn threading_a_scale_is_bit_neutral_and_collapses_the_limbs() {
        let mut rng = test_rng();
        // A dyadic operand pair at two different grids — 9 is fp8's, 24 stands in
        // for the deeper activation/unembedding fracs the forward really carries.
        for &s in &[9u32, 24] {
            let a = on_grid(2, 4, 127, s, &mut rng);
            let b = on_grid(4, 3, 127, s, &mut rng);
            let want = matmul_field(&a, &b);

            // `None`: the balanced residue of a dyadic is full-width, so the
            // operand decomposes to many limbs. The exact width is NOT pinned — it
            // is a property of the sample, not of the mechanism (this fixture
            // measures 8 limbs at s=9 and 6 at s=24, and the 9-limb worst case
            // needs a residue near p/2). The claim under test is the COLLAPSE, so
            // the asserts are relative and the widths are left as data.
            let (off, r_off) = ozaki_grad_gemm_scaled(&a, None, &b, None);
            assert_eq!(off.evals, want.evals, "s={s}: None/None must equal the field GEMM");
            assert!(
                r_off.limb_gemms >= 25,
                "s={s}: a dyadic under None must decompose to MANY limbs, got {:?} -> {}",
                (r_off.l_a, r_off.l_b),
                r_off.limb_gemms
            );

            // `Some(s)`: same product, and the limbs collapse. This is the win.
            let (on, r_on) = ozaki_grad_gemm_scaled(&a, Some(s), &b, Some(s));
            assert_eq!(on.evals, want.evals, "s={s}: threading the scale must not move a bit");
            assert_eq!((r_on.l_a, r_on.l_b), (1, 1), "s={s}: the known grid is 1 slice");
            assert_eq!(r_on.limb_gemms, 1);
            assert!(
                r_off.limb_gemms >= 25 * r_on.limb_gemms,
                "s={s}: the whole point is the collapse — {} limb-GEMMs -> {}",
                r_off.limb_gemms,
                r_on.limb_gemms
            );

            // A WRONG hint is still exact — it just stops paying off. `s+7` pushes
            // `x·2^(s+7)` past the point where the product stays small, and `s-3`
            // leaves a genuine fraction behind; both wrap to residues the
            // decomposition still represents exactly.
            for bad in [s + 7, s.saturating_sub(3)] {
                let (got, _) = ozaki_grad_gemm_scaled(&a, Some(bad), &b, Some(bad));
                assert_eq!(
                    got.evals, want.evals,
                    "s={s}: a WRONG scale hint ({bad}) must still be bit-exact — nothing \
                     downstream validates it"
                );
            }

            // And the mixed form the unembedding actually uses: hint one operand
            // only (the committed weight), leave the activation off-grid.
            let (mixed, r_mixed) = ozaki_grad_gemm_scaled(&a, None, &b, Some(s));
            assert_eq!(mixed.evals, want.evals, "s={s}: one-sided hint must be bit-exact");
            assert_eq!(r_mixed.l_b, 1, "s={s}: the hinted operand collapses");
            assert_eq!(r_mixed.l_a, r_off.l_a, "s={s}: the un-hinted one is unchanged");
            assert_eq!(
                r_mixed.limb_gemms, r_off.l_a,
                "s={s}: a ONE-SIDED hint leaves exactly the un-hinted operand's limbs, \
                 i.e. it divides the pair count by the hinted one's ({} -> {})",
                r_off.limb_gemms, r_mixed.limb_gemms
            );
        }
    }

    /// The balanced residue of any field element reconstructs it exactly, and is
    /// bounded by p/2 in magnitude (so it fits i64 for Goldilocks).
    #[test]
    fn balanced_residue_reconstructs_and_is_bounded() {
        let mut rng = test_rng();
        let p_half: i128 = {
            let p = canonical_u128::<Goldilocks>(&Goldilocks::MODULUS);
            (p / 2) as i128
        };
        for _ in 0..10_000 {
            let x = Goldilocks::rand(&mut rng);
            let g = balanced_residue(&x);
            assert!(g.abs() <= p_half, "balanced residue {g} exceeds p/2");
            // lift(g) mod p == x
            let lifted = if g >= 0 {
                Goldilocks::from(g as u128)
            } else {
                -Goldilocks::from((-g) as u128)
            };
            assert_eq!(lifted, x, "balanced residue must lift back to x");
        }
        // Edge cases: 0, 1, -1, p/2, p/2+1 wrap.
        for &v in &[0u64, 1, 2] {
            assert_eq!(balanced_residue(&Goldilocks::from(v)), v as i128);
        }
        // -1 mod p is p-1, whose balanced residue is -1.
        assert_eq!(balanced_residue(&(-Goldilocks::from(1u64))), -1);
        assert_eq!(balanced_residue(&(-Goldilocks::from(5u64))), -5);
    }

    /// A full-width Goldilocks residue needs 9 balanced int8 limbs, not 8: the
    /// characterization result that makes the gradient path cost `9·l_b` GEMMs.
    #[test]
    fn full_goldilocks_residue_needs_nine_limbs() {
        let p = canonical_u128::<Goldilocks>(&Goldilocks::MODULUS);
        let p_half = (p / 2) as i128;
        // p/2 exceeds the 8-limb balanced span but fits the 9-limb span.
        assert!(balanced_span(8) < p_half, "8 balanced limbs must NOT cover p/2");
        assert!(balanced_span(9) >= p_half, "9 balanced limbs must cover p/2");
        assert_eq!(balanced_limb_count_exact(p_half as u128), 9);
        // And the decomposition of a near-p/2 residue is exact at l=9.
        let limbs = to_balanced_limbs_i128(p_half, 9);
        let mut acc = 0i128;
        for (i, &d) in limbs.iter().enumerate() {
            assert!((-128..=127).contains(&(d as i64)));
            acc += (d as i128) * 256i128.pow(i as u32);
        }
        assert_eq!(acc, p_half, "9 balanced limbs must reconstruct p/2 exactly");
    }

    /// Canonical u64 of a Goldilocks element (the resident `GpuMatrix` buffer view),
    /// independent of `gpu_ntt::to_u64` so this gate holds on the GPU-free build.
    fn canon_u64(x: &F) -> u64 {
        x.into_bigint().0[0]
    }

    /// DEVICE-OPERAND-DECOMPOSE ORACLE GATE (linchpin deliverable #3, part 1): the
    /// on-device operand decompose (`operand_planes_dev_model`, the model
    /// `cuda/ozaki_operand_planes.cu` implements) — reading ONLY the resident
    /// canonical-u64 buffer, per-element integer — reproduces the HOST limb build
    /// `decompose_operand_scaled` (hence `recombine_plan_auto`) BIT-FOR-BIT: same
    /// planes, same limb count `l`, same scale, same off-grid flag. Covers the edge
    /// cases the box previously tripped a SIGN bug on: 0, ±max residue (p/2, forces
    /// 9 limbs), the base-256 boundary limbs (127/128/255/256), and both the
    /// on-grid forward (`Some(9)`) and off-grid 9-limb backward (`None`) policies.
    #[test]
    fn operand_planes_dev_model_matches_host_decompose() {
        let mut rng = test_rng();
        let p = canonical_u128::<F>(&F::MODULUS);
        // Pinned integer edge values (as balanced residues) + random spread.
        let mut vals: Vec<F> = vec![
            F::from(0u64),
            F::from(1u64),
            -F::from(1u64),          // residue -1
            F::from(127u64),
            F::from(128u64),
            -F::from(128u64),
            F::from(255u64),
            F::from(256u64),
            F::from((p - 1) / 2),    // +max residue → 9 limbs
            -F::from((p - 1) / 2),   // -max residue
        ];
        for _ in 0..2000 {
            vals.push(F::rand(&mut rng));
        }
        let canon: Vec<u64> = vals.iter().map(canon_u64).collect();
        for scale in [None, Some(9u32), Some(0u32), Some(12u32)] {
            // HOST reference: the exact planes/scale/l `recombine_plan_auto` builds.
            let host = decompose_operand_scaled::<F>(&vals, scale);
            let host_planes = flatten_planes(&host.planes);
            // DEVICE model: from the resident u64 buffer only.
            let (dev_planes, l, s, off) = operand_planes_dev_model::<F>(&canon, scale);
            assert_eq!(l, host.limbs(), "limb count l must match host (scale={scale:?})");
            assert_eq!(s, host.scale, "scale_used must match host (scale={scale:?})");
            assert_eq!(off, host.off_grid, "off_grid flag must match host (scale={scale:?})");
            assert_eq!(
                dev_planes, host_planes,
                "device operand planes must equal host decompose_operand_scaled (scale={scale:?})"
            );
            // Every digit is a valid signed int8 (the tensor-core operand alphabet).
            assert!(dev_planes.iter().all(|&d| (-128..=127).contains(&(d as i64))));
        }
    }

    /// `ZKML_OZAKI_STATS`' reading is the REAL limb count, not a second opinion:
    /// [`operand_limbs`] must return exactly the `l` the decompose that actually
    /// runs (`decompose_operand_scaled`) derives, for every scale policy. It
    /// skips the plane split, so this is the only thing tying the two together —
    /// if it drifts, the instrumentation reports a launch count the GPU is not
    /// paying and the whole int8 costing is built on a wrong number.
    ///
    /// Also pins the `bits` half: `l` is the balanced base-256 limb count of a
    /// `bits`-bit magnitude, so `l` must sit in `ceil(bits/8) ..= ceil(bits/8)+1`
    /// (balanced digits cover slightly under 8 bits each — `127·(256^l−1)/255`).
    #[test]
    fn operand_limbs_matches_the_decompose_that_runs() {
        let mut rng = test_rng();
        let p = canonical_u128::<F>(&F::MODULUS);
        let mut vals: Vec<F> = vec![
            F::from(0u64),
            F::from(1u64),
            -F::from(1u64),
            F::from(127u64),
            F::from(128u64),
            F::from(255u64),
            F::from(256u64),
            F::from((p - 1) / 2), // +max residue → 9 limbs
        ];
        for _ in 0..500 {
            vals.push(F::rand(&mut rng));
        }
        // Plus an all-zero buffer: `l = 1`, `bits = 0` (the empty-max branch).
        let zeros = vec![F::from(0u64); 8];
        for buf in [&vals, &zeros] {
            for scale in [None, Some(0u32), Some(9u32), Some(12u32)] {
                let (l, bits) = operand_limbs::<F>(buf, scale);
                assert_eq!(
                    l,
                    decompose_operand_scaled::<F>(buf, scale).limbs(),
                    "operand_limbs must equal the decompose's own l (scale={scale:?})"
                );
                let lo = bits.div_ceil(8).max(1) as usize;
                assert!(
                    (lo..=lo + 1).contains(&l),
                    "l={l} out of range for {bits} bits (scale={scale:?})"
                );
            }
        }
    }

    /// DEVICE-OPERAND-DECOMPOSE ORACLE GATE (deliverable #3, part 2): the COMPOSED
    /// device-handle-input GEMM (`resident_dev_gemm_model`) — decompose BOTH
    /// resident u64 operands on device, int8 GEMM, recombine — equals
    /// `matmul_field` AND `ozaki_grad_gemm_scaled` bit-for-bit, across on-grid
    /// forward (fp8×fp8), off-grid backward (grad×act), and grad×grad shapes. This
    /// pins that consuming a resident operand DIRECTLY (no host `Matrix`, no
    /// re-upload) computes the identical witness value the current host-rebuild
    /// path (`ozaki_gemm_recombine_resident`) does — so it is a drop-in for
    /// `witness_gemm` with the mirror rebuild dropped.
    #[test]
    fn resident_dev_gemm_model_matches_field_gemm() {
        let mut rng = test_rng();
        // (a, b, s_a, s_b): forward on-grid, backward off-grid×on-grid, grad×grad.
        let cases: Vec<(Matrix<F>, Matrix<F>, Option<u32>, Option<u32>)> = vec![
            (on_grid(2, 4, 127, 9, &mut rng), on_grid(4, 3, 127, 9, &mut rng), Some(9), Some(9)),
            (off_grid(2, 5, &mut rng), on_grid(5, 3, 127, 9, &mut rng), None, Some(9)),
            (on_grid(3, 3, 127, 9, &mut rng), off_grid(3, 2, &mut rng), Some(9), None),
            (off_grid(2, 4, &mut rng), off_grid(4, 3, &mut rng), None, None),
        ];
        for (a, b, s_a, s_b) in &cases {
            let m = 1usize << a.n_row_vars;
            let k = 1usize << a.n_col_vars;
            let n = 1usize << b.n_col_vars;
            let a_canon: Vec<u64> = a.evals.iter().map(canon_u64).collect();
            let b_canon: Vec<u64> = b.evals.iter().map(canon_u64).collect();
            let got = resident_dev_gemm_model::<F>(&a_canon, *s_a, &b_canon, *s_b, m, k, n);
            assert_eq!(got, matmul_field(a, b).evals, "resident-dev GEMM must equal matmul_field");
            let (want, _) = ozaki_grad_gemm_scaled(a, *s_a, b, *s_b);
            assert_eq!(got, want.evals, "resident-dev GEMM must equal ozaki_grad_gemm_scaled");
        }
    }

    /// **THE UNGATED GATE ON THE cuBLAS GEMM BACKEND.**
    ///
    /// `cuda/ozaki_int8_gemm.cu`'s limb-pair GEMM is now `cublasGemmEx`
    /// (`CUDA_R_8I → CUDA_R_32I`, `CUBLAS_COMPUTE_32I`) with the old naive WMMA
    /// kernel demoted to a fallback. The arithmetic cannot move — signed int8 into
    /// int32 is exact and associative, so every tiling and every backend gives the
    /// bit-identical answer — but cuBLAS is COLUMN-major and our tensors are not,
    /// so the `.cu` asks it for `Cᵀ` with the operands swapped and one transposed.
    /// A wrong `transa`/`lda` in that permutation is the whole risk, and it is
    /// invisible on a laptop with no nvcc and no GPU.
    ///
    /// [`dev_i8_gemm_layout_model`] replays that argument tuple under cuBLAS's own
    /// column-major indexing, on top of the padded staging buffers the split kernel
    /// writes, in BOTH B layouts: row-major (the two host-plane entries) and
    /// column-major (`transpose = 1`, the fused resident arm, which writes its own
    /// planes and stages them K-major for the tensor cores' "TN" form). It must
    /// equal the plain row-major product in every one.
    ///
    /// **The shapes are deliberately not multiples of 16.** The pad/remainder path
    /// is where layout bugs live; a suite of powers of two would pass with `lda`
    /// and `ldb` swapped whenever `Kp == Np`.
    #[test]
    fn the_device_gemm_layout_is_the_row_major_product_in_both_b_layouts() {
        let mut rng = test_rng();
        for &(m, k, n) in &[
            (17usize, 33usize, 15usize), // nothing aligned
            (1, 1, 1),                   // all pad
            (16, 16, 16),                // exactly one tile
            (31, 17, 48),                // Kp != Np, so a swapped ld is visible
            (5, 64, 7),
            (48, 16, 16), // Mp != Np
        ] {
            let a: Vec<i8> = (0..m * k).map(|_| rng.gen_range(-128i32..=127) as i8).collect();
            let b: Vec<i8> = (0..k * n).map(|_| rng.gen_range(-128i32..=127) as i8).collect();
            // The value the witness needs: the plain row-major int32 product (the
            // same CPU mirror the batched WMMA path has always been gated on).
            let want = limb_gemm_batched_cpu(&a, 1, &b, 1, m, k, n);
            assert!(want.iter().any(|&v| v != 0), "NON-VACUITY: shape {m}x{k}x{n} gave an all-zero product");
            let np = n.div_ceil(16) * 16;
            let mp = m.div_ceil(16) * 16;
            for b_col_major in [false, true] {
                let got = dev_i8_gemm_layout_model(&a, &b, m, k, n, b_col_major);
                for i in 0..m {
                    for j in 0..n {
                        assert_eq!(
                            got[i * np + j],
                            want[i * n + j],
                            "({i},{j}) of {m}x{k}x{n}, b_col_major={b_col_major}"
                        );
                    }
                }
                // The pad region is the product of zero rows/columns, so it must be
                // zero. A nonzero there is a wrong `lda`/`ldb` reading real data
                // into the padding — which the top-left comparison alone can miss.
                for i in 0..mp {
                    for j in 0..np {
                        if i >= m || j >= n {
                            assert_eq!(
                                got[i * np + j],
                                0,
                                "pad ({i},{j}) of {m}x{k}x{n}, b_col_major={b_col_major}"
                            );
                        }
                    }
                }
            }
        }
    }

    /// `to_balanced_limbs_i128` reconstructs a spread of values exactly, digits in i8.
    #[test]
    fn balanced_limbs_reconstruct_exactly() {
        let mut rng = test_rng();
        let mut vals: Vec<i128> =
            vec![0, 1, -1, 127, 128, -128, -129, 255, 256, -100_000, 1 << 50, -(1 << 50)];
        for _ in 0..1000 {
            vals.push(rng.gen_range(-(1i128 << 63)..(1i128 << 63)));
        }
        for x in vals {
            let l = balanced_limb_count_exact(x.unsigned_abs());
            let limbs = to_balanced_limbs_i128(x, l);
            let mut acc = 0i128;
            for (i, &d) in limbs.iter().enumerate() {
                assert!((-128..=127).contains(&(d as i64)), "digit {d} out of i8 range");
                acc += (d as i128) * 256i128.pow(i as u32);
            }
            assert_eq!(acc, x, "balanced base-256 must reconstruct {x}");
            // nth_balanced_limb agrees with the vector decomposition.
            for (i, &d) in limbs.iter().enumerate() {
                assert_eq!(nth_balanced_limb(x, i), d, "nth_balanced_limb mismatch at {i} for {x}");
            }
        }
    }
}
