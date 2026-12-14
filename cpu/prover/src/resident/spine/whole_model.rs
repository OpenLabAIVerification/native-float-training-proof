//! The WHOLE-MODEL resident chain — the generalization of the two-layer forward
//! ([`crate::resident::spine::chain::resident_two_layer`]) and backward
//! ([`crate::resident::spine::backward::resident_two_layer_backward`]) models to an
//! arbitrary L-layer MLP stack (see `RESIDENT_PROVER_ARCH.md`).
//!
//! This is the true per-token whole-model residency target: across a stack of L
//! linear layers the activations (forward) and the gradient adjoints (backward)
//! chain layer-to-layer ENTIRELY ON DEVICE. Only the per-layer weights are
//! uploaded once (H→D) and only the Fiat–Shamir scalars cross the bus (round-polys
//! D→H, challenges H→D). No O(2ⁿ) activation / adjoint / gradient buffer ever
//! re-crosses PCIe between layers — the invariant.
//!
//! Forward:  x0 → x1 = x0·W1 → x2 = x1·W2 → … → xL, each xᵢ resident (consumes
//! the resident xᵢ₋₁ directly).
//! Backward: from grad_xL, for each layer i = L..1
//!     grad_Wᵢ = xᵢ₋₁ᵀ · grad_xᵢ      (weight gradient)
//!     grad_xᵢ₋₁ = grad_xᵢ · Wᵢᵀ      (input gradient, the resident adjoint chain)
//!     Wᵢ' = Wᵢ − lr·grad_Wᵢ          (fp32 master SGD update)
//! the intermediate adjoint grad_xᵢ feeds layer i−1's backward WITHOUT crossing
//! the bus.
//!
//! Proven exactly as the two-layer models do: the final layer-1 `grad_W1` claim
//! (forward: the final `xL` claim) is restricted into two operands and reduced by
//! a resident product sum-check, whose proof the ORDINARY `verify_ext` accepts —
//! residency does not touch the transcript, so soundness is untouched. Gated on
//! the [`crate::gpu_pipeline`] CPU mirror + ledger (the bit-exact oracle), WITHOUT
//! a GPU; under `cuda_kernels` the same op sequence runs on the device kernels and
//! the ledger counts are the cudaMemcpy volume.

use crate::bf16::Bf16;
use crate::cast::cast_values;
use crate::dyadic::Dyadic;
use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::gpu_pipeline::{
    DeviceResident, GpuPipeline, ResidentSumcheck, TransferLedger, BASE_ELEM_BYTES, EXT_ELEM_BYTES,
};
use crate::sumcheck_ext::{restrict_base_by_ext, verify_ext};
use crate::transcript::Transcript;
use ark_ff::Zero;

type B = Goldilocks;
type E = Goldilocks2;

/// Outcome of an L-layer resident forward chain: the final activation `xL`
/// (read via `host_view`, no bus cost), the proven `xL` claim sum-check, whether
/// the ordinary verifier accepted, and the full transfer ledger.
pub struct ForwardOutcome {
    pub x_final: Vec<B>,
    pub rs: ResidentSumcheck,
    pub verified: bool,
    pub ledger: TransferLedger,
}

/// Outcome of an L-layer resident backward + SGD chain: per-layer weight
/// gradients and updated masters (index `i` = layer `i+1`, i.e. `[0]` is layer 1),
/// the final input gradient `grad_x0`, the proven layer-1 `grad_W1` claim, whether
/// it verified, and the transfer ledger. All read via `host_view` (no bus cost).
pub struct WholeBackwardOutcome {
    pub grad_w: Vec<Vec<B>>,
    pub w_new: Vec<Vec<B>>,
    pub grad_x0: Vec<B>,
    pub rs: ResidentSumcheck,
    pub verified: bool,
    pub ledger: TransferLedger,
}

/// Run the whole L-layer forward chain resident and prove the final `xL` claim.
///
/// `x0` is `2^r0 × 2^dims[0]`; layer `i` (0-based) multiplies by `weights[i]`
/// (`2^dims[i] × 2^dims[i+1]`), producing `x_{i+1}` (`2^r0 × 2^dims[i+1]`), which
/// stays resident and feeds layer `i+1` directly. `L = weights.len() =
/// dims.len()-1`. `eq_f`/`eq_g` (len `2^r0`) restrict `xL`'s rows into the two
/// sum-check operands; the sum-check has `dims[L]` rounds. Only the weights (and
/// `x0`) upload once and only FS scalars come back — no activation crosses the bus.
pub fn resident_whole_model_forward(
    x0: &[B],
    weights: &[&[B]],
    eq_f: &[E],
    eq_g: &[E],
    r0: usize,
    dims: &[usize],
    label: &'static [u8],
) -> ForwardOutcome {
    let l = weights.len();
    assert_eq!(dims.len(), l + 1, "dims must be [k0, k1, …, kL] (len L+1)");
    let kl = dims[l];
    let (rows, cols) = (1usize << r0, 1usize << kl);

    let mut p = GpuPipeline::new();
    let mut cur = p.upload_base(x0); // activation in, resident (2^r0 × 2^dims[0])
    for i in 0..l {
        let w_dev = p.upload_base(weights[i]); // weight pinned once
        // layer i+1 eats the resident x_i directly — no bus traffic between layers.
        cur = p.witness_gemm(&cur, &w_dev, r0, dims[i], dims[i + 1]);
    }
    // Operand-build by restricting the final resident activation xL, then reduce.
    let f_dev = p.restrict(&cur, eq_f, rows, cols, true);
    let g_dev = p.restrict(&cur, eq_g, rows, cols, true);
    let mut pt = Transcript::new(label);
    let rs = p.sumcheck_resident(&f_dev, &g_dev, &mut pt);

    let mut vt = Transcript::new(label);
    let verified = match verify_ext(rs.claimed_sum, kl, &rs.proof, &mut vt) {
        Some((point, expected)) => point == rs.point && expected == rs.f_final * rs.g_final,
        None => false,
    };

    // SEAM 19: see `GpuPipeline::host_or_absent` — a no-oracle placeholder is
    // ABSENT, not empty, and this harness's caller skips the cross-check then.
    let x_final = p.host_or_absent(&cur).unwrap_or_default();
    ForwardOutcome { x_final, rs, verified, ledger: p.ledger() }
}

/// Run the whole L-layer backward adjoint + SGD chain resident and prove the
/// final layer-1 `grad_W1` claim.
///
/// `acts[i]` is layer `i`'s input `x_i` (`2^r0 × 2^dims[i]`), for `i = 0..L`
/// (`acts.len() == L`, the saved forward activations feeding each layer's
/// backward). `weights[i]` is `W_{i+1}` (`2^dims[i] × 2^dims[i+1]`). `grad_xL`
/// (`2^r0 × 2^dims[L]`) is the incoming gradient. For `i = L..1` it forms
/// `grad_Wᵢ = xᵢ₋₁ᵀ·grad_xᵢ`, `grad_xᵢ₋₁ = grad_xᵢ·Wᵢᵀ` (the resident adjoint
/// chain), and `Wᵢ' = Wᵢ − lr·grad_Wᵢ`. `eq_f`/`eq_g` (len `2^dims[0]`) restrict
/// `grad_W1`'s rows; the proven sum-check has `dims[1]` rounds. Only the weights /
/// activations / grad_xL upload once and only FS scalars come back — every
/// grad_xᵢ adjoint stays resident.
#[allow(clippy::too_many_arguments)]
pub fn resident_whole_model_backward(
    acts: &[&[B]],
    weights: &[&[B]],
    grad_xl: &[B],
    eq_f: &[E],
    eq_g: &[E],
    r0: usize,
    dims: &[usize],
    lr: B,
    label: &'static [u8],
) -> WholeBackwardOutcome {
    let l = weights.len();
    assert_eq!(dims.len(), l + 1, "dims must be [k0, k1, …, kL] (len L+1)");
    assert_eq!(acts.len(), l, "acts must be x_0..x_{{L-1}} (len L)");
    assert!(l >= 1, "need at least one layer");

    let mut p = GpuPipeline::new();
    // Upload the per-layer inputs and weights once (H→D, one-time), plus grad_xL.
    let act_dev: Vec<_> = acts.iter().map(|a| p.upload_base(a)).collect();
    let w_dev: Vec<_> = weights.iter().map(|w| p.upload_base(w)).collect();
    let mut grad_x = p.upload_base(grad_xl); // grad_x_L (resident from above)

    // Per-layer results, index [i] = layer i+1.
    let mut grad_w_dev = vec![None; l];
    let mut w_new_dev = vec![None; l];

    // Backward from layer L down to layer 1; grad_x is the resident adjoint chain.
    for j in (1..=l).rev() {
        let i = j - 1; // 0-based layer index
        let (d_in, d_out) = (dims[i], dims[i + 1]);
        // grad_W_j = x_{j-1}ᵀ · grad_x_j   (2^d_in × 2^d_out)
        let xt = p.transpose_resident(&act_dev[i], 1 << r0, 1 << d_in); // (2^d_in × 2^r0)
        let gw = p.witness_gemm(&xt, &grad_x, d_in, r0, d_out);
        // grad_x_{j-1} = grad_x_j · W_jᵀ   (2^r0 × 2^d_in), resident to next iter.
        let wt = p.transpose_resident(&w_dev[i], 1 << d_in, 1 << d_out); // (2^d_out × 2^d_in)
        let gx_prev = p.witness_gemm(&grad_x, &wt, r0, d_out, d_in);
        // Master SGD update W_j' = W_j − lr·grad_W_j (resident).
        let wn = p.sgd_update(&w_dev[i], &gw, lr);

        grad_w_dev[i] = Some(gw);
        w_new_dev[i] = Some(wn);
        grad_x = gx_prev; // feeds layer j-1 WITHOUT crossing the bus
    }

    // Prove the final layer-1 grad_W1 claim (depends on the whole chained adjoint).
    let gw1 = grad_w_dev[0].as_ref().expect("grad_W1 present");
    let (rows, cols) = (1usize << dims[0], 1usize << dims[1]);
    let f = p.restrict(gw1, eq_f, rows, cols, true);
    let g = p.restrict(gw1, eq_g, rows, cols, true);
    let mut pt = Transcript::new(label);
    let rs = p.sumcheck_resident(&f, &g, &mut pt);
    let mut vt = Transcript::new(label);
    let verified = match verify_ext(rs.claimed_sum, dims[1], &rs.proof, &mut vt) {
        Some((point, expected)) => point == rs.point && expected == rs.f_final * rs.g_final,
        None => false,
    };

    // host_view reads (NO ledger/bus cost — the residency ledger stays clean).
    let grad_w = grad_w_dev
        .iter()
        .map(|g| p.host_or_absent(g.as_ref().expect("grad_W present")).unwrap_or_default())
        .collect();
    let w_new = w_new_dev
        .iter()
        .map(|w| p.host_or_absent(w.as_ref().expect("W' present")).unwrap_or_default())
        .collect();
    WholeBackwardOutcome {
        grad_w,
        w_new,
        grad_x0: p.host_or_absent(&grad_x).unwrap_or_default(),
        rs,
        verified,
        ledger: p.ledger(),
    }
}

// ---------------------------------------------------------------------------
// Independent references (naive field GEMM), so the gates are not circular.
// ---------------------------------------------------------------------------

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

/// Reference forward: chain naive GEMMs x0·W1·…·WL, returning xL.
pub fn whole_model_forward_reference(x0: &[B], weights: &[&[B]], r0: usize, dims: &[usize]) -> Vec<B> {
    let mut cur = x0.to_vec();
    for i in 0..weights.len() {
        cur = naive_gemm(&cur, weights[i], 1 << r0, 1 << dims[i], 1 << dims[i + 1]);
    }
    cur
}

/// Reference for the forward `xL` claimed sum (Σ f·g over the restricted operands).
pub fn whole_model_forward_claim_reference(
    x0: &[B],
    weights: &[&[B]],
    eq_f: &[E],
    eq_g: &[E],
    r0: usize,
    dims: &[usize],
) -> E {
    let xl = whole_model_forward_reference(x0, weights, r0, dims);
    let (rows, cols) = (1usize << r0, 1usize << dims[weights.len()]);
    let f = restrict_base_by_ext(&xl, eq_f, rows, cols, true);
    let g = restrict_base_by_ext(&xl, eq_g, rows, cols, true);
    f.iter().zip(&g).fold(E::zero(), |acc, (&x, &y)| acc + x * y)
}

/// Reference backward: naive grad_W / grad_x chain + SGD masters. Returns
/// `(grad_w[i]=layer i+1, w_new[i], grad_x0)`.
pub fn whole_model_backward_reference(
    acts: &[&[B]],
    weights: &[&[B]],
    grad_xl: &[B],
    r0: usize,
    dims: &[usize],
    lr: B,
) -> (Vec<Vec<B>>, Vec<Vec<B>>, Vec<B>) {
    let l = weights.len();
    let mut grad_w = vec![Vec::new(); l];
    let mut w_new = vec![Vec::new(); l];
    let mut grad_x = grad_xl.to_vec();
    for j in (1..=l).rev() {
        let i = j - 1;
        let (d_in, d_out) = (dims[i], dims[i + 1]);
        let xt = transpose(acts[i], 1 << r0, 1 << d_in);
        let gw = naive_gemm(&xt, &grad_x, 1 << d_in, 1 << r0, 1 << d_out);
        let wt = transpose(weights[i], 1 << d_in, 1 << d_out);
        let gx_prev = naive_gemm(&grad_x, &wt, 1 << r0, 1 << d_out, 1 << d_in);
        let wn: Vec<B> = weights[i].iter().zip(&gw).map(|(&a, &g)| a - lr * g).collect();
        grad_w[i] = gw;
        w_new[i] = wn;
        grad_x = gx_prev;
    }
    (grad_w, w_new, grad_x)
}

// ===========================================================================
// The production-scale SPINE (forward + backward + SGD, one pipeline scope) —
// the A/B target the `resident_spine_bench` measures. This threads all FOUR
// resident spine ops per the arch chain `GEMM → restrict → sum-check → cast`
// (the cast is the layer-boundary requant, applied to the input activation that
// feeds the first matmul — the one place with a valid exact-dyadic operand;
// `cast_values` panics on arbitrary field elements, so the deep GEMM products
// are NOT re-cast, only proved via GEMM→restrict→sum-check). A single
// `resident` switch toggles device-to-device residency (the invariant) vs the
// per-op round-trip baseline: with `resident=false` every witness output is
// forced back to host and re-uploaded (`download_base`+`upload_base`), which the
// [`TransferLedger`] records as exactly the O(2ⁿ) traffic residency eliminates.
// ===========================================================================

/// Outcome of one whole-model resident SPINE (forward + backward + SGD).
pub struct SpineOutcome {
    /// Final forward activation `x_L` (`host_view`, no bus cost).
    pub x_final: Vec<B>,
    /// The layer-boundary cast re-embed of the input activation (spine op #4).
    pub cast_reembed: Vec<B>,
    /// Proven forward `x_L` claim + whether the ordinary verifier accepted.
    pub fwd_rs: ResidentSumcheck,
    pub fwd_verified: bool,
    /// Backward per-matmul weight gradients / updated masters (index = matmul).
    pub grad_w: Vec<Vec<B>>,
    pub w_new: Vec<Vec<B>>,
    /// Final input gradient `grad_x0` (the resident adjoint chain's bottom).
    pub grad_x0: Vec<B>,
    /// Proven backward `grad_W1` claim + whether it verified.
    pub bwd_rs: ResidentSumcheck,
    pub bwd_verified: bool,
    /// The whole-spine transfer ledger.
    pub ledger: TransferLedger,
}

/// Force a resident base buffer back to host and re-upload it — the per-op
/// round-trip a NON-resident prover pays at each witness→next-op boundary. The
/// [`TransferLedger`] records the O(2ⁿ) D→H + H→D; the residency path skips it.
fn roundtrip_base(p: &mut GpuPipeline, d: &DeviceResident<B>) -> DeviceResident<B> {
    let h = p.download_base(d);
    p.upload_base(&h)
}

/// Run the whole-model forward + backward + SGD SPINE in one pipeline scope, at
/// arbitrary L-layer dims, proving BOTH the forward `x_L` claim and the backward
/// `grad_W1` claim with resident sum-checks the ordinary verifier accepts.
///
/// `x0` (`2^r0 × 2^dims[0]`) must be exact dyadics at `cast_frac` (the boundary
/// cast operand); `weights[i]` is `2^dims[i] × 2^dims[i+1]`; `grad_xl`
/// (`2^r0 × 2^dims[L]`) is the incoming top gradient. `eq_f*`/`eq_g*` restrict
/// the forward `x_L` rows (len `2^r0`) and the backward `grad_W1` rows
/// (len `2^dims[0]`). `resident=true` chains device-to-device (the invariant:
/// only weights/inputs cross once, only FS scalars come back); `resident=false`
/// round-trips every witness output (the baseline). Both paths compute the
/// bit-identical claims (gated vs [`whole_model_spine_reference`]).
#[allow(clippy::too_many_arguments)]
pub fn resident_whole_model_spine(
    x0: &[B],
    cast_frac: u32,
    weights: &[&[B]],
    grad_xl: &[B],
    eq_ff: &[E],
    eq_fg: &[E],
    eq_bf: &[E],
    eq_bg: &[E],
    r0: usize,
    dims: &[usize],
    lr: B,
    resident: bool,
    label: &'static [u8],
) -> SpineOutcome {
    let l = weights.len();
    assert_eq!(dims.len(), l + 1, "dims must be [k0, …, kL] (len L+1)");
    assert!(l >= 1, "spine needs at least one layer");

    let mut p = GpuPipeline::new();
    // No-mirror TIMING (box-only): ZKML_TIMING_ONLY on the resident path skips the
    // CPU oracle in every resident op so the wall-clock is the true device-only
    // spine. Sound now that all spine ops honor the flag. Per-op baseline keeps the
    // mirror (needs the round-trip model); correctness gates never set it.
    if resident && crate::runtime::flag("ZKML_TIMING_ONLY") {
        p.set_timing_only(true);
    }

    // ---- forward: cast(x0) → GEMM chain, activations chain resident ----------
    let x0_dev = p.upload_base(x0);
    // Spine op #4 (the layer-boundary cast): quantize the input activation to
    // Bf16 and re-embed as the resident operand feeding layer 1's matmul.
    let (x0c_dev, _q) = p.cast_resident::<Bf16>(&x0_dev, cast_frac);
    let mut cur = if resident { x0c_dev } else { roundtrip_base(&mut p, &x0c_dev) };
    // SEAM 19: under a no-oracle mode these O(2^n) reads are PLACEHOLDERS the
    // A/B correctness cross-check skips anyway (`resident_spine_bench` gates on
    // `ZKML_TIMING_ONLY`). `host_or_absent` makes that explicit at the call site
    // instead of returning a silent `&[]` that reads as "an empty tensor".
    let cast_reembed = p.host_or_absent(&cur).unwrap_or_default();
    let mut acts: Vec<DeviceResident<B>> = Vec::with_capacity(l); // acts[i] = layer i input
    let mut w_devs: Vec<DeviceResident<B>> = Vec::with_capacity(l);
    for i in 0..l {
        acts.push(cur.clone()); // x_i feeds layer i's backward (resident, no bus)
        let w = p.upload_base(weights[i]); // weight pinned once
        let mut out = p.witness_gemm(&cur, &w, r0, dims[i], dims[i + 1]);
        if !resident {
            out = roundtrip_base(&mut p, &out); // baseline: the witness round-trip
        }
        w_devs.push(w);
        cur = out;
    }
    // cur = x_L. Operand-build (restrict) + resident sum-check on the xL claim.
    let (frows, fcols) = (1usize << r0, 1usize << dims[l]);
    let f = p.restrict(&cur, eq_ff, frows, fcols, true);
    let g = p.restrict(&cur, eq_fg, frows, fcols, true);
    let mut fpt = Transcript::new(label);
    let fwd_rs = p.sumcheck_resident(&f, &g, &mut fpt);
    let mut fvt = Transcript::new(label);
    let fwd_verified = match verify_ext(fwd_rs.claimed_sum, dims[l], &fwd_rs.proof, &mut fvt) {
        Some((point, expected)) => point == fwd_rs.point && expected == fwd_rs.f_final * fwd_rs.g_final,
        None => false,
    };
    let x_final = p.host_or_absent(&cur).unwrap_or_default();

    // ---- backward: grad adjoint chain + SGD masters, all resident ------------
    let mut grad_x = p.upload_base(grad_xl); // grad_x_L (incoming, one-time)
    let mut grad_w_dev: Vec<Option<DeviceResident<B>>> = (0..l).map(|_| None).collect();
    let mut w_new_dev: Vec<Option<DeviceResident<B>>> = (0..l).map(|_| None).collect();
    for j in (1..=l).rev() {
        let i = j - 1;
        let (d_in, d_out) = (dims[i], dims[i + 1]);
        // grad_W_j = x_{j-1}ᵀ · grad_x_j.
        let xt = p.transpose_resident(&acts[i], 1 << r0, 1 << d_in);
        let mut gw = p.witness_gemm(&xt, &grad_x, d_in, r0, d_out);
        if !resident {
            gw = roundtrip_base(&mut p, &gw);
        }
        // grad_x_{j-1} = grad_x_j · W_jᵀ (the resident adjoint, feeds layer j-1).
        let wt = p.transpose_resident(&w_devs[i], 1 << d_in, 1 << d_out);
        let mut gx_prev = p.witness_gemm(&grad_x, &wt, r0, d_out, d_in);
        if !resident {
            gx_prev = roundtrip_base(&mut p, &gx_prev);
        }
        let wn = p.sgd_update(&w_devs[i], &gw, lr);
        grad_w_dev[i] = Some(gw);
        w_new_dev[i] = Some(wn);
        grad_x = gx_prev;
    }

    // Prove the layer-1 grad_W1 claim (depends on the whole chained adjoint).
    let gw1 = grad_w_dev[0].as_ref().expect("grad_W1 present");
    let (brows, bcols) = (1usize << dims[0], 1usize << dims[1]);
    let bf = p.restrict(gw1, eq_bf, brows, bcols, true);
    let bg = p.restrict(gw1, eq_bg, brows, bcols, true);
    let mut bpt = Transcript::new(label);
    let bwd_rs = p.sumcheck_resident(&bf, &bg, &mut bpt);
    let mut bvt = Transcript::new(label);
    let bwd_verified = match verify_ext(bwd_rs.claimed_sum, dims[1], &bwd_rs.proof, &mut bvt) {
        Some((point, expected)) => point == bwd_rs.point && expected == bwd_rs.f_final * bwd_rs.g_final,
        None => false,
    };

    let grad_w = grad_w_dev
        .iter()
        .map(|g| p.host_or_absent(g.as_ref().expect("grad_W present")).unwrap_or_default())
        .collect();
    let w_new = w_new_dev
        .iter()
        .map(|w| p.host_or_absent(w.as_ref().expect("W' present")).unwrap_or_default())
        .collect();
    SpineOutcome {
        x_final,
        cast_reembed,
        fwd_rs,
        fwd_verified,
        grad_w,
        w_new,
        grad_x0: p.host_or_absent(&grad_x).unwrap_or_default(),
        bwd_rs,
        bwd_verified,
        ledger: p.ledger(),
    }
}

/// Independent reference for the whole SPINE (naive GEMMs + production
/// `cast_values`/`restrict_base_by_ext`), so the gate is not circular. Returns
/// `(x_final, fwd_claim, grad_x0, grad_w, w_new, bwd_claim, cast_reembed)`.
#[allow(clippy::too_many_arguments)]
pub fn whole_model_spine_reference(
    x0: &[B],
    cast_frac: u32,
    weights: &[&[B]],
    grad_xl: &[B],
    eq_ff: &[E],
    eq_fg: &[E],
    eq_bf: &[E],
    eq_bg: &[E],
    r0: usize,
    dims: &[usize],
    lr: B,
) -> (Vec<B>, E, Vec<B>, Vec<Vec<B>>, Vec<Vec<B>>, E, Vec<B>) {
    let l = weights.len();
    // Boundary cast of the input activation.
    let q = cast_values::<B, Bf16>(x0, cast_frac);
    let x0c: Vec<B> = q.iter().map(|v| v.to_field::<B>()).collect();
    // Forward chain, saving each layer's input (acts[i] = x_i, i = 0..L-1).
    let mut acts: Vec<Vec<B>> = Vec::with_capacity(l);
    let mut cur = x0c.clone();
    for i in 0..l {
        acts.push(cur.clone());
        cur = naive_gemm(&cur, weights[i], 1 << r0, 1 << dims[i], 1 << dims[i + 1]);
    }
    let x_final = cur.clone();
    let (frows, fcols) = (1usize << r0, 1usize << dims[l]);
    let ff = restrict_base_by_ext(&x_final, eq_ff, frows, fcols, true);
    let fg = restrict_base_by_ext(&x_final, eq_fg, frows, fcols, true);
    let fwd_claim = ff.iter().zip(&fg).fold(E::zero(), |acc, (&x, &y)| acc + x * y);

    // Backward + SGD reference (consumes the forward acts).
    let act_refs: Vec<&[B]> = acts.iter().map(|a| a.as_slice()).collect();
    let (grad_w, w_new, grad_x0) =
        whole_model_backward_reference(&act_refs, weights, grad_xl, r0, dims, lr);
    let (brows, bcols) = (1usize << dims[0], 1usize << dims[1]);
    let bf = restrict_base_by_ext(&grad_w[0], eq_bf, brows, bcols, true);
    let bg = restrict_base_by_ext(&grad_w[0], eq_bg, brows, bcols, true);
    let bwd_claim = bf.iter().zip(&bg).fold(E::zero(), |acc, (&x, &y)| acc + x * y);

    (x_final, fwd_claim, grad_x0, grad_w, w_new, bwd_claim, x0c)
}

#[cfg(test)]
mod tests;
