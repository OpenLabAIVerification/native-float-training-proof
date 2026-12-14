//! Arch §4 assembly: a device-RESIDENT FAITHFUL MLP block (forward + backward +
//! SGD) — composing the resident spine (`witness_gemm → restrict → sum-check →
//! cast`, from `resident::spine::chain`/`resident::spine::whole_model`/`resident::spine::backward`) with
//! the resident non-spine MLP ops (`hadamard`/`dmul`/`gather`/`rmsnorm`/`drmsnorm`,
//! from `resident::mlp::ops`, wired as `GpuPipeline` methods) so a WHOLE SwiGLU MLP
//! block runs device-to-device with NO host island between ops (ledger-checked).
//!
//! Faithful op order reproduced (from `stark/mlp/backward_ext.rs`):
//!   forward:  cast(x) → rmsnorm → gate = normed·Wgate ─┐  up = normed·Wup
//!             → silu = SiLU(gate) [gather] → h = silu ⊙ up → out = h·Wdown
//!   backward: grad_h = grad_out·Wdownᵀ ; grad_Wdown = hᵀ·grad_out
//!             → (grad_silu, grad_up) = dmul(grad_h, up, silu)
//!             → grad_gate = grad_silu ⊙ silu'(gate) [gather deriv + hadamard = d-SiLU]
//!             → grad_normed_g = grad_gate·Wgateᵀ ; grad_Wgate = normedᵀ·grad_gate
//!             → grad_normed_u = grad_up·Wupᵀ   ;   grad_Wup   = normedᵀ·grad_up
//!             → grad_normed = grad_normed_g + grad_normed_u
//!             → grad_x = drmsnorm(grad_normed, x_c) ; W' = W − lr·grad_W (×3)
//!
//! CAST PLACEMENT: per the established spine precedent
//! (`resident::spine::whole_model::resident_whole_model_spine`), the layer-boundary cast is
//! demonstrated on the ONE valid exact-dyadic operand — the input activation `x`
//! (`cast_values` panics on arbitrary field elements, so the deep GEMM products
//! gate/up/silu/h are NOT re-cast; they are proved via GEMM→restrict→sum-check).
//!
//! RESIDENCY: every O(2ⁿ) tensor (activations, gradients, adjoints) stays on
//! device across ops; only the one-time weights (Wgate/Wup/Wdown + the silu/deriv
//! tables), the input `x`, `grad_out`, the small eq-vectors, and the Fiat–Shamir
//! scalars cross the bus. The O(seq) rmsnorm scalars (`rf`/`coef`) and the gather
//! `perm` (modeled as on-device leading-bit index extraction) are the arch's
//! sanctioned host-scalar side-channel, NOT the forbidden O(2ⁿ) crossings. Gated
//! WITHOUT a GPU on the `gpu_pipeline` CPU mirror + ledger (the bit-exact oracle);
//! under `cuda_kernels` the same op sequence runs on the device kernels and the
//! ledger counts are the cudaMemcpy volume.

use crate::goldilocks::{Goldilocks, Goldilocks2};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline, ResidentSumcheck, TransferLedger};
use crate::resident::mlp::ops::{canonical, drmsnorm_coef, drmsnorm_ref, gather_ref, hadamard_ref, rmsnorm_ref};
use crate::sumcheck_ext::{restrict_base_by_ext, verify_ext};
use crate::transcript::Transcript;
use ark_ff::Zero;

type B = Goldilocks;
type E = Goldilocks2;

/// Derive the lookup permutation for the SiLU/dSiLU gather from the (resident)
/// gate activation: `perm[i] = canonical(gate[i]) mod table_len`. A deterministic
/// function of the resident operand — on device it is an integer leading-bit index
/// extraction (no host round-trip); here it is the bit-exact oracle both the
/// resident chain and the reference use identically.
fn derive_perm(gate: &[B], table_len: usize) -> Vec<usize> {
    gate.iter().map(|&g| (canonical(g) as usize) % table_len).collect()
}

/// Outcome of the resident MLP block FORWARD: the block output `out = h·Wdown`
/// plus every forward activation (host views, no bus cost) needed to drive the
/// backward, the proven `out` claim, whether the ordinary verifier accepted, and
/// the transfer ledger.
pub struct MlpForwardOutcome {
    pub out: Vec<B>,
    pub xc: Vec<B>,
    pub normed: Vec<B>,
    pub gate: Vec<B>,
    pub up: Vec<B>,
    pub silu: Vec<B>,
    pub h: Vec<B>,
    pub perm: Vec<usize>,
    pub rs: ResidentSumcheck,
    pub verified: bool,
    pub ledger: TransferLedger,
}

/// Outcome of the resident MLP block BACKWARD + SGD: the input-gradient adjoint
/// `grad_x` (chains to the previous layer), the three weight gradients + their
/// SGD-updated masters, the proven `grad_x` claim, whether it verified, and the
/// ledger. All host views (no bus cost).
pub struct MlpBackwardOutcome {
    pub grad_x: Vec<B>,
    pub grad_wgate: Vec<B>,
    pub grad_wup: Vec<B>,
    pub grad_wdown: Vec<B>,
    pub wgate_new: Vec<B>,
    pub wup_new: Vec<B>,
    pub wdown_new: Vec<B>,
    pub rs: ResidentSumcheck,
    pub verified: bool,
    pub ledger: TransferLedger,
}

/// The forward faithful SwiGLU MLP block, threaded device-to-device through the
/// resident spine + resident MLP ops, proving the block-output `out` claim.
///
/// Dims: `x` is `2^r0 × 2^dm` (rows × d_model), exact dyadics at `frac` (the
/// boundary-cast operand); `wgate`/`wup` are `2^dm × 2^df`; `wdown` is
/// `2^df × 2^dm`; `silu_table` is the public gather table (any length ≥ 1); `rf`
/// is the per-row (`2^r0`) rmsnorm reciprocal-sqrt scalar. `eq_f`/`eq_g`
/// (len `2^r0`) restrict `out`'s rows; the sum-check has `dm` rounds.
#[allow(clippy::too_many_arguments)]
pub fn resident_mlp_block_forward(
    x: &[B],
    frac: u32,
    wgate: &[B],
    wup: &[B],
    wdown: &[B],
    silu_table: &[B],
    rf: &[B],
    eq_f: &[E],
    eq_g: &[E],
    r0: usize,
    dm: usize,
    df: usize,
    label: &'static [u8],
) -> MlpForwardOutcome {
    let (rows, dmodel) = (1usize << r0, 1usize << dm);
    let mut p = GpuPipeline::new();

    // ---- forward chain, all resident --------------------------------------
    let x_dev = p.upload_base(x);
    let (xc_dev, _q) = p.cast_resident::<crate::bf16::Bf16>(&x_dev, frac); // spine op #4
    let normed = p.rmsnorm_resident(&xc_dev, rf, rows, dmodel);
    let wgate_dev = p.upload_base(wgate);
    let wup_dev = p.upload_base(wup);
    let gate = p.witness_gemm(&normed, &wgate_dev, r0, dm, df); // 2^r0 × 2^df
    let up = p.witness_gemm(&normed, &wup_dev, r0, dm, df); // 2^r0 × 2^df
    let table_dev = p.upload_base(silu_table);
    let perm = derive_perm(gate.host_view(), silu_table.len());
    let silu = p.gather_resident(&table_dev, &perm); // SiLU lookup
    let h = p.hadamard_resident(&silu, &up); // h = silu ⊙ up
    let wdown_dev = p.upload_base(wdown);
    let out = p.witness_gemm(&h, &wdown_dev, r0, df, dm); // 2^r0 × 2^dm

    // ---- prove the block-output claim -------------------------------------
    let f = p.restrict(&out, eq_f, rows, dmodel, true);
    let g = p.restrict(&out, eq_g, rows, dmodel, true);
    let mut pt = Transcript::new(label);
    let rs = p.sumcheck_resident(&f, &g, &mut pt);
    let mut vt = Transcript::new(label);
    let verified = match verify_ext(rs.claimed_sum, dm, &rs.proof, &mut vt) {
        Some((point, expected)) => point == rs.point && expected == rs.f_final * rs.g_final,
        None => false,
    };

    MlpForwardOutcome {
        out: out.host_view().to_vec(),
        xc: xc_dev.host_view().to_vec(),
        normed: normed.host_view().to_vec(),
        gate: gate.host_view().to_vec(),
        up: up.host_view().to_vec(),
        silu: silu.host_view().to_vec(),
        h: h.host_view().to_vec(),
        perm,
        rs,
        verified,
        ledger: p.ledger(),
    }
}

/// The backward faithful SwiGLU MLP block + SGD, threaded device-to-device,
/// proving the `grad_x` adjoint claim (which depends on the WHOLE backward chain
/// through `drmsnorm`). Consumes the forward activations (`xc`, `normed`, `up`,
/// `silu`, `perm`) saved by [`resident_mlp_block_forward`].
///
/// `grad_out` is `2^r0 × 2^dm`; `deriv_table` is the public SiLU-derivative gather
/// table; `eq_f`/`eq_g` (len `2^r0`) restrict `grad_x`'s rows; the sum-check has
/// `dm` rounds. `coef` is derived host-side as `rf³·2^-dm` (rmsnorm over `2^dm`).
#[allow(clippy::too_many_arguments)]
pub fn resident_mlp_block_backward(
    grad_out: &[B],
    xc: &[B],
    normed: &[B],
    up: &[B],
    silu: &[B],
    perm: &[usize],
    rf: &[B],
    wgate: &[B],
    wup: &[B],
    wdown: &[B],
    deriv_table: &[B],
    eq_f: &[E],
    eq_g: &[E],
    r0: usize,
    dm: usize,
    df: usize,
    lr: B,
    label: &'static [u8],
) -> MlpBackwardOutcome {
    let (rows, dmodel, dff) = (1usize << r0, 1usize << dm, 1usize << df);
    let inv_n = crate::wide::pow2::<B>(-(dm as i32));
    let coef = drmsnorm_coef(rf, inv_n);

    let mut p = GpuPipeline::new();
    // One-time uploads (resident): the incoming gradient, saved acts, weights.
    let grad_out_dev = p.upload_base(grad_out);
    let xc_dev = p.upload_base(xc);
    let normed_dev = p.upload_base(normed);
    let up_dev = p.upload_base(up);
    let silu_dev = p.upload_base(silu);
    let wgate_dev = p.upload_base(wgate);
    let wup_dev = p.upload_base(wup);
    let wdown_dev = p.upload_base(wdown);
    let deriv_dev = p.upload_base(deriv_table);

    // grad_h = grad_out · Wdownᵀ ; grad_Wdown = hᵀ · grad_out ------------------
    let wdownt = p.transpose_resident(&wdown_dev, dff, dmodel); // (2^dm × 2^df)
    let grad_h = p.witness_gemm(&grad_out_dev, &wdownt, r0, dm, df); // 2^r0 × 2^df
    // h = silu ⊙ up (resident, recomputed from saved acts for grad_Wdown).
    let h_dev = p.hadamard_resident(&silu_dev, &up_dev);
    let ht = p.transpose_resident(&h_dev, rows, dff); // (2^df × 2^r0)
    let grad_wdown = p.witness_gemm(&ht, &grad_out_dev, df, r0, dm); // 2^df × 2^dm

    // (grad_silu, grad_up) = dmul(grad_h, up, silu) ----------------------------
    let (grad_silu, grad_up) = p.dmul_resident(&grad_h, &up_dev, &silu_dev);

    // d-SiLU: grad_gate = grad_silu ⊙ silu'(gate) [gather deriv-table + hadamard]
    let silu_prime = p.gather_resident(&deriv_dev, perm);
    let grad_gate = p.hadamard_resident(&grad_silu, &silu_prime);

    // gate path: grad_normed_g = grad_gate·Wgateᵀ ; grad_Wgate = normedᵀ·grad_gate
    let wgatet = p.transpose_resident(&wgate_dev, dmodel, dff); // (2^df × 2^dm)
    let grad_normed_g = p.witness_gemm(&grad_gate, &wgatet, r0, df, dm); // 2^r0 × 2^dm
    let normedt = p.transpose_resident(&normed_dev, rows, dmodel); // (2^dm × 2^r0)
    let grad_wgate = p.witness_gemm(&normedt, &grad_gate, dm, r0, df); // 2^dm × 2^df

    // up path: grad_normed_u = grad_up·Wupᵀ ; grad_Wup = normedᵀ·grad_up --------
    let wupt = p.transpose_resident(&wup_dev, dmodel, dff); // (2^df × 2^dm)
    let grad_normed_u = p.witness_gemm(&grad_up, &wupt, r0, df, dm); // 2^r0 × 2^dm
    let grad_wup = p.witness_gemm(&normedt, &grad_up, dm, r0, df); // 2^dm × 2^df

    // grad_normed = grad_normed_g + grad_normed_u ; grad_x = drmsnorm(...) ------
    let grad_normed = p.add_resident(&grad_normed_g, &grad_normed_u);
    let grad_x = p.drmsnorm_resident(&grad_normed, &xc_dev, rf, &coef, rows, dmodel);

    // SGD master updates W' = W − lr·grad_W (resident) -------------------------
    let wgate_new = p.sgd_update(&wgate_dev, &grad_wgate, lr);
    let wup_new = p.sgd_update(&wup_dev, &grad_wup, lr);
    let wdown_new = p.sgd_update(&wdown_dev, &grad_wdown, lr);

    // ---- prove the grad_x adjoint claim (depends on the whole chain) ----------
    let f = p.restrict(&grad_x, eq_f, rows, dmodel, true);
    let g = p.restrict(&grad_x, eq_g, rows, dmodel, true);
    let mut pt = Transcript::new(label);
    let rs = p.sumcheck_resident(&f, &g, &mut pt);
    let mut vt = Transcript::new(label);
    let verified = match verify_ext(rs.claimed_sum, dm, &rs.proof, &mut vt) {
        Some((point, expected)) => point == rs.point && expected == rs.f_final * rs.g_final,
        None => false,
    };

    MlpBackwardOutcome {
        grad_x: grad_x.host_view().to_vec(),
        grad_wgate: grad_wgate.host_view().to_vec(),
        grad_wup: grad_wup.host_view().to_vec(),
        grad_wdown: grad_wdown.host_view().to_vec(),
        wgate_new: wgate_new.host_view().to_vec(),
        wup_new: wup_new.host_view().to_vec(),
        wdown_new: wdown_new.host_view().to_vec(),
        rs,
        verified,
        ledger: p.ledger(),
    }
}

/// Outcome of the combined resident MLP block (forward + backward + SGD in one
/// pipeline scope) — the production-dim bench entry's return.
pub struct MlpBlockOutcome {
    pub out: Vec<B>,
    pub grad_x: Vec<B>,
    pub fwd_rs: ResidentSumcheck,
    pub fwd_verified: bool,
    pub bwd_rs: ResidentSumcheck,
    pub bwd_verified: bool,
    pub ledger: TransferLedger,
}

/// Force a resident base buffer back to host and re-upload it — the per-op
/// round-trip a NON-resident prover pays at each op boundary (the traffic the
/// residency invariant eliminates). Mirrors `resident::spine::whole_model::roundtrip_base`.
fn roundtrip_base(p: &mut GpuPipeline, d: &DeviceResident<B>) -> DeviceResident<B> {
    let h = p.download_base(d);
    p.upload_base(&h)
}

/// The WHOLE faithful MLP block — forward + backward + SGD — in ONE pipeline
/// scope, at arbitrary dims, proving BOTH the forward `out` claim and the backward
/// `grad_x` claim with resident sum-checks the ordinary verifier accepts. This is
/// the production-dim TIMING HOOK: call at `dm=11` (d_model 2048), `df=13`
/// (d_ff 8192) with `resident=true` for the full-residency number.
///
/// `resident=true` chains device-to-device (the invariant: only weights/inputs
/// cross once, only FS scalars come back); `resident=false` round-trips every
/// witness output through host (the A/B baseline). Both paths compute the
/// bit-identical claims (the gates anchor this vs the reference).
#[allow(clippy::too_many_arguments)]
pub fn resident_mlp_block(
    x: &[B],
    frac: u32,
    wgate: &[B],
    wup: &[B],
    wdown: &[B],
    silu_table: &[B],
    deriv_table: &[B],
    grad_out: &[B],
    rf: &[B],
    eq_ff: &[E],
    eq_fg: &[E],
    eq_bf: &[E],
    eq_bg: &[E],
    r0: usize,
    dm: usize,
    df: usize,
    lr: B,
    resident: bool,
    label: &'static [u8],
) -> MlpBlockOutcome {
    let (rows, dmodel, dff) = (1usize << r0, 1usize << dm, 1usize << df);
    let inv_n = crate::wide::pow2::<B>(-(dm as i32));
    let coef = drmsnorm_coef(rf, inv_n);
    let rt = |p: &mut GpuPipeline, d: &DeviceResident<B>| if resident { d.clone() } else { roundtrip_base(p, d) };

    let mut p = GpuPipeline::new();

    // ---- forward -----------------------------------------------------------
    let x_dev = p.upload_base(x);
    let (xc_dev0, _q) = p.cast_resident::<crate::bf16::Bf16>(&x_dev, frac);
    let xc_dev = rt(&mut p, &xc_dev0);
    let normed0 = p.rmsnorm_resident(&xc_dev, rf, rows, dmodel);
    let normed = rt(&mut p, &normed0);
    let wgate_dev = p.upload_base(wgate);
    let wup_dev = p.upload_base(wup);
    let gate0 = p.witness_gemm(&normed, &wgate_dev, r0, dm, df);
    let gate = rt(&mut p, &gate0);
    let up0 = p.witness_gemm(&normed, &wup_dev, r0, dm, df);
    let up = rt(&mut p, &up0);
    let table_dev = p.upload_base(silu_table);
    let perm = derive_perm(gate.host_view(), silu_table.len());
    let silu0 = p.gather_resident(&table_dev, &perm);
    let silu = rt(&mut p, &silu0);
    let h0 = p.hadamard_resident(&silu, &up);
    let h = rt(&mut p, &h0);
    let wdown_dev = p.upload_base(wdown);
    let out0 = p.witness_gemm(&h, &wdown_dev, r0, df, dm);
    let out = rt(&mut p, &out0);

    let ff = p.restrict(&out, eq_ff, rows, dmodel, true);
    let fg = p.restrict(&out, eq_fg, rows, dmodel, true);
    let mut fpt = Transcript::new(label);
    let fwd_rs = p.sumcheck_resident(&ff, &fg, &mut fpt);
    let mut fvt = Transcript::new(label);
    let fwd_verified = match verify_ext(fwd_rs.claimed_sum, dm, &fwd_rs.proof, &mut fvt) {
        Some((point, expected)) => point == fwd_rs.point && expected == fwd_rs.f_final * fwd_rs.g_final,
        None => false,
    };
    let out_host = out.host_view().to_vec();

    // ---- backward ----------------------------------------------------------
    let grad_out_dev = p.upload_base(grad_out);
    let deriv_dev = p.upload_base(deriv_table);
    let wdownt = p.transpose_resident(&wdown_dev, dff, dmodel);
    let grad_h0 = p.witness_gemm(&grad_out_dev, &wdownt, r0, dm, df);
    let grad_h = rt(&mut p, &grad_h0);
    let ht = p.transpose_resident(&h, rows, dff);
    let grad_wdown0 = p.witness_gemm(&ht, &grad_out_dev, df, r0, dm);
    let grad_wdown = rt(&mut p, &grad_wdown0);

    let (grad_silu0, grad_up0) = p.dmul_resident(&grad_h, &up, &silu);
    let grad_silu = rt(&mut p, &grad_silu0);
    let grad_up = rt(&mut p, &grad_up0);
    let silu_prime = p.gather_resident(&deriv_dev, &perm);
    let grad_gate0 = p.hadamard_resident(&grad_silu, &silu_prime);
    let grad_gate = rt(&mut p, &grad_gate0);

    let wgatet = p.transpose_resident(&wgate_dev, dmodel, dff);
    let grad_normed_g0 = p.witness_gemm(&grad_gate, &wgatet, r0, df, dm);
    let grad_normed_g = rt(&mut p, &grad_normed_g0);
    let normedt = p.transpose_resident(&normed, rows, dmodel);
    let grad_wgate0 = p.witness_gemm(&normedt, &grad_gate, dm, r0, df);
    let _grad_wgate = rt(&mut p, &grad_wgate0);

    let wupt = p.transpose_resident(&wup_dev, dmodel, dff);
    let grad_normed_u0 = p.witness_gemm(&grad_up, &wupt, r0, df, dm);
    let grad_normed_u = rt(&mut p, &grad_normed_u0);
    let grad_wup0 = p.witness_gemm(&normedt, &grad_up, dm, r0, df);
    let _grad_wup = rt(&mut p, &grad_wup0);

    let grad_normed = p.add_resident(&grad_normed_g, &grad_normed_u);
    let grad_x0 = p.drmsnorm_resident(&grad_normed, &xc_dev, rf, &coef, rows, dmodel);
    let grad_x = rt(&mut p, &grad_x0);

    // SGD master updates.
    let _wgate_new = p.sgd_update(&wgate_dev, &grad_wgate0, lr);
    let _wup_new = p.sgd_update(&wup_dev, &grad_wup0, lr);
    let _wdown_new = p.sgd_update(&wdown_dev, &grad_wdown, lr);

    let bf = p.restrict(&grad_x, eq_bf, rows, dmodel, true);
    let bg = p.restrict(&grad_x, eq_bg, rows, dmodel, true);
    let mut bpt = Transcript::new(label);
    let bwd_rs = p.sumcheck_resident(&bf, &bg, &mut bpt);
    let mut bvt = Transcript::new(label);
    let bwd_verified = match verify_ext(bwd_rs.claimed_sum, dm, &bwd_rs.proof, &mut bvt) {
        Some((point, expected)) => point == bwd_rs.point && expected == bwd_rs.f_final * bwd_rs.g_final,
        None => false,
    };

    MlpBlockOutcome {
        out: out_host,
        grad_x: grad_x.host_view().to_vec(),
        fwd_rs,
        fwd_verified,
        bwd_rs,
        bwd_verified,
        ledger: p.ledger(),
    }
}

// ===========================================================================
// Independent references (naive field GEMM + production cast/restrict), so the
// gates are not circular.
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

/// Independent forward reference: `cast_values` + `rmsnorm_ref` + naive GEMMs +
/// `gather_ref` + `hadamard_ref`. Returns `(out, xc, normed, gate, up, silu, h, perm)`.
#[allow(clippy::too_many_arguments)]
pub fn mlp_forward_reference(
    x: &[B],
    frac: u32,
    wgate: &[B],
    wup: &[B],
    wdown: &[B],
    silu_table: &[B],
    rf: &[B],
    r0: usize,
    dm: usize,
    df: usize,
) -> (Vec<B>, Vec<B>, Vec<B>, Vec<B>, Vec<B>, Vec<B>, Vec<B>, Vec<usize>) {
    let (rows, dmodel, dff) = (1usize << r0, 1usize << dm, 1usize << df);
    let q = crate::cast::cast_values::<B, crate::bf16::Bf16>(x, frac);
    let xc: Vec<B> = q.iter().map(|v| v.to_field::<B>()).collect();
    let normed = rmsnorm_ref(&xc, rf, rows, dmodel);
    let gate = naive_gemm(&normed, wgate, rows, dmodel, dff);
    let up = naive_gemm(&normed, wup, rows, dmodel, dff);
    let perm = derive_perm(&gate, silu_table.len());
    let silu = gather_ref(silu_table, &perm);
    let h = hadamard_ref(&silu, &up);
    let out = naive_gemm(&h, wdown, rows, dff, dmodel);
    (out, xc, normed, gate, up, silu, h, perm)
}

/// Reference for the forward `out` claimed sum (Σ f·g over the restricted rows).
#[allow(clippy::too_many_arguments)]
pub fn mlp_forward_claim_reference(
    x: &[B],
    frac: u32,
    wgate: &[B],
    wup: &[B],
    wdown: &[B],
    silu_table: &[B],
    rf: &[B],
    eq_f: &[E],
    eq_g: &[E],
    r0: usize,
    dm: usize,
    df: usize,
) -> E {
    let (out, ..) = mlp_forward_reference(x, frac, wgate, wup, wdown, silu_table, rf, r0, dm, df);
    let (rows, dmodel) = (1usize << r0, 1usize << dm);
    let f = restrict_base_by_ext(&out, eq_f, rows, dmodel, true);
    let g = restrict_base_by_ext(&out, eq_g, rows, dmodel, true);
    f.iter().zip(&g).fold(E::zero(), |acc, (&a, &b)| acc + a * b)
}

/// Independent backward reference. Returns
/// `(grad_x, grad_wgate, grad_wup, grad_wdown, wgate', wup', wdown', grad_x_claim)`.
#[allow(clippy::too_many_arguments)]
pub fn mlp_backward_reference(
    grad_out: &[B],
    xc: &[B],
    normed: &[B],
    up: &[B],
    silu: &[B],
    perm: &[usize],
    rf: &[B],
    wgate: &[B],
    wup: &[B],
    wdown: &[B],
    deriv_table: &[B],
    eq_f: &[E],
    eq_g: &[E],
    r0: usize,
    dm: usize,
    df: usize,
    lr: B,
) -> (Vec<B>, Vec<B>, Vec<B>, Vec<B>, Vec<B>, Vec<B>, Vec<B>, E) {
    let (rows, dmodel, dff) = (1usize << r0, 1usize << dm, 1usize << df);
    let inv_n = crate::wide::pow2::<B>(-(dm as i32));
    let coef = drmsnorm_coef(rf, inv_n);

    let grad_h = naive_gemm(grad_out, &transpose(wdown, dff, dmodel), rows, dmodel, dff);
    let h = hadamard_ref(silu, up);
    let grad_wdown = naive_gemm(&transpose(&h, rows, dff), grad_out, dff, rows, dmodel);
    let grad_silu: Vec<B> = grad_h.iter().zip(up).map(|(&g, &u)| g * u).collect();
    let grad_up: Vec<B> = grad_h.iter().zip(silu).map(|(&g, &s)| g * s).collect();
    let silu_prime = gather_ref(deriv_table, perm);
    let grad_gate = hadamard_ref(&grad_silu, &silu_prime);
    let grad_normed_g = naive_gemm(&grad_gate, &transpose(wgate, dmodel, dff), rows, dff, dmodel);
    let grad_wgate = naive_gemm(&transpose(normed, rows, dmodel), &grad_gate, dmodel, rows, dff);
    let grad_normed_u = naive_gemm(&grad_up, &transpose(wup, dmodel, dff), rows, dff, dmodel);
    let grad_wup = naive_gemm(&transpose(normed, rows, dmodel), &grad_up, dmodel, rows, dff);
    let grad_normed: Vec<B> = grad_normed_g.iter().zip(&grad_normed_u).map(|(&a, &b)| a + b).collect();
    let grad_x = drmsnorm_ref(&grad_normed, xc, rf, &coef, rows, dmodel);

    let wgate_new: Vec<B> = wgate.iter().zip(&grad_wgate).map(|(&a, &g)| a - lr * g).collect();
    let wup_new: Vec<B> = wup.iter().zip(&grad_wup).map(|(&a, &g)| a - lr * g).collect();
    let wdown_new: Vec<B> = wdown.iter().zip(&grad_wdown).map(|(&a, &g)| a - lr * g).collect();

    let f = restrict_base_by_ext(&grad_x, eq_f, rows, dmodel, true);
    let g = restrict_base_by_ext(&grad_x, eq_g, rows, dmodel, true);
    let claim = f.iter().zip(&g).fold(E::zero(), |acc, (&a, &b)| acc + a * b);

    (grad_x, grad_wgate, grad_wup, grad_wdown, wgate_new, wup_new, wdown_new, claim)
}

#[cfg(test)]
mod tests;
