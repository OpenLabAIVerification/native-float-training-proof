//! Masked LM head, shifted/masked cross-entropy loss (`ce_grad`, `tgt_shift`),
//! `unembed^T` dgrad (`k = 12`), `dU` wgrad (D-s on `g_embedding` with transposed point),
//! and final masked `d-RMSNorm`.
//!
//! Author: Deepak Buddha
//!
//! Privacy invariants (`TV_M1_SPRINT_SPEC.md` sections 2.3(f)-(g), 2.5, 3.4, 3.7):
//! - ZERO reveals of `sum_exp_int`, `sum_exp_field`, `smax`, `token_ids`, `sum_sq`,
//!   `dot`, or gradients: every unit is private-safe (masked) from line 1.
//! - `tgt` (`S x V = 2^20` at Llama Nano 8M) is committed in oracle 6 and bound to the
//!   gather one-hot `O` through [`shift_mle_eval`] (`O(log S)` verifier work); any wrong
//!   shift or unmasked position `S - 1` is refused by name with [`NAME_TGT_SHIFT`].
//! - CE `1/N` scale and softmax row denominators are checked privately via committed
//!   per-row `ce_denom` and private exp/softmax sites (`ExpSplit`, `ExpFinal`,
//!   `SmaxFinal`, `SmaxOpen`); a tampered `1/N` or row scale is refused by name with
//!   [`NAME_CE_SCALE`] or [`Site::SmaxFinal`].
//! - `unembed^T` dgrad (`k = 12`) reuses `reduce::masked_weight_ds` directly on the
//!   oracle-5 weight slot.
//! - `dU` wgrad runs MSC form D-s against oracle-6 `g_embedding` at `transpose_point(rho, nm)`
//!   (joined via [`HomeScalarSplit`] in tied mode).
//! - Final `d-RMSNorm` uses committed per-row `drms_dot_{2L}` and forward's committed
//!   `rowscale_vec_{2L}` in oracle 6 (no `sum_sq` or `dot` clear reveal).

pub use super::embed_masked::{check_secret_mask_nontrivial, draw_unit_rho, NAME_TRIVIAL_MASK};
use super::embed_masked::{
    build_ds_closing_lin_claim, degs_with_raise, eq_eval_ext, inv_two_pow, kappa_at,
    scalar_group_term, tied_head_point, DsClosing, HomeScalarSplit, ScalarGroupRef, SlotRef,
    NAME_DS_SHAPE,
};
use crate::goldilocks::{lift, Ext as E, Goldilocks as B};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::matmul::EvalClaim;
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use zkml_reduction::fasr_next::msc::{LinClaim, LinTerm, ORACLE_BOUNDARY, ORACLE_MODEL};
use zkml_reduction::fasr_next::site::Site;
use zkml_reduction::skel::v4v::bwd_head;
pub use zkml_reduction::skel::v4v::bwd_head::{CeScale, LossMask, RowMask};

/// Refusal name for F-mask: wrong shift or unmasked position `S - 1` (spec 3.4, 3.7).
pub const NAME_TGT_SHIFT: &str = "masked tgt_shift: wrong shift or unmasked position S-1";
/// Refusal name for F-scale: tampered or inconsistent CE `1/N` scale (spec 3.4, 3.7).
pub const NAME_CE_SCALE: &str = "masked ce_grad: wrong or zero 1/N scale";
/// Refusal name for Stage B.2 Head/Bridge `AuxBwd` chain shape, slot, or schedule mismatch.
pub const NAME_HEAD_AUX_SHAPE: &str = "head_aux_chain: schedule, shape, or slot mismatch";

/// Oracle-6 slot name for the committed shifted/masked target one-hot (`S x V = 2^20`).
pub const SLOT_TGT: &str = "tgt";
/// Oracle-6 slot name prefix for committed per-row d-RMSNorm dot products (`drms_dot_i`).
pub const SLOT_DRMS_DOT_PREFIX: &str = "drms_dot";
/// Oracle-6 slot name prefix for forward's committed per-row RMSNorm scales (`rowscale_vec_i`).
pub const SLOT_ROWSCALE_PREFIX: &str = "rowscale_vec";
/// Oracle-6 slot name for the private per-row CE softmax denominator (`S` cells, never revealed).
pub const SLOT_CE_DENOM: &str = "ce_denom";

/// Port site labels for masked head/loss backward units.
pub const SITE_TGT_SHIFT: &str = "tgt_shift";
pub const SITE_CE_GRAD: &str = "ce_grad";
pub const SITE_CE_SMAX_DENOM: &str = "ce_denom_ds";
pub const SITE_CE_SOFTMAX_DIV: &str = "ce_softmax_div";
pub const SITE_HEAD_DU: &str = "head_du_ds";
pub const SITE_HEAD_DRMS_TERM1: &str = "head_drms_t1";
pub const SITE_HEAD_DRMS_TERM2: &str = "head_drms_t2";
pub const SITE_HEAD_DRMS_DOT: &str = "head_drms_dot_ds";

/// Canonical oracle-6 `drms_dot_i` slot name (`i = 2 * L` for final norm).
pub fn drms_dot_slot_name(norm_index: usize) -> String {
    format!("{SLOT_DRMS_DOT_PREFIX}_{norm_index}")
}

/// Canonical oracle-6 `rowscale_vec_i` slot name (`i = 2 * L` for final norm).
pub fn rowscale_slot_name(norm_index: usize) -> String {
    format!("{SLOT_ROWSCALE_PREFIX}_{norm_index}")
}

/// Log2 dimensions of the masked head and loss units (`S = 2^ns, d = 2^nm, V = 2^nv`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MaskedHeadDims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
}

impl MaskedHeadDims {
    /// Llama Nano 8M shape (`S = 256, d = 256, V = 4096`).
    pub const NANO: Self = Self { n_s_vars: 8, n_model_vars: 8, n_vocab_vars: 12 };

    pub const fn s(self) -> usize {
        1usize << self.n_s_vars
    }
    pub const fn d(self) -> usize {
        1usize << self.n_model_vars
    }
    pub const fn v(self) -> usize {
        1usize << self.n_vocab_vars
    }
}

/// Loss-mask mode (spec 2.3 (g), D11): public in debug rows, committed in oracle 6 otherwise.
pub enum LossMaskMode<'a> {
    /// Public post-shift row mask (`S` entries in `{0, 1}` with `mask[S - 1] == 0`),
    /// validated through [`RowMask::from_tokens`].
    Public(&'a [B]),
    /// Public token-indexed loss mask (`S` booleans; bit `t` scores token `t`),
    /// shifted via [`RowMask::from_tokens`] so row `S - 1` is always masked off.
    PublicTokens(&'a [bool]),
    /// Private committed row mask in oracle 6 (`S` cells, never revealed in clear).
    Committed {
        mask_dev: &'a DeviceResident<B>,
        mask_slot: SlotRef,
    },
}

/// Claimed cross-entropy scale accepted by [`prove_ce_grad_masked`],
/// [`check_public_mask_and_ce_scale`], and [`verify_ce_scale_and_softmax_relation`].
///
/// The canonical type of record is [`CeScale`] (FP32 RNE integer mantissa +
/// declared binary exponent `-shift`, never a Goldilocks modular inverse).
/// Passing a raw field scalar [`B`] is checked strictly against
/// `B::from(u64::from(want.mant))` (never `N^-1 mod p`), so a caller passing
/// `255^-1 mod p` is refused at runtime with [`NAME_CE_SCALE`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CeScaleClaim {
    /// Full verifier [`CeScale`] (`n`, FP32 `bits`, integer `mant`, `shift`).
    Exact(CeScale),
    /// Field multiplier only; accepted iff it equals `B::from(u64::from(want.mant))`.
    Multiplier(B),
}

impl From<CeScale> for CeScaleClaim {
    fn from(s: CeScale) -> Self {
        Self::Exact(s)
    }
}

impl From<B> for CeScaleClaim {
    fn from(m: B) -> Self {
        Self::Multiplier(m)
    }
}

/// Public shift-MLE evaluation mode (allows paired mutant kill for F-mask in spec 3.4, 3.7).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ShiftMleMode {
    /// Production exact next-token shift indicator `1_{r < S - 1 && y == r + 1}`.
    Exact,
    /// Paired test mutant (spec 3.4 / 3.7): evaluates shift MLE as identity `eq(r, y)`.
    #[cfg(any(test, feature = "test-support"))]
    IdentityMutant,
}

/// Exact `O(log S)` multilinear extension of the next-token causal shift indicator:
///
/// `Shift(r, y) = 1` iff `r in {0, ..., 2^n - 2}` and `y = r + 1`, and `0` otherwise
/// (in particular, `Shift(2^n - 1, y) = 0` for all `y`, unconditionally masking position `S - 1`).
///
/// Little-endian bit order (`r_row[0]` = LSB, matching `eq_eval` across `sprint_tree`).
/// Cost: `O(n) = O(log S)` field multiplications.
pub fn shift_mle_eval(r_row: &[E], y_row: &[E]) -> Result<E, &'static str> {
    if r_row.len() != y_row.len() || r_row.is_empty() {
        return Err(NAME_TGT_SHIFT);
    }
    let one = E::one();
    // Carry-chain DP for y = r + 1 with carry_in = 1 and carry_out = 0 (no wrap at S - 1).
    let mut dp_c0 = E::zero();
    let mut dp_c1 = one;
    for (&rk, &yk) in r_row.iter().zip(y_row) {
        let eq_k = rk * yk + (one - rk) * (one - yk);
        let next_c0 = dp_c0 * eq_k + dp_c1 * (one - rk) * yk;
        let next_c1 = dp_c1 * rk * (one - yk);
        dp_c0 = next_c0;
        dp_c1 = next_c1;
    }
    Ok(dp_c0)
}

/// Evaluate the shift MLE under `mode` (`Exact` in production; `IdentityMutant` only in tests).
pub fn eval_shift_mle_with_mode(
    r_row: &[E],
    y_row: &[E],
    mode: ShiftMleMode,
) -> Result<E, &'static str> {
    match mode {
        ShiftMleMode::Exact => shift_mle_eval(r_row, y_row),
        #[cfg(any(test, feature = "test-support"))]
        ShiftMleMode::IdentityMutant => eq_eval_ext(r_row, y_row).map_err(|_| NAME_TGT_SHIFT),
    }
}

/// Build the dense `S`-element evaluation table `tab[y] = Shift~(r_row, y)` for fixed `r_row`
/// (`y in 0..S`). Because `Shift(r, y) = 1_{y > 0 && r == y - 1}`, `tab[0] = 0` and
/// `tab[y] = eq(r_row, y - 1)` for `y in 1..S` (exact multilinear extension in `r_row`!).
pub fn shift_mle_table_for_r(r_row: &[E]) -> Result<Vec<E>, &'static str> {
    if r_row.is_empty() || r_row.len() >= 24 {
        return Err(NAME_TGT_SHIFT);
    }
    let s = 1usize << r_row.len();
    let eq_r = eq_table_ext(r_row);
    let mut tab = vec![E::zero(); s];
    for y in 1..s {
        tab[y] = eq_r[y - 1];
    }
    Ok(tab)
}

/// Host `eq(point, .)` table of length `2^point.len()` (little-endian bit order).
pub fn eq_table_ext(point: &[E]) -> Vec<E> {
    let one = E::one();
    let mut v = vec![one];
    for &z in point {
        let one_minus_z = one - z;
        let mut next = Vec::with_capacity(v.len() * 2);
        for &cur in &v {
            next.push(cur * one_minus_z);
        }
        for &cur in &v {
            next.push(cur * z);
        }
        v = next;
    }
    v
}

/// Validate a post-shift public row mask `&[B]` (`S >= 2` power of 2, entries
/// in `{0, 1}`, row `S - 1` strictly `0`) and construct it through the verifier's
/// [`RowMask::from_tokens`] so row `S - 1` is unconditionally masked off.
pub fn public_row_mask(mask: &[B]) -> Result<RowMask, &'static str> {
    let s = mask.len();
    if s < 2 || !s.is_power_of_two() {
        return Err(NAME_TGT_SHIFT);
    }
    let zero = B::zero();
    let one = B::one();
    for &m in mask {
        if m != zero && m != one {
            return Err(NAME_TGT_SHIFT);
        }
    }
    if mask[s - 1] != zero {
        return Err(NAME_TGT_SHIFT);
    }
    let mut token_mask = vec![false; s];
    for r in 0..(s - 1) {
        token_mask[r + 1] = mask[r] == one;
    }
    let rm = RowMask::from_tokens(&token_mask);
    debug_assert!(!rm.rows()[s - 1]);
    Ok(rm)
}

/// Convert a token-indexed loss mask (`bit t`: token `t` is a scored target)
/// via [`RowMask::from_tokens`] into the post-shift [`RowMask`] and `{0, 1}`
/// base-field row vector (row `S - 1` always 0).
pub fn row_mask_from_tokens(token_mask: &[bool]) -> Result<(RowMask, Vec<B>), &'static str> {
    let s = token_mask.len();
    if s < 2 || !s.is_power_of_two() {
        return Err(NAME_TGT_SHIFT);
    }
    let rm = RowMask::from_tokens(token_mask);
    let bs = rm
        .rows()
        .iter()
        .map(|&keep| if keep { B::one() } else { B::zero() })
        .collect();
    Ok((rm, bs))
}

fn check_ce_scale_claim(want: CeScale, claimed_scale: CeScaleClaim) -> Result<CeScale, &'static str> {
    match claimed_scale {
        CeScaleClaim::Exact(c) => {
            if c != want {
                return Err(NAME_CE_SCALE);
            }
        }
        CeScaleClaim::Multiplier(m) => {
            if m != B::from(u64::from(want.mant)) {
                return Err(NAME_CE_SCALE);
            }
        }
    }
    Ok(want)
}

/// Validate a public post-shift row mask via [`RowMask::from_tokens`] and check
/// `claimed_scale` against the statement's FP32 RNE [`CeScale`] (`mant * 2^-shift`,
/// never a Goldilocks modular inverse `N^-1 mod p`).
///
/// Refuses:
/// - non-power-of-2 or `< 2` shape, non-boolean entries, or unmasked `S - 1`
///   with [`NAME_TGT_SHIFT`],
/// - `N == 0` (all masked) or tampered `claimed_scale` (including `N^-1 mod p`)
///   with [`NAME_CE_SCALE`].
pub fn check_public_mask_and_ce_scale(
    mask: &[B],
    claimed_scale: impl Into<CeScaleClaim>,
) -> Result<CeScale, &'static str> {
    let rm = public_row_mask(mask)?;
    if rm.weight() == 0 {
        return Err(NAME_CE_SCALE);
    }
    let want = bwd_head::ce_scale(&LossMask::Public(rm), mask.len() as u32)
        .map_err(|_| NAME_CE_SCALE)?;
    check_ce_scale_claim(want, claimed_scale.into())
}

/// Validate a token-indexed loss mask directly via [`RowMask::from_tokens`]
/// (row `S - 1` always masked off) and check `claimed_scale` against [`CeScale`].
pub fn check_token_mask_and_ce_scale(
    token_mask: &[bool],
    claimed_scale: CeScale,
) -> Result<(RowMask, CeScale), &'static str> {
    let s = token_mask.len();
    if s < 2 || !s.is_power_of_two() {
        return Err(NAME_TGT_SHIFT);
    }
    let rm = RowMask::from_tokens(token_mask);
    if rm.weight() == 0 {
        return Err(NAME_CE_SCALE);
    }
    let want = bwd_head::ce_scale(&LossMask::Public(rm.clone()), s as u32)
        .map_err(|_| NAME_CE_SCALE)?;
    let checked = check_ce_scale_claim(want, CeScaleClaim::Exact(claimed_scale))?;
    Ok((rm, checked))
}

/// Verify a `tgt_shift` final relation at `(r_row, r_y)`:
/// checks `claimed_shift_eval == Shift~(r_row, r_y)` and `mask_last_ok`.
/// Refuses any wrong shift or unmasked position `S - 1` with [`NAME_TGT_SHIFT`].
pub fn verify_tgt_shift_relation(
    r_row: &[E],
    r_y: &[E],
    claimed_shift_eval: E,
    mode: ShiftMleMode,
) -> Result<(), &'static str> {
    let want = eval_shift_mle_with_mode(r_row, r_y, mode)?;
    if claimed_shift_eval == want {
        Ok(())
    } else {
        Err(NAME_TGT_SHIFT)
    }
}

/// Verify the private softmax denominator / scale relation for a CE row evaluation.
/// Refuses a tampered FP32 RNE [`CeScale`] (including a Goldilocks field inverse)
/// with [`NAME_CE_SCALE`] or a tampered softmax row scale
/// (`p * ce_denom + rem != 2^softmax_frac * exp_num`) with [`Site::SmaxFinal`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CeScaleRefusal {
    CeScale(&'static str),
    SoftmaxSite(Site),
}

pub fn verify_ce_scale_and_softmax_relation(
    active_n: usize,
    claimed_scale: impl Into<CeScaleClaim>,
    softmax_frac: u32,
    p_eval: E,
    denom_eval: E,
    rem_eval: E,
    exp_eval: E,
) -> Result<CeScale, CeScaleRefusal> {
    let want = CeScale::of_count(active_n as u64)
        .ok_or(CeScaleRefusal::CeScale(NAME_CE_SCALE))?;
    let checked = check_ce_scale_claim(want, claimed_scale.into())
        .map_err(CeScaleRefusal::CeScale)?;
    let scale = lift(crate::wide::pow2::<B>(softmax_frac as i32));
    if p_eval * denom_eval + rem_eval != scale * exp_eval {
        return Err(CeScaleRefusal::SoftmaxSite(Site::SmaxFinal));
    }
    Ok(checked)
}

// ---------------------------------------------------------------------------
// 1. Masked `tgt_shift`: binds oracle-6 `tgt` (`S x V`) to gather one-hot `O`
//    through the public shift MLE (`O(log S)` verifier work).
// ---------------------------------------------------------------------------

/// Output of the masked `tgt_shift` unit.
#[derive(Clone, Debug)]
pub struct TgtShiftMaskedOut {
    /// Masked claim on the gather one-hot `O` (`S x V`) at `[r_c || r_y]`.
    pub onehot_claim: EvalClaim<E>,
    /// Optional masked claim on the committed loss mask (`S` cells) when `LossMaskMode::Committed`.
    pub mask_claim: Option<EvalClaim<E>>,
    /// Masked wire body for the shift sum-check (`O(log S)` public shift MLE at close).
    pub shift_masked: zkml_reduction::resident::reduce::masked_port::MaskedPort,
    /// Optional masked wire body for the mask-product step when `LossMaskMode::Committed`.
    pub mask_masked: Option<zkml_reduction::resident::reduce::masked_port::MaskedPort>,
    /// Canonical D-s closing record(s) binding oracle-6 `tgt` at `tgt_point`.
    pub closings: Vec<DsClosing>,
    /// Public `Shift~(r_eff, r_y)` evaluated by the verifier in `O(log S)`.
    pub shift_mle_at_close: E,
}

/// Prove masked `tgt_shift`: binds committed oracle-6 `tgt` (`S x V`) at point
/// `tgt_point = [r_c (nv) || r_r (ns)]` to the gather one-hot `O` (`S x V`) via:
///
/// - **Public mask**: `tgt(r_c, r_r) = sum_{y in 0..S} [sum_r eq(r_r, r) * mask[r] * Shift(r, y)] * O(r_c, y)`.
///   Enforces `mask[S - 1] == 0` (refuses with [`NAME_TGT_SHIFT`]); runs 1 masked D-s unit over
///   `y` (`ns` rounds) with `set_msc_input_claim(0)` and oracle-6 term `-eps * 2^-ns * tgt(tgt_point)`.
///   When `mask[r] == 1` for all `r < S - 1` (unpadded), the weight is identically `Shift~(r_r, y)`,
///   evaluated by the verifier in `O(log S)` via [`shift_mle_eval`].
/// - **Committed mask** (D11 private data):
///   1. 3-operand D-s unit over `r` (`eq(r_r, r) * mask[r] * shifted_O(r_c, r) = tgt(r_c, r_r)`)
///      binding oracle-6 `tgt` and yielding masked claims on `mask(r_1)` and `shifted_O(r_c, r_1)`.
///   2. 2-operand masked shift unit over `y` (`sum_y Shift~(r_1, y) * O(r_c, y) = shifted_O(r_c, r_1)`),
///      whose public factor at `y = r_y` is `shift_mle_eval(r_1, r_y)` (`O(log S)` verifier work!).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_tgt_shift_masked(
    p: &mut GpuPipeline,
    onehot_dev: &DeviceResident<B>,
    shifted_onehot_dev: Option<&DeviceResident<B>>,
    dims: MaskedHeadDims,
    tgt_point: &[E],
    tgt_slot: SlotRef,
    mask_mode: LossMaskMode<'_>,
    shift_effs: crate::gpu_ntt::MaskEffs,
    mask_effs: Option<crate::gpu_ntt::MaskEffs>,
    m_onehot: E,
    m_mask: E,
    m_shifted: E,
    mask_oracle: u32,
    shift_round_cells: &[u64],
    mask_round_cells: Option<&[u64]>,
    shifted_scalar_cell: Option<u64>,
    t: &mut Transcript,
) -> Result<TgtShiftMaskedOut, String> {
    use crate::gpu_ntt::{
        clear_msc_atoms, clear_msc_input_claim, set_msc_atoms_at, set_msc_input_claim, MscAtom,
        Sc3Open,
    };
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    check_secret_mask_nontrivial(m_onehot, "tgt_shift.m_onehot")?;

    let (ns, nv) = (dims.n_s_vars, dims.n_vocab_vars);
    let (s, v) = (dims.s(), dims.v());
    if onehot_dev.len() != s * v || tgt_point.len() != nv + ns {
        return Err(format!("{NAME_DS_SHAPE}: tgt_shift shape mismatch"));
    }
    if tgt_slot.oracle != ORACLE_BOUNDARY || tgt_slot.log_size as usize != nv + ns {
        return Err(format!("{NAME_DS_SHAPE}: tgt_slot must be oracle 6 with log_size {}", nv + ns));
    }
    let (r_c, r_r) = tgt_point.split_at(nv);

    match mask_mode {
        LossMaskMode::Public(mask_pub) => {
            if mask_pub.len() != s {
                return Err(format!("{NAME_TGT_SHIFT}: public mask len {} != S {s}", mask_pub.len()));
            }
            let rm = public_row_mask(mask_pub)
                .map_err(|e| format!("{e}: position S-1 must be masked to 0 and entries boolean"))?;
            bwd_head::check_tgt_mask(&LossMask::Public(rm.clone()), s as u32)
                .map_err(|e| format!("{NAME_TGT_SHIFT}: {}", e.why))?;
            let degs = degs_with_raise(ns, 2, &[ns - 1])?;
            if shift_effs.degs() != degs {
                return Err(format!("{NAME_DS_SHAPE}: tgt_shift mask degree table mismatch"));
            }

            // w[0] = 0, w[y] = eq(r_r, y - 1) * row_mask[y - 1] for y in 1..S.
            let eq_r = eq_table_ext(r_r);
            let mut w_shift = vec![E::zero(); s];
            for y in 1..s {
                if rm.rows()[y - 1] {
                    w_shift[y] = eq_r[y - 1];
                }
            }
            let w_dev = p.upload_ext(&w_shift);
            let o_folded = p.restrict_dev_point(onehot_dev, r_c, s, v, false);

            set_msc_input_claim(E::zero());
            set_msc_atoms_at(
                SITE_TGT_SHIFT,
                vec![MscAtom { t: (ns - 1) as u32, op: 0, m: m_onehot }],
            );
            let run = p
                .sumcheck_resident_masked_d(&o_folded, &w_dev, t, shift_effs, &mut |t, mu_t| {
                    zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
                })
                .inspect_err(|_| {
                    clear_msc_input_claim();
                    clear_msc_atoms();
                })?;

            let fa = run.f_final;
            absorb_ext(&mut TView::new(t), SC_FINALS, &[fa]);

            // Evaluate the public shift-mask factor at run.point (`O(log S)` when mask is all-ones
            // on 0..S-1 via `shift_mle_eval`, or exact MLE of `w_shift` for general public pad mask).
            let all_active_prefix = rm.rows()[..s - 1].iter().all(|&keep| keep);
            let w_at_ry = if all_active_prefix {
                shift_mle_eval(r_r, &run.point).map_err(|e| e.to_string())?
            } else {
                let eq_y = eq_table_ext(&run.point);
                w_shift.iter().zip(&eq_y).fold(E::zero(), |acc, (&a, &b)| acc + a * b)
            };

            let phi = w_at_ry * fa;
            let w = run.eps * inv_two_pow(ns)?;
            let tgt_term = LinTerm {
                oracle: tgt_slot.oracle,
                offset: tgt_slot.offset,
                log_size: tgt_slot.log_size,
                point: tgt_point.to_vec(),
                coef: -w,
            };
            let lin_claim = build_ds_closing_lin_claim(
                mask_oracle,
                shift_round_cells,
                &degs,
                &run.point,
                run.v,
                run.eps,
                phi,
                vec![tgt_term],
            )?;
            let o_point: Vec<E> = r_c.iter().chain(&run.point).copied().collect();
            let shift_masked = zkml_reduction::resident::reduce::masked_port::MaskedPort {
                mu_t: run.mu_t,
                rounds: run.rounds.clone(),
                finals: vec![fa],
            };
            let closing = DsClosing {
                site: SITE_TGT_SHIFT,
                k: ns,
                degs,
                eps: run.eps,
                mu_t: run.mu_t,
                point: run.point,
                finals: vec![fa],
                v: run.v,
                phi,
                sigma: lin_claim.value,
                lin_claim,
            };
            Ok(TgtShiftMaskedOut {
                onehot_claim: EvalClaim { point: o_point, value: fa },
                mask_claim: None,
                shift_masked,
                mask_masked: None,
                closings: vec![closing],
                shift_mle_at_close: w_at_ry,
            })
        }
        LossMaskMode::PublicTokens(token_mask) => {
            if token_mask.len() != s {
                return Err(format!("{NAME_TGT_SHIFT}: token mask len {} != S {s}", token_mask.len()));
            }
            let (_rm, row_b) = row_mask_from_tokens(token_mask)
                .map_err(|e| format!("{e}: invalid token mask shape"))?;
            prove_tgt_shift_masked(
                p,
                onehot_dev,
                shifted_onehot_dev,
                dims,
                tgt_point,
                tgt_slot,
                LossMaskMode::Public(&row_b),
                shift_effs,
                mask_effs,
                m_onehot,
                m_mask,
                m_shifted,
                mask_oracle,
                shift_round_cells,
                mask_round_cells,
                shifted_scalar_cell,
                t,
            )
        }
        LossMaskMode::Committed { mask_dev, mask_slot: _ } => {
            check_secret_mask_nontrivial(m_mask, "tgt_shift.m_mask")?;
            check_secret_mask_nontrivial(m_shifted, "tgt_shift.m_shifted")?;
            if ns < 2 {
                return Err(format!("{NAME_DS_SHAPE}: committed tgt_shift needs ns >= 2"));
            }
            let shifted_dev = shifted_onehot_dev
                .ok_or_else(|| "committed tgt_shift requires shifted_onehot_dev".to_string())?;
            let mask_effs = mask_effs
                .ok_or_else(|| "committed tgt_shift requires mask_effs".to_string())?;
            let mask_round_cells = mask_round_cells
                .ok_or_else(|| "committed tgt_shift requires mask_round_cells".to_string())?;
            if mask_dev.len() != s || shifted_dev.len() != s * v {
                return Err(format!("{NAME_DS_SHAPE}: committed tgt_shift operand shape"));
            }

            // Step 1: 3-operand D-s unit: sum_r eq(r_r, r) * mask[r] * shifted_O(r_c, r) = tgt(r_c, r_r).
            let m_degs = degs_with_raise(ns, 3, &[ns - 2, ns - 1])?;
            if mask_effs.degs() != m_degs {
                return Err(format!("{NAME_DS_SHAPE}: tgt_shift mask step degree table mismatch"));
            }
            let eq_r = p.eq_ext_resident(r_r);
            let mask_ext = p.lift_ext_resident(mask_dev);
            let sh_folded = p.restrict_dev_point(shifted_dev, r_c, s, v, false);

            set_msc_input_claim(E::zero());
            set_msc_atoms_at(
                SITE_TGT_SHIFT,
                vec![
                    MscAtom { t: (ns - 1) as u32, op: 1, m: m_mask },
                    MscAtom { t: (ns - 2) as u32, op: 2, m: m_shifted },
                ],
            );
            let run1 = p
                .sumcheck3_resident_masked_d(
                    &eq_r,
                    &mask_ext,
                    &sh_folded,
                    t,
                    mask_effs,
                    Sc3Open { a: true, b: true },
                    &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t),
                )
                .inspect_err(|_| {
                    clear_msc_input_claim();
                    clear_msc_atoms();
                })?;

            let (fa_mask, fb_sh) = match (run1.a_final, run1.b_final) {
                (Some(a), Some(b)) => (a, b),
                _ => return Err("committed tgt_shift step 1 finals not opened".to_string()),
            };
            absorb_ext(&mut TView::new(t), SC_FINALS, &[fa_mask, fb_sh]);
            let eq1 = eq_eval_ext(r_r, &run1.point)?;
            let phi1 = eq1 * fa_mask * fb_sh;
            let w1 = run1.eps * inv_two_pow(ns)?;
            let tgt_term = LinTerm {
                oracle: tgt_slot.oracle,
                offset: tgt_slot.offset,
                log_size: tgt_slot.log_size,
                point: tgt_point.to_vec(),
                coef: -w1,
            };
            let lin1 = build_ds_closing_lin_claim(
                mask_oracle,
                mask_round_cells,
                &m_degs,
                &run1.point,
                run1.v,
                run1.eps,
                phi1,
                vec![tgt_term],
            )?;
            let mask_masked = zkml_reduction::resident::reduce::masked_port::MaskedPort {
                mu_t: run1.mu_t,
                rounds: run1.rounds.clone(),
                finals: vec![fa_mask, fb_sh],
            };
            let closing1 = DsClosing {
                site: SITE_TGT_SHIFT,
                k: ns,
                degs: m_degs,
                eps: run1.eps,
                mu_t: run1.mu_t,
                point: run1.point.clone(),
                finals: vec![fa_mask, fb_sh],
                v: run1.v,
                phi: phi1,
                sigma: lin1.value,
                lin_claim: lin1,
            };

            // Step 2: 2-operand masked shift unit over y:
            //   sum_y Shift~(r_1, y) * O(r_c, y) = shifted_O(r_c, r_1) (discharging form-(b) fb_sh).
            let s_degs = degs_with_raise(ns, 2, &[ns - 1])?;
            if shift_effs.degs() != s_degs {
                return Err(format!("{NAME_DS_SHAPE}: tgt_shift shift step degree table mismatch"));
            }
            let shift_tab = shift_mle_table_for_r(&run1.point).map_err(|e| e.to_string())?;
            let shift_dev = p.upload_ext(&shift_tab);
            let o_folded = p.restrict_dev_point(onehot_dev, r_c, s, v, false);

            set_msc_input_claim(fb_sh);
            set_msc_atoms_at(
                SITE_TGT_SHIFT,
                vec![MscAtom { t: (ns - 1) as u32, op: 0, m: m_onehot }],
            );
            let run2 = p
                .sumcheck_resident_masked_d(&o_folded, &shift_dev, t, shift_effs, &mut |t, mu_t| {
                    zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
                })
                .inspect_err(|_| {
                    clear_msc_input_claim();
                    clear_msc_atoms();
                })?;

            let fa_o = run2.f_final;
            absorb_ext(&mut TView::new(t), SC_FINALS, &[fa_o]);
            let shift_val = shift_mle_eval(&run1.point, &run2.point).map_err(|e| e.to_string())?;
            let phi2 = shift_val * fa_o;
            // Discharging form-(b) input claim `fb_sh = shifted_O + kappa(r1[ns-2]) * m_shifted`:
            // closing carries the round blocks plus `(+eps_2 * 2^-ns * kappa_sh) * m_shifted`.
            let sh_cell = shifted_scalar_cell.ok_or_else(|| {
                "committed tgt_shift requires shifted_scalar_cell for step-2 form-(b) closing"
                    .to_string()
            })?;
            let w2 = run2.eps * inv_two_pow(ns)?;
            let sh_group = ScalarGroupRef {
                oracle: mask_oracle,
                cell: sh_cell,
                kappa: kappa_at(run1.point[ns - 2]),
            };
            let lin2 = build_ds_closing_lin_claim(
                mask_oracle,
                shift_round_cells,
                &s_degs,
                &run2.point,
                run2.v,
                run2.eps,
                phi2,
                vec![scalar_group_term(sh_group, w2)?],
            )?;
            let shift_masked = zkml_reduction::resident::reduce::masked_port::MaskedPort {
                mu_t: run2.mu_t,
                rounds: run2.rounds.clone(),
                finals: vec![fa_o],
            };
            let closing2 = DsClosing {
                site: SITE_TGT_SHIFT,
                k: ns,
                degs: s_degs,
                eps: run2.eps,
                mu_t: run2.mu_t,
                point: run2.point.clone(),
                finals: vec![fa_o],
                v: run2.v,
                phi: phi2,
                sigma: lin2.value,
                lin_claim: lin2,
            };
            let o_point: Vec<E> = r_c.iter().chain(&run2.point).copied().collect();
            Ok(TgtShiftMaskedOut {
                onehot_claim: EvalClaim { point: o_point, value: fa_o },
                mask_claim: Some(EvalClaim { point: run1.point, value: fa_mask }),
                shift_masked,
                mask_masked: Some(mask_masked),
                closings: vec![closing1, closing2],
                shift_mle_at_close: shift_val,
            })
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Masked `ce_grad`: `grad_logits = mask * mant * (p - one_scale * tgt)`
//    with FP32 RNE `CeScale` (declared exponent `-shift`, zero `N^-1 mod p` wrap)
//    plus private softmax denominator binding (`ce_denom`, zero `sum_exp` reveal!).
// ---------------------------------------------------------------------------

/// Output of the masked `ce_grad` reduction (reduces `grad_logits` claim to masked
/// claims on `p` (fed to private exp/softmax sites) and `tgt` (fed to `tgt_shift`)).
#[derive(Clone, Debug)]
pub struct CeGradMaskedOut {
    /// Masked claim on softmax probabilities `p` (`S x V`) at `[r_c || r_1]`.
    /// Discharged by private softmax/exp sites (`ExpSplit`, `ExpFinal`, `SmaxFinal`, `SmaxOpen`).
    pub probs_claim: EvalClaim<E>,
    /// Claim point `[r_c || r_1]` on oracle-6 `tgt`, bound via [`prove_tgt_shift_masked`].
    pub tgt_point: Vec<E>,
    /// Verified FP32 RNE [`CeScale`] (`mant` multiplier + declared `exp2 = -shift`).
    pub ce_scale: CeScale,
    /// Masked split scalar `a_p = p(r_c, r_1) + kappa * m_split` (zero leg reveal).
    pub diff_split: HomeScalarSplit,
    /// Masked wire body for the `ce_grad` row-mask/scale sum-check.
    pub masked: zkml_reduction::resident::reduce::masked_port::MaskedPort,
    /// Sum-check closing record for `grad_logits = mask * mant * diff`.
    pub closing: DsClosing,
    /// Canonical 3-term linear claim tying `diff = p - one_scale * tgt` without revealing any leg:
    /// `(-one_scale) * tgt(pt) + (+kappa_diff) * m_diff + (-kappa_split) * m_split = fa_diff - a_p`.
    pub diff_split_lin_claim: LinClaim<E>,
}

/// Prove masked `ce_grad` over `V = 4096` (general `S x V`):
///
/// `grad_logits[r, c] = mask[r] * ce_scale.mant * (p[r, c] - one_scale * tgt[r, c])`
/// with declared binary exponent `ce_scale.exp2() = -ce_scale.shift` (no Goldilocks
/// modular inverse `N^-1 mod p`).
///
/// Zero reveals: `sum_exp_int`, `sum_exp_field`, `token_ids`, `p(pt)`, and `tgt(pt)` are
/// never sent in clear. Checks `claimed_scale` against [`CeScale`] (refusing tampering
/// or modular-inverse wrap with [`NAME_CE_SCALE`]) and splits `diff = p - one_scale * tgt`
/// through 1 home scalar (`CopyTie` count 2) while keeping `tgt` on oracle 6.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_ce_grad_masked(
    p: &mut GpuPipeline,
    probs_dev: &DeviceResident<B>,
    tgt_dev: &DeviceResident<B>,
    diff_dev: &DeviceResident<B>,
    dims: MaskedHeadDims,
    mask_pub: &[B],
    claimed_scale: impl Into<CeScaleClaim>,
    one_scale: B,
    grad_logits_claim: &EvalClaim<E>,
    grad_logits_scalar_group: Option<ScalarGroupRef>,
    tgt_slot: SlotRef,
    split_group: ScalarGroupRef,
    m_split_secret: E,
    effs: crate::gpu_ntt::MaskEffs,
    m_diff: E,
    diff_scalar_cell: u64,
    mask_oracle: u32,
    round_cells: &[u64],
    t: &mut Transcript,
) -> Result<CeGradMaskedOut, String> {
    use crate::gpu_ntt::{
        clear_msc_atoms, clear_msc_input_claim, set_msc_atoms_at, set_msc_input_claim, MscAtom,
    };
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    check_secret_mask_nontrivial(m_diff, "ce_grad.m_diff")?;
    check_secret_mask_nontrivial(m_split_secret, "ce_grad.m_split_secret")?;

    let (ns, nv) = (dims.n_s_vars, dims.n_vocab_vars);
    let (s, v) = (dims.s(), dims.v());
    if probs_dev.len() != s * v || tgt_dev.len() != s * v || diff_dev.len() != s * v {
        return Err(format!("{NAME_DS_SHAPE}: ce_grad tensor shape mismatch"));
    }
    if mask_pub.len() != s {
        return Err(format!("{NAME_TGT_SHIFT}: public mask len {} != S {s}", mask_pub.len()));
    }
    if grad_logits_claim.point.len() != nv + ns {
        return Err(format!("{NAME_DS_SHAPE}: grad_logits claim point arity"));
    }
    if tgt_slot.oracle != ORACLE_BOUNDARY || tgt_slot.log_size as usize != nv + ns {
        return Err(format!("{NAME_DS_SHAPE}: tgt_slot mismatch"));
    }

    // Check public row mask (via RowMask::from_tokens, mask[S - 1] == 0) and FP32 RNE CeScale.
    let ce_scale =
        check_public_mask_and_ce_scale(mask_pub, claimed_scale).map_err(|e| e.to_string())?;

    let degs = degs_with_raise(ns, 2, &[ns - 1])?;
    if effs.degs() != degs {
        return Err(format!("{NAME_DS_SHAPE}: ce_grad mask degree table mismatch"));
    }

    let (r_c, r_r) = grad_logits_claim.point.split_at(nv);
    let eq_r = eq_table_ext(r_r);
    let mult_e = ce_scale.multiplier();
    let u_row: Vec<E> = eq_r
        .iter()
        .zip(mask_pub)
        .map(|(&e, &m)| e * lift(m) * mult_e)
        .collect();
    let u_dev = p.upload_ext(&u_row);
    let diff_folded = p.restrict_dev_point(diff_dev, r_c, s, v, false);

    // Form (b) input claim on grad_logits_claim.value; atom on op 0 (diff_folded) at t = ns - 1.
    set_msc_input_claim(grad_logits_claim.value);
    set_msc_atoms_at(
        SITE_CE_GRAD,
        vec![MscAtom { t: (ns - 1) as u32, op: 0, m: m_diff }],
    );
    let run = p
        .sumcheck_resident_masked_d(&diff_folded, &u_dev, t, effs, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;

    let fa_diff = run.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa_diff]);

    let eq_ry = eq_table_ext(&run.point);
    let u_at_ry = u_row.iter().zip(&eq_ry).fold(E::zero(), |acc, (&a, &b)| acc + a * b);
    let phi = u_at_ry * fa_diff;

    // 1. Sum-check closing: `S(r_1) [+ (eps * 2^-ns * kappa_gl) * m_gl] = v' - eps * phi`.
    let mut sc_extra = Vec::new();
    if let Some(gl_grp) = grad_logits_scalar_group {
        let w_in = run.eps * inv_two_pow(ns)?;
        sc_extra.push(scalar_group_term(gl_grp, w_in)?);
    }
    let lin_claim = build_ds_closing_lin_claim(
        mask_oracle,
        round_cells,
        &degs,
        &run.point,
        run.v,
        run.eps,
        phi,
        sc_extra,
    )?;

    // 2. Split `diff(pt) = p(pt) - one_scale * tgt(pt)` via 1 secret home scalar (zero leg reveal!):
    //      fa_diff = diff(pt) + kappa_diff * m_diff
    //      a_p     = p(pt)    + kappa_split * m_split
    //   => (-one_scale) * tgt(pt) + (+kappa_diff) * m_diff + (-kappa_split) * m_split = fa_diff - a_p
    let pt: Vec<E> = r_c.iter().chain(&run.point).copied().collect();
    let p_folded = p.restrict_dev_point(probs_dev, r_c, s, v, false);
    let eq_ry_dev = p.eq_ext_resident(&run.point);
    let v_p_secret = p.product_sum(&p_folded, &eq_ry_dev);
    let diff_split = super::embed_masked::begin_tied_embedding_split(
        v_p_secret,
        m_split_secret,
        split_group,
        t,
    );

    let one_s = lift(one_scale);
    let diff_group = ScalarGroupRef {
        oracle: mask_oracle,
        cell: diff_scalar_cell,
        kappa: kappa_at(run.point[ns - 1]),
    };
    let diff_split_lin_claim = LinClaim {
        terms: vec![
            LinTerm {
                oracle: tgt_slot.oracle,
                offset: tgt_slot.offset,
                log_size: tgt_slot.log_size,
                point: pt.clone(),
                coef: -one_s,
            },
            scalar_group_term(diff_group, E::one())?,
            scalar_group_term(split_group, -E::one())?,
        ],
        value: fa_diff - diff_split.masked_leg_a,
    }
    .canonical();

    let masked = zkml_reduction::resident::reduce::masked_port::MaskedPort {
        mu_t: run.mu_t,
        rounds: run.rounds.clone(),
        finals: vec![fa_diff],
    };
    let closing = DsClosing {
        site: SITE_CE_GRAD,
        k: ns,
        degs,
        eps: run.eps,
        mu_t: run.mu_t,
        point: run.point,
        finals: vec![fa_diff],
        v: run.v,
        phi,
        sigma: lin_claim.value,
        lin_claim,
    };
    Ok(CeGradMaskedOut {
        probs_claim: EvalClaim { point: pt.clone(), value: diff_split.masked_leg_a },
        tgt_point: pt,
        ce_scale,
        diff_split,
        masked,
        closing,
        diff_split_lin_claim,
    })
}

/// Private CE softmax denominator D-s binding (ZERO `sum_exp_int` / `sum_exp_field` reveal!):
///
/// Binds committed oracle-6 `ce_denom` (`S` cells) to the private exp numerator matrix
/// `exp_num` (`S x V`, proved by private `ExpSplit`/`ExpFinal`/`SmaxFinal`/`SmaxOpen`):
///
/// `ce_denom~(r_row) = sum_{r in 0..S, c in 0..V} eq(r_row, r) * exp_num[r, c]`
///
/// Runs as a masked 2-operand D-s sum-check over `V` columns (`k = nv = 12` rounds) after
/// folding `exp_num` rows with `eq(r_row, .)`, emitting a masked claim on `exp_num` and an
/// oracle-6 D-s closing term `-eps * 2^-nv * ce_denom(r_row)`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_ce_denom_ds_masked(
    p: &mut GpuPipeline,
    exp_num_dev: &DeviceResident<B>,
    dims: MaskedHeadDims,
    r_row: &[E],
    ce_denom_slot: SlotRef,
    effs: crate::gpu_ntt::MaskEffs,
    m_exp: E,
    mask_oracle: u32,
    round_cells: &[u64],
    t: &mut Transcript,
) -> Result<(EvalClaim<E>, DsClosing), String> {
    use crate::gpu_ntt::{
        clear_msc_atoms, clear_msc_input_claim, set_msc_atoms_at, set_msc_input_claim, MscAtom,
    };
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    check_secret_mask_nontrivial(m_exp, "ce_denom_ds.m_exp")?;

    let (ns, nv) = (dims.n_s_vars, dims.n_vocab_vars);
    let (s, v) = (dims.s(), dims.v());
    if exp_num_dev.len() != s * v || r_row.len() != ns {
        return Err(format!("{NAME_DS_SHAPE}: ce_denom_ds shape mismatch"));
    }
    if ce_denom_slot.oracle != ORACLE_BOUNDARY || ce_denom_slot.log_size as usize != ns {
        return Err(format!("{NAME_DS_SHAPE}: ce_denom_slot must be oracle 6 with log_size {ns}"));
    }
    let degs = degs_with_raise(nv, 2, &[nv - 1])?;
    if effs.degs() != degs {
        return Err(format!("{NAME_DS_SHAPE}: ce_denom_ds mask degree table mismatch"));
    }

    let exp_folded = p.restrict_dev_point(exp_num_dev, r_row, s, v, true);
    let ones_dev = p.upload_ext(&vec![E::one(); v]);

    set_msc_input_claim(E::zero());
    set_msc_atoms_at(
        SITE_CE_SMAX_DENOM,
        vec![MscAtom { t: (nv - 1) as u32, op: 0, m: m_exp }],
    );
    let run = p
        .sumcheck_resident_masked_d(&exp_folded, &ones_dev, t, effs, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;

    let fa_exp = run.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa_exp]);

    // Constant-1 polynomial evaluates to 1 at every point, so phi = 1 * A_exp.
    let phi = fa_exp;
    let w = run.eps * inv_two_pow(nv)?;
    let denom_term = LinTerm {
        oracle: ce_denom_slot.oracle,
        offset: ce_denom_slot.offset,
        log_size: ce_denom_slot.log_size,
        point: r_row.to_vec(),
        coef: -w,
    };
    let lin_claim = build_ds_closing_lin_claim(
        mask_oracle,
        round_cells,
        &degs,
        &run.point,
        run.v,
        run.eps,
        phi,
        vec![denom_term],
    )?;
    let exp_point: Vec<E> = run.point.iter().chain(r_row).copied().collect();
    let closing = DsClosing {
        site: SITE_CE_SMAX_DENOM,
        k: nv,
        degs,
        eps: run.eps,
        mu_t: run.mu_t,
        point: run.point,
        finals: vec![fa_exp],
        v: run.v,
        phi,
        sigma: lin_claim.value,
        lin_claim,
    };
    Ok((EvalClaim { point: exp_point, value: fa_exp }, closing))
}

// ---------------------------------------------------------------------------
// 3. `unembed^T` dgrad (`k = 12`, reuses oracle-5 masked weight DS)
// ---------------------------------------------------------------------------

/// Output of the masked `unembed^T` dgrad (`grad_nf = grad_logits_prod * W_unemb^T`).
#[derive(Clone, Debug)]
pub struct UnembedDgradMaskedOut {
    /// Reduced claim on `grad_logits_prod` (`S x V`) at `[j_pt (nv) || r_i (ns)]`.
    pub grad_logits_prod_claim: EvalClaim<E>,
    /// Claimed sum `mu` discharged by the weight DS.
    pub claimed_sum: E,
    /// Sum-check point `j_pt` (`nv = 12` coords).
    pub j_point: Vec<E>,
}

/// Prove `unembed^T` dgrad (`k = nv = 12` at Llama Nano 8M) by reusing
/// `crate::resident::reduce::masked_weight_ds` on the oracle-5 `unembedding` slot.
///
/// `grad_nf[i, m] = sum_{j in 0..V} grad_logits_prod[i, j] * W_unemb[m, j]`
///
/// Point layout: `grad_nf_claim.point = [r_m (nm) || r_i (ns)]` ->
/// - activation claim on `grad_logits_prod` at `[j_pt (nv) || r_i (ns)]`,
/// - oracle-5 weight closing on `W_unemb` (`d x V`) at `[j_pt (nv) || r_m (nm)]` (backward orientation).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_unembed_dgrad_masked(
    p: &mut GpuPipeline,
    grad_logits_prod_dev: &DeviceResident<B>,
    w_unemb_dev: &DeviceResident<B>,
    dims: MaskedHeadDims,
    grad_nf_claim: &EvalClaim<E>,
    unembed_slot: SlotRef,
    t: &mut Transcript,
) -> Result<UnembedDgradMaskedOut, String> {
    let (ns, nm, nv) = (dims.n_s_vars, dims.n_model_vars, dims.n_vocab_vars);
    let (s, dm, v) = (dims.s(), dims.d(), dims.v());
    if grad_logits_prod_dev.len() != s * v || w_unemb_dev.len() != dm * v {
        return Err(format!("{NAME_DS_SHAPE}: unembed^T dgrad tensor shape mismatch"));
    }
    if grad_nf_claim.point.len() != nm + ns {
        return Err(format!("{NAME_DS_SHAPE}: grad_nf_claim point arity"));
    }
    if unembed_slot.oracle != ORACLE_MODEL || unembed_slot.log_size as usize != nm + nv {
        return Err(format!("{NAME_DS_SHAPE}: unembed_slot must be oracle 5 with log_size {}", nm + nv));
    }

    let (r_m, r_i) = grad_nf_claim.point.split_at(nm);
    let f = p.restrict_dev_point(grad_logits_prod_dev, r_i, s, v, true);
    let g = p.restrict_dev_point(w_unemb_dev, r_m, dm, v, true);

    let run = crate::resident::reduce::masked_weight_ds(
        p,
        &f,
        &g,
        t,
        unembed_slot.offset,
        unembed_slot.log_size,
        &|j_pt| j_pt.iter().chain(r_m).copied().collect(),
    );
    debug_assert_eq!(run.mu, grad_nf_claim.value, "unembed^T dgrad must discharge grad_nf_claim");

    let glp_point: Vec<E> = run.point.iter().chain(r_i).copied().collect();
    Ok(UnembedDgradMaskedOut {
        grad_logits_prod_claim: EvalClaim { point: glp_point, value: run.f_final },
        claimed_sum: run.mu,
        j_point: run.point,
    })
}

// ---------------------------------------------------------------------------
// 4. `dU` wgrad (MSC form D-s on `g_embedding` with transposed point)
// ---------------------------------------------------------------------------

/// Output of the masked `dU` wgrad (`dU = nf^T * grad_logits_prod`, shape `d x V`).
#[derive(Clone, Debug)]
pub struct HeadDuMaskedOut {
    /// Masked claim on normalized final activations `nf` (`S x d`) at `[r_d || r_s]`.
    pub nf_claim: EvalClaim<E>,
    /// Masked claim on `grad_logits_prod` (`S x V`) at `[r_v || r_s]`.
    pub grad_logits_prod_claim: EvalClaim<E>,
    /// Transposed evaluation point `[r_v (nv) || r_d (nm)]` on `dU`.
    pub du_point: Vec<E>,
    /// Masked wire body (`mu_t`, form-(b) rounds, 2 masked finals `[A_nf, A_glp]`).
    pub masked: zkml_reduction::resident::reduce::masked_port::MaskedPort,
    /// Canonical D-s closing record binding oracle-6 `g_embedding(rho)` (and `-m_split` if tied).
    pub closing: DsClosing,
}

/// Prove `dU` wgrad (`dU = nf^T * grad_logits_prod`) via MSC form D-s at the transposed
/// point `rho_t = transpose_point(rho, nm)` against oracle-6 `g_embedding(rho)`:
///
/// - `tied_split = Some(sp)`: runs with `set_msc_input_claim(-sp.masked_leg_a)`, closing with
///   `(-eps * 2^-ns) * g_embedding(rho) + (-eps * 2^-ns * kappa_split) * m_split`.
/// - `tied_split = None` (untied): runs with `set_msc_input_claim(0)`, closing with
///   `(-eps * 2^-ns) * g_unembedding(rho_t)`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_head_du_ds_masked(
    p: &mut GpuPipeline,
    nf_dev: &DeviceResident<B>,
    grad_logits_prod_dev: &DeviceResident<B>,
    dims: MaskedHeadDims,
    rho_on_g_embedding: &[E],
    g_embedding_slot: SlotRef,
    tied_split: Option<&HomeScalarSplit>,
    effs: crate::gpu_ntt::MaskEffs,
    m_nf: E,
    m_glp: E,
    mask_oracle: u32,
    round_cells: &[u64],
    t: &mut Transcript,
) -> Result<HeadDuMaskedOut, String> {
    use crate::gpu_ntt::{
        clear_msc_atoms, clear_msc_input_claim, set_msc_atoms_at, set_msc_input_claim, MscAtom,
    };
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    check_secret_mask_nontrivial(m_nf, "head_du_ds.m_nf")?;
    check_secret_mask_nontrivial(m_glp, "head_du_ds.m_glp")?;

    let (ns, nm, nv) = (dims.n_s_vars, dims.n_model_vars, dims.n_vocab_vars);
    let (s, dm, v) = (dims.s(), dims.d(), dims.v());
    if ns < 2 {
        return Err(format!("{NAME_DS_SHAPE}: head dU needs n_s_vars >= 2"));
    }
    if nf_dev.len() != s * dm || grad_logits_prod_dev.len() != s * v {
        return Err(format!("{NAME_DS_SHAPE}: head dU tensor shape mismatch"));
    }
    if g_embedding_slot.oracle != ORACLE_BOUNDARY || g_embedding_slot.log_size as usize != nm + nv {
        return Err(format!("{NAME_DS_SHAPE}: g_embedding_slot mismatch"));
    }
    let du_point = tied_head_point(rho_on_g_embedding, nm, nv)?;
    let (r_v, r_d) = du_point.split_at(nv);

    let degs = degs_with_raise(ns, 2, &[ns - 2, ns - 1])?;
    if effs.degs() != degs {
        return Err(format!("{NAME_DS_SHAPE}: head dU mask degree table mismatch"));
    }

    let f = p.restrict_dev_point(nf_dev, r_d, s, dm, false);
    let g = p.restrict_dev_point(grad_logits_prod_dev, r_v, s, v, false);

    let input_claim = match tied_split {
        Some(sp) => -sp.masked_leg_a,
        None => E::zero(),
    };
    set_msc_input_claim(input_claim);
    set_msc_atoms_at(
        SITE_HEAD_DU,
        vec![
            MscAtom { t: (ns - 1) as u32, op: 0, m: m_nf },
            MscAtom { t: (ns - 2) as u32, op: 1, m: m_glp },
        ],
    );
    let run = p
        .sumcheck_resident_masked_open_d(&f, &g, t, effs, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;

    let (fa_nf, fb_glp) = match (run.f_final, run.b_final) {
        (vf, Some(vg)) => (vf, vg),
        _ => return Err("head_du_ds: closing values not opened".to_string()),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa_nf, fb_glp]);

    let phi = fa_nf * fb_glp;
    let w = run.eps * inv_two_pow(ns)?;
    let mut extra_terms = vec![LinTerm {
        oracle: g_embedding_slot.oracle,
        offset: g_embedding_slot.offset,
        log_size: g_embedding_slot.log_size,
        point: if tied_split.is_some() {
            rho_on_g_embedding.to_vec()
        } else {
            du_point.clone()
        },
        coef: -w,
    }];
    if let Some(sp) = tied_split {
        extra_terms.push(scalar_group_term(sp.group, -w)?);
    }
    let lin_claim = build_ds_closing_lin_claim(
        mask_oracle,
        round_cells,
        &degs,
        &run.point,
        run.v,
        run.eps,
        phi,
        extra_terms,
    )?;

    let nf_point: Vec<E> = r_d.iter().chain(&run.point).copied().collect();
    let glp_point: Vec<E> = r_v.iter().chain(&run.point).copied().collect();
    let masked = zkml_reduction::resident::reduce::masked_port::MaskedPort {
        mu_t: run.mu_t,
        rounds: run.rounds.clone(),
        finals: vec![fa_nf, fb_glp],
    };
    let closing = DsClosing {
        site: SITE_HEAD_DU,
        k: ns,
        degs,
        eps: run.eps,
        mu_t: run.mu_t,
        point: run.point,
        finals: vec![fa_nf, fb_glp],
        v: run.v,
        phi,
        sigma: lin_claim.value,
        lin_claim,
    };
    Ok(HeadDuMaskedOut {
        nf_claim: EvalClaim { point: nf_point, value: fa_nf },
        grad_logits_prod_claim: EvalClaim { point: glp_point, value: fb_glp },
        du_point,
        masked,
        closing,
    })
}

// ---------------------------------------------------------------------------
// 5. Final masked `d-RMSNorm` using committed `drms_dot_{2L}` and `rowscale_vec_{2L}`
//    (ZERO `sum_sq` or `dot` clear reveal!)
// ---------------------------------------------------------------------------

/// Output of the final masked `d-RMSNorm` unit:
///
/// `grad_x[r, c] = rf[r] * grad_n[r, c] - inv_d * c3_dot[r] * x[r, c]`
/// where `dot[r] = sum_c grad_n[r, c] * x[r, c]` is committed in oracle-6 `drms_dot_{2L}`
/// and `rf[r]` is forward's committed `rowscale_vec_{2L}`.
#[derive(Clone, Debug)]
pub struct FinalDrmsMaskedOut {
    /// Masked claims on `grad_n` (from term 1 and from the `drms_dot` D-s binding).
    pub grad_n_claims: [EvalClaim<E>; 2],
    /// Masked claims on `x_final` (from term 2 and from the `drms_dot` D-s binding).
    pub x_claims: [EvalClaim<E>; 2],
    /// Masked claim on forward's committed `rowscale_vec_{2L}` (`S` cells, oracle 6).
    pub rowscale_claim: EvalClaim<E>,
    /// Masked claim on per-row `c3_dot = rf^3 * dot` (`S` cells, discharged by 2 masked Hadamard row units).
    pub c3_dot_claim: EvalClaim<E>,
    /// Home-scalar split separating `term1` and `term2` (zero leg reveal).
    pub term_split: HomeScalarSplit,
    /// Closing records for term 1, term 2, and `drms_dot_{2L}` D-s binding.
    pub closings: [DsClosing; 3],
}

/// Prove final masked `d-RMSNorm` without revealing `sum_sq`, `rf`, or `dot`:
///
/// 1. Splits `grad_x(r_c, r_r) = term1(r_c, r_r) - inv_d * term2(r_c, r_r)` via 1 home scalar.
/// 2. `term1`: 3-operand masked sum-check `eq(r_r, r) * rf(r) * grad_n(r_c, r)` over `ns` rounds.
/// 3. `term2`: 3-operand masked sum-check `eq(r_r, r) * c3_dot(r) * x(r_c, r)` over `ns` rounds.
/// 4. `drms_dot_{2L}` D-s unit: 3-operand masked sum-check `eq(r_dot, r) * grad_n[r, c] * x[r, c]`
///    over `nm + ns` rounds binding committed oracle-6 `drms_dot_{2L}(r_dot)` with `-eps * 2^-(nm+ns)`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_final_drms_masked(
    p: &mut GpuPipeline,
    grad_n_dev: &DeviceResident<B>,
    x_dev: &DeviceResident<B>,
    rf_dev: &DeviceResident<B>,
    term1_dev: &DeviceResident<B>,
    c3_dot_dev: &DeviceResident<B>,
    n_s_vars: usize,
    n_model_vars: usize,
    grad_x_claim: &EvalClaim<E>,
    grad_x_scalar_group: Option<ScalarGroupRef>,
    r_dot: &[E],
    drms_dot_slot: SlotRef,
    split_group: ScalarGroupRef,
    m_split_secret: E,
    effs_t1: crate::gpu_ntt::MaskEffs,
    effs_t2: crate::gpu_ntt::MaskEffs,
    effs_dot: crate::gpu_ntt::MaskEffs,
    atoms_t1: (E, E),
    atoms_t2: (E, E),
    atoms_dot: (E, E),
    mask_oracle: u32,
    cells_t1: &[u64],
    cells_t2: &[u64],
    cells_dot: &[u64],
    t: &mut Transcript,
) -> Result<FinalDrmsMaskedOut, String> {
    use crate::gpu_ntt::{
        clear_msc_atoms, clear_msc_input_claim, set_msc_atoms_at, set_msc_input_claim, MscAtom,
        Sc3Open,
    };
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    check_secret_mask_nontrivial(m_split_secret, "final_drms.m_split_secret")?;
    check_secret_mask_nontrivial(atoms_t1.0, "final_drms.atoms_t1.0")?;
    check_secret_mask_nontrivial(atoms_t1.1, "final_drms.atoms_t1.1")?;
    check_secret_mask_nontrivial(atoms_t2.0, "final_drms.atoms_t2.0")?;
    check_secret_mask_nontrivial(atoms_t2.1, "final_drms.atoms_t2.1")?;
    check_secret_mask_nontrivial(atoms_dot.0, "final_drms.atoms_dot.0")?;
    check_secret_mask_nontrivial(atoms_dot.1, "final_drms.atoms_dot.1")?;

    let (s, dm) = (1usize << n_s_vars, 1usize << n_model_vars);
    if n_s_vars < 2 || n_model_vars == 0 {
        return Err(format!("{NAME_DS_SHAPE}: final d-RMSNorm requires ns >= 2, nm >= 1"));
    }
    if grad_n_dev.len() != s * dm
        || x_dev.len() != s * dm
        || term1_dev.len() != s * dm
        || rf_dev.len() != s
        || c3_dot_dev.len() != s
        || grad_x_claim.point.len() != n_model_vars + n_s_vars
        || r_dot.len() != n_s_vars
    {
        return Err(format!("{NAME_DS_SHAPE}: final d-RMSNorm shape mismatch"));
    }
    if drms_dot_slot.oracle != ORACLE_BOUNDARY || drms_dot_slot.log_size as usize != n_s_vars {
        return Err(format!("{NAME_DS_SHAPE}: drms_dot_slot must be oracle 6 with log_size {n_s_vars}"));
    }

    let (r_c, r_r) = grad_x_claim.point.split_at(n_model_vars);
    let inv_d = inv_two_pow(n_model_vars)?;

    // Compute term1(r_c, r_r) 100% on device from resident `term1_dev = rf * grad_n` (ZERO D2H!).
    let eq_r = p.eq_ext_resident(r_r);
    let rf_ext = p.lift_ext_resident(rf_dev);
    let gn_folded = p.restrict_dev_point(grad_n_dev, r_c, s, dm, false);
    let t1_folded = p.restrict_dev_point(term1_dev, r_c, s, dm, false);
    let v_t1_secret = p.product_sum(&eq_r, &t1_folded);
    let term_split = super::embed_masked::begin_tied_embedding_split(
        v_t1_secret,
        m_split_secret,
        split_group,
        t,
    );

    // 1. Term 1: eq(r_r, r) * rf(r) * grad_n(r_c, r) discharging `a_t1 = v_t1 + kappa * m_split`.
    let degs_row = degs_with_raise(n_s_vars, 3, &[n_s_vars - 2, n_s_vars - 1])?;
    if effs_t1.degs() != degs_row || effs_t2.degs() != degs_row {
        return Err(format!("{NAME_DS_SHAPE}: final d-RMSNorm row degree table mismatch"));
    }
    set_msc_input_claim(term_split.masked_leg_a);
    set_msc_atoms_at(
        SITE_HEAD_DRMS_TERM1,
        vec![
            MscAtom { t: (n_s_vars - 1) as u32, op: 1, m: atoms_t1.0 },
            MscAtom { t: (n_s_vars - 2) as u32, op: 2, m: atoms_t1.1 },
        ],
    );
    let run1 = p
        .sumcheck3_resident_masked_d(
            &eq_r,
            &rf_ext,
            &gn_folded,
            t,
            effs_t1,
            Sc3Open { a: true, b: true },
            &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t),
        )
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;
    let (fa_rf, fb_gn1) = match (run1.a_final, run1.b_final) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err("final d-RMSNorm term1 finals not opened".to_string()),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa_rf, fb_gn1]);
    let phi1 = eq_eval_ext(r_r, &run1.point)? * fa_rf * fb_gn1;
    let w1 = run1.eps * inv_two_pow(n_s_vars)?;
    let lin1 = build_ds_closing_lin_claim(
        mask_oracle,
        cells_t1,
        &degs_row,
        &run1.point,
        run1.v,
        run1.eps,
        phi1,
        vec![scalar_group_term(split_group, w1)?],
    )?;
    let closing1 = DsClosing {
        site: SITE_HEAD_DRMS_TERM1,
        k: n_s_vars,
        degs: degs_row.clone(),
        eps: run1.eps,
        mu_t: run1.mu_t,
        point: run1.point.clone(),
        finals: vec![fa_rf, fb_gn1],
        v: run1.v,
        phi: phi1,
        sigma: lin1.value,
        lin_claim: lin1,
    };

    // 2. Term 2: eq(r_r, r) * c3_dot(r) * x(r_c, r) discharging
    //    `inv_d^-1 * (a_t1 - grad_x_claim.value) = v_t2 + inv_d^-1 * kappa * m_split`.
    let d_scale = lift(B::from(dm as u64));
    let a_t2 = d_scale * (term_split.masked_leg_a - grad_x_claim.value);
    let c3_ext = p.lift_ext_resident(c3_dot_dev);
    let x_folded = p.restrict_dev_point(x_dev, r_c, s, dm, false);
    set_msc_input_claim(a_t2);
    set_msc_atoms_at(
        SITE_HEAD_DRMS_TERM2,
        vec![
            MscAtom { t: (n_s_vars - 1) as u32, op: 1, m: atoms_t2.0 },
            MscAtom { t: (n_s_vars - 2) as u32, op: 2, m: atoms_t2.1 },
        ],
    );
    let run2 = p
        .sumcheck3_resident_masked_d(
            &eq_r,
            &c3_ext,
            &x_folded,
            t,
            effs_t2,
            Sc3Open { a: true, b: true },
            &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t),
        )
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;
    let (fa_c3, fb_x1) = match (run2.a_final, run2.b_final) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err("final d-RMSNorm term2 finals not opened".to_string()),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa_c3, fb_x1]);
    let phi2 = eq_eval_ext(r_r, &run2.point)? * fa_c3 * fb_x1;
    let w2 = run2.eps * inv_two_pow(n_s_vars)?;
    let _ = inv_d;
    // Offset on term2: a_t2 - v_t2 = +d_scale * kappa_split * m_split - d_scale * kappa_gx * m_gx.
    let mut t2_extra = vec![scalar_group_term(split_group, w2 * d_scale)?];
    if let Some(gx_grp) = grad_x_scalar_group {
        t2_extra.push(scalar_group_term(gx_grp, -(w2 * d_scale))?);
    }
    let lin2 = build_ds_closing_lin_claim(
        mask_oracle,
        cells_t2,
        &degs_row,
        &run2.point,
        run2.v,
        run2.eps,
        phi2,
        t2_extra,
    )?;
    let closing2 = DsClosing {
        site: SITE_HEAD_DRMS_TERM2,
        k: n_s_vars,
        degs: degs_row,
        eps: run2.eps,
        mu_t: run2.mu_t,
        point: run2.point.clone(),
        finals: vec![fa_c3, fb_x1],
        v: run2.v,
        phi: phi2,
        sigma: lin2.value,
        lin_claim: lin2,
    };

    // 3. `drms_dot_{2L}` D-s unit: sum_{r, c} eq(r_dot, r) * grad_n[r, c] * x[r, c] = dot(r_dot).
    let k_dot = n_model_vars + n_s_vars;
    let degs_dot = degs_with_raise(k_dot, 3, &[k_dot - 2, k_dot - 1])?;
    if effs_dot.degs() != degs_dot {
        return Err(format!("{NAME_DS_SHAPE}: drms_dot degree table mismatch"));
    }
    let eq_dot_rows = eq_table_ext(r_dot);
    let mut eq_dot_bcast = Vec::with_capacity(s * dm);
    for &er in &eq_dot_rows {
        eq_dot_bcast.resize(eq_dot_bcast.len() + dm, er);
    }
    let eq_dot_dev = p.upload_ext(&eq_dot_bcast);
    let gn_ext = p.lift_ext_resident(grad_n_dev);
    let x_ext = p.lift_ext_resident(x_dev);

    set_msc_input_claim(E::zero());
    set_msc_atoms_at(
        SITE_HEAD_DRMS_DOT,
        vec![
            MscAtom { t: (k_dot - 1) as u32, op: 1, m: atoms_dot.0 },
            MscAtom { t: (k_dot - 2) as u32, op: 2, m: atoms_dot.1 },
        ],
    );
    let run3 = p
        .sumcheck3_resident_masked_d(
            &eq_dot_dev,
            &gn_ext,
            &x_ext,
            t,
            effs_dot,
            Sc3Open { a: true, b: true },
            &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t),
        )
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;
    let (fa_gn2, fb_x2) = match (run3.a_final, run3.b_final) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err("final d-RMSNorm dot finals not opened".to_string()),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa_gn2, fb_x2]);
    // High ns coordinates of run3.point are row vars x_r; eq_dot_bcast(x_c, x_r) == eq(r_dot, x_r).
    let x_r_dot = &run3.point[n_model_vars..];
    let phi3 = eq_eval_ext(r_dot, x_r_dot)? * fa_gn2 * fb_x2;
    let w3 = run3.eps * inv_two_pow(k_dot)?;
    let dot_slot_term = LinTerm {
        oracle: drms_dot_slot.oracle,
        offset: drms_dot_slot.offset,
        log_size: drms_dot_slot.log_size,
        point: r_dot.to_vec(),
        coef: -w3,
    };
    let lin3 = build_ds_closing_lin_claim(
        mask_oracle,
        cells_dot,
        &degs_dot,
        &run3.point,
        run3.v,
        run3.eps,
        phi3,
        vec![dot_slot_term],
    )?;
    let closing3 = DsClosing {
        site: SITE_HEAD_DRMS_DOT,
        k: k_dot,
        degs: degs_dot,
        eps: run3.eps,
        mu_t: run3.mu_t,
        point: run3.point.clone(),
        finals: vec![fa_gn2, fb_x2],
        v: run3.v,
        phi: phi3,
        sigma: lin3.value,
        lin_claim: lin3,
    };

    let gn1_pt: Vec<E> = r_c.iter().chain(&run1.point).copied().collect();
    let x1_pt: Vec<E> = r_c.iter().chain(&run2.point).copied().collect();
    Ok(FinalDrmsMaskedOut {
        grad_n_claims: [
            EvalClaim { point: gn1_pt, value: fb_gn1 },
            EvalClaim { point: run3.point.clone(), value: fa_gn2 },
        ],
        x_claims: [
            EvalClaim { point: x1_pt, value: fb_x1 },
            EvalClaim { point: run3.point, value: fb_x2 },
        ],
        rowscale_claim: EvalClaim { point: run1.point, value: fa_rf },
        c3_dot_claim: EvalClaim { point: run2.point, value: fa_c3 },
        term_split,
        closings: [closing1, closing2, closing3],
    })
}

/// One planned Stage B.2 `AuxBwd` Head or Bridge unit with its frozen `bwd_space` and `inst`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadAuxUnitPlan {
    pub spec: zkml_reduction::skel::v4v::bwd_layer::AuxSpec,
    pub space: u32,
    pub inst: u32,
    pub degs: Vec<usize>,
    pub n_finals: usize,
}

/// Plan the `7` Stage B.2 `HeadAux` units (`12` finals total) in frozen `aux_schedule` order,
/// all bound to `bwd_space(BwdSpaceKind::Head)` (`2048`).
pub fn plan_head_aux(
    geo: &zkml_reduction::fasr_next::c2p_verify::v4::PeGeo,
) -> Result<Vec<HeadAuxUnitPlan>, String> {
    use zkml_reduction::skel::mask_slot::{bwd_space, BwdSpaceKind, MaskAudit, MaskDomain};
    use zkml_reduction::skel::v4v::bwd_layer::{aux_schedule, AuxFamily};

    let space = bwd_space(BwdSpaceKind::Head)?;
    let sched = aux_schedule(geo, false);
    let mut audit = MaskAudit::default();
    let mut out = Vec::new();
    for spec in sched.into_iter().filter(|u| u.family == AuxFamily::HeadAux) {
        let inst = u32::try_from(out.len())
            .map_err(|_| format!("{NAME_HEAD_AUX_SHAPE}: head aux inst overflow"))?;
        audit.draw(MaskDomain::Sc, space, inst)?;
        let degs = spec.degs.clone();
        let n_finals = spec.finals;
        out.push(HeadAuxUnitPlan { spec, space, inst, degs, n_finals });
    }
    let total_finals: usize = out.iter().map(|u| u.n_finals).sum();
    if out.len() != 7 || total_finals != 12 {
        return Err(format!(
            "{NAME_HEAD_AUX_SHAPE}: expected 7 head aux units / 12 finals, got {} / {total_finals}",
            out.len()
        ));
    }
    Ok(out)
}

/// Plan the `2 * L - 1` Stage B.2 `EvalBridge` units (`15` at Nano: `8` read + `7` write for
/// `grad_x_1..=L`) in frozen `aux_schedule` order, all bound to `bwd_space(BwdSpaceKind::Bridge)` (`2049`).
pub fn plan_eval_bridges(
    geo: &zkml_reduction::fasr_next::c2p_verify::v4::PeGeo,
) -> Result<Vec<HeadAuxUnitPlan>, String> {
    use zkml_reduction::skel::mask_slot::{bwd_space, BwdSpaceKind, MaskAudit, MaskDomain};
    use zkml_reduction::skel::v4v::bwd_layer::{aux_schedule, AuxFamily};

    if geo.layers == 0 {
        return Err(format!("{NAME_HEAD_AUX_SHAPE}: geo.layers must be >= 1"));
    }
    let space = bwd_space(BwdSpaceKind::Bridge)?;
    let sched = aux_schedule(geo, false);
    let mut audit = MaskAudit::default();
    let mut out = Vec::new();
    for spec in sched.into_iter().filter(|u| u.family == AuxFamily::EvalBridge) {
        let inst = u32::try_from(out.len())
            .map_err(|_| format!("{NAME_HEAD_AUX_SHAPE}: bridge aux inst overflow"))?;
        audit.draw(MaskDomain::Sc, space, inst)?;
        let degs = spec.degs.clone();
        let n_finals = spec.finals;
        out.push(HeadAuxUnitPlan { spec, space, inst, degs, n_finals });
    }
    let want = 2 * geo.layers as usize - 1;
    if out.len() != want {
        return Err(format!(
            "{NAME_HEAD_AUX_SHAPE}: expected {want} eval_bridge units, got {}",
            out.len()
        ));
    }
    Ok(out)
}

/// Plan and jointly audit both the `7` Head aux units (`2048`) and the `2 * L - 1` EvalBridge
/// units (`2049`), verifying pairwise disjointness in `MaskAudit`.
pub fn plan_head_and_bridge_aux(
    geo: &zkml_reduction::fasr_next::c2p_verify::v4::PeGeo,
) -> Result<(Vec<HeadAuxUnitPlan>, Vec<HeadAuxUnitPlan>), String> {
    use zkml_reduction::skel::mask_slot::{MaskAudit, MaskDomain};

    let head = plan_head_aux(geo)?;
    let bridges = plan_eval_bridges(geo)?;
    let mut audit = MaskAudit::default();
    for u in head.iter().chain(bridges.iter()) {
        audit.draw(MaskDomain::Sc, u.space, u.inst)?;
    }
    Ok((head, bridges))
}

/// Fail-closed pre-flight for Stage B.2 `prove_head_aux_chain`: enforces both `R-08`
/// (`CeScale` FP32 RNE mantissa + `mask_pub[S - 1] == 0`) and `R-04` (non-trivial secret masks
/// across all `12` Head atoms and all `2 * L - 1` Bridge atoms).
pub fn validate_head_aux_masks_and_scale(
    mask_pub: &[B],
    claimed_scale: impl Into<CeScaleClaim>,
    head_atom_masks: &[E],
    bridge_atom_masks: &[E],
    layers: u32,
) -> Result<CeScale, String> {
    let ce_scale =
        check_public_mask_and_ce_scale(mask_pub, claimed_scale).map_err(|e| e.to_string())?;
    if layers == 0 {
        return Err(format!("{NAME_HEAD_AUX_SHAPE}: layers must be >= 1"));
    }
    let want_bridge = 2 * layers as usize - 1;
    if head_atom_masks.len() != 12 {
        return Err(format!(
            "{NAME_HEAD_AUX_SHAPE}: head_atom_masks len {} != 12",
            head_atom_masks.len()
        ));
    }
    if bridge_atom_masks.len() != want_bridge {
        return Err(format!(
            "{NAME_HEAD_AUX_SHAPE}: bridge_atom_masks len {} != {want_bridge}",
            bridge_atom_masks.len()
        ));
    }
    const HEAD_MASK_LABELS: [&str; 12] = [
        "head_aux.ce_grad.m_diff",
        "head_aux.ce_softmax_div.m_probs",
        "head_aux.ce_softmax_div.m_denom",
        "head_aux.final_drms_term1.m_rf",
        "head_aux.final_drms_term1.m_dnorm_final",
        "head_aux.final_drms_term2.m_c3_dot",
        "head_aux.final_drms_term2.m_x_final",
        "head_aux.final_drms_c3_dot.m_rf_sq",
        "head_aux.final_drms_c3_dot.m_drms_dot_2L",
        "head_aux.final_drms_rf_sq.m_rf_a",
        "head_aux.final_drms_rf_sq.m_rf_b",
        "head_aux.head_batch_dnorm_final.m_dnorm_final_out",
    ];
    for (&m, &lbl) in head_atom_masks.iter().zip(HEAD_MASK_LABELS.iter()) {
        check_secret_mask_nontrivial(m, lbl)?;
    }
    for (i, &m) in bridge_atom_masks.iter().enumerate() {
        check_secret_mask_nontrivial(m, &format!("eval_bridge[{i}].m_grad_x"))?;
    }
    Ok(ce_scale)
}

/// Device-resident witnesses, claims, and mask parameters for Stage B.2 [`prove_head_aux_chain`].
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub struct HeadAuxChainInputs<'a> {
    pub geo: zkml_reduction::fasr_next::c2p_verify::v4::PeGeo,
    pub mask_pub: &'a [B],
    pub claimed_scale: CeScaleClaim,
    pub mask_oracle: u32,
    pub ce_diff_dev: &'a DeviceResident<B>,
    pub ce_probs_dev: &'a DeviceResident<B>,
    pub ce_denom_bcast_dev: &'a DeviceResident<B>,
    pub final_rf_dev: &'a DeviceResident<B>,
    pub final_rf_sq_dev: &'a DeviceResident<B>,
    pub final_drms_dot_dev: &'a DeviceResident<B>,
    pub final_c3_dot_dev: &'a DeviceResident<B>,
    pub dnorm_final_dev: &'a DeviceResident<B>,
    pub x_final_dev: &'a DeviceResident<B>,
    pub dlogits_claim: EvalClaim<E>,
    pub dlogits_scalar_group: Option<ScalarGroupRef>,
    pub ce_div_point: &'a [E],
    pub ce_div_input_claim: E,
    pub ce_div_scalar_group: Option<ScalarGroupRef>,
    pub grad_x_top_claim: EvalClaim<E>,
    pub grad_x_top_scalar_group: Option<ScalarGroupRef>,
    pub term1_split_value: E,
    pub term1_split_group: ScalarGroupRef,
    pub c3_dot_scalar_cell: u64,
    pub rf_sq_scalar_cell: u64,
    pub dnorm_final_batch_weights: &'a [(Vec<E>, E)],
    pub dnorm_batch_input_claim: E,
    pub dnorm_batch_extra_groups: &'a [(ScalarGroupRef, E)],
    /// Device-resident `grad_x_1 .. grad_x_L` (length `L`, each `S * d`).
    pub grad_x_devs: &'a [&'a DeviceResident<B>],
    /// Oracle-6 `O6Slot::GradX(1..=L)` slots (length `L`).
    pub grad_x_slots: &'a [SlotRef],
    /// `L` bridge read points in reverse layer order `l = L-1..=0` (each arity `nm + ns`).
    pub bridge_read_points: &'a [Vec<E>],
    /// Optional form-(b) input claim + scalar group for each bridge read (`None` = D-s mode).
    pub bridge_read_inputs: &'a [Option<(E, ScalarGroupRef)>],
    /// `L - 1` bridge write points in reverse layer order `l = L-1..=1` (each arity `nm + ns`).
    pub bridge_write_points: &'a [Vec<E>],
    /// Optional form-(b) input claim + scalar group for each bridge write (`None` = D-s mode).
    pub bridge_write_inputs: &'a [Option<(E, ScalarGroupRef)>],
    /// `12` non-trivial R-04 secret masks for the `7` Head aux units (`1+2+2+2+2+2+1`).
    pub head_atom_masks: &'a [E],
    /// `2 * L - 1` non-trivial R-04 secret masks for the `EvalBridge` units (`15` at Nano).
    pub bridge_atom_masks: &'a [E],
    /// Round mask cells for each of the `7` Head aux units.
    pub head_round_cells: &'a [Vec<u64>],
    /// Round mask cells for each of the `2 * L - 1` `EvalBridge` units.
    pub bridge_round_cells: &'a [Vec<u64>],
}

/// Reduced masked evaluation claims produced by the `7` Head aux units (`12` finals total).
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[derive(Clone, Debug)]
pub struct HeadAuxReducedClaims {
    pub ce_diff_claim: EvalClaim<E>,
    pub ce_probs_claim: EvalClaim<E>,
    pub ce_denom_claim: EvalClaim<E>,
    pub drms_rf_claim: EvalClaim<E>,
    pub drms_dnorm_claim: EvalClaim<E>,
    pub drms_c3_dot_claim: EvalClaim<E>,
    pub drms_x_final_claim: EvalClaim<E>,
    pub c3_rf_sq_claim: EvalClaim<E>,
    pub c3_dot_claim: EvalClaim<E>,
    pub rf_sq_rf_a_claim: EvalClaim<E>,
    pub rf_sq_rf_b_claim: EvalClaim<E>,
    pub dnorm_final_batched_claim: EvalClaim<E>,
}

/// Output of Stage B.2 [`prove_head_aux_chain`]: `7` Head aux units (`bwd_space(Head) = 2048`),
/// `2 * L - 1` `EvalBridge` units (`15` at Nano, `bwd_space(Bridge) = 2049`), closings, claims,
/// and all `12 + (2 * L - 1)` `TakeLedger` final keys.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[derive(Clone, Debug)]
pub struct HeadAuxChainOut {
    pub ce_scale: CeScale,
    pub head_space: u32,
    pub bridge_space: u32,
    pub head_units: Vec<zkml_reduction::tv::m1_bwd_section::WireMaskedUnit>,
    pub head_closings: Vec<DsClosing>,
    pub head_claims: HeadAuxReducedClaims,
    pub bridge_units: Vec<zkml_reduction::tv::m1_bwd_section::WireMaskedUnit>,
    pub bridge_closings: Vec<DsClosing>,
    pub bridge_read_claims: Vec<(u32, EvalClaim<E>)>,
    pub bridge_write_claims: Vec<(u32, EvalClaim<E>)>,
    pub ledger_keys: Vec<zkml_reduction::skel::v4v::bwd_layer::FinalKey>,
}

/// Prove the `7` Stage B.2 Head aux units (`bwd_space(Head) = 2048`) and `2 * L - 1`
/// (`15` at Nano: `8` read + `7` write for `grad_x_1..=L`) `eval_bridge` units
/// (`bwd_space(Bridge) = 2049`), enforcing `R-08` FP32 RNE `CeScale`, `R-04` non-trivial masks,
/// `MaskAudit` zero-reuse, and device-resident `MaskEffs::Dev` (zero host mask copies).
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub fn prove_head_aux_chain(
    p: &mut GpuPipeline,
    seed: &crate::c2p_gpu::GpuSeed,
    inp: &HeadAuxChainInputs<'_>,
    audit: &mut zkml_reduction::skel::mask_slot::MaskAudit,
    t: &mut Transcript,
) -> Result<HeadAuxChainOut, String> {
    use crate::gpu_ntt::{
        clear_msc_atoms, clear_msc_input_claim, set_msc_atoms_at, set_msc_input_claim, MaskEffs,
        MscAtom, Sc3Open,
    };
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    use zkml_reduction::skel::mask_slot::{bwd_space, BwdSpaceKind, MaskDomain};
    use zkml_reduction::skel::v4v::bwd_layer::aux_keys;
    use zkml_reduction::tv::m1_bwd_section::WireMaskedUnit;

    let layers = inp.geo.layers;
    let ce_scale = validate_head_aux_masks_and_scale(
        inp.mask_pub,
        inp.claimed_scale,
        inp.head_atom_masks,
        inp.bridge_atom_masks,
        layers,
    )?;
    let (head_plan, bridge_plan) = plan_head_and_bridge_aux(&inp.geo)?;
    let head_space = bwd_space(BwdSpaceKind::Head)?;
    let bridge_space = bwd_space(BwdSpaceKind::Bridge)?;

    let (ns, nm, nv) = (
        inp.geo.log_seq() as usize,
        inp.geo.n_model as usize,
        inp.geo.n_vocab as usize,
    );
    let (s, dm, v) = (1usize << ns, 1usize << nm, 1usize << nv);
    let l_usize = layers as usize;
    let n_bridges = 2 * l_usize - 1;

    if inp.mask_pub.len() != s {
        return Err(format!("{NAME_TGT_SHIFT}: mask_pub len {} != S {s}", inp.mask_pub.len()));
    }
    if inp.ce_diff_dev.len() != s * v
        || inp.ce_probs_dev.len() != s * v
        || inp.ce_denom_bcast_dev.len() != s * v
    {
        return Err(format!("{NAME_HEAD_AUX_SHAPE}: CE tensor len != S*V"));
    }
    if inp.final_rf_dev.len() != s
        || inp.final_rf_sq_dev.len() != s
        || inp.final_drms_dot_dev.len() != s
        || inp.final_c3_dot_dev.len() != s
    {
        return Err(format!("{NAME_HEAD_AUX_SHAPE}: final_drms row vector len != S"));
    }
    if inp.dnorm_final_dev.len() != s * dm || inp.x_final_dev.len() != s * dm {
        return Err(format!("{NAME_HEAD_AUX_SHAPE}: dnorm_final/x_final len != S*d"));
    }
    if inp.dlogits_claim.point.len() != nv + ns
        || inp.ce_div_point.len() != nv + ns
        || inp.grad_x_top_claim.point.len() != nm + ns
    {
        return Err(format!("{NAME_HEAD_AUX_SHAPE}: head claim point arity mismatch"));
    }
    if inp.dnorm_final_batch_weights.is_empty()
        || inp.dnorm_final_batch_weights.iter().any(|(pt, _)| pt.len() != nm + ns)
    {
        return Err(format!("{NAME_HEAD_AUX_SHAPE}: dnorm_final batch weights empty or bad arity"));
    }
    if inp.grad_x_devs.len() != l_usize
        || inp.grad_x_slots.len() != l_usize
        || inp.bridge_read_points.len() != l_usize
        || inp.bridge_read_inputs.len() != l_usize
        || inp.bridge_write_points.len() != l_usize - 1
        || inp.bridge_write_inputs.len() != l_usize - 1
        || inp.head_round_cells.len() != 7
        || inp.bridge_round_cells.len() != n_bridges
    {
        return Err(format!("{NAME_HEAD_AUX_SHAPE}: bridge/round_cells slice length mismatch"));
    }
    for (idx, (&dev, &slot)) in inp.grad_x_devs.iter().zip(inp.grad_x_slots.iter()).enumerate() {
        if dev.len() != s * dm
            || slot.oracle != ORACLE_BOUNDARY
            || slot.log_size as usize != nm + ns
        {
            return Err(format!(
                "{NAME_HEAD_AUX_SHAPE}: grad_x_{} dev or oracle-6 slot mismatch",
                idx + 1
            ));
        }
    }

    let draw_effs = |audit: &mut zkml_reduction::skel::mask_slot::MaskAudit,
                     pl: &HeadAuxUnitPlan|
     -> Result<MaskEffs, String> {
        audit.draw(MaskDomain::Sc, pl.space, pl.inst)?;
        let nw = 3 * pl.degs.iter().map(|d| d + 1).sum::<usize>();
        let buf = seed
            .msc_masks_dev(pl.space, pl.inst, 0, nw)
            .map_err(|e| format!("{}: msc_masks_dev failed: {e:?}", pl.spec.name))?;
        Ok(MaskEffs::Dev { buf, degs: pl.degs.clone() })
    };

    let mut head_units = Vec::with_capacity(7);
    let mut head_closings = Vec::with_capacity(7);

    // ---- Head unit 0: ce_grad (R-08 FP32 RNE CeScale, space 2048, inst 0, 1 final) ----
    let (ce_r_c, ce_r_r) = inp.dlogits_claim.point.split_at(nv);
    let mult_e = ce_scale.multiplier();
    let u_ce_row: Vec<E> = eq_table_ext(ce_r_r)
        .iter()
        .zip(inp.mask_pub.iter())
        .map(|(&eq_v, &m)| eq_v * lift(m) * mult_e)
        .collect();
    let u_ce_dev = p.upload_ext(&u_ce_row);
    let diff_folded = p.restrict_dev_point(inp.ce_diff_dev, ce_r_c, s, v, false);
    let effs0 = draw_effs(audit, &head_plan[0])?;
    set_msc_input_claim(inp.dlogits_claim.value);
    set_msc_atoms_at(
        SITE_CE_GRAD,
        vec![MscAtom { t: (ns - 1) as u32, op: 0, m: inp.head_atom_masks[0] }],
    );
    let run0 = p
        .sumcheck_resident_masked_d(&diff_folded, &u_ce_dev, t, effs0, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;
    let fa0 = run0.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa0]);
    let eq_r0 = eq_table_ext(&run0.point);
    let u_at_r0 = u_ce_row.iter().zip(&eq_r0).fold(E::zero(), |acc, (&a, &b)| acc + a * b);
    let phi0 = u_at_r0 * fa0;
    let w0 = run0.eps * inv_two_pow(ns)?;
    let mut extra0 = Vec::new();
    if let Some(grp) = inp.dlogits_scalar_group {
        extra0.push(scalar_group_term(grp, w0)?);
    }
    let lin0 = build_ds_closing_lin_claim(
        inp.mask_oracle,
        &inp.head_round_cells[0],
        &head_plan[0].degs,
        &run0.point,
        run0.v,
        run0.eps,
        phi0,
        extra0,
    )?;
    head_units.push(WireMaskedUnit {
        mu_t: run0.mu_t,
        round_polys: run0.rounds,
        finals: vec![fa0],
    });
    head_closings.push(DsClosing {
        site: SITE_CE_GRAD,
        k: ns,
        degs: head_plan[0].degs.clone(),
        eps: run0.eps,
        mu_t: run0.mu_t,
        point: run0.point.clone(),
        finals: vec![fa0],
        v: run0.v,
        phi: phi0,
        sigma: lin0.value,
        lin_claim: lin0,
    });
    let ce_diff_claim = EvalClaim {
        point: ce_r_c.iter().chain(&run0.point).copied().collect(),
        value: fa0,
    };

    // ---- Head unit 1: ce_softmax_div (space 2048, inst 1, 2 finals: ce_probs, ce_denom) ----
    let k_div = ns + nv;
    let eq_div = p.eq_ext_resident(inp.ce_div_point);
    let probs_ext = p.lift_ext_resident(inp.ce_probs_dev);
    let denom_ext = p.lift_ext_resident(inp.ce_denom_bcast_dev);
    let effs1 = draw_effs(audit, &head_plan[1])?;
    set_msc_input_claim(inp.ce_div_input_claim);
    set_msc_atoms_at(
        "ce_softmax_div",
        vec![
            MscAtom { t: (k_div - 1) as u32, op: 1, m: inp.head_atom_masks[1] },
            MscAtom { t: (k_div - 2) as u32, op: 2, m: inp.head_atom_masks[2] },
        ],
    );
    let run1 = p
        .sumcheck3_resident_masked_d(
            &eq_div,
            &probs_ext,
            &denom_ext,
            t,
            effs1,
            Sc3Open { a: true, b: true },
            &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t),
        )
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;
    let (fa1, fb1) = match (run1.a_final, run1.b_final) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err("ce_softmax_div: finals not opened".to_string()),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa1, fb1]);
    let phi1 = eq_eval_ext(inp.ce_div_point, &run1.point)? * fa1 * fb1;
    let w1 = run1.eps * inv_two_pow(k_div)?;
    let mut extra1 = Vec::new();
    if let Some(grp) = inp.ce_div_scalar_group {
        extra1.push(scalar_group_term(grp, w1)?);
    }
    let lin1 = build_ds_closing_lin_claim(
        inp.mask_oracle,
        &inp.head_round_cells[1],
        &head_plan[1].degs,
        &run1.point,
        run1.v,
        run1.eps,
        phi1,
        extra1,
    )?;
    head_units.push(WireMaskedUnit {
        mu_t: run1.mu_t,
        round_polys: run1.rounds,
        finals: vec![fa1, fb1],
    });
    head_closings.push(DsClosing {
        site: "ce_softmax_div",
        k: k_div,
        degs: head_plan[1].degs.clone(),
        eps: run1.eps,
        mu_t: run1.mu_t,
        point: run1.point.clone(),
        finals: vec![fa1, fb1],
        v: run1.v,
        phi: phi1,
        sigma: lin1.value,
        lin_claim: lin1,
    });
    let ce_probs_claim = EvalClaim { point: run1.point.clone(), value: fa1 };
    let ce_denom_claim = EvalClaim { point: run1.point, value: fb1 };

    // ---- Head unit 2: final_drms_term1 (space 2048, inst 2, 2 finals: rf, dnorm_final) ----
    let (gx_r_c, gx_r_r) = inp.grad_x_top_claim.point.split_at(nm);
    let eq_gx_r = p.eq_ext_resident(gx_r_r);
    let rf_ext = p.lift_ext_resident(inp.final_rf_dev);
    let dn_folded = p.restrict_dev_point(inp.dnorm_final_dev, gx_r_c, s, dm, false);
    let effs2 = draw_effs(audit, &head_plan[2])?;
    set_msc_input_claim(inp.term1_split_value);
    set_msc_atoms_at(
        SITE_HEAD_DRMS_TERM1,
        vec![
            MscAtom { t: (ns - 1) as u32, op: 1, m: inp.head_atom_masks[3] },
            MscAtom { t: (ns - 2) as u32, op: 2, m: inp.head_atom_masks[4] },
        ],
    );
    let run2 = p
        .sumcheck3_resident_masked_d(
            &eq_gx_r,
            &rf_ext,
            &dn_folded,
            t,
            effs2,
            Sc3Open { a: true, b: true },
            &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t),
        )
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;
    let (fa2, fb2) = match (run2.a_final, run2.b_final) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err("final_drms_term1: finals not opened".to_string()),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa2, fb2]);
    let phi2 = eq_eval_ext(gx_r_r, &run2.point)? * fa2 * fb2;
    let w2 = run2.eps * inv_two_pow(ns)?;
    let lin2 = build_ds_closing_lin_claim(
        inp.mask_oracle,
        &inp.head_round_cells[2],
        &head_plan[2].degs,
        &run2.point,
        run2.v,
        run2.eps,
        phi2,
        vec![scalar_group_term(inp.term1_split_group, w2)?],
    )?;
    head_units.push(WireMaskedUnit {
        mu_t: run2.mu_t,
        round_polys: run2.rounds,
        finals: vec![fa2, fb2],
    });
    head_closings.push(DsClosing {
        site: SITE_HEAD_DRMS_TERM1,
        k: ns,
        degs: head_plan[2].degs.clone(),
        eps: run2.eps,
        mu_t: run2.mu_t,
        point: run2.point.clone(),
        finals: vec![fa2, fb2],
        v: run2.v,
        phi: phi2,
        sigma: lin2.value,
        lin_claim: lin2,
    });
    let drms_rf_claim = EvalClaim { point: run2.point.clone(), value: fa2 };
    let drms_dnorm_claim = EvalClaim {
        point: gx_r_c.iter().chain(&run2.point).copied().collect(),
        value: fb2,
    };

    // ---- Head unit 3: final_drms_term2 (space 2048, inst 3, 2 finals: c3_dot, x_final) ----
    let d_scale = lift(B::from(dm as u64));
    let a_t2 = d_scale * (inp.term1_split_value - inp.grad_x_top_claim.value);
    let c3_ext = p.lift_ext_resident(inp.final_c3_dot_dev);
    let xf_folded = p.restrict_dev_point(inp.x_final_dev, gx_r_c, s, dm, false);
    let effs3 = draw_effs(audit, &head_plan[3])?;
    set_msc_input_claim(a_t2);
    set_msc_atoms_at(
        SITE_HEAD_DRMS_TERM2,
        vec![
            MscAtom { t: (ns - 1) as u32, op: 1, m: inp.head_atom_masks[5] },
            MscAtom { t: (ns - 2) as u32, op: 2, m: inp.head_atom_masks[6] },
        ],
    );
    let run3 = p
        .sumcheck3_resident_masked_d(
            &eq_gx_r,
            &c3_ext,
            &xf_folded,
            t,
            effs3,
            Sc3Open { a: true, b: true },
            &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t),
        )
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;
    let (fa3, fb3) = match (run3.a_final, run3.b_final) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err("final_drms_term2: finals not opened".to_string()),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa3, fb3]);
    let phi3 = eq_eval_ext(gx_r_r, &run3.point)? * fa3 * fb3;
    let w3 = run3.eps * inv_two_pow(ns)?;
    let mut extra3 = vec![scalar_group_term(inp.term1_split_group, w3 * d_scale)?];
    if let Some(grp) = inp.grad_x_top_scalar_group {
        extra3.push(scalar_group_term(grp, -(w3 * d_scale))?);
    }
    let lin3 = build_ds_closing_lin_claim(
        inp.mask_oracle,
        &inp.head_round_cells[3],
        &head_plan[3].degs,
        &run3.point,
        run3.v,
        run3.eps,
        phi3,
        extra3,
    )?;
    head_units.push(WireMaskedUnit {
        mu_t: run3.mu_t,
        round_polys: run3.rounds,
        finals: vec![fa3, fb3],
    });
    head_closings.push(DsClosing {
        site: SITE_HEAD_DRMS_TERM2,
        k: ns,
        degs: head_plan[3].degs.clone(),
        eps: run3.eps,
        mu_t: run3.mu_t,
        point: run3.point.clone(),
        finals: vec![fa3, fb3],
        v: run3.v,
        phi: phi3,
        sigma: lin3.value,
        lin_claim: lin3,
    });
    let drms_c3_dot_claim = EvalClaim { point: run3.point.clone(), value: fa3 };
    let drms_x_final_claim = EvalClaim {
        point: gx_r_c.iter().chain(&run3.point).copied().collect(),
        value: fb3,
    };

    // ---- Head unit 4: final_drms_c3_dot (space 2048, inst 4, 2 finals: rf_sq, drms_dot_2L) ----
    let eq_c3 = p.eq_ext_resident(&run3.point);
    let rf_sq_ext = p.lift_ext_resident(inp.final_rf_sq_dev);
    let drms_dot_ext = p.lift_ext_resident(inp.final_drms_dot_dev);
    let effs4 = draw_effs(audit, &head_plan[4])?;
    set_msc_input_claim(fa3);
    set_msc_atoms_at(
        "final_drms_c3_dot",
        vec![
            MscAtom { t: (ns - 1) as u32, op: 1, m: inp.head_atom_masks[7] },
            MscAtom { t: (ns - 2) as u32, op: 2, m: inp.head_atom_masks[8] },
        ],
    );
    let run4 = p
        .sumcheck3_resident_masked_d(
            &eq_c3,
            &rf_sq_ext,
            &drms_dot_ext,
            t,
            effs4,
            Sc3Open { a: true, b: true },
            &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t),
        )
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;
    let (fa4, fb4) = match (run4.a_final, run4.b_final) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err("final_drms_c3_dot: finals not opened".to_string()),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa4, fb4]);
    let phi4 = eq_eval_ext(&run3.point, &run4.point)? * fa4 * fb4;
    let w4 = run4.eps * inv_two_pow(ns)?;
    let c3_group = ScalarGroupRef {
        oracle: inp.mask_oracle,
        cell: inp.c3_dot_scalar_cell,
        kappa: kappa_at(run3.point[ns - 1]),
    };
    let lin4 = build_ds_closing_lin_claim(
        inp.mask_oracle,
        &inp.head_round_cells[4],
        &head_plan[4].degs,
        &run4.point,
        run4.v,
        run4.eps,
        phi4,
        vec![scalar_group_term(c3_group, w4)?],
    )?;
    head_units.push(WireMaskedUnit {
        mu_t: run4.mu_t,
        round_polys: run4.rounds,
        finals: vec![fa4, fb4],
    });
    head_closings.push(DsClosing {
        site: "final_drms_c3_dot",
        k: ns,
        degs: head_plan[4].degs.clone(),
        eps: run4.eps,
        mu_t: run4.mu_t,
        point: run4.point.clone(),
        finals: vec![fa4, fb4],
        v: run4.v,
        phi: phi4,
        sigma: lin4.value,
        lin_claim: lin4,
    });
    let c3_rf_sq_claim = EvalClaim { point: run4.point.clone(), value: fa4 };
    let c3_dot_claim = EvalClaim { point: run4.point.clone(), value: fb4 };

    // ---- Head unit 5: final_drms_rf_sq (space 2048, inst 5, 2 finals: rf_a, rf_b) ----
    let eq_sq = p.eq_ext_resident(&run4.point);
    let effs5 = draw_effs(audit, &head_plan[5])?;
    set_msc_input_claim(fa4);
    set_msc_atoms_at(
        "final_drms_rf_sq",
        vec![
            MscAtom { t: (ns - 1) as u32, op: 1, m: inp.head_atom_masks[9] },
            MscAtom { t: (ns - 2) as u32, op: 2, m: inp.head_atom_masks[10] },
        ],
    );
    let run5 = p
        .sumcheck3_resident_masked_d(
            &eq_sq,
            &rf_ext,
            &rf_ext,
            t,
            effs5,
            Sc3Open { a: true, b: true },
            &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t),
        )
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;
    let (fa5, fb5) = match (run5.a_final, run5.b_final) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err("final_drms_rf_sq: finals not opened".to_string()),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa5, fb5]);
    let phi5 = eq_eval_ext(&run4.point, &run5.point)? * fa5 * fb5;
    let w5 = run5.eps * inv_two_pow(ns)?;
    let rfsq_group = ScalarGroupRef {
        oracle: inp.mask_oracle,
        cell: inp.rf_sq_scalar_cell,
        kappa: kappa_at(run4.point[ns - 1]),
    };
    let lin5 = build_ds_closing_lin_claim(
        inp.mask_oracle,
        &inp.head_round_cells[5],
        &head_plan[5].degs,
        &run5.point,
        run5.v,
        run5.eps,
        phi5,
        vec![scalar_group_term(rfsq_group, w5)?],
    )?;
    head_units.push(WireMaskedUnit {
        mu_t: run5.mu_t,
        round_polys: run5.rounds,
        finals: vec![fa5, fb5],
    });
    head_closings.push(DsClosing {
        site: "final_drms_rf_sq",
        k: ns,
        degs: head_plan[5].degs.clone(),
        eps: run5.eps,
        mu_t: run5.mu_t,
        point: run5.point.clone(),
        finals: vec![fa5, fb5],
        v: run5.v,
        phi: phi5,
        sigma: lin5.value,
        lin_claim: lin5,
    });
    let rf_sq_rf_a_claim = EvalClaim { point: run5.point.clone(), value: fa5 };
    let rf_sq_rf_b_claim = EvalClaim { point: run5.point, value: fb5 };

    // ---- Head unit 6: head_batch_dnorm_final (space 2048, inst 6, 1 final) ----
    let k_dn = ns + nm;
    let mut u_dn = vec![E::zero(); s * dm];
    for (pt, wt) in inp.dnorm_final_batch_weights {
        let eq_tab = eq_table_ext(pt);
        for (dst, &ev) in u_dn.iter_mut().zip(eq_tab.iter()) {
            *dst += *wt * ev;
        }
    }
    let u_dn_dev = p.upload_ext(&u_dn);
    let dn_ext = p.lift_ext_resident(inp.dnorm_final_dev);
    let effs6 = draw_effs(audit, &head_plan[6])?;
    set_msc_input_claim(inp.dnorm_batch_input_claim);
    set_msc_atoms_at(
        "head_batch_dnorm_final",
        vec![MscAtom { t: (k_dn - 1) as u32, op: 0, m: inp.head_atom_masks[11] }],
    );
    let run6 = p
        .sumcheck_resident_masked_d(&dn_ext, &u_dn_dev, t, effs6, &mut |t, mu_t| {
            zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
        })
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;
    let fa6 = run6.f_final;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa6]);
    let mut u_eval6 = E::zero();
    for (pt, wt) in inp.dnorm_final_batch_weights {
        u_eval6 += *wt * eq_eval_ext(pt, &run6.point)?;
    }
    let phi6 = u_eval6 * fa6;
    let w6 = run6.eps * inv_two_pow(k_dn)?;
    let mut extra6 = Vec::with_capacity(inp.dnorm_batch_extra_groups.len());
    for &(grp, scale) in inp.dnorm_batch_extra_groups {
        extra6.push(scalar_group_term(grp, w6 * scale)?);
    }
    let lin6 = build_ds_closing_lin_claim(
        inp.mask_oracle,
        &inp.head_round_cells[6],
        &head_plan[6].degs,
        &run6.point,
        run6.v,
        run6.eps,
        phi6,
        extra6,
    )?;
    head_units.push(WireMaskedUnit {
        mu_t: run6.mu_t,
        round_polys: run6.rounds,
        finals: vec![fa6],
    });
    head_closings.push(DsClosing {
        site: "head_batch_dnorm_final",
        k: k_dn,
        degs: head_plan[6].degs.clone(),
        eps: run6.eps,
        mu_t: run6.mu_t,
        point: run6.point.clone(),
        finals: vec![fa6],
        v: run6.v,
        phi: phi6,
        sigma: lin6.value,
        lin_claim: lin6,
    });
    let dnorm_final_batched_claim = EvalClaim { point: run6.point, value: fa6 };

    // ---- EvalBridge units: 2*L - 1 (15 at Nano: 8 reads + 7 writes, space 2049) ----
    let mut bridge_units = Vec::with_capacity(n_bridges);
    let mut bridge_closings = Vec::with_capacity(n_bridges);
    let mut bridge_read_claims = Vec::with_capacity(l_usize);
    let mut bridge_write_claims = Vec::with_capacity(l_usize - 1);

    let mut b_idx = 0usize;
    let mut r_idx = 0usize;
    let mut w_idx = 0usize;
    for l in (0..layers).rev() {
        // Read bridge: grad_x_{l+1} (index l in grad_x_devs / grad_x_slots).
        {
            let pl = &bridge_plan[b_idx];
            let pt = &inp.bridge_read_points[r_idx];
            if pt.len() != k_dn {
                return Err(format!("{NAME_HEAD_AUX_SHAPE}: bridge read {l} point arity mismatch"));
            }
            let gx_ext = p.lift_ext_resident(inp.grad_x_devs[l as usize]);
            let eq_pt = p.eq_ext_resident(pt);
            let effs = draw_effs(audit, pl)?;
            let in_spec = inp.bridge_read_inputs[r_idx];
            let in_val = in_spec.map(|(v, _)| v).unwrap_or_else(E::zero);
            set_msc_input_claim(in_val);
            set_msc_atoms_at(
                "eval_bridge_read",
                vec![MscAtom { t: (k_dn - 1) as u32, op: 0, m: inp.bridge_atom_masks[b_idx] }],
            );
            let run = p
                .sumcheck_resident_masked_d(&gx_ext, &eq_pt, t, effs, &mut |t, mu_t| {
                    zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
                })
                .inspect_err(|_| {
                    clear_msc_input_claim();
                    clear_msc_atoms();
                })?;
            let fa = run.f_final;
            absorb_ext(&mut TView::new(t), SC_FINALS, &[fa]);
            let phi = eq_eval_ext(pt, &run.point)? * fa;
            let w_b = run.eps * inv_two_pow(k_dn)?;
            let extra = match in_spec {
                Some((_, grp)) => vec![scalar_group_term(grp, w_b)?],
                None => {
                    let slot = inp.grad_x_slots[l as usize];
                    vec![LinTerm {
                        oracle: slot.oracle,
                        offset: slot.offset,
                        log_size: slot.log_size,
                        point: pt.clone(),
                        coef: -w_b,
                    }]
                }
            };
            let lin = build_ds_closing_lin_claim(
                inp.mask_oracle,
                &inp.bridge_round_cells[b_idx],
                &pl.degs,
                &run.point,
                run.v,
                run.eps,
                phi,
                extra,
            )?;
            bridge_units.push(WireMaskedUnit {
                mu_t: run.mu_t,
                round_polys: run.rounds,
                finals: vec![fa],
            });
            bridge_closings.push(DsClosing {
                site: "eval_bridge_read",
                k: k_dn,
                degs: pl.degs.clone(),
                eps: run.eps,
                mu_t: run.mu_t,
                point: run.point.clone(),
                finals: vec![fa],
                v: run.v,
                phi,
                sigma: lin.value,
                lin_claim: lin,
            });
            bridge_read_claims.push((l, EvalClaim { point: run.point, value: fa }));
            b_idx += 1;
            r_idx += 1;
        }
        // Write bridge for l >= 1: grad_x_l (index l - 1 in grad_x_devs / grad_x_slots).
        if l >= 1 {
            let pl = &bridge_plan[b_idx];
            let pt = &inp.bridge_write_points[w_idx];
            if pt.len() != k_dn {
                return Err(format!("{NAME_HEAD_AUX_SHAPE}: bridge write {l} point arity mismatch"));
            }
            let gx_ext = p.lift_ext_resident(inp.grad_x_devs[(l - 1) as usize]);
            let eq_pt = p.eq_ext_resident(pt);
            let effs = draw_effs(audit, pl)?;
            let in_spec = inp.bridge_write_inputs[w_idx];
            let in_val = in_spec.map(|(v, _)| v).unwrap_or_else(E::zero);
            set_msc_input_claim(in_val);
            set_msc_atoms_at(
                "eval_bridge_write",
                vec![MscAtom { t: (k_dn - 1) as u32, op: 0, m: inp.bridge_atom_masks[b_idx] }],
            );
            let run = p
                .sumcheck_resident_masked_d(&gx_ext, &eq_pt, t, effs, &mut |t, mu_t| {
                    zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t)
                })
                .inspect_err(|_| {
                    clear_msc_input_claim();
                    clear_msc_atoms();
                })?;
            let fa = run.f_final;
            absorb_ext(&mut TView::new(t), SC_FINALS, &[fa]);
            let phi = eq_eval_ext(pt, &run.point)? * fa;
            let w_b = run.eps * inv_two_pow(k_dn)?;
            let extra = match in_spec {
                Some((_, grp)) => vec![scalar_group_term(grp, w_b)?],
                None => {
                    let slot = inp.grad_x_slots[(l - 1) as usize];
                    vec![LinTerm {
                        oracle: slot.oracle,
                        offset: slot.offset,
                        log_size: slot.log_size,
                        point: pt.clone(),
                        coef: -w_b,
                    }]
                }
            };
            let lin = build_ds_closing_lin_claim(
                inp.mask_oracle,
                &inp.bridge_round_cells[b_idx],
                &pl.degs,
                &run.point,
                run.v,
                run.eps,
                phi,
                extra,
            )?;
            bridge_units.push(WireMaskedUnit {
                mu_t: run.mu_t,
                round_polys: run.rounds,
                finals: vec![fa],
            });
            bridge_closings.push(DsClosing {
                site: "eval_bridge_write",
                k: k_dn,
                degs: pl.degs.clone(),
                eps: run.eps,
                mu_t: run.mu_t,
                point: run.point.clone(),
                finals: vec![fa],
                v: run.v,
                phi,
                sigma: lin.value,
                lin_claim: lin,
            });
            bridge_write_claims.push((l, EvalClaim { point: run.point, value: fa }));
            b_idx += 1;
            w_idx += 1;
        }
    }

    let mut all_specs: Vec<_> = head_plan.into_iter().map(|u| u.spec).collect();
    all_specs.extend(bridge_plan.into_iter().map(|u| u.spec));
    let ledger_keys = aux_keys(&all_specs);

    Ok(HeadAuxChainOut {
        ce_scale,
        head_space,
        bridge_space,
        head_units,
        head_closings,
        head_claims: HeadAuxReducedClaims {
            ce_diff_claim,
            ce_probs_claim,
            ce_denom_claim,
            drms_rf_claim,
            drms_dnorm_claim,
            drms_c3_dot_claim,
            drms_x_final_claim,
            c3_rf_sq_claim,
            c3_dot_claim,
            rf_sq_rf_a_claim,
            rf_sq_rf_b_claim,
            dnorm_final_batched_claim,
        },
        bridge_units,
        bridge_closings,
        bridge_read_claims,
        bridge_write_claims,
        ledger_keys,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ext_from(x: u64) -> E {
        lift(B::from(x))
    }

    fn bool_vec(idx: usize, n: usize) -> Vec<E> {
        (0..n).map(|b| ext_from(((idx >> b) & 1) as u64)).collect()
    }

    #[test]
    fn shift_mle_exact_on_boolean_hypercube_and_random_extension() {
        for n in 1..=4usize {
            let s = 1usize << n;
            // Exact Boolean truth table: 1 iff r < s - 1 && y == r + 1 (0 at r == s - 1!).
            for r in 0..s {
                let rv = bool_vec(r, n);
                for y in 0..s {
                    let yv = bool_vec(y, n);
                    let got = shift_mle_eval(&rv, &yv).unwrap();
                    let want = if r + 1 < s && y == r + 1 { E::one() } else { E::zero() };
                    assert_eq!(got, want, "n={n} r={r} y={y}");
                }
            }
            // Random non-Boolean point matches dense multilinear extension!
            let r_pt: Vec<E> = (0..n).map(|i| ext_from(17 * i as u64 + 3)).collect();
            let y_pt: Vec<E> = (0..n).map(|i| ext_from(29 * i as u64 + 7)).collect();
            let fast = shift_mle_eval(&r_pt, &y_pt).unwrap();
            let eq_r = eq_table_ext(&r_pt);
            let eq_y = eq_table_ext(&y_pt);
            let mut dense = E::zero();
            for r in 0..(s - 1) {
                dense += eq_r[r] * eq_y[r + 1];
            }
            assert_eq!(fast, dense, "O(log S) shift MLE must equal dense MLE (n={n})");
            // Also check shift_mle_table_for_r matches fast evaluation.
            let tab = shift_mle_table_for_r(&r_pt).unwrap();
            let tab_eval = tab.iter().zip(&eq_y).fold(E::zero(), |a, (&t, &e)| a + t * e);
            assert_eq!(tab_eval, fast);
        }
    }

    #[test]
    fn f_mask_forgery_and_paired_identity_mutant_kill() {
        // Forgery F-mask: prover uses unshifted targets (identity: Shift_forged(r, y) = eq(r, y),
        // which also unmasks position S - 1).
        let n = 8; // S = 256 (Llama Nano)
        let r_pt: Vec<E> = (0..n).map(|i| ext_from(11 * i as u64 + 5)).collect();
        let y_pt: Vec<E> = (0..n).map(|i| ext_from(23 * i as u64 + 9)).collect();

        let honest_shift = shift_mle_eval(&r_pt, &y_pt).unwrap();
        let forged_identity = eq_eval_ext(&r_pt, &y_pt).unwrap();
        assert_ne!(honest_shift, forged_identity);

        // Honest control passes exact verifier.
        assert!(verify_tgt_shift_relation(&r_pt, &y_pt, honest_shift, ShiftMleMode::Exact).is_ok());
        // F-mask forgery refused with NAME_TGT_SHIFT on exact verifier.
        assert_eq!(
            verify_tgt_shift_relation(&r_pt, &y_pt, forged_identity, ShiftMleMode::Exact),
            Err(NAME_TGT_SHIFT)
        );
        // Paired mutant (shift MLE as identity) ACCEPTS the F-mask forgery (mutant killed!).
        assert!(
            verify_tgt_shift_relation(&r_pt, &y_pt, forged_identity, ShiftMleMode::IdentityMutant)
                .is_ok()
        );

        // Unmasked position S - 1 in public mask is refused with NAME_TGT_SHIFT.
        let mut mask = vec![B::one(); 16];
        assert_eq!(
            check_public_mask_and_ce_scale(&mask, CeScale::of_count(16).unwrap()),
            Err(NAME_TGT_SHIFT)
        );
        mask[15] = B::zero();
        let want15 = CeScale::of_count(15).unwrap();
        assert_eq!(check_public_mask_and_ce_scale(&mask, want15), Ok(want15));
    }

    #[test]
    fn f_scale_forgery_refused_at_ce_scale_and_smax_final() {
        let mut mask = vec![B::one(); 8];
        mask[7] = B::zero();
        mask[3] = B::zero(); // pad token -> active_n = 6
        let sc6 = CeScale::of_count(6).unwrap();
        let sc7 = CeScale::of_count(7).unwrap();
        assert_eq!(check_public_mask_and_ce_scale(&mask, sc6), Ok(sc6));
        assert_eq!(check_public_mask_and_ce_scale(&mask, B::from(u64::from(sc6.mant))), Ok(sc6));
        // Tampered 1/N (uses 7 instead of 6) refused with NAME_CE_SCALE.
        assert_eq!(check_public_mask_and_ce_scale(&mask, sc7), Err(NAME_CE_SCALE));
        // All-masked batch: active_n = 0 refused with NAME_CE_SCALE.
        let zero_mask = vec![B::zero(); 8];
        assert_eq!(check_public_mask_and_ce_scale(&zero_mask, B::zero()), Err(NAME_CE_SCALE));
        assert_eq!(check_public_mask_and_ce_scale(&zero_mask, B::one()), Err(NAME_CE_SCALE));

        // Softmax denominator relation: p * denom + rem == 2^16 * exp.
        let frac = 16u32;
        let p_e = ext_from(40_000);
        let d_e = ext_from(123_456);
        let exp_e = ext_from(75_352);
        let rem_e = lift(crate::wide::pow2::<B>(frac as i32)) * exp_e - p_e * d_e;
        assert_eq!(
            verify_ce_scale_and_softmax_relation(6, sc6, frac, p_e, d_e, rem_e, exp_e),
            Ok(sc6)
        );
        // Tampered 1/N -> NAME_CE_SCALE.
        assert_eq!(
            verify_ce_scale_and_softmax_relation(6, sc7, frac, p_e, d_e, rem_e, exp_e),
            Err(CeScaleRefusal::CeScale(NAME_CE_SCALE))
        );
        // Tampered softmax row denominator -> Site::SmaxFinal.
        assert_eq!(
            verify_ce_scale_and_softmax_relation(6, sc6, frac, p_e, d_e + E::one(), rem_e, exp_e),
            Err(CeScaleRefusal::SoftmaxSite(Site::SmaxFinal))
        );
    }

    #[test]
    fn r08_ce_scale_n255_uses_fp32_rne_mantissa_and_refuses_field_inverse() {
        use ark_ff::Field;

        let token_mask = vec![true; 256];
        let (rm, mask_b) = row_mask_from_tokens(&token_mask).unwrap();
        assert_eq!(rm.len(), 256);
        assert!(!rm.rows()[255], "RowMask::from_tokens always masks row S - 1");
        assert_eq!(mask_b[255], B::zero());
        assert_eq!(rm.weight(), 255);

        let sc255 = CeScale::of_count(255).unwrap();
        assert_eq!(sc255.n, 255);
        assert_eq!(sc255.mant, 8_421_505);
        assert_eq!(sc255.shift, 31);
        assert_eq!(sc255.bits, 0x3B80_8081);
        assert_eq!(sc255.exp2(), -31);
        assert_eq!(sc255.multiplier(), lift(B::from(8_421_505u64)));

        // Positive controls: CeScale and token-mask API accept exact FP32 RNE scale.
        assert_eq!(check_public_mask_and_ce_scale(&mask_b, sc255), Ok(sc255));
        assert_eq!(check_public_mask_and_ce_scale(&mask_b, B::from(8_421_505u64)), Ok(sc255));
        let (rm_checked, sc_checked) = check_token_mask_and_ce_scale(&token_mask, sc255).unwrap();
        assert_eq!(rm_checked, rm);
        assert_eq!(sc_checked, sc255);

        // Negative controls: Goldilocks field inverse 255^-1 mod p MUST be refused!
        let field_inv_255 = B::from(255u64).inverse().unwrap();
        assert_eq!(field_inv_255, B::from(18_374_403_896_593_350_657u64));
        assert_eq!(check_public_mask_and_ce_scale(&mask_b, field_inv_255), Err(NAME_CE_SCALE));
        let frac = 16u32;
        let p_e = ext_from(100);
        let d_e = ext_from(200);
        let exp_e = ext_from(300);
        let rem_e = lift(crate::wide::pow2::<B>(frac as i32)) * exp_e - p_e * d_e;
        assert_eq!(
            verify_ce_scale_and_softmax_relation(255, field_inv_255, frac, p_e, d_e, rem_e, exp_e),
            Err(CeScaleRefusal::CeScale(NAME_CE_SCALE))
        );
        // 1/S (256), 1-ulp bit tamper, and wrong exponent are all refused by name.
        assert_eq!(
            check_public_mask_and_ce_scale(&mask_b, CeScale::of_count(256).unwrap()),
            Err(NAME_CE_SCALE)
        );
        let bad_ulp = CeScale { bits: 0x3B80_8080, ..sc255 };
        assert_eq!(check_public_mask_and_ce_scale(&mask_b, bad_ulp), Err(NAME_CE_SCALE));
        let bad_shift = CeScale { shift: 30, ..sc255 };
        assert_eq!(check_public_mask_and_ce_scale(&mask_b, bad_shift), Err(NAME_CE_SCALE));
    }

    #[test]
    fn r04_head_trivial_masks_refused_by_name() {
        for label in [
            "tgt_shift.m_onehot",
            "ce_grad.m_diff",
            "ce_denom_ds.m_exp",
            "head_du_ds.m_nf",
            "final_drms.atoms_t1.0",
        ] {
            let e0 = check_secret_mask_nontrivial(E::zero(), label).unwrap_err();
            assert!(e0.starts_with(NAME_TRIVIAL_MASK) && e0.contains(label), "{e0}");
            let e1 = check_secret_mask_nontrivial(E::one(), label).unwrap_err();
            assert!(e1.starts_with(NAME_TRIVIAL_MASK) && e1.contains(label), "{e1}");
        }
        assert!(check_secret_mask_nontrivial(ext_from(123_457), "ce_grad.m_diff").is_ok());
    }

    #[test]
    fn stage_b2_head_and_bridge_aux_plan_matches_schedule_and_disjoint_spaces() {
        use zkml_reduction::fasr_next::c2p_verify::v4::PeGeo;
        use zkml_reduction::skel::mask_slot::{
            bwd_space, o6_slot_ex, BwdSpaceKind, MaskAudit, MaskDomain, O6Slot, Oracle6Dims,
            BWD_BRIDGE_SPACE, BWD_GAIN_SPACE, BWD_HEAD_SPACE, NAME_MASK_REUSE,
        };
        use zkml_reduction::skel::v4v::bwd_layer::{
            aux_keys, aux_schedule, AuxFamily, TakeLedger, HEAD_DIRECT_LIN,
        };

        let geo = PeGeo::of_shape((1, 256, 8)).unwrap();
        let (head, bridges) = plan_head_and_bridge_aux(&geo).unwrap();
        assert_eq!(head.len(), 7, "7 Head aux units");
        assert_eq!(bridges.len(), 15, "15 EvalBridge units (8 read + 7 write for grad_x_1..=8)");
        assert_eq!(head.iter().map(|u| u.n_finals).sum::<usize>(), 12);
        assert_eq!(bridges.iter().map(|u| u.n_finals).sum::<usize>(), 15);
        assert_eq!(HEAD_DIRECT_LIN.len(), 19);

        let head_sp = bwd_space(BwdSpaceKind::Head).unwrap();
        let bridge_sp = bwd_space(BwdSpaceKind::Bridge).unwrap();
        let gain_sp = bwd_space(BwdSpaceKind::Gain).unwrap();
        assert_eq!((head_sp, bridge_sp, gain_sp), (BWD_HEAD_SPACE, BWD_BRIDGE_SPACE, BWD_GAIN_SPACE));
        assert_eq!((head_sp, bridge_sp, gain_sp), (2048, 2049, 2050));

        let sched = aux_schedule(&geo, false);
        let ref_head: Vec<_> = sched.iter().filter(|u| u.family == AuxFamily::HeadAux).collect();
        let ref_bridge: Vec<_> = sched.iter().filter(|u| u.family == AuxFamily::EvalBridge).collect();
        assert_eq!(ref_head.len(), 7);
        assert_eq!(ref_bridge.len(), 15);

        let mut audit = MaskAudit::default();
        for (idx, (pl, want)) in head.iter().zip(ref_head.iter()).enumerate() {
            assert_eq!(pl.spec, **want);
            assert_eq!(pl.space, 2048);
            assert_eq!(pl.inst, idx as u32);
            audit.draw(MaskDomain::Sc, pl.space, pl.inst).unwrap();
        }
        let mut n_read = 0usize;
        let mut n_write = 0usize;
        for (idx, (pl, want)) in bridges.iter().zip(ref_bridge.iter()).enumerate() {
            assert_eq!(pl.spec, **want);
            assert_eq!(pl.space, 2049);
            assert_eq!(pl.inst, idx as u32);
            assert_eq!(pl.degs, [vec![2; 15], vec![3]].concat());
            if pl.spec.name.starts_with("eval_bridge_read_") {
                n_read += 1;
            } else if pl.spec.name.starts_with("eval_bridge_write_") {
                n_write += 1;
            }
            audit.draw(MaskDomain::Sc, pl.space, pl.inst).unwrap();
        }
        assert_eq!((n_read, n_write), (8, 7));
        assert!(!bridges.iter().any(|u| u.spec.name == "eval_bridge_write_0"));

        // Negative control: reusing any (Sc, Head|Bridge, inst) fails closed.
        assert!(audit.draw(MaskDomain::Sc, head_sp, 0).unwrap_err().contains(NAME_MASK_REUSE));
        assert!(audit.draw(MaskDomain::Sc, bridge_sp, 0).unwrap_err().contains(NAME_MASK_REUSE));

        // Oracle-6 grad_x_1..=8 exist and grad_x_0 is absent (layer-0 column).
        let o6d = Oracle6Dims::nano(8, 8);
        for l in 1..=8u32 {
            let (_, log_sz) = o6_slot_ex(&o6d, Some(true), true, O6Slot::GradX(l))
                .expect("O6Slot::GradX(1..=8) must exist in chained Nano layout");
            assert_eq!(log_sz, 16);
        }
        assert!(o6_slot_ex(&o6d, Some(true), true, O6Slot::GradX(0)).is_none());

        // TakeLedger closes all 12 + 15 = 27 Head + Bridge finals in exact order.
        let mut specs: Vec<_> = head.iter().map(|u| u.spec.clone()).collect();
        specs.extend(bridges.iter().map(|u| u.spec.clone()));
        let keys = aux_keys(&specs);
        assert_eq!(keys.len(), 27);
        let mut ledger: TakeLedger<usize> = TakeLedger::new("head_bridge_aux", keys.clone()).unwrap();
        for (i, k) in keys.iter().enumerate() {
            ledger.owe(k, i).unwrap();
            assert_eq!(ledger.take(k).unwrap(), i);
        }
        ledger.finish().unwrap();
    }

    #[test]
    fn stage_b2_head_aux_enforces_r04_trivial_masks_and_r08_fp32_rne_ce_scale() {
        use ark_ff::Field;
        let mut mask_b = vec![B::one(); 256];
        mask_b[255] = B::zero();
        let sc255 = CeScale::of_count(255).unwrap();
        let head_masks: Vec<E> = (0..12u64).map(|i| ext_from(100_003 + i)).collect();
        let bridge_masks: Vec<E> = (0..15u64).map(|i| ext_from(200_003 + i)).collect();

        // Positive control: valid FP32 RNE CeScale + 12 + 15 non-trivial masks pass.
        let got = validate_head_aux_masks_and_scale(&mask_b, sc255, &head_masks, &bridge_masks, 8)
            .unwrap();
        assert_eq!(got, sc255);
        assert_eq!((got.mant, got.shift), (8_421_505, 31));

        // Negative control R-08: Goldilocks field inverse 255^-1 mod p is refused.
        let field_inv_255 = B::from(255u64).inverse().unwrap();
        let err_r08 =
            validate_head_aux_masks_and_scale(&mask_b, field_inv_255, &head_masks, &bridge_masks, 8)
                .unwrap_err();
        assert_eq!(err_r08, NAME_CE_SCALE);

        // Negative control: unmasked last row S-1 refused.
        let mut bad_mask = mask_b.clone();
        bad_mask[255] = B::one();
        let err_m =
            validate_head_aux_masks_and_scale(&bad_mask, sc255, &head_masks, &bridge_masks, 8)
                .unwrap_err();
        assert_eq!(err_m, NAME_TGT_SHIFT);

        // Negative control R-04: 0 or 1 in any Head or Bridge secret mask is refused.
        for bad in [E::zero(), E::one()] {
            let mut hm = head_masks.clone();
            hm[5] = bad;
            assert!(validate_head_aux_masks_and_scale(&mask_b, sc255, &hm, &bridge_masks, 8)
                .unwrap_err()
                .starts_with(NAME_TRIVIAL_MASK));

            let mut bm = bridge_masks.clone();
            bm[14] = bad;
            assert!(validate_head_aux_masks_and_scale(&mask_b, sc255, &head_masks, &bm, 8)
                .unwrap_err()
                .starts_with(NAME_TRIVIAL_MASK));
        }

        // Negative control: wrong mask vector lengths fail closed.
        assert!(validate_head_aux_masks_and_scale(&mask_b, sc255, &head_masks[..11], &bridge_masks, 8)
            .unwrap_err()
            .starts_with(NAME_HEAD_AUX_SHAPE));
        assert!(validate_head_aux_masks_and_scale(&mask_b, sc255, &head_masks, &bridge_masks[..14], 8)
            .unwrap_err()
            .starts_with(NAME_HEAD_AUX_SHAPE));
    }
}
