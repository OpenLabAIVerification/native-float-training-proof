//! Unfolded RMSNorm gain support (`2L + 1` norms, `2^nm` each in oracle 5 / `g_*_norm`
//! in oracle 6) with clean toggle for rung C3 folded fallback.
//!
//! Author: Deepak Buddha
//!
//! Architecture (`TV_M1_SPRINT_SPEC.md` sections 1.1, 2.3(h), 2.5, 3.4, 5.2):
//! - Mode [`GainMode::Unfolded`] (G-b):
//!   - Oracle 5 adds `attn_norm_l`, `mlp_norm_l` (`l = 0..L-1`), and `final_norm` (`2^nm` each).
//!   - Oracle 6 adds `g_attn_norm_l`, `g_mlp_norm_l`, and `g_final_norm` (`2^nm` each).
//!   - Forward `gain_mul` (`y[r, c] = n[r, c] * gamma[c]`): masked 3-operand unit
//!     `sum_{c in 0..d} eq(r_c, c) * n(r_r, c) * gamma[c]` over `nm` rounds using
//!     `sumcheck3_resident_masked_d` with `Sc3Open { a: true, b: false }` (weight `gamma`
//!     never opened or downloaded!) and an oracle-5 weight-side closing `LinClaim`.
//!   - Backward `d-gain` (`grad_n[r, c] = grad_y[r, c] * gamma[c]`): exact same
//!     3-operand masked unit with oracle-5 closing on `gamma`.
//!   - Backward `grad_gamma` (`grad_gamma[c] = sum_{r in 0..S} n[r, c] * grad_y[r, c]`):
//!     MSC form D-s 3-operand unit over `(c, r)` (`nm + ns` rounds) with `eq(rho_c, c)`
//!     broadcast across rows, `set_msc_input_claim(0)`, and oracle-6 closing term
//!     `-eps * 2^-(nm + ns) * g_*_norm(rho_c)` (zero gradient reveal!).
//! - Mode [`GainMode::FoldedC3`] (rung C3 fallback):
//!   - Forward `gain_mul` and backward `d-gain` pass the claim through unchanged;
//!     `grad_gamma` is omitted and no gain slots are added to oracle 5 or oracle 6.

pub use super::embed_masked::{check_secret_mask_nontrivial, draw_unit_rho, NAME_TRIVIAL_MASK};
use super::embed_masked::{
    build_ds_closing_lin_claim, degs_with_raise, eq_eval_ext, inv_two_pow, scalar_group_term,
    DsClosing, ScalarGroupRef, SlotRef, NAME_DS_SHAPE,
};
use crate::goldilocks::{Ext as E, Goldilocks as B};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::matmul::EvalClaim;
use crate::transcript::Transcript;
use ark_ff::Zero;
use zkml_reduction::fasr_next::msc::{LinClaim, LinTerm, ORACLE_BOUNDARY, ORACLE_MODEL};

/// Port site label for forward/backward 3-operand masked `gain_mul` (`eq * act * gamma`).
pub const SITE_GAIN_MUL: &str = "gain_mul";
/// Port site label for backward D-s `grad_gamma` over rows (`sum_r n * grad_y`).
pub const SITE_GRAD_GAMMA: &str = "grad_gamma_ds";
/// Refusal name when a gain unit is invoked under `GainMode::FoldedC3` with a non-empty slot.
pub const NAME_GAIN_MODE_MISMATCH: &str = "gain unit invoked under incompatible GainMode";
/// Refusal name when the Stage B.2 `gain_mul` aux chain is off `aux_schedule`.
pub const NAME_GAIN_AUX_ORDER: &str = "gain_mul aux chain: unit order or count off aux_schedule";

/// Clean toggle between unfolded norm gains (G-b, rung C2) and folded export (rung C3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GainMode {
    /// G-b: `2L + 1` explicit gain vectors (`2^nm` cells each) in oracle 5 and oracle 6.
    Unfolded,
    /// Rung C3 fallback: gains folded into downstream weights at export (`weights.rs:22`).
    FoldedC3,
}

impl GainMode {
    pub const fn is_unfolded(self) -> bool {
        matches!(self, GainMode::Unfolded)
    }

    /// Number of gain parameter tensors (`2L + 1` unfolded, `0` folded).
    pub const fn num_norm_sites(self, layers: u32) -> usize {
        match self {
            GainMode::Unfolded => 2 * (layers as usize) + 1,
            GainMode::FoldedC3 => 0,
        }
    }

    /// Total gain parameters across all norms (`(2L + 1) * d` unfolded, `0` folded).
    pub const fn param_count(self, layers: u32, d_model: usize) -> usize {
        self.num_norm_sites(layers) * d_model
    }
}

/// Identifies one of the `2L + 1` RMSNorm gain sites in a Llama-style model.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NormGainSite {
    Attn(u32),
    Mlp(u32),
    Final,
}

impl NormGainSite {
    /// Oracle-5 model slot name (`TV_M1_SPRINT_SPEC.md` section 2.5).
    pub fn model_slot_name(self) -> String {
        match self {
            NormGainSite::Attn(l) => format!("attn_norm_{l}"),
            NormGainSite::Mlp(l) => format!("mlp_norm_{l}"),
            NormGainSite::Final => "final_norm".to_string(),
        }
    }

    /// Oracle-6 gradient slot name (`TV_M1_SPRINT_SPEC.md` section 2.5).
    pub fn grad_slot_name(self) -> String {
        match self {
            NormGainSite::Attn(l) => format!("g_attn_norm_{l}"),
            NormGainSite::Mlp(l) => format!("g_mlp_norm_{l}"),
            NormGainSite::Final => "g_final_norm".to_string(),
        }
    }

    /// Canonical norm index `i in 0..=2L`, matching `rowscale_vec_i` and `drms_dot_i`.
    pub const fn norm_index(self, layers: u32) -> usize {
        match self {
            NormGainSite::Attn(l) => 2 * (l as usize),
            NormGainSite::Mlp(l) => 2 * (l as usize) + 1,
            NormGainSite::Final => 2 * (layers as usize),
        }
    }
}

/// Enumerate all `2L + 1` RMSNorm gain sites in canonical forward index order `0..=2L`.
pub fn all_gain_sites(layers: u32) -> Vec<NormGainSite> {
    let mut out = Vec::with_capacity(2 * layers as usize + 1);
    for l in 0..layers {
        out.push(NormGainSite::Attn(l));
        out.push(NormGainSite::Mlp(l));
    }
    out.push(NormGainSite::Final);
    out
}

/// Output of the masked 3-operand `gain_mul` unit (`y = n * gamma` or `grad_n = grad_y * gamma`).
#[derive(Clone, Debug)]
pub struct GainMulMaskedOut {
    /// Reduced masked claim on the activation operand (`n` in forward, `grad_y` in backward)
    /// at `[c_pt (nm) || r_r (ns)]`.
    pub act_claim: EvalClaim<E>,
    /// Masked wire body (`mu_t`, form-(b) rounds, 1 masked activation final `[A_act]`).
    /// `None` in `GainMode::FoldedC3` pass-through.
    pub masked: Option<zkml_reduction::resident::reduce::masked_port::MaskedPort>,
    /// Oracle-5 weight-side closing `LinClaim` binding `gamma(c_pt)` (never revealed in clear!).
    /// `None` in `GainMode::FoldedC3` pass-through.
    pub weight_closing: Option<LinClaim<E>>,
    /// Sum-check point `c_pt` (length `nm`) on the gain vector `gamma`.
    pub gamma_point: Vec<E>,
}

/// Output of the masked backward D-s `grad_gamma` unit (`grad_gamma[c] = sum_r n[r, c] * grad_y[r, c]`).
#[derive(Clone, Debug)]
pub struct GradGammaMaskedOut {
    /// Masked claim on normalized activation `n` (`S x d`) at `[x_c || x_r]`.
    pub n_claim: EvalClaim<E>,
    /// Masked claim on upstream gradient `grad_y` (`S x d`) at `[x_c || x_r]`.
    pub grad_y_claim: EvalClaim<E>,
    /// Masked wire body (`mu_t`, form-(b) rounds, 2 masked finals `[A_n, A_gy]`).
    pub masked: zkml_reduction::resident::reduce::masked_port::MaskedPort,
    /// Canonical D-s closing record with oracle-6 term `-eps * 2^-(nm + ns) * g_*_norm(rho_c)`.
    pub closing: DsClosing,
}

/// Build the device-resident column-broadcast eq vector `eq_bcast[r * d + c] = eq(rho_c, c)`
/// of length `S * d` for `grad_gamma` over `(c, r)` (`[c_vars (nm) || r_vars (ns)]`).
/// `rho_c` is a public Fiat-Shamir challenge; computed on host with zero D2H and uploaded once.
fn build_col_broadcast_eq(p: &mut GpuPipeline, rho_c: &[E], rows: usize) -> DeviceResident<E> {
    let eq_c = super::head_masked::eq_table_ext(rho_c);
    let cols = eq_c.len();
    let mut bcast = Vec::with_capacity(rows * cols);
    for _ in 0..rows {
        bcast.extend_from_slice(&eq_c);
    }
    p.upload_ext(&bcast)
}

/// Shared 3-operand masked core for `out[r, c] = act[r, c] * gamma[c]` (`eq * act_folded * gamma`):
///
/// - Contracts `act` along rows at `r_r` (`S x d -> d`, `nm` rounds) on device.
/// - Runs `sumcheck3_resident_masked_d(&eq_c, &act_folded, &gamma_ext, ..., Sc3Open { a: true, b: false })`.
/// - `gamma` is NEVER opened or downloaded (`b: false`); its evaluation `gamma(c_pt)` enters
///   the oracle-5 weight-side closing `LinClaim` with coefficient `eps * eq(r_c, c_pt) * A_act`.
/// - When `mode == GainMode::FoldedC3`, returns `out_claim` unchanged with `masked = None`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_gain_mul_masked(
    mode: GainMode,
    p: &mut GpuPipeline,
    act_dev: &DeviceResident<B>,
    gamma_dev: Option<&DeviceResident<B>>,
    n_s_vars: usize,
    n_model_vars: usize,
    out_claim: &EvalClaim<E>,
    out_scalar_group: Option<ScalarGroupRef>,
    gamma_slot: Option<SlotRef>,
    effs: Option<crate::gpu_ntt::MaskEffs>,
    m_act: E,
    mask_oracle: u32,
    round_cells: &[u64],
    t: &mut Transcript,
) -> Result<GainMulMaskedOut, String> {
    use crate::gpu_ntt::{
        clear_msc_atoms, clear_msc_input_claim, set_msc_atoms_at, set_msc_input_claim, MscAtom,
        Sc3Open,
    };
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    if mode == GainMode::FoldedC3 {
        return Ok(GainMulMaskedOut {
            act_claim: out_claim.clone(),
            masked: None,
            weight_closing: None,
            gamma_point: Vec::new(),
        });
    }

    check_secret_mask_nontrivial(m_act, "gain_mul.m_act")?;

    let gamma_dev = gamma_dev.ok_or_else(|| format!("{NAME_GAIN_MODE_MISMATCH}: missing gamma buffer"))?;
    let gamma_slot = gamma_slot.ok_or_else(|| format!("{NAME_GAIN_MODE_MISMATCH}: missing oracle-5 gain slot"))?;
    let effs = effs.ok_or_else(|| format!("{NAME_GAIN_MODE_MISMATCH}: missing mask effs"))?;

    if gamma_slot.oracle != ORACLE_MODEL || gamma_slot.log_size as usize != n_model_vars {
        return Err(format!("{NAME_DS_SHAPE}: gain slot must be oracle 5 with log_size {n_model_vars}"));
    }
    let (s, dm) = (1usize << n_s_vars, 1usize << n_model_vars);
    if act_dev.len() != s * dm || gamma_dev.len() != dm || out_claim.point.len() != n_model_vars + n_s_vars {
        return Err(format!("{NAME_DS_SHAPE}: gain_mul shape mismatch"));
    }
    // Base degree 3 (`eq * act * gamma`), 1 raised round at t = nm - 1 for atom `m_act` -> degs [3..3, 4].
    let degs = degs_with_raise(n_model_vars, 3, &[n_model_vars - 1])?;
    if effs.degs() != degs {
        return Err(format!("{NAME_DS_SHAPE}: gain_mul mask degree table mismatch"));
    }

    let (r_c, r_r) = out_claim.point.split_at(n_model_vars);
    let eq_c = p.eq_ext_resident(r_c);
    let act_folded = p.restrict_dev_point(act_dev, r_r, s, dm, true);
    let gamma_ext = p.lift_ext_resident(gamma_dev);

    if out_scalar_group.is_some() {
        set_msc_input_claim(out_claim.value);
    }
    // Z-L7 atom on operand 1 (`act_folded`) at t = nm - 1; operand 2 (`gamma_ext`) stays CLOSED.
    set_msc_atoms_at(
        SITE_GAIN_MUL,
        vec![MscAtom { t: (n_model_vars - 1) as u32, op: 1, m: m_act }],
    );
    let run = p
        .sumcheck3_resident_masked_d(
            &eq_c,
            &act_folded,
            &gamma_ext,
            t,
            effs,
            Sc3Open { a: true, b: false },
            &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t),
        )
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;

    let fa = run
        .a_final
        .ok_or_else(|| "gain_mul: activation final not opened".to_string())?;
    debug_assert!(run.b_final.is_none(), "gain_mul: secret gamma must never be downloaded");
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa]);

    // Weight-side closing on oracle 5:
    //   S(c_pt) + (eps * eq(r_c, c_pt) * A_act) * gamma(c_pt) [+ form-(b) input scalar term] = v
    let eq_val = eq_eval_ext(r_c, &run.point)?;
    let mut extra_terms = vec![LinTerm {
        oracle: gamma_slot.oracle,
        offset: gamma_slot.offset,
        log_size: gamma_slot.log_size,
        point: run.point.clone(),
        coef: run.eps * eq_val * fa,
    }];
    if let Some(grp) = out_scalar_group {
        let w_in = run.eps * inv_two_pow(n_model_vars)?;
        extra_terms.push(scalar_group_term(grp, w_in)?);
    }
    let weight_closing = build_ds_closing_lin_claim(
        mask_oracle,
        round_cells,
        &degs,
        &run.point,
        run.v,
        run.eps,
        E::zero(),
        extra_terms,
    )?;

    let act_point: Vec<E> = run.point.iter().chain(r_r).copied().collect();
    let masked = zkml_reduction::resident::reduce::masked_port::MaskedPort {
        mu_t: run.mu_t,
        rounds: run.rounds.clone(),
        finals: vec![fa],
    };
    Ok(GainMulMaskedOut {
        act_claim: EvalClaim { point: act_point, value: fa },
        masked: Some(masked),
        weight_closing: Some(weight_closing),
        gamma_point: run.point,
    })
}

/// Forward alias for [`prove_gain_mul_masked`]: reduces `y = n * gamma` to a claim on `n`
/// plus an oracle-5 weight-side closing on `gamma`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_gain_fwd_masked(
    mode: GainMode,
    p: &mut GpuPipeline,
    n_dev: &DeviceResident<B>,
    gamma_dev: Option<&DeviceResident<B>>,
    n_s_vars: usize,
    n_model_vars: usize,
    y_claim: &EvalClaim<E>,
    y_scalar_group: Option<ScalarGroupRef>,
    gamma_slot: Option<SlotRef>,
    effs: Option<crate::gpu_ntt::MaskEffs>,
    m_n: E,
    mask_oracle: u32,
    round_cells: &[u64],
    t: &mut Transcript,
) -> Result<GainMulMaskedOut, String> {
    if mode.is_unfolded() {
        check_secret_mask_nontrivial(m_n, "gain_fwd.m_n")?;
    }
    prove_gain_mul_masked(
        mode, p, n_dev, gamma_dev, n_s_vars, n_model_vars, y_claim, y_scalar_group, gamma_slot,
        effs, m_n, mask_oracle, round_cells, t,
    )
}

/// Backward d-gain alias for [`prove_gain_mul_masked`]: reduces `grad_n = grad_y * gamma`
/// to a claim on `grad_y` plus an oracle-5 weight-side closing on `gamma`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_gain_dgrad_masked(
    mode: GainMode,
    p: &mut GpuPipeline,
    grad_y_dev: &DeviceResident<B>,
    gamma_dev: Option<&DeviceResident<B>>,
    n_s_vars: usize,
    n_model_vars: usize,
    grad_n_claim: &EvalClaim<E>,
    grad_n_scalar_group: Option<ScalarGroupRef>,
    gamma_slot: Option<SlotRef>,
    effs: Option<crate::gpu_ntt::MaskEffs>,
    m_grad_y: E,
    mask_oracle: u32,
    round_cells: &[u64],
    t: &mut Transcript,
) -> Result<GainMulMaskedOut, String> {
    if mode.is_unfolded() {
        check_secret_mask_nontrivial(m_grad_y, "gain_dgrad.m_grad_y")?;
    }
    prove_gain_mul_masked(
        mode, p, grad_y_dev, gamma_dev, n_s_vars, n_model_vars, grad_n_claim, grad_n_scalar_group,
        gamma_slot, effs, m_grad_y, mask_oracle, round_cells, t,
    )
}

/// Backward D-s unit for RMSNorm gain gradient over rows:
///
/// `grad_gamma[c] = sum_{r in 0..S} n[r, c] * grad_y[r, c]`
///
/// Discharges `g_*_norm(rho_c)` on oracle 6 WITHOUT revealing `grad_gamma(rho_c)` in clear:
/// runs a 3-operand masked sum-check over `(c, r)` (`k = nm + ns` rounds) with
/// `eq_col_broadcast[r, c] = eq(rho_c, c)`, `set_msc_input_claim(0)`, 2 device atoms
/// (`m_n` on op 1 at `t = k - 1`, `m_grad_y` on op 2 at `t = k - 2`), and closes with
/// `LinTerm { oracle: 6, offset: g_norm_slot, log_size: nm, point: rho_c, coef: -eps * 2^-k }`.
/// Returns `Ok(None)` cleanly when `mode == GainMode::FoldedC3`.
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_grad_gamma_ds_masked(
    mode: GainMode,
    p: &mut GpuPipeline,
    n_dev: &DeviceResident<B>,
    grad_y_dev: &DeviceResident<B>,
    n_s_vars: usize,
    n_model_vars: usize,
    rho_c: &[E],
    g_norm_slot: SlotRef,
    effs: crate::gpu_ntt::MaskEffs,
    m_n: E,
    m_grad_y: E,
    mask_oracle: u32,
    round_cells: &[u64],
    t: &mut Transcript,
) -> Result<Option<GradGammaMaskedOut>, String> {
    use crate::gpu_ntt::{
        clear_msc_atoms, clear_msc_input_claim, set_msc_atoms_at, set_msc_input_claim, MscAtom,
        Sc3Open,
    };
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    if mode == GainMode::FoldedC3 {
        return Ok(None);
    }

    check_secret_mask_nontrivial(m_n, "grad_gamma_ds.m_n")?;
    check_secret_mask_nontrivial(m_grad_y, "grad_gamma_ds.m_grad_y")?;

    let k = n_model_vars + n_s_vars;
    if k < 2 {
        return Err(format!("{NAME_DS_SHAPE}: grad_gamma needs nm + ns >= 2"));
    }
    if g_norm_slot.oracle != ORACLE_BOUNDARY || g_norm_slot.log_size as usize != n_model_vars {
        return Err(format!("{NAME_DS_SHAPE}: g_norm_slot must be oracle 6 with log_size {n_model_vars}"));
    }
    let (s, dm) = (1usize << n_s_vars, 1usize << n_model_vars);
    if n_dev.len() != s * dm || grad_y_dev.len() != s * dm || rho_c.len() != n_model_vars {
        return Err(format!("{NAME_DS_SHAPE}: grad_gamma shape mismatch"));
    }
    // Base degree 3 (`eq_col * n * grad_y`), raised at k - 2 and k - 1 -> degs [3..3, 4, 4].
    let degs = degs_with_raise(k, 3, &[k - 2, k - 1])?;
    if effs.degs() != degs {
        return Err(format!("{NAME_DS_SHAPE}: grad_gamma mask degree table mismatch"));
    }

    let eq_bcast = build_col_broadcast_eq(p, rho_c, s);
    let n_ext = p.lift_ext_resident(n_dev);
    let gy_ext = p.lift_ext_resident(grad_y_dev);

    set_msc_input_claim(E::zero());
    set_msc_atoms_at(
        SITE_GRAD_GAMMA,
        vec![
            MscAtom { t: (k - 1) as u32, op: 1, m: m_n },
            MscAtom { t: (k - 2) as u32, op: 2, m: m_grad_y },
        ],
    );
    let run = p
        .sumcheck3_resident_masked_d(
            &eq_bcast,
            &n_ext,
            &gy_ext,
            t,
            effs,
            Sc3Open { a: true, b: true },
            &mut |t, mu_t| zkml_reduction::skel::msc_prove::port_mu_t_eps(t, mu_t),
        )
        .inspect_err(|_| {
            clear_msc_input_claim();
            clear_msc_atoms();
        })?;

    let (fa, fb) = match (run.a_final, run.b_final) {
        (Some(va), Some(vb)) => (va, vb),
        _ => return Err("grad_gamma_ds: closing values not opened".to_string()),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa, fb]);

    // Low nm coordinates of run.point are column vars x_c; eq_bcast(x_c, x_r) == eq(rho_c, x_c).
    let x_c = &run.point[..n_model_vars];
    let eq_val = eq_eval_ext(rho_c, x_c)?;
    let phi = eq_val * fa * fb;
    let w = run.eps * inv_two_pow(k)?;
    let slot_term = LinTerm {
        oracle: g_norm_slot.oracle,
        offset: g_norm_slot.offset,
        log_size: g_norm_slot.log_size,
        point: rho_c.to_vec(),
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
        vec![slot_term],
    )?;

    let masked = zkml_reduction::resident::reduce::masked_port::MaskedPort {
        mu_t: run.mu_t,
        rounds: run.rounds.clone(),
        finals: vec![fa, fb],
    };
    let closing = DsClosing {
        site: SITE_GRAD_GAMMA,
        k,
        degs,
        eps: run.eps,
        mu_t: run.mu_t,
        point: run.point.clone(),
        finals: vec![fa, fb],
        v: run.v,
        phi,
        sigma: lin_claim.value,
        lin_claim,
    };
    Ok(Some(GradGammaMaskedOut {
        n_claim: EvalClaim { point: run.point.clone(), value: fa },
        grad_y_claim: EvalClaim { point: run.point, value: fb },
        masked,
        closing,
    }))
}

/// Canonical frozen `aux_schedule` name for a Stage B.2 `gain_mul` unit.
pub fn gain_aux_unit_name(is_fwd: bool, site: NormGainSite) -> String {
    let dir = if is_fwd { "fwd" } else { "bwd" };
    match site {
        NormGainSite::Final => format!("{dir}_gain_final"),
        NormGainSite::Mlp(l) => format!("{dir}_gain_mlp_{l}"),
        NormGainSite::Attn(l) => format!("{dir}_gain_attn_{l}"),
    }
}

/// Parse an `aux_schedule` `GainMul` unit name into `(is_fwd, NormGainSite)`.
pub fn parse_gain_aux_name(name: &str) -> Result<(bool, NormGainSite), String> {
    let (is_fwd, rest) = if let Some(r) = name.strip_prefix("fwd_gain_") {
        (true, r)
    } else if let Some(r) = name.strip_prefix("bwd_gain_") {
        (false, r)
    } else {
        return Err(format!("{NAME_GAIN_AUX_ORDER}: invalid gain aux name '{name}'"));
    };
    if rest == "final" {
        return Ok((is_fwd, NormGainSite::Final));
    }
    if let Some(ls) = rest.strip_prefix("mlp_") {
        let l: u32 = ls
            .parse()
            .map_err(|_| format!("{NAME_GAIN_AUX_ORDER}: invalid layer in '{name}'"))?;
        return Ok((is_fwd, NormGainSite::Mlp(l)));
    }
    if let Some(ls) = rest.strip_prefix("attn_") {
        let l: u32 = ls
            .parse()
            .map_err(|_| format!("{NAME_GAIN_AUX_ORDER}: invalid layer in '{name}'"))?;
        return Ok((is_fwd, NormGainSite::Attn(l)));
    }
    Err(format!("{NAME_GAIN_AUX_ORDER}: unrecognized gain aux site in '{name}'"))
}

/// One planned Stage B.2 `AuxBwd` `gain_mul` unit bound to `bwd_space(BwdSpaceKind::Gain)` (`2050`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GainAuxUnitPlan {
    pub spec: zkml_reduction::skel::v4v::bwd_layer::AuxSpec,
    pub is_fwd: bool,
    pub site: NormGainSite,
    pub space: u32,
    pub inst: u32,
    pub degs: Vec<usize>,
}

/// Build the frozen Stage B.2 `gain_mul` aux schedule in `bwd_space(BwdSpaceKind::Gain)` (`2050`).
/// Returns `2 * (2L + 1)` units (`34` at Nano: `17` fwd then `17` bwd) for [`GainMode::Unfolded`],
/// and `0` units for [`GainMode::FoldedC3`]. Audits every `(Sc, space, inst)` draw for uniqueness.
pub fn plan_gain_mul_aux(
    geo: &zkml_reduction::fasr_next::c2p_verify::v4::PeGeo,
    mode: GainMode,
) -> Result<Vec<GainAuxUnitPlan>, String> {
    use zkml_reduction::skel::mask_slot::{bwd_space, BwdSpaceKind, MaskAudit, MaskDomain};
    use zkml_reduction::skel::v4v::bwd_layer::{aux_schedule, AuxFamily};

    let space = bwd_space(BwdSpaceKind::Gain)?;
    let sched = aux_schedule(geo, mode.is_unfolded());
    let mut audit = MaskAudit::default();
    let mut out = Vec::new();
    for spec in sched.into_iter().filter(|u| u.family == AuxFamily::GainMul) {
        let (is_fwd, site) = parse_gain_aux_name(&spec.name)?;
        let inst = u32::try_from(out.len())
            .map_err(|_| format!("{NAME_GAIN_AUX_ORDER}: gain aux inst overflow"))?;
        audit.draw(MaskDomain::Sc, space, inst)?;
        let degs = spec.degs.clone();
        out.push(GainAuxUnitPlan { spec, is_fwd, site, space, inst, degs });
    }
    let want = if mode.is_unfolded() { 2 * mode.num_norm_sites(geo.layers) } else { 0 };
    if out.len() != want {
        return Err(format!("{NAME_GAIN_AUX_ORDER}: planned {} gain units != expected {want}", out.len()));
    }
    Ok(out)
}

/// Input witness and claim for one Stage B.2 `gain_mul` aux unit in [`prove_gain_mul_aux_chain`].
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
pub struct GainAuxChainItem<'a> {
    pub is_fwd: bool,
    pub site: NormGainSite,
    pub act_dev: &'a DeviceResident<B>,
    pub gamma_dev: &'a DeviceResident<B>,
    pub out_claim: EvalClaim<E>,
    pub out_scalar_group: Option<ScalarGroupRef>,
    pub gamma_slot: SlotRef,
    pub m_act: E,
    pub round_cells: &'a [u64],
}

/// Output of [`prove_gain_mul_aux_chain`]: all `gain_mul` wire units (`34` at Nano unfolded,
/// `0` folded), reduced activation claims, oracle-5 closings, and `TakeLedger` final keys.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[derive(Clone, Debug)]
pub struct GainAuxChainOut {
    pub gain_space: u32,
    pub units: Vec<zkml_reduction::tv::m1_bwd_section::WireMaskedUnit>,
    pub outs: Vec<GainMulMaskedOut>,
    pub ledger_keys: Vec<zkml_reduction::skel::v4v::bwd_layer::FinalKey>,
}

/// Prove all Stage B.2 `AuxBwd` `gain_mul` units (`17` fwd + `17` bwd = `34` at Nano unfolded;
/// `0` under `GainMode::FoldedC3`) in frozen `aux_schedule` order using strictly disjoint
/// `bwd_space(BwdSpaceKind::Gain)` (`2050`), `MaskAudit` zero-reuse, `R-04` mask checks, and
/// device-resident `MaskEffs::Dev` (zero host mask copy).
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_gain_mul_aux_chain(
    mode: GainMode,
    geo: &zkml_reduction::fasr_next::c2p_verify::v4::PeGeo,
    p: &mut GpuPipeline,
    seed: &crate::c2p_gpu::GpuSeed,
    items: &[GainAuxChainItem<'_>],
    mask_oracle: u32,
    audit: &mut zkml_reduction::skel::mask_slot::MaskAudit,
    t: &mut Transcript,
) -> Result<GainAuxChainOut, String> {
    use crate::gpu_ntt::MaskEffs;
    use zkml_reduction::skel::mask_slot::{bwd_space, BwdSpaceKind, MaskDomain};
    use zkml_reduction::skel::v4v::bwd_layer::aux_keys;
    use zkml_reduction::tv::m1_bwd_section::WireMaskedUnit;

    let gain_space = bwd_space(BwdSpaceKind::Gain)?;
    let plan = plan_gain_mul_aux(geo, mode)?;
    if items.len() != plan.len() {
        return Err(format!(
            "{NAME_GAIN_AUX_ORDER}: got {} items, expected {}",
            items.len(),
            plan.len()
        ));
    }
    if !mode.is_unfolded() {
        return Ok(GainAuxChainOut {
            gain_space,
            units: Vec::new(),
            outs: Vec::new(),
            ledger_keys: Vec::new(),
        });
    }

    // Fail-closed pre-flight: validate schedule order and R-04 non-trivial masks before GPU work.
    for (idx, (pl, item)) in plan.iter().zip(items.iter()).enumerate() {
        if item.is_fwd != pl.is_fwd || item.site != pl.site {
            return Err(format!(
                "{NAME_GAIN_AUX_ORDER}: item {idx} is '{}' != schedule '{}'",
                gain_aux_unit_name(item.is_fwd, item.site),
                pl.spec.name
            ));
        }
        check_secret_mask_nontrivial(item.m_act, &pl.spec.name)?;
    }

    let n_s_vars = geo.log_seq() as usize;
    let n_model_vars = geo.n_model as usize;
    let mut units = Vec::with_capacity(plan.len());
    let mut outs = Vec::with_capacity(plan.len());
    let specs: Vec<_> = plan.iter().map(|pl| pl.spec.clone()).collect();
    let ledger_keys = aux_keys(&specs);

    for (pl, item) in plan.iter().zip(items.iter()) {
        audit.draw(MaskDomain::Sc, gain_space, pl.inst)?;
        let nw = 3 * pl.degs.iter().map(|d| d + 1).sum::<usize>();
        let buf = seed
            .msc_masks_dev(gain_space, pl.inst, 0, nw)
            .map_err(|e| format!("{}: msc_masks_dev failed: {e:?}", pl.spec.name))?;
        let effs = MaskEffs::Dev { buf, degs: pl.degs.clone() };
        let out = prove_gain_mul_masked(
            mode,
            p,
            item.act_dev,
            Some(item.gamma_dev),
            n_s_vars,
            n_model_vars,
            &item.out_claim,
            item.out_scalar_group,
            Some(item.gamma_slot),
            Some(effs),
            item.m_act,
            mask_oracle,
            item.round_cells,
            t,
        )?;
        let mp = out
            .masked
            .as_ref()
            .ok_or_else(|| format!("{}: unfolded gain_mul produced no masked port", pl.spec.name))?;
        units.push(WireMaskedUnit {
            mu_t: mp.mu_t,
            round_polys: mp.rounds.clone(),
            finals: mp.finals.clone(),
        });
        outs.push(out);
    }

    Ok(GainAuxChainOut { gain_space, units, outs, ledger_keys })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nano_gain_sites_and_counts_match_spec() {
        // Llama Nano 8M: L = 8, d = 256 -> 2L + 1 = 17 norms, 17 * 256 = 4,352 gain params.
        let sites = all_gain_sites(8);
        assert_eq!(sites.len(), 17);
        assert_eq!(GainMode::Unfolded.num_norm_sites(8), 17);
        assert_eq!(GainMode::Unfolded.param_count(8, 256), 4_352);
        assert_eq!(GainMode::FoldedC3.num_norm_sites(8), 0);
        assert_eq!(GainMode::FoldedC3.param_count(8, 256), 0);
        // 8,655,104 (unfolded) - 8,650,752 (C3 folded) = 4,352 (spec section 1.1).
        assert_eq!(8_655_104 - 8_650_752, GainMode::Unfolded.param_count(8, 256));

        assert_eq!(sites[0].model_slot_name(), "attn_norm_0");
        assert_eq!(sites[0].grad_slot_name(), "g_attn_norm_0");
        assert_eq!(sites[0].norm_index(8), 0);
        assert_eq!(sites[1].model_slot_name(), "mlp_norm_0");
        assert_eq!(sites[1].grad_slot_name(), "g_mlp_norm_0");
        assert_eq!(sites[1].norm_index(8), 1);
        assert_eq!(sites[16].model_slot_name(), "final_norm");
        assert_eq!(sites[16].grad_slot_name(), "g_final_norm");
        assert_eq!(sites[16].norm_index(8), 16);
    }

    #[test]
    fn degree_tables_stay_within_mask_block_limit() {
        // Forward gain_mul (nm = 8): [3, 3, ..., 3, 4], max degree 4 <= 7.
        let fwd_degs = degs_with_raise(8, 3, &[7]).unwrap();
        assert_eq!(fwd_degs, vec![3, 3, 3, 3, 3, 3, 3, 4]);
        // Backward grad_gamma (nm + ns = 16): [3, ..., 3, 4, 4], max degree 4 <= 7.
        let bwd_degs = degs_with_raise(16, 3, &[14, 15]).unwrap();
        assert_eq!(bwd_degs.len(), 16);
        assert_eq!(bwd_degs[14], 4);
        assert_eq!(bwd_degs[15], 4);
        assert!(bwd_degs.iter().all(|&d| (3..=7).contains(&d)));
    }

    #[test]
    fn r04_gain_trivial_masks_refused_by_name() {
        use crate::goldilocks::lift;
        use ark_ff::One;

        for label in ["gain_fwd.m_n", "gain_dgrad.m_grad_y", "grad_gamma_ds.m_n", "grad_gamma_ds.m_grad_y"] {
            let e0 = check_secret_mask_nontrivial(E::zero(), label).unwrap_err();
            assert!(e0.starts_with(NAME_TRIVIAL_MASK) && e0.contains(label), "{e0}");
            let e1 = check_secret_mask_nontrivial(E::one(), label).unwrap_err();
            assert!(e1.starts_with(NAME_TRIVIAL_MASK) && e1.contains(label), "{e1}");
        }
        assert!(check_secret_mask_nontrivial(lift(B::from(777_773u64)), "gain_dgrad.m_grad_y").is_ok());
    }

    #[test]
    fn stage_b2_gain_mul_aux_plan_matches_34_unit_schedule_and_space_2050() {
        use zkml_reduction::fasr_next::c2p_verify::v4::PeGeo;
        use zkml_reduction::skel::mask_slot::{
            bwd_space, BwdSpaceKind, MaskAudit, MaskDomain, BWD_BRIDGE_SPACE, BWD_GAIN_SPACE,
            BWD_HEAD_SPACE, NAME_MASK_REUSE,
        };
        use zkml_reduction::skel::v4v::bwd_layer::{aux_keys, aux_schedule, AuxFamily, TakeLedger};

        let geo = PeGeo::of_shape((1, 256, 8)).unwrap();
        let plan = plan_gain_mul_aux(&geo, GainMode::Unfolded).unwrap();
        assert_eq!(plan.len(), 34, "Llama Nano 8M has 17 fwd + 17 bwd = 34 gain_mul aux units");
        assert_eq!(plan.iter().filter(|u| u.is_fwd).count(), 17);
        assert_eq!(plan.iter().filter(|u| !u.is_fwd).count(), 17);

        let gain_sp = bwd_space(BwdSpaceKind::Gain).unwrap();
        assert_eq!(gain_sp, BWD_GAIN_SPACE);
        assert_eq!(gain_sp, 2050);
        assert_ne!(gain_sp, bwd_space(BwdSpaceKind::Head).unwrap());
        assert_ne!(gain_sp, bwd_space(BwdSpaceKind::Bridge).unwrap());
        assert_eq!(bwd_space(BwdSpaceKind::Head).unwrap(), BWD_HEAD_SPACE);
        assert_eq!(bwd_space(BwdSpaceKind::Bridge).unwrap(), BWD_BRIDGE_SPACE);

        // Exact 1-to-1 parity with frozen aux_schedule GainMul slice.
        let ref_gain: Vec<_> = aux_schedule(&geo, true)
            .into_iter()
            .filter(|u| u.family == AuxFamily::GainMul)
            .collect();
        assert_eq!(ref_gain.len(), 34);
        let mut audit = MaskAudit::default();
        for (idx, (pl, want)) in plan.iter().zip(ref_gain.iter()).enumerate() {
            assert_eq!(pl.spec, *want);
            assert_eq!(pl.space, 2050);
            assert_eq!(pl.inst, idx as u32);
            assert_eq!(pl.degs, vec![3, 3, 3, 3, 3, 3, 3, 4]);
            assert_eq!(gain_aux_unit_name(pl.is_fwd, pl.site), want.name);
            audit.draw(MaskDomain::Sc, pl.space, pl.inst).unwrap();
        }
        // Negative control: reusing any (Sc, 2050, inst) draw fails closed.
        assert!(audit
            .draw(MaskDomain::Sc, gain_sp, 0)
            .unwrap_err()
            .contains(NAME_MASK_REUSE));

        // TakeLedger accepts all 34 finals in emission order with zero leftovers.
        let specs: Vec<_> = plan.iter().map(|u| u.spec.clone()).collect();
        let keys = aux_keys(&specs);
        assert_eq!(keys.len(), 34);
        let mut ledger: TakeLedger<usize> = TakeLedger::new("gain_aux", keys.clone()).unwrap();
        for (i, k) in keys.iter().enumerate() {
            ledger.owe(k, i).unwrap();
            assert_eq!(ledger.take(k).unwrap(), i);
        }
        ledger.finish().unwrap();

        // FoldedC3 fallback yields 0 gain_mul units; bad gain names fail closed.
        assert!(plan_gain_mul_aux(&geo, GainMode::FoldedC3).unwrap().is_empty());
        assert!(parse_gain_aux_name("bad_gain_mlp_0")
            .unwrap_err()
            .starts_with(NAME_GAIN_AUX_ORDER));
        assert!(parse_gain_aux_name("fwd_gain_unknown_0")
            .unwrap_err()
            .starts_with(NAME_GAIN_AUX_ORDER));
    }
}
