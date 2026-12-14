//! Masked embedding gradient scatter (`emb_scatter`, MSC form D-s) and tied
//! embedding gradient split (1 home-scalar split, zero leg reveal).
//!
//! Author: Deepak Buddha
//!
//! Architecture (`TV_M1_SPRINT_SPEC.md` sections 2.3(e), 2.3(g), 2.5, 3.4):
//! - `g_embedding` (`V x d = 2^20` at Llama Nano 8M) lives in oracle 6 (hidden in mode 7).
//! - Untied mode: `emb_scatter` runs an MSC form D-s unit on `O^T * grad_x0` directly
//!   against `g_embedding(rho)` without sending `g_embedding(rho)` in clear:
//!     `S(r) + (-eps * 2^-k) * g_embedding(rho) = v' - eps * phi(r, [A_O, A_gx0])`.
//! - Tied mode: `g_embedding(rho) = grad_emb_scatter(rho) + dU(transpose_point(rho, nm))`.
//!   A single secret home scalar `m_split` masks the scatter leg as
//!   `a_scat = grad_emb_scatter(rho) + kappa_split * m_split`.
//!   1. `emb_scatter` runs with `input_claim = a_scat` -> closing term
//!      `(+eps_1 * 2^-k * kappa_split) * m_split`.
//!   2. `dU` (`head_masked.rs`) runs with `input_claim = -a_scat` -> closing terms
//!      `(-eps_2 * 2^-k) * g_embedding(rho) + (-eps_2 * 2^-k * kappa_split) * m_split`.
//!   Adding the two identities cancels both `a_scat` and `m_split`, proving
//!   `grad_emb_scatter(rho) + dU(rho_t) == g_embedding(rho)` with zero leg reveal
//!   and `CopyTie` split-pad multiplicity 2.

use crate::goldilocks::{lift, Ext as E, Goldilocks as B};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::matmul::EvalClaim;
use crate::resident::model::train_sound::transpose_point;
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use zkml_reduction::fasr_next::field::ChallengeField;
use zkml_reduction::fasr_next::msc::{LinClaim, LinTerm, ORACLE_BOUNDARY};

pub use super::mlp_masked::draw_unit_rho;

/// Canonical oracle-6 slot name for the tied embedding gradient (`2^20` at Nano).
pub const SLOT_G_EMBEDDING: &str = "g_embedding";
/// Port site label for the masked embedding scatter D-s unit.
pub const SITE_EMB_SCATTER: &str = "emb_scatter_ds";
/// Refusal name when a tied split leg sum does not match `g_embedding(rho)`.
pub const NAME_TIED_SPLIT_MISMATCH: &str = "tied embedding split does not sum to g_embedding";
/// Refusal name when a D-s unit is given an invalid shape or round count.
pub const NAME_DS_SHAPE: &str = "masked D-s unit shape or round count mismatch";
/// Refusal name for R-04: public or trivial atom scalar (`0` or `1`) in a masked unit.
pub const NAME_TRIVIAL_MASK: &str = "masked unit refused: trivial public atom scalar (0 or 1)";
/// Refusal name for P2-8: invalid public `token_ids` or `tgt` slot in `prove_emb_scatter_from_tgt`.
pub const NAME_PUBLIC_TOKEN_IDS: &str = "embed_masked: invalid public token_ids or tgt slot";

/// Fail-closed R-04 guard: refuse trivial public masks `E::zero()` or `E::one()`
/// in any private-mode masked unit so masked finals cannot collapse to clear values.
pub fn check_secret_mask_nontrivial(m: E, label: &str) -> Result<(), String> {
    if m.is_zero() || m == E::one() {
        return Err(format!("{NAME_TRIVIAL_MASK}: {label}"));
    }
    Ok(())
}

/// Oracle slot placement (`oracle`, `offset`, `log_size`) for a D-s or weight-DS closing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SlotRef {
    pub oracle: u32,
    pub offset: u64,
    pub log_size: u32,
}

impl SlotRef {
    /// Construct an oracle-6 (boundary/gradient) slot reference.
    pub const fn oracle6(offset: u64, log_size: u32) -> Self {
        Self { oracle: ORACLE_BOUNDARY, offset, log_size }
    }
}

/// Home-scalar group placement in oracle 6 (O_end MSC scalar slot) or oracle 1
/// (layer mask slot), holding 4 aligned cells for 1 extension scalar `m`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ScalarGroupRef {
    pub oracle: u32,
    /// Aligned 4-cell offset (`log_size = 2`).
    pub cell: u64,
    /// Public multiplier `kappa` on `m` (`r_t * (1 - r_t)` or `1` for a split pad).
    pub kappa: E,
}

/// One-home-scalar masked split descriptor for `total = leg_a + leg_b` (zero leg reveal).
///
/// Only `masked_leg_a = leg_a + kappa * m` is absorbed into the transcript; `m` stays
/// secret on the committed scalar group (`CopyTie` count 2: consumed by leg A with
/// `+eps_a * 2^-k_a * kappa` and by leg B with `-eps_b * 2^-k_b * kappa`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HomeScalarSplit {
    /// Committed scalar group holding `m` (split pad, CopyTie count 2).
    pub group: ScalarGroupRef,
    /// Masked scalar `a_leg = leg_a + group.kappa * m` sent on transcript.
    pub masked_leg_a: E,
}

/// MSC form D-s closing record emitted by a masked gradient or tied-split unit.
#[derive(Clone, Debug)]
pub struct DsClosing {
    pub site: &'static str,
    pub k: usize,
    pub degs: Vec<usize>,
    pub eps: E,
    pub mu_t: E,
    pub point: Vec<E>,
    pub finals: Vec<E>,
    /// Final evaluation `v' = h_k(r_k)` from the masked sum-check.
    pub v: E,
    /// Public final relation `phi(point, finals)`.
    pub phi: E,
    /// Residual `sigma = v' - eps * phi`.
    pub sigma: E,
    /// Canonical `O_end` linear claim combining the round mask blocks and D-s/split terms.
    pub lin_claim: LinClaim<E>,
}

/// Exact `eq(a, b) = prod_i (a_i * b_i + (1 - a_i) * (1 - b_i))`.
pub fn eq_eval_ext(a: &[E], b: &[E]) -> Result<E, String> {
    if a.len() != b.len() {
        return Err(format!("{NAME_DS_SHAPE}: eq arity {} != {}", a.len(), b.len()));
    }
    let one = E::one();
    Ok(a.iter()
        .zip(b)
        .fold(one, |acc, (&x, &y)| acc * (x * y + (one - x) * (one - y))))
}

/// `2^-k` in `E` (exact base-field inverse lifted to `E`).
pub fn inv_two_pow(k: usize) -> Result<E, String> {
    if k >= 64 {
        return Err(format!("{NAME_DS_SHAPE}: 2^-{k} out of range"));
    }
    let pow2_b = B::from(1u64 << k);
    let inv_b = pow2_b.inverse().ok_or_else(|| "2^k not invertible".to_string())?;
    Ok(lift(inv_b))
}

/// Degree table of a `k`-round masked unit with base degree `base_deg` and
/// 1 raised degree (+1) at each distinct round in `raised`.
pub fn degs_with_raise(k: usize, base_deg: usize, raised: &[usize]) -> Result<Vec<usize>, String> {
    if k == 0 {
        return Err(format!("{NAME_DS_SHAPE}: k = 0"));
    }
    let mut degs = vec![base_deg; k];
    for &t in raised {
        if t >= k {
            return Err(format!("{NAME_DS_SHAPE}: raised round {t} >= k {k}"));
        }
        degs[t] += 1;
    }
    Ok(degs)
}

/// Evaluate `kappa(r) = r * (1 - r)` for a raised-round atom coordinate.
#[inline]
pub fn kappa_at(r: E) -> E {
    r * (E::one() - r)
}

/// Build the 4-cell scalar-group [`LinTerm`] for a home scalar `m` with public weight `weight`:
/// `weight * kappa * (1 + X)(1 + X^2)` at `(X/(1+X), X^2/(1+X^2))`.
/// Requires GF(p^3) (`E::DEGREE == 3`) for masked profiles.
pub fn scalar_group_term(group: ScalarGroupRef, weight: E) -> Result<LinTerm<E>, String> {
    if <E as ChallengeField>::DEGREE != 3 {
        return Err("embed_masked: scalar_group_term requires GF(p^3) (field_k3)".to_string());
    }
    let one = E::one();
    let x = <E as ChallengeField>::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or_else(|| "1 + X not invertible".to_string())?;
    let z2 = x2 * (one + x2).inverse().ok_or_else(|| "1 + X^2 not invertible".to_string())?;
    let tail = (one + x) * (one + x2);
    Ok(LinTerm {
        oracle: group.oracle,
        offset: group.cell,
        log_size: 2,
        point: vec![z1, z2],
        coef: weight * group.kappa * tail,
    })
}

/// Build the canonical [`LinClaim`] for an MSC form D-s unit on oracle 6 (or layer oracle):
///
/// `sum_j <block_j, pw(r_j)> + extra_terms = v' - eps * phi`
///
/// where each round `j` occupies block `round_cells[j]` on `mask_oracle` (oracle 6 for
/// `O_end` units) with degree `degs[j]`. Guarantees `terms.len() >= 2` so neither
/// `LinFewTerms` nor `LinInClear` fires.
pub fn build_ds_closing_lin_claim(
    mask_oracle: u32,
    round_cells: &[u64],
    degs: &[usize],
    point: &[E],
    v: E,
    eps: E,
    phi: E,
    extra_terms: Vec<LinTerm<E>>,
) -> Result<LinClaim<E>, String> {
    if round_cells.len() != point.len() || degs.len() != point.len() || point.is_empty() {
        return Err(format!(
            "{NAME_DS_SHAPE}: round_cells {} degs {} point {}",
            round_cells.len(),
            degs.len(),
            point.len()
        ));
    }
    let mut terms = Vec::with_capacity(point.len() + extra_terms.len());
    for (j, (&g, (&at, &d))) in point.iter().zip(round_cells.iter().zip(degs)).enumerate() {
        let mut blk = zkml_reduction::resident::reduce::masked_port::round_block(g, d, at)
            .map_err(|e| format!("D-s round {j} block: {e}"))?;
        for t in blk.iter_mut() {
            t.oracle = mask_oracle;
        }
        terms.extend(blk);
    }
    terms.extend(extra_terms);
    if terms.len() < 2 {
        return Err("D-s closing must carry >= 2 terms (LinFewTerms guard)".to_string());
    }
    let sigma = v - eps * phi;
    Ok(LinClaim { terms, value: sigma }.canonical())
}

/// Compute the transposed point on `dU` (`d x V`) corresponding to `rho` on `g_embedding` (`V x d`):
/// `rho = [r_d (nm) || r_v (nv)]` -> `rho_t = [r_v (nv) || r_d (nm)]`.
pub fn tied_head_point(rho: &[E], n_model_vars: usize, n_vocab_vars: usize) -> Result<Vec<E>, String> {
    if rho.len() != n_model_vars + n_vocab_vars {
        return Err(format!(
            "{NAME_DS_SHAPE}: rho len {} != nm({n_model_vars}) + nv({n_vocab_vars})",
            rho.len()
        ));
    }
    Ok(transpose_point(rho, n_model_vars))
}

/// Mask the scatter leg `v_scat` with 1 secret home scalar `m_split` and absorb the
/// masked scalar `a_scat = v_scat + kappa_split * m_split` onto the transcript (zero leg reveal).
///
/// The caller scrubs `m_split` after this call; `v_scat` is never absorbed or returned in clear.
pub fn begin_tied_embedding_split(
    v_scat_secret: E,
    m_split_secret: E,
    group: ScalarGroupRef,
    t: &mut Transcript,
) -> HomeScalarSplit {
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    let masked_leg_a = v_scat_secret + group.kappa * m_split_secret;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[masked_leg_a]);
    HomeScalarSplit { group, masked_leg_a }
}

/// Fail-closed variant of [`begin_tied_embedding_split`] enforcing R-04 (`m_split_secret`
/// must not be the public constants `0` or `1`).
pub fn try_begin_tied_embedding_split(
    v_scat_secret: E,
    m_split_secret: E,
    group: ScalarGroupRef,
    t: &mut Transcript,
) -> Result<HomeScalarSplit, String> {
    check_secret_mask_nontrivial(m_split_secret, "tied_embedding_split.m_split")?;
    Ok(begin_tied_embedding_split(v_scat_secret, m_split_secret, group, t))
}

/// Build the two closing `extra_terms` for the tied embedding split:
/// - `scatter_terms`: `[ (+eps_scat * 2^-k_scat * kappa_split) * m_split ]`
/// - `head_terms`: `[ (-eps_head * 2^-k_head) * g_embedding(rho), (-eps_head * 2^-k_head * kappa_split) * m_split ]`
///
/// Verifier algebraic check: adding the two input-offset equations cancels both `a_scat`
/// and `m_split`, leaving `v_scat + v_head == g_embedding(rho)`.
pub fn tied_split_extra_terms(
    split: &HomeScalarSplit,
    g_embedding_slot: SlotRef,
    rho: &[E],
    k_scat: usize,
    eps_scat: E,
    k_head: usize,
    eps_head: E,
) -> Result<(Vec<LinTerm<E>>, Vec<LinTerm<E>>), String> {
    if rho.len() != g_embedding_slot.log_size as usize {
        return Err(format!(
            "{NAME_DS_SHAPE}: rho len {} != slot log_size {}",
            rho.len(),
            g_embedding_slot.log_size
        ));
    }
    let w_scat = eps_scat * inv_two_pow(k_scat)?;
    let w_head = eps_head * inv_two_pow(k_head)?;
    let scat_term = scalar_group_term(split.group, w_scat)?;
    let head_slot_term = LinTerm {
        oracle: g_embedding_slot.oracle,
        offset: g_embedding_slot.offset,
        log_size: g_embedding_slot.log_size,
        point: rho.to_vec(),
        coef: -w_head,
    };
    let head_split_term = scalar_group_term(split.group, -w_head)?;
    Ok((vec![scat_term], vec![head_slot_term, head_split_term]))
}

/// Output of the masked `emb_scatter` D-s reduction (`O^T * grad_x0`).
#[derive(Clone, Debug)]
pub struct EmbScatterMaskedOut {
    /// Masked claim on the gather one-hot `O` (`S x V`) at `[r_v || r_s]`.
    pub onehot_claim: EvalClaim<E>,
    /// Masked claim on `grad_x0` (`S x d`) at `[r_d || r_s]`, driving layer 0 backward.
    pub grad_x0_claim: EvalClaim<E>,
    /// Masked wire body (`mu_t`, form-(b) rounds, 2 masked finals `[A_O, A_gx0]`).
    pub masked: zkml_reduction::resident::reduce::masked_port::MaskedPort,
    /// Canonical D-s / tied-split closing claim for `O_end`.
    pub closing: DsClosing,
}

/// Target mode for `prove_emb_scatter_ds`: either tied to `dU` via a 1-home-scalar split
/// (`g_embedding(rho) = scatter + dU(rho_t)`), or untied (direct D-s on `g_embedding`).
#[derive(Clone, Debug)]
pub enum ScatterTarget<'a> {
    /// Tied embedding: discharges `a_scat = v_scat + kappa_split * m_split` against the
    /// split pad `split.group`. `head_masked::prove_head_du_ds` discharges `-a_scat`
    /// against `g_embedding(rho)` and `-m_split`.
    TiedSplit(&'a HomeScalarSplit),
    /// Untied embedding: discharges `g_embedding(rho)` directly via MSC form D-s
    /// (`input_claim = 0`, closing adds `-eps * 2^-k * g_embedding(rho)` on oracle 6).
    UntiedDirect { g_embedding_slot: SlotRef },
}

/// Prove masked `emb_scatter` (`grad_emb_scatter = O^T * grad_x0`) on device-resident
/// `onehot` (`S x V`) and `grad_x0` (`S x d`) at post-BR14 point `rho = [r_d (nm) || r_v (nv)]`.
///
/// Zero reveals: neither `token_ids`, nor `grad_emb_scatter(rho)`, nor the raw operand
/// finals leave the masked channel. Uses `sumcheck_resident_masked_open_d` with 2 device
/// atoms (`m_onehot` on op 0 at `t = ns - 1`, `m_grad_x0` on op 1 at `t = ns - 2`) and
/// `set_msc_input_claim` (`a_scat` in tied mode, `0` in untied D-s mode).
#[cfg(all(feature = "cuda_kernels", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_emb_scatter_ds(
    p: &mut GpuPipeline,
    onehot_dev: &DeviceResident<B>,
    grad_x0_dev: &DeviceResident<B>,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    rho: &[E],
    target: ScatterTarget<'_>,
    effs: impl Into<crate::gpu_ntt::MaskEffs>,
    m_onehot: E,
    m_grad_x0: E,
    mask_oracle: u32,
    round_cells: &[u64],
    t: &mut Transcript,
) -> Result<EmbScatterMaskedOut, String> {
    use crate::gpu_ntt::{
        clear_msc_atoms, clear_msc_input_claim, set_msc_atoms_at, set_msc_input_claim, MaskEffs,
        MscAtom,
    };
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;

    check_secret_mask_nontrivial(m_onehot, "emb_scatter_ds.m_onehot")?;
    check_secret_mask_nontrivial(m_grad_x0, "emb_scatter_ds.m_grad_x0")?;
    if n_s_vars < 2 {
        return Err(format!("{NAME_DS_SHAPE}: emb_scatter needs n_s_vars >= 2 (got {n_s_vars})"));
    }
    let (s, dm, v) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_vocab_vars);
    if onehot_dev.len() != s * v || grad_x0_dev.len() != s * dm {
        return Err(format!("{NAME_DS_SHAPE}: operand length mismatch"));
    }
    if rho.len() != n_model_vars + n_vocab_vars {
        return Err(format!("{NAME_DS_SHAPE}: rho len {} != nm + nv", rho.len()));
    }
    let degs = degs_with_raise(n_s_vars, 2, &[n_s_vars - 2, n_s_vars - 1])?;
    let effs: MaskEffs = effs.into();
    if effs.degs() != degs {
        return Err(format!("{NAME_DS_SHAPE}: emb_scatter mask degree table mismatch"));
    }

    // rho = [r_d (nm) || r_v (nv)] -> f[i] = O(r_v, i), g[i] = grad_x0(r_d, i).
    let (r_d, r_v) = rho.split_at(n_model_vars);
    let f = p.restrict_dev_point(onehot_dev, r_v, s, v, false);
    let g = p.restrict_dev_point(grad_x0_dev, r_d, s, dm, false);

    let input_claim = match &target {
        ScatterTarget::TiedSplit(sp) => sp.masked_leg_a,
        ScatterTarget::UntiedDirect { .. } => E::zero(),
    };
    set_msc_input_claim(input_claim);
    set_msc_atoms_at(
        SITE_EMB_SCATTER,
        vec![
            MscAtom { t: (n_s_vars - 1) as u32, op: 0, m: m_onehot },
            MscAtom { t: (n_s_vars - 2) as u32, op: 1, m: m_grad_x0 },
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

    let (fa, fb) = match (run.f_final, run.b_final) {
        (vf, Some(vg)) => (vf, vg),
        _ => return Err("emb_scatter_ds: closing values not opened".to_string()),
    };
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa, fb]);

    let phi = fa * fb;
    let w = run.eps * inv_two_pow(n_s_vars)?;
    let extra_terms = match target {
        ScatterTarget::TiedSplit(sp) => vec![scalar_group_term(sp.group, w)?],
        ScatterTarget::UntiedDirect { g_embedding_slot } => {
            if g_embedding_slot.log_size as usize != rho.len() {
                return Err(format!("{NAME_DS_SHAPE}: g_embedding_slot log_size mismatch"));
            }
            vec![LinTerm {
                oracle: g_embedding_slot.oracle,
                offset: g_embedding_slot.offset,
                log_size: g_embedding_slot.log_size,
                point: rho.to_vec(),
                coef: -w,
            }]
        }
    };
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

    let onehot_point: Vec<E> = r_v.iter().chain(&run.point).copied().collect();
    let grad_x0_point: Vec<E> = r_d.iter().chain(&run.point).copied().collect();
    let masked = zkml_reduction::resident::reduce::masked_port::MaskedPort {
        mu_t: run.mu_t,
        rounds: run.rounds.clone(),
        finals: vec![fa, fb],
    };
    let closing = DsClosing {
        site: SITE_EMB_SCATTER,
        k: n_s_vars,
        degs,
        eps: run.eps,
        mu_t: run.mu_t,
        point: run.point,
        finals: vec![fa, fb],
        v: run.v,
        phi,
        sigma: lin_claim.value,
        lin_claim,
    };
    Ok(EmbScatterMaskedOut {
        onehot_claim: EvalClaim { point: onehot_point, value: fa },
        grad_x0_claim: EvalClaim { point: grad_x0_point, value: fb },
        masked,
        closing,
    })
}

/// Pure algebraic verification of the tied embedding split closing consistency:
/// checks that the scatter offset `(a_scat - v_scat) = +kappa * m` and the head offset
/// `(-a_scat - v_head) = -g_embedding(rho) - kappa * m` imply `v_scat + v_head == g_embedding(rho)`.
/// Refuses any tampered split with [`NAME_TIED_SPLIT_MISMATCH`].
pub fn verify_tied_split_algebra(
    a_scat: E,
    v_scat: E,
    v_head: E,
    g_emb_at_rho: E,
    kappa_split: E,
    m_split: E,
) -> Result<(), &'static str> {
    let scat_ok = a_scat - v_scat == kappa_split * m_split;
    let head_ok = -a_scat - v_head == -g_emb_at_rho - kappa_split * m_split;
    if scat_ok && head_ok && (v_scat + v_head == g_emb_at_rho) {
        Ok(())
    } else {
        Err(NAME_TIED_SPLIT_MISMATCH)
    }
}

/// Evaluate `eq(point, bits(idx))` in `O(point.len())` (LSB-first bit order).
pub fn eq_point_at_index(point: &[E], idx: usize) -> E {
    let mut acc = E::one();
    for (b, &r) in point.iter().enumerate() {
        let bit = (idx >> b) & 1;
        acc *= if bit == 1 { r } else { E::one() - r };
    }
    acc
}

/// Fold public `token_ids` one-hot table over vocab point `r_v` in `O(S * log V)`.
/// Returns `f[s] = O(r_v, s) = eq(r_v, token_ids[s])` with `O(S)` memory (zero `S x V` table).
pub fn fold_public_onehot_over_vocab(token_ids: &[usize], r_v: &[E]) -> Result<Vec<E>, String> {
    if token_ids.is_empty() || !token_ids.len().is_power_of_two() {
        return Err(format!("{NAME_PUBLIC_TOKEN_IDS}: token_ids len {} not power of two", token_ids.len()));
    }
    if r_v.is_empty() || r_v.len() >= usize::BITS as usize {
        return Err(format!("{NAME_PUBLIC_TOKEN_IDS}: invalid n_vocab_vars {}", r_v.len()));
    }
    let v = 1usize << r_v.len();
    let mut out = Vec::with_capacity(token_ids.len());
    for (s, &tid) in token_ids.iter().enumerate() {
        if tid >= v {
            return Err(format!("{NAME_PUBLIC_TOKEN_IDS}: token_ids[{s}] = {tid} >= V = {v}"));
        }
        out.push(eq_point_at_index(r_v, tid));
    }
    Ok(out)
}

/// Evaluate the public gather one-hot MLE `O~(r_v, r_s)` in `O(S * log V)` time and `O(S)` memory.
/// Reuses public `token_ids` directly so Stage B.2 needs no duplicate `onehot` oracle-6 slot.
pub fn eval_public_onehot_mle(token_ids: &[usize], r_v: &[E], r_s: &[E]) -> Result<E, String> {
    let s = 1usize
        .checked_shl(r_s.len() as u32)
        .ok_or_else(|| format!("{NAME_PUBLIC_TOKEN_IDS}: r_s arity overflow"))?;
    if token_ids.len() != s {
        return Err(format!("{NAME_PUBLIC_TOKEN_IDS}: token_ids len {} != 2^{}", token_ids.len(), r_s.len()));
    }
    let folded = fold_public_onehot_over_vocab(token_ids, r_v)?;
    let mut acc = E::zero();
    for (row, &fv) in folded.iter().enumerate() {
        acc += eq_point_at_index(r_s, row) * fv;
    }
    Ok(acc)
}

/// Evaluate the shifted, masked next-token target MLE `tgt~(r_v, r_s)` in `O(S * log V)` from
/// public `token_ids` and `mask_rows` (enforcing `mask_rows[S - 1] == false`).
pub fn eval_public_tgt_mle(
    token_ids: &[usize],
    mask_rows: &[bool],
    r_v: &[E],
    r_s: &[E],
) -> Result<E, String> {
    let s = 1usize
        .checked_shl(r_s.len() as u32)
        .ok_or_else(|| format!("{NAME_PUBLIC_TOKEN_IDS}: r_s arity overflow"))?;
    if token_ids.len() != s || mask_rows.len() != s {
        return Err(format!("{NAME_PUBLIC_TOKEN_IDS}: token_ids/mask_rows len mismatch for S={s}"));
    }
    if s < 2 || mask_rows[s - 1] {
        return Err(format!("{NAME_PUBLIC_TOKEN_IDS}: final row S-1 must be masked off"));
    }
    let folded = fold_public_onehot_over_vocab(token_ids, r_v)?;
    let mut acc = E::zero();
    for row in 0..(s - 1) {
        if mask_rows[row] {
            acc += eq_point_at_index(r_s, row) * folded[row + 1];
        }
    }
    Ok(acc)
}

/// Verify that `tgt_slot` is the canonical oracle-6 `O6Slot::Tgt` slot (`S x V`), with no
/// duplicate `onehot` slot committed on oracle 6.
pub fn check_tgt_slot_no_duplicate_onehot(
    tgt_slot: SlotRef,
    n_s_vars: usize,
    n_vocab_vars: usize,
) -> Result<(), String> {
    if tgt_slot.oracle != ORACLE_BOUNDARY || tgt_slot.log_size as usize != n_s_vars + n_vocab_vars {
        return Err(format!(
            "{NAME_PUBLIC_TOKEN_IDS}: tgt_slot oracle/log_size mismatch (got oracle={}, log_size={})",
            tgt_slot.oracle, tgt_slot.log_size
        ));
    }
    Ok(())
}

/// Compute the `emb_scatter_onehot_close` direct closing (`A_O - O_pub = kappa * m_onehot`)
/// from public `token_ids` without allocating or committing a duplicate `onehot` slot.
pub fn emb_scatter_onehot_direct_close(
    a_onehot: E,
    token_ids: &[usize],
    r_v: &[E],
    r_s: &[E],
    onehot_scalar_group: ScalarGroupRef,
) -> Result<(E, E, LinTerm<E>), String> {
    let o_pub = eval_public_onehot_mle(token_ids, r_v, r_s)?;
    let close_val = a_onehot - o_pub;
    let close_term = scalar_group_term(onehot_scalar_group, E::one())?;
    Ok((o_pub, close_val, close_term))
}

/// Output of Stage B.2 [`prove_emb_scatter_from_tgt`]: reuses Oracle-6 `tgt` and public
/// `token_ids` `O(S)` MLE evaluation with zero duplicate `onehot` slot or `S x V` allocation.
#[cfg(feature = "field_k3")]
#[derive(Clone, Debug)]
pub struct EmbScatterFromTgtOut {
    /// Masked claim on `grad_x0` (`S x d`) at `[r_d || r_s]`, driving layer 0 backward.
    pub grad_x0_claim: EvalClaim<E>,
    /// Evaluation point `[r_v || r_s]` for the public one-hot final `A_O`.
    pub onehot_point: Vec<E>,
    /// Masked final `A_O = O_pub(r_v, r_s) + kappa * m_onehot` from the sum-check.
    pub onehot_masked_final: E,
    /// Public `O(S)` evaluation `O_pub(r_v, r_s)` derived directly from `token_ids`.
    pub onehot_public_eval: E,
    /// Direct closing residual `A_O - O_pub = kappa * m_onehot` (`emb_scatter_onehot_close`).
    pub onehot_direct_close: E,
    /// Scalar-group linear term binding `onehot_direct_close` at `O_end`.
    pub onehot_close_term: LinTerm<E>,
    /// Reused Oracle-6 `O6Slot::Tgt` slot (no duplicate `onehot` slot).
    pub tgt_slot: SlotRef,
    /// Chained wire unit carrying `mu_t`, form-(b) rounds, and `[A_O, A_gx0]`.
    pub wire: zkml_reduction::tv::m1_bwd_section::WireMaskedUnit,
    /// Masked port view (`mu_t`, rounds, finals) for compatibility with Stage A callers.
    pub masked: zkml_reduction::resident::reduce::masked_port::MaskedPort,
    /// Canonical D-s / tied-split closing claim for `O_end`.
    pub closing: DsClosing,
}

/// Stage B.2 masked `emb_scatter` reusing Oracle-6 `tgt` and public `token_ids` in `O(S)` memory
/// (no duplicate `onehot` slot and no `S x V` device `onehot` matrix).
///
/// Folds `O(r_v, s) = eq(r_v, token_ids[s])` in `O(S * log V)`, uploads only `S` extension
/// elements, runs `sumcheck_resident_masked_open_d` with `R-04` non-trivial masks, and closes
/// `A_O` directly via `emb_scatter_onehot_close = A_O - eval_public_onehot_mle(token_ids, r_v, r_s)`.
#[cfg(all(feature = "cuda_kernels", feature = "field_k3", feature = "skel"))]
#[allow(clippy::too_many_arguments)]
pub fn prove_emb_scatter_from_tgt(
    p: &mut GpuPipeline,
    token_ids: &[usize],
    tgt_slot: SlotRef,
    grad_x0_dev: &DeviceResident<B>,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    rho: &[E],
    target: ScatterTarget<'_>,
    effs: impl Into<crate::gpu_ntt::MaskEffs>,
    m_onehot: E,
    m_grad_x0: E,
    onehot_scalar_cell: u64,
    mask_oracle: u32,
    round_cells: &[u64],
    t: &mut Transcript,
) -> Result<EmbScatterFromTgtOut, String> {
    use crate::gpu_ntt::{
        clear_msc_atoms, clear_msc_input_claim, set_msc_atoms_at, set_msc_input_claim, MaskEffs,
        MscAtom,
    };
    use zkml_reduction::fasr_next::fs::absorb_ext;
    use zkml_reduction::fasr_next::tags::SC_FINALS;
    use zkml_reduction::fasr_next::tview::TView;
    use zkml_reduction::tv::m1_bwd_section::WireMaskedUnit;

    check_secret_mask_nontrivial(m_onehot, "emb_scatter_from_tgt.m_onehot")?;
    check_secret_mask_nontrivial(m_grad_x0, "emb_scatter_from_tgt.m_grad_x0")?;
    check_tgt_slot_no_duplicate_onehot(tgt_slot, n_s_vars, n_vocab_vars)?;
    if n_s_vars < 2 {
        return Err(format!(
            "{NAME_DS_SHAPE}: emb_scatter_from_tgt needs n_s_vars >= 2 (got {n_s_vars})"
        ));
    }
    let (s, dm) = (1usize << n_s_vars, 1usize << n_model_vars);
    if token_ids.len() != s {
        return Err(format!("{NAME_PUBLIC_TOKEN_IDS}: token_ids len {} != S {s}", token_ids.len()));
    }
    if grad_x0_dev.len() != s * dm {
        return Err(format!("{NAME_DS_SHAPE}: grad_x0_dev len {} != S*d", grad_x0_dev.len()));
    }
    if rho.len() != n_model_vars + n_vocab_vars {
        return Err(format!("{NAME_DS_SHAPE}: rho len {} != nm + nv", rho.len()));
    }
    let degs = degs_with_raise(n_s_vars, 2, &[n_s_vars - 2, n_s_vars - 1])?;
    let effs: MaskEffs = effs.into();
    if effs.degs() != degs {
        return Err(format!("{NAME_DS_SHAPE}: emb_scatter_from_tgt mask degree table mismatch"));
    }

    // Fold public token_ids over r_v in O(S * log V) and upload only S extension elements.
    let (r_d, r_v) = rho.split_at(n_model_vars);
    let f_host = fold_public_onehot_over_vocab(token_ids, r_v)?;
    let f = p.upload_ext(&f_host);
    let g = p.restrict_dev_point(grad_x0_dev, r_d, s, dm, false);

    let input_claim = match &target {
        ScatterTarget::TiedSplit(sp) => sp.masked_leg_a,
        ScatterTarget::UntiedDirect { .. } => E::zero(),
    };
    set_msc_input_claim(input_claim);
    set_msc_atoms_at(
        SITE_EMB_SCATTER,
        vec![
            MscAtom { t: (n_s_vars - 1) as u32, op: 0, m: m_onehot },
            MscAtom { t: (n_s_vars - 2) as u32, op: 1, m: m_grad_x0 },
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

    let fa = run.f_final;
    let fb = run
        .b_final
        .ok_or_else(|| "emb_scatter_from_tgt: b_final not opened".to_string())?;
    absorb_ext(&mut TView::new(t), SC_FINALS, &[fa, fb]);

    let phi = fa * fb;
    let w = run.eps * inv_two_pow(n_s_vars)?;
    let extra_terms = match target {
        ScatterTarget::TiedSplit(sp) => vec![scalar_group_term(sp.group, w)?],
        ScatterTarget::UntiedDirect { g_embedding_slot } => {
            if g_embedding_slot.oracle != ORACLE_BOUNDARY
                || g_embedding_slot.log_size as usize != rho.len()
            {
                return Err(format!("{NAME_DS_SHAPE}: untied g_embedding_slot mismatch"));
            }
            vec![LinTerm {
                oracle: g_embedding_slot.oracle,
                offset: g_embedding_slot.offset,
                log_size: g_embedding_slot.log_size,
                point: rho.to_vec(),
                coef: -w,
            }]
        }
    };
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

    let onehot_group = ScalarGroupRef {
        oracle: mask_oracle,
        cell: onehot_scalar_cell,
        kappa: kappa_at(run.point[n_s_vars - 1]),
    };
    let (onehot_public_eval, onehot_direct_close, onehot_close_term) =
        emb_scatter_onehot_direct_close(fa, token_ids, r_v, &run.point, onehot_group)?;

    let onehot_point: Vec<E> = r_v.iter().chain(&run.point).copied().collect();
    let grad_x0_point: Vec<E> = r_d.iter().chain(&run.point).copied().collect();
    let wire = WireMaskedUnit {
        mu_t: run.mu_t,
        round_polys: run.rounds.clone(),
        finals: vec![fa, fb],
    };
    let masked = zkml_reduction::resident::reduce::masked_port::MaskedPort {
        mu_t: run.mu_t,
        rounds: run.rounds,
        finals: vec![fa, fb],
    };
    let closing = DsClosing {
        site: SITE_EMB_SCATTER,
        k: n_s_vars,
        degs,
        eps: run.eps,
        mu_t: run.mu_t,
        point: run.point,
        finals: vec![fa, fb],
        v: run.v,
        phi,
        sigma: lin_claim.value,
        lin_claim,
    };
    Ok(EmbScatterFromTgtOut {
        grad_x0_claim: EvalClaim { point: grad_x0_point, value: fb },
        onehot_point,
        onehot_masked_final: fa,
        onehot_public_eval,
        onehot_direct_close,
        onehot_close_term,
        tgt_slot,
        wire,
        masked,
        closing,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ext_from(x: u64) -> E {
        lift(B::from(x))
    }

    #[test]
    fn tied_head_point_swaps_model_and_vocab_halves() {
        // Nano: nm = 8, nv = 12, rho = [r_d (8) || r_v (12)].
        let rho: Vec<E> = (1..=20u64).map(ext_from).collect();
        let rho_t = tied_head_point(&rho, 8, 12).unwrap();
        assert_eq!(rho_t.len(), 20);
        assert_eq!(&rho_t[..12], &rho[8..20]);
        assert_eq!(&rho_t[12..20], &rho[0..8]);
        // Involution under matching split.
        let back = transpose_point(&rho_t, 12);
        assert_eq!(back, rho);
    }

    #[test]
    fn tied_split_cancels_mask_and_catches_tamper() {
        let v_scat = ext_from(123_456);
        let v_head = ext_from(789_012);
        let g_emb = v_scat + v_head;
        let kappa = ext_from(77);
        let m_split = ext_from(999_983);
        let mut t = Transcript::new(b"test.tied_split");
        let sp = begin_tied_embedding_split(
            v_scat,
            m_split,
            ScalarGroupRef { oracle: ORACLE_BOUNDARY, cell: 1024, kappa },
            &mut t,
        );
        // Honest split passes.
        assert!(verify_tied_split_algebra(sp.masked_leg_a, v_scat, v_head, g_emb, kappa, m_split).is_ok());
        // Positive control: tampered g_emb refused by name.
        assert_eq!(
            verify_tied_split_algebra(sp.masked_leg_a, v_scat, v_head, g_emb + E::one(), kappa, m_split),
            Err(NAME_TIED_SPLIT_MISMATCH)
        );
        // Positive control: tampered scatter leg refused by name.
        assert_eq!(
            verify_tied_split_algebra(sp.masked_leg_a, v_scat + E::one(), v_head, g_emb, kappa, m_split),
            Err(NAME_TIED_SPLIT_MISMATCH)
        );
    }

    #[test]
    fn tied_split_extra_terms_carry_opposite_split_weights_and_neg_slot() {
        if <E as ChallengeField>::DEGREE != 3 {
            return;
        }
        let kappa = ext_from(13);
        let sp = HomeScalarSplit {
            group: ScalarGroupRef { oracle: ORACLE_BOUNDARY, cell: 4096, kappa },
            masked_leg_a: ext_from(555),
        };
        let rho: Vec<E> = (1..=20u64).map(ext_from).collect();
        let slot = SlotRef::oracle6(1 << 20, 20);
        let eps = ext_from(19);
        let (st, ht) = tied_split_extra_terms(&sp, slot, &rho, 8, eps, 8, eps).unwrap();
        assert_eq!(st.len(), 1);
        assert_eq!(ht.len(), 2);
        assert_eq!(ht[0].oracle, ORACLE_BOUNDARY);
        assert_eq!(ht[0].offset, slot.offset);
        assert_eq!(ht[0].point, rho);
        // Split pad terms have exact opposite coefficients when eps and k match.
        assert_eq!(st[0].offset, ht[1].offset);
        assert_eq!(st[0].coef + ht[1].coef, E::zero());
        // Slot term coefficient is -eps * 2^-8.
        let want_w = eps * inv_two_pow(8).unwrap();
        assert_eq!(ht[0].coef, -want_w);
    }

    #[test]
    fn r04_trivial_secret_masks_refused_by_name() {
        let e0 = check_secret_mask_nontrivial(E::zero(), "emb_scatter_ds.m_onehot").unwrap_err();
        assert!(e0.starts_with(NAME_TRIVIAL_MASK) && e0.contains("emb_scatter_ds.m_onehot"), "{e0}");
        let e1 = check_secret_mask_nontrivial(E::one(), "emb_scatter_ds.m_grad_x0").unwrap_err();
        assert!(e1.starts_with(NAME_TRIVIAL_MASK) && e1.contains("emb_scatter_ds.m_grad_x0"), "{e1}");
        assert!(check_secret_mask_nontrivial(ext_from(999_983), "emb_scatter_ds.m_onehot").is_ok());

        let grp = ScalarGroupRef { oracle: ORACLE_BOUNDARY, cell: 1024, kappa: ext_from(7) };
        let mut t = Transcript::new(b"test.r04.split");
        let es0 = try_begin_tied_embedding_split(ext_from(12), E::zero(), grp, &mut t).unwrap_err();
        assert!(es0.starts_with(NAME_TRIVIAL_MASK), "{es0}");
        let es1 = try_begin_tied_embedding_split(ext_from(12), E::one(), grp, &mut t).unwrap_err();
        assert!(es1.starts_with(NAME_TRIVIAL_MASK), "{es1}");
        assert!(try_begin_tied_embedding_split(ext_from(12), ext_from(42_421), grp, &mut t).is_ok());
    }

    #[test]
    fn p2_8_public_onehot_and_tgt_mle_match_dense_tables_in_o_s() {
        let (ns, nv) = (4usize, 5usize);
        let (s, v) = (1usize << ns, 1usize << nv);
        let token_ids: Vec<usize> = (0..s).map(|i| (i * 7 + 3) % v).collect();
        let mut mask_rows = vec![true; s];
        mask_rows[3] = false;
        mask_rows[s - 1] = false;
        let r_v: Vec<E> = (0..nv).map(|i| ext_from(13 * i as u64 + 5)).collect();
        let r_s: Vec<E> = (0..ns).map(|i| ext_from(19 * i as u64 + 11)).collect();

        // Build dense S x V onehot and shifted/masked tgt tables for exact reference check.
        let mut dense_o = E::zero();
        let mut dense_tgt = E::zero();
        let mut dense_fold = vec![E::zero(); s];
        for row in 0..s {
            let eq_row = eq_point_at_index(&r_s, row);
            for col in 0..v {
                let eq_col = eq_point_at_index(&r_v, col);
                if col == token_ids[row] {
                    dense_fold[row] += eq_col;
                    dense_o += eq_row * eq_col;
                }
                if row + 1 < s && mask_rows[row] && col == token_ids[row + 1] {
                    dense_tgt += eq_row * eq_col;
                }
            }
        }

        let got_fold = fold_public_onehot_over_vocab(&token_ids, &r_v).unwrap();
        assert_eq!(got_fold, dense_fold);
        assert_eq!(eval_public_onehot_mle(&token_ids, &r_v, &r_s).unwrap(), dense_o);
        assert_eq!(eval_public_tgt_mle(&token_ids, &mask_rows, &r_v, &r_s).unwrap(), dense_tgt);

        // Negative controls: bad token id, wrong length, and unmasked last row fail closed.
        let mut bad_toks = token_ids.clone();
        bad_toks[2] = v;
        assert!(eval_public_onehot_mle(&bad_toks, &r_v, &r_s)
            .unwrap_err()
            .starts_with(NAME_PUBLIC_TOKEN_IDS));
        assert!(eval_public_onehot_mle(&token_ids[..s - 1], &r_v, &r_s)
            .unwrap_err()
            .starts_with(NAME_PUBLIC_TOKEN_IDS));
        let mut bad_mask = mask_rows.clone();
        bad_mask[s - 1] = true;
        assert!(eval_public_tgt_mle(&token_ids, &bad_mask, &r_v, &r_s)
            .unwrap_err()
            .starts_with(NAME_PUBLIC_TOKEN_IDS));
    }

    #[test]
    fn p2_8_emb_scatter_direct_close_uses_o6_tgt_without_duplicate_onehot() {
        if <E as ChallengeField>::DEGREE != 3 {
            return;
        }
        use zkml_reduction::skel::mask_slot::{o6_slot_ex, O6Slot, Oracle6Dims};

        let dims = Oracle6Dims::nano(8, 8);
        let (tgt_off, tgt_log) = o6_slot_ex(&dims, Some(true), true, O6Slot::Tgt)
            .expect("Oracle-6 O6Slot::Tgt must exist in chained Nano layout");
        assert_eq!(tgt_log, 20, "Tgt slot is S * V = 2^8 * 2^12 = 2^20");
        let tgt_slot = SlotRef::oracle6(tgt_off, tgt_log);
        check_tgt_slot_no_duplicate_onehot(tgt_slot, 8, 12).unwrap();
        // Negative control: wrong log_size or oracle refused.
        assert!(check_tgt_slot_no_duplicate_onehot(SlotRef::oracle6(tgt_off, 19), 8, 12)
            .unwrap_err()
            .starts_with(NAME_PUBLIC_TOKEN_IDS));
        assert!(check_tgt_slot_no_duplicate_onehot(
            SlotRef { oracle: zkml_reduction::fasr_next::msc::ORACLE_MODEL, offset: tgt_off, log_size: 20 },
            8,
            12
        )
        .unwrap_err()
        .starts_with(NAME_PUBLIC_TOKEN_IDS));

        let (ns, nv) = (4usize, 5usize);
        let token_ids: Vec<usize> = (0..(1usize << ns)).map(|i| (i * 5 + 1) % (1usize << nv)).collect();
        let r_v: Vec<E> = (0..nv).map(|i| ext_from(7 * i as u64 + 2)).collect();
        let r_s: Vec<E> = (0..ns).map(|i| ext_from(11 * i as u64 + 3)).collect();
        let o_pub = eval_public_onehot_mle(&token_ids, &r_v, &r_s).unwrap();
        let m_onehot = ext_from(424_243);
        let kappa = kappa_at(r_s[ns - 1]);
        let a_onehot = o_pub + kappa * m_onehot;
        let grp = ScalarGroupRef { oracle: ORACLE_BOUNDARY, cell: 2048, kappa };

        let (got_pub, got_close, term) =
            emb_scatter_onehot_direct_close(a_onehot, &token_ids, &r_v, &r_s, grp).unwrap();
        assert_eq!(got_pub, o_pub);
        assert_eq!(got_close, kappa * m_onehot);
        assert_eq!(term.oracle, ORACLE_BOUNDARY);
        assert_eq!(term.offset, 2048);
    }
}
