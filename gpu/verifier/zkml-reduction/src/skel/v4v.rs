//! **Statement version 4 entry of the verifier of record** (spec v1.4.4
//! 11.1, 11.4, 11.5, 11.7). It composes, without new arithmetic:
//!
//! * ST's `SB14`, `MR14`, `BR14` and the version-4 refusals
//!   (`zkml_verifier::statement_v14`), run by name before any event;
//! * the format-8 section (V-M1), parsed in full before any event;
//! * D2M's layer states ([`Sched`]), deferred store and order guard
//!   ([`defer`]) around RPCS-V's C2' prefix and group end;
//! * the claim sink `Lambda` (11.4 (g)) and RPCS-V's `O_end`, run last.
//!
//! The port side (P1, P2 rows, the head, the layer bodies on `t`) stays the
//! caller's: it calls the methods of [`V4Verifier`] in the spec order and
//! pushes its claims on oracles 5 and 6 into the sink.

use crate::fasr_next::c2p_verify::verify::{
    is_hiding, Shape, END_LAYER_FIELD, FIELD_GF3, MODE_H1K3E, MODE_OPEN, ORACLE_BOUNDARY, ORACLE_END_MASK,
    ORACLE_MODEL,
};
use crate::fasr_next::c2p_verify::{
    self as cv, C2pSchedule, Claim, Commitment, DeferRecord, EndStatement, LinClaim, OpenLedger, Params, Refusal,
    Statement, pe_mode7_ok, pe_shapes, NAME_PE_MODE7,
};
use crate::fasr_next::fs::{Blake3Chain, FsChain};
use crate::fasr_next::tags::GLOBAL_STATEMENT;
use crate::skel::defer::{self, C2pGuard, DeferRec, DeferStore, T1Rec};
use crate::skel::v4port;
use crate::skel::full::{get_full_v4_body_m, FullSection, Sched, FULL_LABEL, FULL_VERSION_C2P};
use crate::transcript::Transcript;
use zkml_verifier::sound_inference::{design_has_bwd, HidingPolicy};
use zkml_verifier::statement_v13::{LayerDesign, StatementVersion, FIELD_GL3, STMT_V125};
use zkml_verifier::statement_v14::{
    self as s14, Facts14, RootKind, RootRecord, SiluArmFacts, NAME_MODEL_ROOT, NAME_PORT_LIGERO, NAME_SCHEDULE,
    NAME_V2_RETIRED, STMT_V14,
};
use zkml_verifier::wire::Reader;

/// First u32 of the version-4 container (11.7 (b), erratum 12: was "container 8").
pub const FORMAT_V4: u32 = 8;
/// Most layers of 1 proof (the `C2P_MAIN(l)` id has 8 layer bits).
pub const MAX_LAYERS: u64 = 256;
/// `t` absorbs a chain digest under this separator (as `full::sync_t`).
pub const SYNC: &[u8] = b"fasr-skel/v1/sync";
/// Prefix of the `C_end` parameter digest (INT proposal; requests row V4V).
pub const PD_END: &[u8] = b"fasr-skel/v4/pd_end";

/// Refusal names this module adds (INT proposals; requests row V4V).
pub const NAME_LAYOUT: &str = "proof-end layout not registered";
pub const NAME_FORMAT: &str = "section format not allowed at statement version 4";
pub const NAME_COUNT: &str = "layer count";
pub const NAME_ORDER: &str = "layers out of order";
pub const NAME_LEFT: &str = "bytes left over";
pub const NAME_MASK_ROOT: &str = "mask root present iff mode 7";
pub const NAME_ROOTS_FIRST: &str = "challenge on t before MR14 and BR14";
pub const NAME_ROOT_ORDER: &str = "root record out of order";
pub const NAME_CLAIM_AFTER: &str = "claim after the proof-end opening";
pub const NAME_2ND_OPEN: &str = "2nd opening of a commitment";
pub const NAME_NOT_CLOSED: &str = "proof-end opening before every layer is closed";
pub const NAME_GROUP_DUE: &str = "group end due after the prefix of its last layer";
pub const NAME_COUNT_SCHED: &str = "claim count differs from the schedule";
pub const NAME_ORACLE: &str = "oracle id";
pub const NAME_E1: &str = "the 2 E1 builders differ";
pub const NAME_PROFILE_MODE: &str = "hiding policy and C2' mode differ";
pub const NAME_NO_PIN: &str = "mode 0 needs the auditor-held model root";
pub const NAME_PIN_SHAPE: &str = "proof shape differs from the auditor's pins";
pub const NAME_BOUNDARY_ROOT: &str = "boundary root differs from the statement";
pub const NAME_NO_V4_PINS: &str = "statement version 4 needs the auditor's version-4 pins";
pub const NAME_LIN_ENC: &str = "the 2 linear-claim encoders differ";
pub const NAME_RS_SHAPE: &str = "row-scale vectors not of the statement's shape";
pub const NAME_RS_PRIVATE: &str = "plaintext row scales in a private-weights statement";
pub const NAME_RS_UNBOUND: &str = "row scales not bound before the first challenge";
/// 0xF4 (CC-47): the head scale `final_rf` stays committed; a clear one is refused.
pub const NAME_RS_FINAL_CLEAR: &str = "final row scale in clear at the 0xF4 statement";
pub const NAME_RS_DIFFER: &str = "row scales differ from the RS14 record";
pub const NAME_MSC_LAYOUT: &str = "MSC terms outside the statement's msc slot";
/// A chained layer finish with no backward list from the chained section.
pub const NAME_CHAIN_LAYER_OPEN: &str = "chained section: layer backward claims not opened on the layer C2'";
/// A chained layer's backward list without its forward lin list.
pub const NAME_CHAIN_FWD_LIN: &str = "chained section: layer backward claims with no forward lin list";
/// Backward lists set twice, outside a chained file, or left unopened.
pub const NAME_CHAIN_BWD_LIST: &str = "chained section: layer backward list set twice, empty or left unopened";
/// A chained layer's forward-point ties set twice, off their form, or a layer left untied.
pub const NAME_CHAIN_FWD_TIE: &str = "chained section: layer forward-point ties set twice, off form or missing";
/// Stage A vs Stage B.2 downgrade or mismatch: 0xB8 requires TVBWDCH2, 0x38 requires TVBWDSEC.
pub const NAME_BWD_DESIGN_TAIL_MISMATCH: &str =
    "backward section tail magic disagrees with statement layer design";
/// Erratum 8 (RED-RZK-2): `SB14` row 6 is 32 zero bytes with private weights.
pub const NAME_WEIGHT_HASH: &str = "weight-file hash in a private-weights statement";
/// The version-4 guard of the activation class (prover twin: v4_route).
pub const NAME_V4_PRIVATE_PATH: &str =
    "private weights at statement version 4 need the new-design layer path (full,c2p, C2' mode 7, MSC form D)";

/// Test seam: bit k set turns part k of [`v4_private_parts`] off (refusal only).
#[cfg(any(test, feature = "test-support"))]
static PARTS_OFF: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(any(test, feature = "test-support"))]
pub fn force_parts_off(mask: u8) {
    PARTS_OFF.store(mask & 15, std::sync::atomic::Ordering::SeqCst);
}

/// The 4 parts of the version-4 private path: (full, c2p, mode 7, MSC).
pub fn v4_private_parts() -> [bool; 4] {
    let st = crate::skel::stages();
    let p = [st.full, st.c2p, crate::skel::c2p_mode() == MODE_H1K3E, msc_ds::active()];
    #[cfg(any(test, feature = "test-support"))]
    let p = parts_off(PARTS_OFF.load(std::sync::atomic::Ordering::SeqCst), p);
    p
}

/// The seam as a pure function: bit k of `mask` turns part k off.
#[cfg(any(test, feature = "test-support"))]
pub fn parts_off(mask: u8, mut p: [bool; 4]) -> [bool; 4] {
    p.iter_mut().enumerate().for_each(|(k, on)| *on &= mask >> k & 1 == 0);
    p
}

/// The new-design layer path with C2' mode 7 and the masked weight DS.
pub fn v4_private_path() -> bool {
    v4_private_parts().iter().all(|&x| x)
}

/// The activation class at the attention half: below version 4 it needs the
/// shared-alpha wide-exp arm (`Err(None)`, unnamed as before); at version 4
/// the private path carries it, else the named refusal with the parts off.
pub fn activation_class(hide: bool, shared_alpha: bool) -> Result<(), Option<String>> {
    activation_class_at(hide, shared_alpha, crate::skel::v4port::active(), v4_private_parts())
}

/// [`activation_class`] on explicit inputs (the test seam).
pub fn activation_class_at(hide: bool, shared_alpha: bool, v4: bool, parts: [bool; 4]) -> Result<(), Option<String>> {
    if !hide || shared_alpha {
        return Ok(());
    }
    if !v4 {
        return Err(None);
    }
    let names = ["full", "c2p", "mode 7", "MSC"];
    let off: Vec<&str> = names.iter().zip(parts).filter(|(_, on)| !on).map(|(n, _)| *n).collect();
    if off.is_empty() { Ok(()) } else { Err(Some(format!("{NAME_V4_PRIVATE_PATH}: {} off", off.join(", ")))) }
}

/// E-18 (b)(7): the (c2) logit-row map holds for R = 1 only.
pub const NAME_R_NOT_1: &str = "logit row claims more than 1 position in a private-weights statement";
pub const NAME_TRAINING_RESPONSE: &str = "empty response in a training statement needs full prompt_len and empty eos_ids";
/// E-18 (b)(4): the port's pad count and the E-12 table must agree.
pub const NAME_PAD_DIFFER: &str = "the 2 n_pad_vars derivations differ";
/// A private-weights file is DEV until the R-ZK items pass their skeptics.
pub const NAME_PRIVATE_DEV: &str = "private-weights file at statement version 4 is DEV only";
/// E-19: the 4 port-only SiLU fields of the in-file statement carry no data.
pub const NAME_SILU_V4: &str = "SiLU table in a version-4 port statement";

/// E-19 (3): at version 4 every layer has empty SiLU tables, silu_format 0 and
/// the default silu_index; the first fault, layer-major, is named. Reads the
/// in-file statement only (no proof byte, no transcript).
pub fn refuse_v4_silu_fields(stmt: &zkml_verifier::sound_inference::SoundInferenceStatement) -> Result<(), Refused> {
    use zkml_verifier::sound_inference::{SiluIndex, SILU_FORMAT_FP8};
    #[cfg(any(test, feature = "test-support"))]
    if kill::E19_OFF.with(|c| c.get()) {
        return Ok(());
    }
    for (l, ls) in stmt.layers.iter().enumerate() {
        let field = if !ls.mlp_table_inputs.is_empty() {
            "mlp_table_inputs"
        } else if !ls.mlp_table_outputs.is_empty() {
            "mlp_table_outputs"
        } else if ls.silu_format != SILU_FORMAT_FP8 {
            "silu_format"
        } else if ls.silu_index != SiluIndex::default() {
            "silu_index"
        } else {
            continue;
        };
        return no(V4Site::Statement, format!("{NAME_SILU_V4}: layers[{l}].{field}"));
    }
    Ok(())
}

/// Where a refusal happened: before any event (`Statement`, `Shape`), an
/// order rule, the sink or ledger (`Input`), or a C2' check (RPCS-V site).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum V4Site {
    Statement,
    Shape,
    TranscriptOrder,
    Input,
    C2p(cv::Site),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refused {
    pub site: V4Site,
    pub why: String,
}

impl Refused {
    /// The verifier's line: `REFUSED <why> (site <site>)`.
    pub fn line(&self) -> String {
        format!("REFUSED {} (site {:?})", self.why, self.site)
    }
}

/// Index of the statement byte in `SB14`. Part F is `is_part_f` of that byte: the DEV values 0xF4
/// (C1a) and 0xF5 (C1b, Z2-A1).
const SB14_STMT_AT: usize = 8;
fn sb14_is_part_f(sb14: &[u8]) -> bool {
    sb14.get(SB14_STMT_AT).copied().is_some_and(zkml_verifier::fasr_next::is_part_f)
}

/// Layer `l`'s masked port closings against its derived linear claims and
/// groups (d0 D20, P-CLAIM-99; part A): none dropped, none extra.
fn bind_port_closings(l: u32, cs: &[Commitment], d: &[LinClaim], items: &[crate::fasr_next::msc::TieItem]) -> Result<(), Refused> {
    use crate::fasr_next::msc::TieKind;
    use crate::resident::reduce::masked_port as mp;
    use crate::skel::mask_slot::{R_B_CELLS, R_B_START};
    let cl = mp::take_layer_closings(l);
    if cl.is_empty() {
        return Ok(());
    }
    let st = |why: String| Refused { site: V4Site::Statement, why };
    let Some(main) = cs.iter().find(|c| c.oracle == mp::ORACLE_LAYER_MAIN) else {
        return Err(st(format!("{}: layer {l} has no oracle 1", mp::NAME_CLOSING_UNBOUND)));
    };
    let base = mp::layer_slot_base(main.log_n).map_err(st)?;
    let (lo, hi) = (base + R_B_START, base + R_B_START + R_B_CELLS);
    let have: Vec<(Vec<u8>, bool)> = d
        .iter()
        .map(|c| {
            let rb = !c.terms.is_empty() && c.terms.iter().all(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset >= lo && t.offset < hi);
            (c.bytes(), rb)
        })
        .collect();
    let blocks: Vec<u64> = items.iter().filter(|i| matches!(i.kind, TieKind::Block | TieKind::Block32)).map(|i| i.cell).collect();
    mp::bind_layer_lin(main.log_n, &cl, &have, &blocks).map_err(st)?;
    // part B: the Z-L7 scalar claim of every final is in the layer list
    let cc = mp::closing_claims(main.log_n, &cl).map_err(st)?;
    // form (b): the public edge list binds by tuple, every listed edge, at its count
    mp::formb_layer_check(&cl).map_err(|e| st(format!("{e} (layer {l})")))?;
    // C1a class A: at 0xF4 the closed list of clear finals, folded into their own sigma
    if mp::statement() {
        mp::vf_check(&cl).map_err(st)?;
    } else if !cc.folded.is_empty() {
        return Err(st(format!("{}: layer {l} has {}", mp::NAME_VF_BYTE, cc.folded.len())));
    }
    bind_final_scalar_claims(&cc, main.log_n, d).map(|_| ()).map_err(st)
}

/// [`bind_port_closings`] with the claims that [`part_f_layer_lin_with_claims`] kept: read
/// only when their `log_n` and closings equal those of layer `l` now, else made again.
/// Test-support builds only: the verifier of record has no memo (its Record arm calls
/// [`bind_port_closings`]).
#[cfg(any(test, feature = "test-support"))]
fn bind_port_closings_with(
    l: u32,
    cs: &[Commitment],
    d: &[LinClaim],
    items: &[crate::fasr_next::msc::TieItem],
    memo: Option<crate::resident::reduce::masked_port::ClosingMemo>,
) -> Result<(), Refused> {
    use crate::fasr_next::msc::TieKind;
    use crate::resident::reduce::masked_port as mp;
    use crate::skel::mask_slot::{R_B_CELLS, R_B_START};
    let cl = mp::take_layer_closings(l);
    if cl.is_empty() {
        return Ok(());
    }
    let st = |why: String| Refused { site: V4Site::Statement, why };
    let Some(main) = cs.iter().find(|c| c.oracle == mp::ORACLE_LAYER_MAIN) else {
        return Err(st(format!("{}: layer {l} has no oracle 1", mp::NAME_CLOSING_UNBOUND)));
    };
    let base = mp::layer_slot_base(main.log_n).map_err(st)?;
    let (lo, hi) = (base + R_B_START, base + R_B_START + R_B_CELLS);
    let have: Vec<(Vec<u8>, bool)> = d
        .iter()
        .map(|c| {
            let rb = !c.terms.is_empty() && c.terms.iter().all(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset >= lo && t.offset < hi);
            (c.bytes(), rb)
        })
        .collect();
    let blocks: Vec<u64> = items.iter().filter(|i| matches!(i.kind, TieKind::Block | TieKind::Block32)).map(|i| i.cell).collect();
    let cc = mp::closing_claims_memo(memo, main.log_n, &cl).map_err(st)?;
    mp::bind_layer_lin_with(main.log_n, &cl, &cc, &have, &blocks).map_err(st)?;
    // part B: the Z-L7 scalar claim of every final is in the layer list
    // form (b): the public edge list binds by tuple, every listed edge, at its count
    mp::formb_layer_check(&cl).map_err(|e| st(format!("{e} (layer {l})")))?;
    // C1a class A: at 0xF4 the closed list of clear finals, folded into their own sigma
    if mp::statement() {
        mp::vf_check(&cl).map_err(st)?;
    } else if !cc.folded.is_empty() {
        return Err(st(format!("{}: layer {l} has {}", mp::NAME_VF_BYTE, cc.folded.len())));
    }
    bind_final_scalar_claims(&cc, main.log_n, d).map(|_| ()).map_err(st)
}

/// Z-L7 (P-CLAIM-99, d0 v8 D14 (d)): each masked final has 1 scalar claim in
/// the layer list `d`: 1 term of 4 cells (log_size 2, oracle 1) at its group
/// cell, point (X/(1+X), X^2/(1+X^2)), coefficient kappa (1+X)(1+X^2), at
/// least 1 column term besides, and value = the sent final. The C2' opening of
/// `d` then proves `V~ + kappa m = final`: the verifier has no separate `V~`
/// or `m` to hand to `check_final_scalars` (the opening checks the batched sum
/// only), so no closure here returns an unread value. Returns the count bound.
pub fn bind_final_scalar_claims(cc: &crate::resident::reduce::masked_port::ClosingClaims, log_n: u32, d: &[LinClaim]) -> Result<usize, String> {
    use crate::fasr_next::field::ChallengeField;
    use crate::goldilocks::Ext as E;
    use crate::resident::reduce::masked_port as mp;
    use ark_ff::{Field, One};
    if cc.finals.is_empty() {
        // 0xF4: a layer with every final folded or bound passes the partition guard
        if !mp::statement() || (cc.folded.is_empty() && cc.bound.is_empty()) {
            return Err(mp::NAME_FINAL_NONE.into());
        }
        mp::final_partition(cc, log_n)?;
    }
    let base = mp::layer_slot_base(log_n)?;
    // port values are the build's Ext; the list `d` is GF(p^3): refuse p^2
    let gf = |x: E| cv::gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[x])).ok_or_else(|| "version 4 is GF(p^3)".to_string());
    let one = E::one();
    let x = E::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or("1 + X not invertible")?;
    let z2 = x2 * (one + x2).inverse().ok_or("1 + X^2 not invertible")?;
    let tail = (one + x) * (one + x2);
    let (z1, z2) = (gf(z1)?, gf(z2)?);
    for f in &cc.finals {
        if f.cell != crate::skel::mask_slot::scal_group_cell(log_n, f.q) {
            return Err(format!("{}: layer {} q {}", mp::NAME_FINAL_CELL, f.layer, f.q));
        }
        let hit = |t: &cv::verify::LinTerm| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset == f.cell && t.log_size == 2;
        let mut at = d.iter().filter(|c| c.terms.iter().any(hit));
        let (Some(c), None) = (at.next(), at.next()) else {
            return Err(format!("{}: layer {} q {}", mp::NAME_FINAL_NO_CONSUMER, f.layer, f.q));
        };
        let mut sc = c.terms.iter().filter(|t| hit(t));
        let (Some(t), None) = (sc.next(), sc.next()) else {
            return Err(format!("{}: layer {} q {}", mp::NAME_FINAL_NO_CONSUMER, f.layer, f.q));
        };
        if c.terms.len() < 2 || t.point != [z1, z2] || t.coef != gf(f.kappa * tail)? || c.value != gf(f.value)? {
            return Err(format!("{}: layer {} q {}", mp::NAME_FINAL_MISMATCH, f.layer, f.q));
        }
    }
    // reverse: every term on a scalar-group cell belongs to exactly 1 final
    let (s_lo, s_hi) = {
        use crate::skel::mask_slot::{R_S_CELLS, R_S_START};
        (base + R_S_START, base + R_S_START + R_S_CELLS)
    };
    for c in d {
        for t in &c.terms {
            let width = 1u64 << t.log_size;
            if t.oracle != mp::ORACLE_LAYER_MAIN || t.offset >= s_hi || t.offset.saturating_add(width) <= s_lo {
                continue;
            }
            let owned = t.log_size == 2
                && (cc.finals.iter().any(|f| f.cell == t.offset)
                    || cc.bound.iter().any(|b| b.1 == t.offset)
                    || cc.folded.iter().any(|b| b.1 == t.offset));
            if !owned {
                return Err(format!("{}: cell {} log_size {}", mp::NAME_FINAL_EXTRA, t.offset, t.log_size));
            }
        }
    }
    // form (b): a bound final's cell is in exactly 1 claim (its receiver's sigma), once
    for &(_, cell) in &cc.bound {
        let n: usize = d.iter().map(|c| c.terms.iter().filter(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset == cell && t.log_size == 2).count()).sum();
        if n != 1 {
            return Err(format!("{}: cell {cell} in {n} terms", mp::NAME_EDGE_TWICE));
        }
    }
    // C1a fold: a clear final's cell is in exactly 1 claim (its own unit's sigma), once
    for &(_, cell) in &cc.folded {
        let n: usize = d.iter().map(|c| c.terms.iter().filter(|t| t.oracle == mp::ORACLE_LAYER_MAIN && t.offset == cell && t.log_size == 2).count()).sum();
        if n != 1 || cc.bound.iter().any(|b| b.1 == cell) || cc.finals.iter().any(|f| f.cell == cell) {
            return Err(format!("{}: cell {cell} in {n} terms", mp::NAME_VF_FOLD));
        }
    }
    Ok(cc.finals.len())
}

/// P-CLAIM-95 (2): under Part F a masked layer (mode 7) with no lin list set
/// is refused by name; version-4 private keeps the old path.
pub(crate) fn layer_lin_policy(part_f: bool, mode: u8, list_set: bool) -> Result<(), Refused> {
    let ok = !(part_f && mode == 7 && !list_set);
    if crate::fasr_next::site::check(crate::fasr_next::site::Site::LayerLinMissing, ok).is_none() {
        return no(V4Site::Input, "copy tie: masked layer finished with no lin list (part F)");
    }
    Ok(())
}

/// A layer lin list: derived claims, slot groups, the schedule's n_lin.
pub(crate) type LayerLin = (Vec<LinClaim>, Vec<crate::fasr_next::msc::TieItem>, usize);

/// Part F, mode 7: layer `l`'s lin list from the verifier's own closings,
/// never from prover bytes: the sigma claims of `closing_claims` (form (b)
/// edge and fold terms in), 1 block group per round frame, 1 scalar group per
/// bound or folded final, n_lin from the public schedule. `None`: no list,
/// and the finish's policy decides. A residual final gets no claim here:
/// `bind_final_scalar_claims` refuses it by name.
#[cfg_attr(feature = "test-support", allow(dead_code))]
pub(crate) fn part_f_layer_lin(part_f: bool, mode: u8, l: u32, cs: &[Commitment]) -> Result<Option<LayerLin>, Refused> {
    use crate::fasr_next::msc::{TieItem, TieKind};
    use crate::resident::reduce::masked_port as mp;
    use crate::skel::mask_slot::round_frame_cell;
    if !part_f || mode != 7 {
        return Ok(None);
    }
    let cl = mp::layer_closings(l);
    let Some(main) = cs.iter().find(|c| c.oracle == mp::ORACLE_LAYER_MAIN) else {
        return Ok(None);
    };
    if cl.is_empty() {
        return Ok(None);
    }
    let st = |why: String| Refused { site: V4Site::Statement, why };
    let cc = mp::closing_claims(main.log_n, &cl).map_err(st)?;
    // port values are the build's Ext; the list is GF(p^3): refuse p^2
    let gf = |x: crate::goldilocks::Ext| {
        cv::gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[x])).ok_or_else(|| st(format!("copy tie: layer {l} lin claims are not GF(p^3)")))
    };
    let mut derived = Vec::with_capacity(cc.lin.len());
    for (_, c) in &cc.lin {
        let mut terms = Vec::with_capacity(c.terms.len());
        for t in &c.terms {
            let point = t.point.iter().map(|x| gf(*x)).collect::<Result<Vec<_>, _>>()?;
            terms.push(cv::verify::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: gf(t.coef)? });
        }
        derived.push(LinClaim { terms, value: gf(c.value)? });
    }
    let base = mp::layer_slot_base(main.log_n).map_err(st)?;
    let mut items = Vec::new();
    let mut r_i = 0u64;
    for c in &cl {
        for (j, &dj) in c.degs.iter().enumerate() {
            items.push(TieItem { kind: mp::round_tie_kind(dj), cell: round_frame_cell(main.log_n, r_i, j as u64) - base });
        }
        r_i += c.point.len() as u64;
    }
    for &(_, cell) in cc.bound.iter().chain(&cc.folded) {
        items.push(TieItem { kind: TieKind::Scalar, cell: cell - base });
    }
    let n_sched = mp::formb_layer().0.len() + cc.finals.len();
    Ok(Some((derived, items, n_sched)))
}

/// [`part_f_layer_lin`] and the closings and `closing_claims` it made them from (test-support
/// builds only: the verifier of record keeps nothing).
#[cfg(any(test, feature = "test-support"))]
pub(crate) fn part_f_layer_lin_with_claims(
    part_f: bool,
    mode: u8,
    l: u32,
    cs: &[Commitment],
) -> Result<Option<(LayerLin, crate::resident::reduce::masked_port::ClosingMemo)>, Refused> {
    use crate::fasr_next::msc::{TieItem, TieKind};
    use crate::resident::reduce::masked_port as mp;
    use crate::skel::mask_slot::round_frame_cell;
    if !part_f || mode != 7 {
        return Ok(None);
    }
    let cl = mp::layer_closings(l);
    let Some(main) = cs.iter().find(|c| c.oracle == mp::ORACLE_LAYER_MAIN) else {
        return Ok(None);
    };
    if cl.is_empty() {
        return Ok(None);
    }
    let st = |why: String| Refused { site: V4Site::Statement, why };
    let cc = mp::closing_claims(main.log_n, &cl).map_err(st)?;
    // port values are the build's Ext; the list is GF(p^3): refuse p^2
    let gf = |x: crate::goldilocks::Ext| {
        cv::gf::E::from_bytes(&crate::fasr_next::fs::ext_bytes(&[x])).ok_or_else(|| st(format!("copy tie: layer {l} lin claims are not GF(p^3)")))
    };
    let mut derived = Vec::with_capacity(cc.lin.len());
    for (_, c) in &cc.lin {
        let mut terms = Vec::with_capacity(c.terms.len());
        for t in &c.terms {
            let point = t.point.iter().map(|x| gf(*x)).collect::<Result<Vec<_>, _>>()?;
            terms.push(cv::verify::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: gf(t.coef)? });
        }
        derived.push(LinClaim { terms, value: gf(c.value)? });
    }
    let base = mp::layer_slot_base(main.log_n).map_err(st)?;
    let mut items = Vec::new();
    let mut r_i = 0u64;
    for c in &cl {
        for (j, &dj) in c.degs.iter().enumerate() {
            items.push(TieItem { kind: mp::round_tie_kind(dj), cell: round_frame_cell(main.log_n, r_i, j as u64) - base });
        }
        r_i += c.point.len() as u64;
    }
    for &(_, cell) in cc.bound.iter().chain(&cc.folded) {
        items.push(TieItem { kind: TieKind::Scalar, cell: cell - base });
    }
    let n_sched = mp::formb_layer().0.len() + cc.finals.len();
    Ok(Some(((derived, items, n_sched), (main.log_n, cl, cc))))
}

fn no<T>(site: V4Site, why: impl Into<String>) -> Result<T, Refused> {
    Err(Refused { site, why: why.into() })
}

impl From<Refusal> for Refused {
    fn from(r: Refusal) -> Self {
        Refused { site: V4Site::C2p(r.site), why: r.why }
    }
}

/// D2M's text refusals: the V-M3 states and the store.
fn order_no<T>(why: String) -> Result<T, Refused> {
    no(V4Site::TranscriptOrder, why)
}

// ---- the auditor-held statement and its screen (11.1)

/// Everything the version-4 entry reads from the auditor, never the proof.
#[derive(Clone, Debug)]
pub struct V4Stmt {
    pub sv: StatementVersion,
    pub design: Option<LayerDesign>,
    /// `(B, S, L)`.
    pub shape: (u32, u32, u32),
    /// C2' mode of every opening: 0 (open) or 7 (private).
    pub mode: u8,
    pub hiding: HidingPolicy,
    pub token_ids: bool,
    /// Mode 0: the root the auditor recomputed from the public weights.
    pub model_root: Option<[u8; 32]>,
    /// Mode 0: the boundary root the auditor recomputed (`BR14`'s pin).
    pub boundary_root: Option<[u8; 32]>,
    /// The auditor's `V4Pins` (fields of both root records, mode, shape);
    /// the route always sets them, unit tests may leave them out.
    pub pins: Option<zkml_verifier::expectation::V4Pins>,
}

/// The registered proof-end layout of `(B, S, L)`: model and boundary.
pub fn pe_layout(shape: (u32, u32, u32)) -> Option<((u32, u32), (u32, u32))> {
    pe_shapes(shape)
}

impl V4Stmt {
    pub fn layers(&self) -> u32 {
        self.shape.2
    }

    pub fn n_g(&self) -> u16 {
        self.sv.n_g.unwrap_or(0)
    }

    /// The statement screen, before any event; the first refusal by name.
    pub fn screen(&self) -> Result<((u32, u32), (u32, u32)), Refused> {
        let st = |w: &str| no(V4Site::Statement, w);
        let v = self.sv.stmt_version;
        if v == STMT_V125 {
            return st(NAME_V2_RETIRED);
        }
        if let Some(name) = zkml_verifier::fasr_next::dev_refusal(v) {
            return st(name);
        }
        if zkml_verifier::fasr_next::base_version(v) != STMT_V14 {
            return st(&format!("statement version {v} does not take the version-4 entry"));
        }
        self.sv.screen().map_err(|w| Refused { site: V4Site::Statement, why: w.into() })?;
        if self.sv.field_id != FIELD_GL3 || self.sv.sb13.is_none() {
            return st("version 4 is GF(p^3) with its statement block");
        }
        let facts = Facts14 {
            version: v,
            design: self.design,
            hiding: self.hiding,
            token_ids: self.token_ids,
            n_g: self.n_g(),
            layers: self.layers(),
            c2p_mode: self.mode,
            silu: SiluArmFacts::default(),
            port_ligero: false,
        };
        s14::screen(&facts).map_err(|r| Refused { site: V4Site::Statement, why: r.name().into() })?;
        // 0xF8/0xF9 name the composed step; this verifier takes section designs.
        if self.design.is_some_and(|d| zkml_verifier::fasr_next::is_m1_step_design(d.0)) {
            return st("design 0xF8/0xF9 is a step design, not a section design");
        }
        if self.hiding.weights() && self.sv.sb13.as_ref().is_some_and(|b| b.weights_sha256 != [0u8; 32]) {
            return st(NAME_WEIGHT_HASH);
        }
        if self.mode != MODE_OPEN && self.mode != MODE_H1K3E {
            return st(&format!("C2' mode {} is not 0 or 7", self.mode));
        }
        // on the file route mode comes from this bit: the pin check below binds
        if self.hiding.weights() != (self.mode == MODE_H1K3E) {
            return st(NAME_PROFILE_MODE);
        }
        if self.mode == MODE_OPEN && self.model_root.is_none() {
            return st(NAME_NO_PIN);
        }
        let Some(pe) = bwd::pe_layout_for(self.shape, self.design) else {
            let (b, s, l) = self.shape;
            return st(&format!("{NAME_LAYOUT}: PE({b}, {s}, {l})"));
        };
        if self.bwd() && !bwd::bwd_shape_ok(self.shape) {
            let (b, s, l) = self.shape;
            return st(&format!("{}: PE({b}, {s}, {l})", bwd::NAME_BWD_SHAPE));
        }
        if self.bwd() && self.mode != MODE_H1K3E {
            return st(bwd::NAME_BWD_MODE);
        }
        if self.mode == MODE_H1K3E && !pe_mode7_ok(self.shape) {
            return st(NAME_PE_MODE7);
        }
        if self.mode == MODE_OPEN && self.boundary_root.is_none() {
            return st(NAME_NO_PIN);
        }
        if let Some(p) = &self.pins {
            if p.mode != self.mode {
                return st(NAME_PROFILE_MODE);
            }
            if p.shape != self.shape {
                return st(NAME_PIN_SHAPE);
            }
            let fields = |r: &RootRecord, (log_n, log_m): (u32, u32)| (r.log_n, r.log_m, r.mode) == (log_n, log_m, self.mode);
            if !fields(&p.model, pe.0) || !fields(&p.boundary, pe.1) {
                return st(s14::NAME_ROOT_FIELDS);
            }
        }
        Ok(pe)
    }

    /// The `SB14` bytes (first event on `t`); row 12 is the design in force
    /// (`0xB8`/`0xB9` for chained bwd, `0x38` for Stage A bwd, else `0x18`).
    pub fn sb14(&self) -> Vec<u8> {
        let row12 = if self.chain_design() {
            self.design.map_or(s14::DESIGN_M1_CHAIN, |d| d.0)
        } else if self.bwd() {
            s14::DESIGN_M1
        } else {
            s14::DESIGN_V14
        };
        s14::sb14_bytes_vd(self.sv.sb13.as_ref().expect("screened"), self.n_g(), self.sv.stmt_version, row12)
    }

    /// The statement's design is an M1 step (`0x38` Stage A or `0xB8`/`0xB9` chained).
    pub fn bwd(&self) -> bool {
        self.design.is_some_and(|d| d.0 == s14::DESIGN_M1 || zkml_verifier::fasr_next::is_m1_chain_design(d.0))
    }

    /// The statement's design is the chained step (`full,c2p,bwd,chain`, `0xB8`/`0xB9`).
    pub fn chain_design(&self) -> bool {
        self.design.is_some_and(|d| zkml_verifier::fasr_next::is_m1_chain_design(d.0))
    }

    /// The slot options of the statement's design ([`bwd::bwd_opts`]).
    pub fn pe_opts(&self) -> cv::v4::PeOpts {
        bwd::bwd_opts(self.design)
    }

    /// The proof-end statement of this layout and mode.
    pub fn end_statement(&self, model: (u32, u32), boundary: (u32, u32)) -> Statement {
        Statement::proof_end_at(model, boundary, self.mode)
    }
}

// ---- container 8 (11.7 (b), V-M1)

/// A parsed format-8 section; nothing of it has been absorbed.
pub struct F6 {
    pub n_g: u16,
    pub entries: Vec<FullSection>,
    pub model_root: [u8; 32],
    pub boundary_root: [u8; 32],
    pub mask_root: Option<[u8; 32]>,
    pub end_wire: Vec<u8>,
}

/// V-M1: parse every part before any event; refuse by name.
pub fn parse_f6(b: &[u8], st: &V4Stmt) -> Result<F6, Refused> {
    parse_f6_ex(b, st).map(|(f, _)| f)
}

/// [`parse_f6`] and, for a bwd statement only, the backward section after
/// the `O_end` wire: `u64 len` and the `tv::m1_bwd_section` bytes.
pub fn parse_f6_ex(b: &[u8], st: &V4Stmt) -> Result<(F6, Option<Vec<u8>>), Refused> {
    let sh = |w: String| no::<(F6, Option<Vec<u8>>)>(V4Site::Shape, w);
    let bad = |e| Refused { site: V4Site::Shape, why: format!("undecodable: {e:?}") };
    let mut r = Reader::new(b);
    let fmt = r.u32().map_err(bad)?;
    if fmt != FORMAT_V4 {
        return sh(format!("{NAME_FORMAT}: format {fmt}"));
    }
    let count = r.u64().map_err(bad)?;
    if count == 0 || count > MAX_LAYERS || count != u64::from(st.layers()) {
        return sh(format!("{NAME_COUNT}: {count} entries, statement L = {}", st.layers()));
    }
    let ng = r.take(2).map_err(bad)?;
    let n_g = u16::from_le_bytes([ng[0], ng[1]]);
    if n_g != st.n_g() {
        return sh(format!("{NAME_SCHEDULE}: header n_g {n_g}, statement {}", st.n_g()));
    }
    let mut entries = Vec::with_capacity(count as usize);
    for want in 0..count as u32 {
        let l = r.u32().map_err(bad)?;
        if l != want {
            return sh(format!("{NAME_ORDER}: entry {want} carries layer {l}"));
        }
        let f = r.u32().map_err(bad)?;
        if f != FULL_VERSION_C2P {
            return sh(format!("{NAME_FORMAT}: layer {l} entry format {f}"));
        }
        let s = get_full_v4_body_m(&mut r, st.mode == MODE_H1K3E).map_err(bad)?;
        if !s.roots.is_empty() || !s.opens.is_empty() {
            return sh(format!("{NAME_PORT_LIGERO}: layer {l}"));
        }
        entries.push(s);
    }
    let model_root = r.arr32().map_err(bad)?;
    let boundary_root = r.arr32().map_err(bad)?;
    let tail = &b[b.len() - r.remaining()..];
    let len_at = |at: usize| tail.get(at..at + 8).map(|x| u64::from_le_bytes(x.try_into().expect("8 B")));
    let fits = |at: usize| tail.len().checked_sub(at + 8).is_some_and(|k| len_at(at) == Some(k as u64));
    if st.mode == MODE_H1K3E && fits(0) && !fits(32) {
        return sh(format!("{NAME_MASK_ROOT}: no mask root under a mode-7 statement"));
    }
    if st.mode == MODE_OPEN && fits(32) && !fits(0) {
        return sh(format!("{NAME_MASK_ROOT}: a mask root under a mode-0 statement"));
    }
    let mask_root = if st.mode == MODE_H1K3E { Some(r.arr32().map_err(bad)?) } else { None };
    let n = r.u64().map_err(bad)?;
    if n > r.remaining() as u64 {
        return sh(format!("{NAME_LEFT}: wire_len {n} exceeds the {} bytes left", r.remaining()));
    }
    let end_wire = r.take(n as usize).map_err(bad)?.to_vec();
    let tail = if st.bwd() {
        let Ok(n) = r.u64() else {
            return sh(format!("{}: no backward section after the O_end wire", bwd::NAME_BWD_PAYLOAD));
        };
        if n > r.remaining() as u64 {
            return sh(format!("{}: length {n} exceeds the {} bytes left", bwd::NAME_BWD_PAYLOAD, r.remaining()));
        }
        Some(r.take(n as usize).map_err(bad)?.to_vec())
    } else {
        None
    };
    if r.remaining() != 0 {
        return sh(format!("{NAME_LEFT}: {} bytes after the O_end wire", r.remaining()));
    }
    if let (MODE_OPEN, Some(pin)) = (st.mode, st.model_root) {
        if pin != model_root {
            return no(V4Site::Statement, NAME_MODEL_ROOT);
        }
    }
    if let (MODE_OPEN, Some(pin)) = (st.mode, st.boundary_root) {
        if pin != boundary_root {
            return no(V4Site::Statement, NAME_BOUNDARY_ROOT);
        }
    }
    Ok((F6 { n_g, entries, model_root, boundary_root, mask_root, end_wire }, tail))
}

/// The layer entries of a container 8 (the in-process check of the prover):
/// no statement screen and no check of the tail, which `parse_f6` does.
pub fn decode_f6_entries(b: &[u8]) -> Result<Vec<FullSection>, String> {
    let bad = |e| format!("container 8: undecodable: {e:?}");
    let mut r = Reader::new(b);
    if r.u32().map_err(bad)? != FORMAT_V4 {
        return Err(format!("{NAME_FORMAT}"));
    }
    let count = r.u64().map_err(bad)?;
    if count == 0 || count > MAX_LAYERS {
        return Err(format!("{NAME_COUNT}: {count} entries"));
    }
    r.take(2).map_err(bad)?;
    let mut out = Vec::with_capacity(count as usize);
    for want in 0..count as u32 {
        if r.u32().map_err(bad)? != want || r.u32().map_err(bad)? != FULL_VERSION_C2P {
            return Err(format!("{NAME_ORDER}: entry {want}"));
        }
        let mode7 = crate::skel::c2p_mode() == MODE_H1K3E;
        out.push(get_full_v4_body_m(&mut r, mode7).map_err(bad)?);
    }
    Ok(out)
}

/// Writer of [`parse_f6`] (tests build proofs with it).
#[cfg(any(test, feature = "test-support"))]
pub fn put_f6(f: &F6) -> Vec<u8> {
    let es: Vec<&FullSection> = f.entries.iter().collect();
    put_f6_refs(f.n_g, &es, &f.model_root, &f.boundary_root, f.mask_root.as_ref(), &f.end_wire)
}

/// The container 8 bytes of a version-4 proof (11.7 (b)), without the
/// trailer: `u32 8, u64 count, u16 n_g`, per layer `u32 l` and its section 4,
/// then `MR14`'s root, `BR14`'s root, the mask root (mode 7) and the `O_end`
/// wire with its `u64` length.
#[cfg(any(test, feature = "test-support"))]
pub fn put_f6_refs(
    n_g: u16,
    entries: &[&FullSection],
    model_root: &[u8; 32],
    boundary_root: &[u8; 32],
    mask_root: Option<&[u8; 32]>,
    end_wire: &[u8],
) -> Vec<u8> {
    use zkml_verifier::wire;
    let mut w = Vec::new();
    wire::put_u32(&mut w, FORMAT_V4);
    wire::put_u64(&mut w, entries.len() as u64);
    w.extend_from_slice(&n_g.to_le_bytes());
    for (l, s) in entries.iter().enumerate() {
        wire::put_u32(&mut w, l as u32);
        crate::skel::full::put_full_v4(&mut w, s);
    }
    w.extend_from_slice(model_root);
    w.extend_from_slice(boundary_root);
    if let Some(m) = mask_root {
        w.extend_from_slice(m);
    }
    wire::put_u64(&mut w, end_wire.len() as u64);
    w.extend_from_slice(end_wire);
    w
}

// ---- the chains

/// What the verifier absorbs on `t` and reads back from it.
pub trait TChain {
    fn absorb_bytes(&mut self, b: &[u8]);
    fn digest(&self) -> [u8; 32];
}

impl TChain for Transcript {
    fn absorb_bytes(&mut self, b: &[u8]) {
        Transcript::absorb_bytes(self, b)
    }
    fn digest(&self) -> [u8; 32] {
        Transcript::digest(self)
    }
}

/// Parameter digest of `C_end`: `t`'s digest and the proof-end statement.
pub fn end_param_digest(t: &[u8; 32], st: &Statement, p: &Params) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    h.update(PD_END);
    h.update(t);
    h.update(&st.layer.to_le_bytes());
    h.update(&[st.mode]);
    for s in &st.shapes {
        for v in [s.log_n, s.log_m, s.oracle] {
            h.update(&v.to_le_bytes());
        }
    }
    for v in [p.rate0, p.rate_tail, p.fold, p.final_log, p.sec_bits, p.ood] {
        h.update(&v.to_le_bytes());
    }
    *h.finalize().as_bytes()
}

/// `C_end` (11.4 (f)), created like `C_l`: spec 2.2 init at version 4 with
/// the statement's hiding byte, then the `global/statement` frame (`SB14`).
pub fn end_chain(t: &[u8; 32], st: &Statement, p: &Params, hiding: u8, sb14: &[u8]) -> Blake3Chain {
    let pd = end_param_digest(t, st, p);
    let mut c = Blake3Chain::new_versioned(u32::from(STMT_V14), FULL_LABEL, hiding, FIELD_GF3, &pd);
    c.absorb(GLOBAL_STATEMENT, sb14);
    c
}

// ---- the slots of oracles 5 and 6 (11.4 (b), (c), (l))

/// 1 per-column slot: its oracle, name, first cell and `log2` of its cells.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slot {
    pub oracle: u32,
    pub name: String,
    pub offset: u64,
    pub log_size: u32,
}

/// Lay out slots in decreasing size, ties in listed order, no gap (each
/// slot is aligned to its size because the sizes do not grow).
fn lay_out(oracle: u32, listed: Vec<(String, u32)>) -> Vec<Slot> {
    let mut v: Vec<(usize, String, u32)> = listed.into_iter().enumerate().map(|(i, (n, l))| (i, n, l)).collect();
    v.sort_by(|a, b| b.2.cmp(&a.2).then(a.0.cmp(&b.0)));
    let mut at = 0u64;
    v.into_iter()
        .map(|(_, name, log_size)| {
            let s = Slot { oracle, name, offset: at, log_size };
            at += 1u64 << log_size;
            s
        })
        .collect()
}

/// The model slots of `L` layers (11.4 (b)): embedding, unembedding (`2^28`
/// each), then `gate_l, up_l, down_l` (`2^24`), `wq_l, wo_l` (`2^22`),
/// `wk_l, wv_l` (`2^20`), layer-major.
pub fn model_slots(l_count: u32) -> Vec<Slot> {
    let mut v = vec![("embedding".to_string(), 28), ("unembedding".to_string(), 28)];
    for (names, log) in [(["gate", "up", "down"].as_slice(), 24u32), (["wq", "wo"].as_slice(), 22), (["wk", "wv"].as_slice(), 20)] {
        for l in 0..l_count {
            v.extend(names.iter().map(|n| (format!("{n}_{l}"), log)));
        }
    }
    lay_out(ORACLE_MODEL, v)
}

/// Model slots for any registered proof-end shape `PE(1, S, L)` (1B or Llama Nano 8M).
pub fn model_slots_for(shape: (u32, u32, u32)) -> Vec<Slot> {
    let (_, s, l_count) = shape;
    if matches!(s, 256 | 8192) {
        let mut v = vec![("embedding".to_string(), 20), ("unembedding".to_string(), 20)];
        for (names, log) in [(["gate", "up", "down"].as_slice(), 18u32), (["wq", "wo"].as_slice(), 16), (["wk", "wv"].as_slice(), 14)] {
            for l in 0..l_count {
                v.extend(names.iter().map(|n| (format!("{n}_{l}"), log)));
            }
        }
        return lay_out(ORACLE_MODEL, v);
    }
    model_slots(l_count)
}

/// [`model_slots_for`] at the slot options `o`: with gains (Nano only) the
/// norm gains follow the weights, `attn_norm_l, mlp_norm_l` per layer then
/// `final_norm` (`2^8` each), so no weight slot moves.
pub fn model_slots_opts(shape: (u32, u32, u32), o: cv::v4::PeOpts) -> Vec<Slot> {
    let mut v = model_slots_for(shape);
    let Some(g) = cv::v4::PeGeo::of_shape(shape).filter(|g| g.nano && o.gains) else {
        return v;
    };
    let mut at = v.last().map_or(0, |s| s.offset + (1u64 << s.log_size));
    let mut put = |name: String| {
        v.push(Slot { oracle: ORACLE_MODEL, name, offset: at, log_size: g.n_model });
        at += 1u64 << g.n_model;
    };
    for l in 0..g.layers {
        put(format!("attn_norm_{l}"));
        put(format!("mlp_norm_{l}"));
    }
    put("final_norm".to_string());
    v
}

/// Boundary slots for any registered proof-end shape `PE(1, S, L)` (1B or Llama Nano 8M).
pub fn boundary_slots_for(shape: (u32, u32, u32)) -> Option<Vec<Slot>> {
    boundary_slots_opts(shape, cv::v4::PeOpts::FWD)
}

/// [`boundary_slots_for`] at the slot options `o` (the backward slots move
/// every forward slot below them).
pub fn boundary_slots_opts(shape: (u32, u32, u32), o: impl Into<cv::v4::PeOptsEx>) -> Option<Vec<Slot>> {
    let (_, s, l_count) = shape;
    Some(
        cv::v4::boundary_slot_table_opts(s, l_count, o)?
            .into_iter()
            .map(|x| Slot { oracle: ORACLE_BOUNDARY, name: x.name, offset: x.offset, log_size: x.log_size })
            .collect(),
    )
}

#[cfg(feature = "field_k3")]
struct NanoBackwardEndRead {
    column: (u32, u64, u32),
    activity: Option<(u32, u64, u32)>,
    evaluations: usize,
    pad: u64,
}

#[cfg(feature = "field_k3")]
fn nano_backward_end_reads(
    shape: (u32, u32, u32), opts: cv::v4::PeOptsEx, full: bool, with_activity: bool,
) -> Result<Vec<NanoBackwardEndRead>, Refused> {
    use crate::tv::{
        b3_ce_denom::CE_DENOM_BR14_HOME, b3_hn1_bridge::HN1_MODEL_HOME, b3_hn2_bridge::HN2_BR14_HOME,
        b3_interlayer_handoff::{INTERLAYER_VALUES, LINKS, LinkPart, LinkSide, link_activity_column, link_br14_home, link_column},
    };

    let (batch, seq, layers) = shape;
    if (batch, seq, layers) != (1, 256, LINKS + 1) || opts != cv::v4::PeOpts::M1_BWD_CHAIN {
        return no(V4Site::Shape, "Nano backward joins require the 256-token chained layout");
    }
    let missing = || Refused { site: V4Site::Shape, why: "missing Nano backward join column".into() };
    let boundary = boundary_slots_opts(shape, opts).ok_or_else(missing)?;
    let unembedding = model_slots_opts(shape, opts.pe).into_iter()
        .find(|s| s.name == "unembedding").ok_or_else(missing)?;
    let read = |s: &Slot, evaluations, pad| NanoBackwardEndRead {
        column: (s.oracle, s.offset, s.log_size), activity: None, evaluations, pad,
    };
    let row_scale_name = format!("rowscale_vec_{}", 2 * layers);
    let row_scale = boundary.iter().find(|s| s.name == row_scale_name).ok_or_else(missing)?;
    let mut expected = Vec::with_capacity(if full { 3 + INTERLAYER_VALUES } else { 2 });
    expected.extend([read(&unembedding, 1, HN1_MODEL_HOME), read(row_scale, 1, HN2_BR14_HOME)]);
    if full {
        let ce = boundary.iter().find(|s| s.name == "ce_denom").ok_or_else(missing)?;
        expected.push(read(ce, 2, CE_DENOM_BR14_HOME));
        for consumer in 0..LINKS {
            for side in LinkSide::ALL {
                for part in LinkPart::ALL {
                    let s = link_column(consumer, part)?;
                    let activity = if with_activity && part == LinkPart::Exponent {
                        let flag = link_activity_column(consumer)?;
                        Some((flag.oracle, flag.offset, flag.log_size))
                    } else {
                        None
                    };
                    expected.push(NanoBackwardEndRead {
                        column: (s.oracle, s.offset, s.log_size),
                        activity,
                        evaluations: 1,
                        pad: link_br14_home(consumer, side, part)?,
                    });
                }
            }
        }
    }
    Ok(expected)
}

#[cfg(feature = "field_k3")]
fn checked_nano_backward_end_joins(
    shape: (u32, u32, u32), opts: cv::v4::PeOptsEx, full: bool, with_activity: bool,
    mut claims: Vec<crate::fasr_next::msc::LinClaim<crate::goldilocks::Ext>>,
) -> Result<Vec<LinClaim>, Refused> {
    use ark_ff::{One, Zero};
    use crate::fasr_next::msc::{OpeningKind, check_forms_in};
    use crate::goldilocks::Ext as E;

    let expected = nano_backward_end_reads(shape, opts, full, with_activity)?;
    if claims.len() != expected.len() {
        return no(V4Site::Input, "wrong Nano backward proof-end join count");
    }
    claims.sort_by_cached_key(crate::fasr_next::msc::LinClaim::encode);
    if check_forms_in(OpeningKind::End, &claims).is_none() {
        return no(V4Site::Input, "invalid Nano backward proof-end join forms");
    }
    for read in expected {
        let pad = bwd::home_term(ORACLE_BOUNDARY, read.pad, E::one())?;
        let right_claim = |claim: &&crate::fasr_next::msc::LinClaim<E>| {
            let is_pad = |t: &crate::fasr_next::msc::LinTerm<E>| {
                (t.oracle, t.offset, t.log_size) == (pad.oracle, pad.offset, pad.log_size) && t.point == pad.point
            };
            let is_column = |t: &crate::fasr_next::msc::LinTerm<E>| {
                (t.oracle, t.offset, t.log_size) == read.column
            };
            let activity_ok = read.activity.is_none_or(|activity| {
                let flag = claim.terms.iter().find(|t| (t.oracle, t.offset, t.log_size) == activity);
                let exponent = claim.terms.iter().find(|t| is_column(t));
                flag.zip(exponent).is_some_and(|(flag, exponent)| flag.point == exponent.point)
            });
            claim.terms.len() == read.evaluations + 1 + usize::from(read.activity.is_some())
                && claim.terms.iter().all(|t| !t.coef.is_zero() && t.point.len() == t.log_size as usize)
                && claim.terms.iter().filter(|t| is_pad(t)).count() == 1
                && claim.terms.iter().filter(|t| is_column(t)).count() == read.evaluations
                && activity_ok
        };
        if claims.iter().filter(right_claim).count() != 1 {
            return no(V4Site::Input, format!("Nano backward proof-end join does not read its assigned column and pad {}", read.pad));
        }
    }
    claims.iter().map(crate::tv::m1_bwd_chain::head_b3::head_b3_gf).collect()
}

#[cfg(all(test, feature = "field_k3"))]
mod nano_backward_end_join_tests {
    use super::*;
    use crate::fasr_next::c2p_verify::verify::{SETTLED, schedule_end};
    use crate::fasr_next::msc::{LinClaim, LinTerm};
    use crate::goldilocks::Ext as E;
    use crate::tv::b3_ce_denom::CeDenomContext;
    use crate::tv::b3_interlayer_handoff::{
        LINKS, LinkPart, LinkSide, link_claims, link_opening, link_opening_with_activity,
    };
    use crate::tv::m1_bwd_chain::{head_b3::head_b3_layout, layers_b3::layers_b3_layout_ops};

    #[test]
    fn nano_backward_end_joins_use_a_separate_private_inventory() {
        let shape = (1, 256, 8);
        let opts = cv::v4::PeOpts::M1_BWD_CHAIN;
        let heads = nano_backward_end_reads(shape, opts, false, false).unwrap();
        let mut claims: Vec<_> = heads.iter().map(|s| {
            let (oracle, offset, log_size) = s.column;
            LinClaim {
                terms: vec![
                    LinTerm { oracle, offset, log_size, point: vec![E::from(3u64); log_size as usize], coef: E::from(1u64) },
                    bwd::home_term(ORACLE_BOUNDARY, s.pad, E::from(5u64)).unwrap(),
                ],
                value: E::from(7u64),
            }.canonical()
        }).collect();
        assert_eq!(checked_nano_backward_end_joins(shape, opts, false, false, claims.clone()).unwrap().len(), 2);

        let ctx = CeDenomContext { step: [1; 32], br14: [2; 32], head_roots: [[3; 32], [4; 32]] };
        let head = head_b3_layout(24, vec![1; 256]).unwrap();
        claims.push(ctx.claims(&head, E::from(11u64)).unwrap().end);
        let mut layouts = Vec::new();
        for layer in 0..shape.2 {
            layouts.push(layers_b3_layout_ops(layer, &[1; 1024], [9, 9]).unwrap());
        }
        let mut with_activity = claims.clone();
        for consumer in 0..LINKS {
            for (side, layer) in [(LinkSide::Producer, consumer + 1), (LinkSide::Consumer, consumer)] {
                for part in LinkPart::ALL {
                    let opening = link_opening(&ctx.step, &ctx.br14, &[[5; 32]; 3], consumer, side, part, E::from(13u64)).unwrap();
                    claims.push(link_claims(&layouts[layer as usize], &opening).unwrap().1);
                    let extended = link_opening_with_activity(
                        &ctx.step, &ctx.br14, &[[5; 32]; 3], consumer, side, part, E::from(13u64),
                    ).unwrap();
                    with_activity.push(link_claims(&layouts[layer as usize], &extended).unwrap().1);
                }
            }
        }
        assert!(checked_nano_backward_end_joins(shape, opts, true, true, claims.clone()).is_err());
        let legacy = checked_nano_backward_end_joins(shape, opts, true, false, claims).unwrap();
        let joined = checked_nano_backward_end_joins(shape, opts, true, true, with_activity).unwrap();
        assert_eq!(legacy.len(), 31);
        assert_eq!(joined.len(), 31);
        let commitments: Vec<_> = [
            (ORACLE_MODEL, 26, 6),
            (ORACLE_BOUNDARY, 25, 3),
            (ORACLE_END_MASK, 23, 1),
        ].iter().map(|&(oracle, log_n, log_m)| Commitment {
            root: [oracle as u8; 32], log_n, log_m, layer: END_LAYER_FIELD, oracle, mode: MODE_H1K3E,
        }).collect();
        schedule_end(&SETTLED, &commitments, &[Vec::new(), Vec::new(), Vec::new()], &joined).unwrap();
    }
}

/// The boundary slots of `PE(1, S, L)` (11.4 (c), (l)): `x0` (`S x 2^11`),
/// the row-scale multiplicities (`2^19`), the MSC slot (`2^18`), 5 logit-row
/// columns (`2^17`), the logit-limb multiplicities (`2^15`) and `2L + 1`
/// row-scale vectors (`2^ceil(log2 S)`), decreasing size, ties listed order.
pub fn boundary_slots(s: u32, l_count: u32) -> Option<Vec<Slot>> {
    let ls = u32::BITS - s.checked_sub(1)?.leading_zeros();
    let mut v = vec![("x0".to_string(), ls + 11), ("rowscale_mult".to_string(), 19), ("msc".to_string(), 18)];
    v.extend((0..5).map(|j| (format!("logit_col_{j}"), 17)));
    v.push(("logit_limb_mult".to_string(), 15));
    v.extend((0..2 * l_count + 1).map(|j| (format!("rowscale_vec_{j}"), ls)));
    Some(lay_out(ORACLE_BOUNDARY, v))
}

/// The mode-7 pad slot of data oracle `oracle` (P = pcs::pad_coeffs_e(oracle) rows of 2^log_m).
pub fn pad_slot(oracle: u32, log_n: u32, log_m: u32) -> Option<(u64, u64)> {
    let top = 1u64.checked_shl(log_n)?;
    let rows = 1u64.checked_shl(log_m).filter(|_| log_m < 64)?;
    let pads = (crate::fasr_next::c2p::pcs::pad_coeffs_e(oracle) as u64).checked_mul(rows)?;
    Some((top.checked_sub(pads)?, top))
}

// ---- the claim sink `Lambda` (11.4 (g), O-D4)

/// The verifier's own claims on oracles 5 and 6, in producer order.
#[derive(Clone, Debug, Default)]
pub struct Lambda {
    pub model: Vec<Claim>,
    pub boundary: Vec<Claim>,
    pub lin: Vec<LinClaim>,
}

impl Lambda {
    pub fn len(&self) -> usize {
        self.model.len() + self.boundary.len() + self.lin.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// ---- the C2' doors

/// Which C2' entry the driver calls: the statement doors of record, or
/// (tests) RPCS-V's test doors at a small layout or the KAT `Params`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Doors {
    Record,
    /// The registered Nano training layout under the DEV statement policy.
    /// Its layer geometry is derived from the screened Nano statement.
    TrainingDev,
    #[cfg(any(test, feature = "test-support"))]
    TestShapes,
    #[cfg(any(test, feature = "test-support"))]
    Kat,
}

/// D2M's record of 1 deferred layer, from RPCS-V's (2 authors, 1 E1).
fn d2m_rec(r: &DeferRecord) -> DeferRec {
    let t1 = r
        .commitments()
        .iter()
        .map(|c| T1Rec { root: c.root, log_n: c.log_n, log_m: c.log_m, layer: c.layer, oracle: c.oracle, mode: c.mode })
        .collect();
    DeferRec { layer: r.layer(), t1, r: r.r().to_vec(), alpha: r.alpha(), v: r.v() }
}

// ---- the driver

/// Proof-level order on `t` (O-D1): `SB14`, `MR14`, P1, `BR14`, then P2.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Head {
    Init,
    Sb14,
    Mr14,
    Br14,
    /// Open profile only (E-14): the row scales are bound on `t`.
    Rs14,
}

#[cfg(feature = "field_k3")]
struct ForwardJoinOpenings<const N: usize> {
    backward: Vec<LinClaim>,
    forward: [Option<LinClaim>; N],
}

/// The version-4 verifier of 1 proof. Built only after the screen and the
/// format-8 parse pass, so nothing has been absorbed when either refuses.
pub struct V4Verifier {
    pub st: V4Stmt,
    pub f6: F6,
    /// Each layer's C2' wire, moved out of its section entry.
    wires: Vec<Vec<u8>>,
    model: (u32, u32),
    boundary: (u32, u32),
    head: Head,
    sched: Sched,
    c2s: C2pSchedule,
    store: DeferStore,
    recs: Vec<Option<DeferRecord>>,
    /// `l_b` and its prefix length, between its prefix and its group end.
    due: Option<(u32, usize)>,
    ledger: OpenLedger,
    lambda: Lambda,
    #[cfg(feature = "field_k3")]
    br14_wgrad_end: Option<Vec<LinClaim>>,
    #[cfg(feature = "field_k3")]
    br14_gradient_bridge: Vec<LinClaim>,
    #[cfg(feature = "field_k3")]
    br14_backward_joins: Vec<LinClaim>,
    #[cfg(feature = "field_k3")]
    br14_extended_backward_joins: Vec<LinClaim>,
    #[cfg(feature = "field_k3")]
    br14_attention_numerators: Option<ForwardJoinOpenings<{ crate::tv::b3_attention_numerator::NUMERATOR_HEADS }>>,
    #[cfg(feature = "field_k3")]
    br14_a17_scales: Vec<LinClaim>,
    #[cfg(feature = "field_k3")]
    br14_gnf_a17: Vec<LinClaim>,
    #[cfg(feature = "field_k3")]
    require_br14_gnf_a17: bool,
    #[cfg(feature = "field_k3")]
    x0_frac_policy: Option<(u32, u32)>,
    #[cfg(feature = "field_k3")]
    br14_x0_frac: Option<LinClaim>,
    #[cfg(feature = "field_k3")]
    br14_layer_row_scales: Vec<LinClaim>,
    #[cfg(feature = "field_k3")]
    br14_mlp_up: Option<ForwardJoinOpenings<{ crate::tv::b3_mlp_up::UP_VALUES }>>,
    end_done: bool,
    #[cfg(feature = "field_k3")]
    b3_forward_operands: Option<(std::collections::BTreeMap<u32, Vec<LinClaim>>, usize)>,
    #[cfg(feature = "field_k3")]
    b2_silu_prime_opened: Option<usize>,
    doors: Doors,
    /// The RS14 copy (open profile): final, attention and MLP row scales.
    rs14: Option<RsCopy>,
    /// Layer T2 linear claims the verifier derived (d0 D20) with the slot
    /// groups (D14, D17), set by the driver before the layer's finish.
    layer_lin: Option<(u32, Vec<LinClaim>, Vec<crate::fasr_next::msc::TieItem>, usize)>,
    /// The backward section of a bwd statement, decoded and screened.
    #[cfg(feature = "field_k3")]
    bwd_payload: Option<crate::tv::m1_bwd_section::M1BwdPayload>,
    /// The chained backward section (`TVBWDCH2`), decoded and screened.
    #[cfg(feature = "field_k3")]
    bwd_chain: Option<crate::tv::m1_bwd_section::M1BwdChainPayload>,
    /// The section is the chained one: the layout is `PeOpts::M1_BWD_CHAIN`.
    chain: bool,
    /// Each chained layer's backward claims and slot items, from the chained
    /// section; its finish opens them with the forward list.
    bwd_layers: std::collections::BTreeMap<u32, BwdOpen>,
    /// Backward claims opened on the layer C2' so far.
    bwd_opened: usize,
    /// Chained O_end backward mask frames for final CopyTie verification across complete `Lambda`.
    #[cfg(feature = "field_k3")]
    bwd_o6_frame: Option<(bwd::DsFrames, Vec<crate::fasr_next::msc::TieReads>)>,
    /// Each chained layer's forward-point ties, set before its finish.
    fwd_ties: std::collections::BTreeMap<u32, FwdTies>,
    #[cfg(feature = "field_k3")]
    normed_p4: crate::tv::b3_normed_operands::P4Openings,
    normed_p4_opened: usize,
    /// Forward-point tie claims opened on the layer C2' and the layers that carried them.
    fwd_tied: (usize, usize),
}

/// A chained layer's backward claims (oracle 1) and the slot items they read
/// (cells above the layer slot base).
pub type BwdOpen = (Vec<LinClaim>, Vec<crate::fasr_next::msc::TieItem>);

/// A chained layer's forward-point ties: oracle-1 singles on backward
/// columns at forward points (forward values), and 2-term copy claims of
/// value 0 between a committed forward column and a backward column.
pub type FwdTies = (Vec<Claim>, Vec<LinClaim>);

/// The opened claims of a chained layer with its forward-point ties, after
/// [`with_bwd`]: the singles join the oracle-1 list, the copies the linear list.
fn with_fwd_ties(
    l: u32,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    lin: Vec<LinClaim>,
    n_lin: usize,
    ties: Option<&FwdTies>,
) -> Result<(Vec<Vec<Claim>>, Vec<LinClaim>, usize), Refused> {
    let Some((singles, copies)) = ties else {
        return Ok((claims.to_vec(), lin, n_lin));
    };
    let main = crate::resident::reduce::masked_port::ORACLE_LAYER_MAIN;
    let Some(i) = cs.iter().position(|c| c.oracle == main).filter(|&i| i < claims.len()) else {
        return no(V4Site::Input, format!("{NAME_CHAIN_FWD_TIE}: layer {l} has no oracle-1 list"));
    };
    let mut out = claims.to_vec();
    out[i].extend(singles.iter().cloned());
    let mut all = lin;
    all.extend(copies.iter().cloned());
    Ok((out, cv::verify::canonical_lin(&all), n_lin + copies.len()))
}

/// The opened list of a chained layer: the forward list `fwd` (canonical,
/// already bound to its closings) and the backward list, in T2 order, the
/// items of both, and the count of both schedules.
fn with_bwd(
    l: u32,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    fwd: &[LinClaim],
    fwd_items: &[crate::fasr_next::msc::TieItem],
    n_fwd: usize,
    bwd: Option<&BwdOpen>,
) -> Result<(Vec<LinClaim>, Vec<crate::fasr_next::msc::TieItem>, usize), Refused> {
    let Some((b, b_items)) = bwd else {
        return Ok((fwd.to_vec(), fwd_items.to_vec(), n_fwd));
    };
    let main_idx = cs
        .iter()
        .position(|c| c.oracle == crate::resident::reduce::masked_port::ORACLE_LAYER_MAIN)
        .ok_or_else(|| Refused { site: V4Site::Input, why: format!("{NAME_CHAIN_LAYER_OPEN}: layer {l} has no oracle-1 commitment") })?;
    let slot = crate::fasr_next::msc::layer_slot(cs[main_idx].log_n)
        .ok_or_else(|| Refused { site: V4Site::Input, why: format!("{NAME_CHAIN_LAYER_OPEN}: layer {l} has no oracle-1 slot") })?;
    bwd::layer_bwd_hygiene(b, slot).map_err(|why| Refused { site: V4Site::Input, why: format!("layer {l}: {why}") })?;
    // P1-2: every forward oracle-1 single/linear data claim must be disjoint from every backward column
    // span (and strictly below the backward column base on a Nano oracle at LAYER_FWD_DATA_NANO).
    let bwd_cols: Vec<(u64, u64)> = b
        .iter()
        .flat_map(|lc| &lc.terms)
        .filter(|t| t.offset < slot.0 || t.offset >= slot.1)
        .map(|t| (t.offset, t.offset.saturating_add(1u64 << t.log_size)))
        .collect();
    if !bwd_cols.is_empty() {
        let bwd_min = bwd_cols.iter().map(|&(lo, _)| lo).min().unwrap();
        let enforce_below = bwd_min >= crate::skel::v4v::bwd_layer::LAYER_FWD_DATA_NANO;
        let overlaps = |lo: u64, hi: u64| -> bool {
            (enforce_below && hi > bwd_min) || bwd_cols.iter().any(|&(blo, bhi)| lo < bhi && blo < hi)
        };
        if let Some(main_claims) = claims.get(main_idx) {
            if let Some(c) = main_claims.iter().find(|c| overlaps(c.offset, c.offset.saturating_add(1u64 << c.log_size))) {
                return no(
                    V4Site::Input,
                    format!("{NAME_CHAIN_LAYER_OPEN}: layer {l} forward claim [{}, +2^{}) overlaps BwdCol region", c.offset, c.log_size),
                );
            }
        }
        if let Some(t) = fwd.iter().flat_map(|lc| &lc.terms).find(|t| {
            t.oracle == crate::resident::reduce::masked_port::ORACLE_LAYER_MAIN
                && (t.offset < slot.0 || t.offset >= slot.1)
                && overlaps(t.offset, t.offset.saturating_add(1u64 << t.log_size))
        }) {
            return no(
                V4Site::Input,
                format!("{NAME_CHAIN_LAYER_OPEN}: layer {l} forward lin term [{}, +2^{}) overlaps BwdCol region", t.offset, t.log_size),
            );
        }
    }
    let mut all = fwd.to_vec();
    all.extend_from_slice(b);
    let mut items = fwd_items.to_vec();
    items.extend_from_slice(b_items);
    Ok((cv::verify::canonical_lin(&all), items, n_fwd + b.len()))
}

/// The verifier's own copy of the row scales bound by `RS14` (E-14).
#[derive(Clone, Debug, PartialEq)]
pub struct RsCopy {
    pub final_rf: Vec<crate::goldilocks::Goldilocks>,
    pub attn_r: Vec<Vec<crate::goldilocks::Goldilocks>>,
    pub mlp_rf: Vec<Vec<crate::goldilocks::Goldilocks>>,
}

impl V4Verifier {
    /// Screen and parse, before any event.
    pub fn new(st: V4Stmt, section: &[u8], doors: Doors) -> Result<Self, Refused> {
        let (model, boundary) = st.screen()?;
        if doors == Doors::TrainingDev {
            check_training_dev_scope(st.sv.stmt_version, st.design, st.shape, st.hiding.weights(), st.mode)?;
        }
        let (mut f6, tail) = parse_f6_ex(section, &st)?;
        #[cfg(feature = "field_k3")]
        let (bwd_payload, bwd_chain) = match tail {
            Some(b) if b.starts_with(&crate::tv::m1_bwd_section::CHAIN_MAGIC) => {
                if !st.chain_design() {
                    return no(
                        V4Site::Statement,
                        format!(
                            "{NAME_BWD_DESIGN_TAIL_MISMATCH}: TVBWDCH2 tail requires design 0xB8/0xB9 (chain), got {:?}",
                            st.design
                        ),
                    );
                }
                use crate::tv::m1_bwd_section::{screen_chain_payload, M1BwdChainPayload};
                let p = M1BwdChainPayload::decode(&b)
                    .map_err(|e| Refused { site: V4Site::Shape, why: format!("{}: {e}", bwd::NAME_BWD_PAYLOAD) })?;
                screen_chain_payload(st.shape, st.pe_opts().gains, &p, true)?;
                (None, Some(p))
            }
            Some(b) => {
                if st.chain_design() {
                    return no(
                        V4Site::Statement,
                        format!(
                            "{NAME_BWD_DESIGN_TAIL_MISMATCH}: design 0xB8/0xB9 (chain) requires TVBWDCH2 tail, refused Stage A / non-chain tail"
                        ),
                    );
                }
                use crate::tv::m1_bwd_section::{screen_payload, M1BwdPayload};
                let p = M1BwdPayload::decode(&b)
                    .map_err(|e| Refused { site: V4Site::Shape, why: format!("{}: {e}", bwd::NAME_BWD_PAYLOAD) })?;
                screen_payload(st.shape, st.pe_opts().gains, &p)?;
                (Some(p), None)
            }
            None => (None, None),
        };
        #[cfg(feature = "field_k3")]
        let chain = bwd_chain.is_some();
        #[cfg(not(feature = "field_k3"))]
        let chain = false;
        if st.chain_design() && !chain {
            return no(
                V4Site::Statement,
                format!("{NAME_BWD_DESIGN_TAIL_MISMATCH}: design 0xB8/0xB9 (chain) requires TVBWDCH2 tail"),
            );
        }
        if chain && !st.chain_design() {
            return no(
                V4Site::Statement,
                format!("{NAME_BWD_DESIGN_TAIL_MISMATCH}: TVBWDCH2 tail requires design 0xB8/0xB9 (chain)"),
            );
        }
        #[cfg(not(feature = "field_k3"))]
        if tail.is_some() {
            return no(V4Site::Statement, format!("{}: a GF(p^3) build only", bwd::NAME_BWD_PAYLOAD));
        }
        let wires = f6.entries.iter_mut().map(|e| e.c2p.as_mut().map(|c| std::mem::take(&mut c.opening)).unwrap_or_default()).collect();
        let l = st.layers();
        let n_g = u32::from(st.n_g());
        defer::Schedule::new(l as usize, n_g as usize, st.mode).map_err(|w| Refused { site: V4Site::Statement, why: w })?;
        let c2s = C2pSchedule { layers: l, n_g, mode: st.mode };
        c2s.check()?;
        Ok(V4Verifier {
            f6,
            wires,
            model,
            boundary,
            head: Head::Init,
            sched: Sched::with_groups(l as usize, n_g as usize),
            c2s,
            store: DeferStore::new(l as usize),
            recs: (0..l).map(|_| None).collect(),
            due: None,
            ledger: OpenLedger::default(),
            lambda: Lambda::default(),
            #[cfg(feature = "field_k3")]
            br14_wgrad_end: None,
            #[cfg(feature = "field_k3")]
            br14_gradient_bridge: Vec::new(),
            #[cfg(feature = "field_k3")]
            br14_backward_joins: Vec::new(),
            #[cfg(feature = "field_k3")]
            br14_extended_backward_joins: Vec::new(),
            #[cfg(feature = "field_k3")]
            br14_attention_numerators: None,
            #[cfg(feature = "field_k3")]
            br14_a17_scales: Vec::new(),
            #[cfg(feature = "field_k3")]
            br14_gnf_a17: Vec::new(),
            #[cfg(feature = "field_k3")]
            require_br14_gnf_a17: false,
            #[cfg(feature = "field_k3")]
            x0_frac_policy: None,
            #[cfg(feature = "field_k3")]
            br14_x0_frac: None,
            #[cfg(feature = "field_k3")]
            br14_layer_row_scales: Vec::new(),
            #[cfg(feature = "field_k3")]
            br14_mlp_up: None,
            end_done: false,
            #[cfg(feature = "field_k3")]
            b3_forward_operands: None,
            #[cfg(feature = "field_k3")]
            b2_silu_prime_opened: None,
            doors,
            rs14: None,
            layer_lin: None,
            #[cfg(feature = "field_k3")]
            bwd_payload,
            #[cfg(feature = "field_k3")]
            bwd_chain,
            chain,
            bwd_layers: std::collections::BTreeMap::new(),
            bwd_opened: 0,
            #[cfg(feature = "field_k3")]
            bwd_o6_frame: None,
            fwd_ties: std::collections::BTreeMap::new(),
            #[cfg(feature = "field_k3")]
            normed_p4: Default::default(),
            normed_p4_opened: 0,
            fwd_tied: (0, 0),
            st,
        })
    }

    /// Stage B.2: stash the O_end backward mask frames so `v4drv::end_with` re-verifies
    /// `DsFrames::check_ties` across the complete final `Lambda`.
    #[cfg(feature = "field_k3")]
    pub fn set_bwd_o6_frame(&mut self, frame: bwd::DsFrames, extra: Vec<crate::fasr_next::msc::TieReads>) {
        self.bwd_o6_frame = Some((frame, extra));
    }

    /// Re-verify O_end backward `DsFrames::check_ties` across the complete final `self.lambda.lin`.
    #[cfg(feature = "field_k3")]
    pub fn check_bwd_o6_ties(&self) -> Result<(), Refused> {
        let Some((frame, extra)) = &self.bwd_o6_frame else {
            return Ok(());
        };
        let mut reads: Vec<crate::fasr_next::msc::TieReads> = self
            .lambda
            .lin
            .iter()
            .map(|c| c.terms.iter().filter(|t| t.oracle == ORACLE_BOUNDARY).map(|t| (t.offset, t.log_size)).collect())
            .collect();
        reads.extend(extra.iter().cloned());
        if frame.check_ties(&reads).is_none() {
            return no(V4Site::Input, bwd::NAME_DS_TIE);
        }
        Ok(())
    }

    /// Cells of 1 masked unit after the chained section, on the stashed
    /// oracle-6 frame: its round blocks, then 1 home scalar group read once.
    #[cfg(feature = "field_k3")]
    pub fn bwd_o6_alloc(&mut self, degs: &[usize]) -> Result<(Vec<u64>, u64), Refused> {
        let Some((frame, _)) = self.bwd_o6_frame.as_mut() else {
            return no(V4Site::Statement, format!("{}: no chained oracle-6 frame", bwd::NAME_DS_TIE));
        };
        let bad = |why: String| Refused { site: V4Site::Input, why };
        let cells = frame.alloc_blocks(degs).map_err(bad)?;
        let home = frame.alloc_scalar(1).map_err(bad)?;
        Ok((cells, home))
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn record_br14_forward_normed(
        &mut self, layer: u32, operand: crate::tv::b3_normed_operands::Operand,
        point: &[crate::goldilocks::Ext], value: crate::goldilocks::Ext,
    ) -> Result<(), Refused> {
        self.normed_p4.record(layer, operand, point, value)
    }

    /// Layer `l`'s forward-point ties, before its finish, each count exact:
    /// view singles on backward columns; copies of 1 forward and 1 backward
    /// term of value 0; exp ties of backward terms only. Every backward span
    /// lies in `[LAYER_FWD_DATA_NANO, LAYER_DATA_CEIL_NANO)`, every forward
    /// span below it, and no coefficient is 0; refused outside a chained
    /// file, or set twice.
    pub fn set_layer_fwd_ties(&mut self, l: u32, mut singles: Vec<Claim>, copies: Vec<LinClaim>) -> Result<(), Refused> {
        let (base, ceil) = (bwd_layer::LAYER_FWD_DATA_NANO, bwd_layer::LAYER_DATA_CEIL_NANO);
        let main = crate::resident::reduce::masked_port::ORACLE_LAYER_MAIN;
        let end = |off: u64, log: u32| 1u64.checked_shl(log).and_then(|n| off.checked_add(n));
        let in_bwd = |off: u64, log: u32| off >= base && end(off, log).is_some_and(|e| e <= ceil);
        let in_fwd = |off: u64, log: u32| end(off, log).is_some_and(|e| e <= base);
        let want = cv::v4::PeGeo::of_shape(self.st.shape).filter(|g| g.nano).map(|g| bwd_layer::fwd_tie_counts(&g));
        let s_ok = singles.iter().all(|c| in_bwd(c.offset, c.log_size) && c.point.len() == c.log_size as usize);
        let terms_ok = copies
            .iter()
            .all(|c| c.terms.iter().all(|t| t.oracle == main && t.coef != cv::gf::E::ZERO && t.point.len() == t.log_size as usize));
        let is_copy = |c: &LinClaim| c.terms.iter().any(|t| t.offset < base);
        let copy_ok = |c: &LinClaim| {
            c.terms.len() == 2
                && c.value == cv::gf::E::ZERO
                && c.terms.iter().filter(|t| in_fwd(t.offset, t.log_size)).count() == 1
                && c.terms.iter().filter(|t| in_bwd(t.offset, t.log_size)).count() == 1
        };
        let exp_ok = |c: &LinClaim| c.terms.len() >= 2 && c.terms.iter().all(|t| in_bwd(t.offset, t.log_size));
        let shapes_ok = copies.iter().all(|c| if is_copy(c) { copy_ok(c) } else { exp_ok(c) });
        let n_copy = copies.iter().filter(|c| is_copy(c)).count();
        let counts_ok = want == Some((singles.len(), n_copy, copies.len() - n_copy));
        if !self.chain || !counts_ok || !s_ok || !terms_ok || !shapes_ok || self.fwd_ties.contains_key(&l) {
            return no(
                V4Site::Input,
                format!("{NAME_CHAIN_FWD_TIE}: layer {l} ({} singles, {n_copy} copies, {} exp ties, want {want:?})", singles.len(), copies.len() - n_copy),
            );
        }
        #[cfg(feature = "field_k3")]
        {
            let required = self.requires_b3_forward_operands();
            for claim in self.normed_p4.take_layer(l, required)? {
                singles.push(crate::skel::full::rpcsv_claim(&claim).ok_or_else(|| {
                    crate::tv::b3_normed_operands::refuse("P4 cast claim conversion")
                })?);
            }
        }
        self.fwd_ties.insert(l, (singles, copies));
        Ok(())
    }

    fn normed_p4_per_layer(&self) -> usize {
        #[cfg(feature = "field_k3")]
        if self.requires_b3_forward_operands() {
            return crate::tv::b3_normed_operands::PER_LAYER;
        }
        0
    }

    /// Forward-point tie claims every chained layer opens on its C2'.
    pub fn fwd_ties_per_layer(&self) -> Option<usize> {
        cv::v4::PeGeo::of_shape(self.st.shape).filter(|g| g.nano).map(|g| {
            let (v, c, e) = bwd_layer::fwd_tie_counts(&g);
            v + c + e
        })
    }

    /// Forward-point tie claims opened and the layers that carried them.
    pub fn fwd_tied(&self) -> (usize, usize) {
        self.fwd_tied
    }

    #[cfg(test)]
    pub(crate) fn plant_fwd_tied(&mut self, t: (usize, usize)) {
        self.fwd_tied = t;
    }

    /// At the end of a chained file: every layer's forward-point ties opened,
    /// the exact count per layer.
    pub fn check_fwd_ties_done(&self) -> Result<(), Refused> {
        if let Some(l) = self.fwd_ties.keys().next() {
            return no(V4Site::Statement, format!("{NAME_CHAIN_FWD_TIE}: layer {l} left unopened"));
        }
        let layers = self.st.layers() as usize;
        if self.fwd_tied.1 != layers {
            return no(V4Site::Statement, format!("{NAME_CHAIN_FWD_TIE}: {} of {} layers tied", self.fwd_tied.1, self.st.layers()));
        }
        let want_normed = self.normed_p4_per_layer() * layers;
        if self.normed_p4_opened != want_normed {
            return no(V4Site::Statement, format!("normalized P4 cast evaluations: {} opened, want {want_normed}", self.normed_p4_opened));
        }
        let want = self.fwd_ties_per_layer().map(|n| n * layers);
        if want != Some(self.fwd_tied.0) {
            return no(V4Site::Statement, format!("{NAME_CHAIN_FWD_TIE}: {} tie claims opened, want {want:?}", self.fwd_tied.0));
        }
        Ok(())
    }

    /// Layer `l`'s backward list from the chained section, before its finish:
    /// refused outside a chained file, empty, or set twice.
    pub fn set_bwd_layer_lin(&mut self, l: u32, claims: Vec<LinClaim>, items: Vec<crate::fasr_next::msc::TieItem>) -> Result<(), Refused> {
        if !self.chain || claims.is_empty() || items.is_empty() || self.bwd_layers.contains_key(&l) {
            return no(V4Site::Input, format!("{NAME_CHAIN_BWD_LIST}: layer {l}"));
        }
        self.bwd_layers.insert(l, (claims, items));
        Ok(())
    }

    /// Layer `l`'s backward list while it waits for its finish.
    pub fn bwd_layer_lin(&self, l: u32) -> Option<&BwdOpen> {
        self.bwd_layers.get(&l)
    }

    /// Test seam: edit a waiting backward list (relocation, forgeries).
    #[cfg(test)]
    pub(crate) fn bwd_layer_lin_mut(&mut self, l: u32) -> Option<&mut BwdOpen> {
        self.bwd_layers.get_mut(&l)
    }

    /// Backward claims opened on the layer C2' so far.
    pub fn bwd_opened(&self) -> usize {
        self.bwd_opened
    }

    /// At the end of a chained file: every backward list was opened.
    pub fn check_bwd_layers_opened(&self) -> Result<(), Refused> {
        match self.bwd_layers.keys().next() {
            Some(l) => no(V4Site::Statement, format!("{NAME_CHAIN_BWD_LIST}: layer {l} left unopened")),
            None => Ok(()),
        }
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn require_b3_forward_operands(&mut self, b2_silu_prime: bool) -> Result<(), Refused> {
        if !self.chain || self.b3_forward_operands.is_some() || self.c2s.n_g != 1 {
            return no(V4Site::Statement, "unexpected Nano backward operand proof scope");
        }
        self.b3_forward_operands = Some((std::collections::BTreeMap::new(), 0));
        self.b2_silu_prime_opened = b2_silu_prime.then_some(0);
        Ok(())
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn requires_b3_forward_operands(&self) -> bool {
        self.b3_forward_operands.is_some()
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn b3_forward_operands_opened(&self) -> usize {
        self.b3_forward_operands.as_ref().map_or(0, |(_, opened)| *opened)
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn b2_silu_prime_opened(&self) -> usize {
        self.b2_silu_prime_opened.unwrap_or(0)
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn stage_b3_forward_operands(
        &mut self, claims: Vec<(u32, Vec<crate::fasr_next::msc::LinClaim<crate::goldilocks::Ext>>)>,
    ) -> Result<(), Refused> {
        let Some((layer_claims, opened)) = self.b3_forward_operands.as_mut() else {
            return no(V4Site::Statement, "unexpected Nano forward operand joins");
        };
        let per_layer = crate::tv::b3_forward_operands::PER_LAYER + crate::tv::b3_normed_operands::PER_LAYER + 1
            + usize::from(self.b2_silu_prime_opened.is_some());
        if *opened != 0 || !layer_claims.is_empty() || claims.len() != crate::tv::f8_contract::N_LAYERS
            || claims.iter().enumerate().any(|(i, (layer, joins))| *layer as usize != i || joins.len() != per_layer)
        {
            return no(V4Site::Statement, "incomplete Nano forward operand opening inventory");
        }
        for (layer, joins) in claims {
            layer_claims.insert(layer, joins.iter().map(bwd::layer_gf).collect::<Result<_, _>>()?);
        }
        Ok(())
    }

    /// The backward section, once (`None` for a forward statement).
    #[cfg(feature = "field_k3")]
    pub fn take_bwd_payload(&mut self) -> Option<crate::tv::m1_bwd_section::M1BwdPayload> {
        self.bwd_payload.take()
    }

    /// The chained backward section, once.
    #[cfg(feature = "field_k3")]
    pub fn take_bwd_chain(&mut self) -> Option<crate::tv::m1_bwd_section::M1BwdChainPayload> {
        self.bwd_chain.take()
    }

    /// The file carries the chained section (`TVBWDCH2`).
    pub fn chain(&self) -> bool {
        self.chain
    }

    /// The slot options in force: the design's, chained when the section is.
    pub fn pe_opts_ex(&self) -> cv::v4::PeOptsEx {
        cv::v4::PeOptsEx { pe: self.st.pe_opts(), chain: self.chain }
    }

    pub fn model_record(&self) -> RootRecord {
        let root = self.st.model_root.unwrap_or(self.f6.model_root);
        RootRecord { kind: RootKind::Model, root, log_n: self.model.0, log_m: self.model.1, mode: self.st.mode }
    }

    pub fn boundary_record(&self) -> RootRecord {
        let (log_n, log_m) = self.boundary;
        RootRecord { kind: RootKind::Boundary, root: self.f6.boundary_root, log_n, log_m, mode: self.st.mode }
    }

    fn step(&mut self, from: Head, to: Head) -> Result<(), Refused> {
        if self.head != from {
            return order_no(format!("{NAME_ROOT_ORDER}: {to:?} after {:?}", self.head));
        }
        self.head = to;
        Ok(())
    }

    /// First event after init: `SB14` (1 `absorb_bytes` on `t`).
    pub fn absorb_sb14<T: TChain>(&mut self, t: &mut T) -> Result<(), Refused> {
        self.step(Head::Init, Head::Sb14)?;
        let sb = self.st.sb14();
        t.absorb_bytes(&sb);
        crate::resident::reduce::masked_port::set_statement_byte(sb.get(8).copied().unwrap_or(0));
        Ok(())
    }

    /// `MR14` right after `SB14`, before P1 (O-D1).
    pub fn absorb_mr14<T: TChain>(&mut self, t: &mut T) -> Result<(), Refused> {
        self.step(Head::Sb14, Head::Mr14)?;
        t.absorb_bytes(&self.model_record().bytes());
        Ok(())
    }

    /// `BR14`: the first P2 event on `t` (O-D1).
    pub fn absorb_br14<T: TChain>(&mut self, t: &mut T) -> Result<(), Refused> {
        self.step(Head::Mr14, Head::Br14)?;
        t.absorb_bytes(&self.boundary_record().bytes());
        Ok(())
    }

    /// Private weights: the 32-byte oracle-6 root that `msc/root6` frames on
    /// `t` right after `BR14` (spec 11.6 (d)); `None` in the open profile.
    pub fn msc_root6(&self) -> Option<[u8; 32]> {
        self.st.hiding.weights().then_some(self.f6.boundary_root)
    }

    /// Every challenge on `t` asks first: both roots are absorbed (O-1).
    pub fn challenge_ok(&self) -> Result<(), Refused> {
        let want = if self.rs_open() { Head::Rs14 } else { Head::Br14 };
        if self.head != want {
            if want == Head::Rs14 && self.head == Head::Br14 {
                return order_no(NAME_RS_UNBOUND.to_string());
            }
            return order_no(format!("{NAME_ROOTS_FIRST} (at {:?})", self.head));
        }
        Ok(())
    }

    /// RS14 runs at the open profile (policy 0x00) only (E-14 (1), (5)).
    pub fn rs_open(&self) -> bool {
        !self.st.hiding.weights()
    }

    /// 0xF4 and 0xF5 (C1a, CC-47; C1b gates it by part 5): `attn_r` and `mlp_rf` are in clear, in shape.
    pub fn rs_clear(&self) -> bool {
        !self.rs_open()
            && crate::resident::reduce::masked_port::rs_link_off_part_f(self.st.sb14().get(8).copied().unwrap_or(0))
    }

    /// Profile and shape screen of the plaintext row-scale fields (E-14 (6)),
    /// before any event: the open profile needs `2 L + 1` vectors of `S`
    /// bounded positive dyadics; the private profile takes none.
    pub fn check_row_scales(
        &self,
        final_rf: &[crate::goldilocks::Goldilocks],
        attn_r: &[Vec<crate::goldilocks::Goldilocks>],
        mlp_rf: &[Vec<crate::goldilocks::Goldilocks>],
    ) -> Result<(), Refused> {
        if self.rs_clear() {
            // Z2-A1: at 0xF5 the clear scales are part 5 and pass only while it is on CLEAR_AT_C1B.
            crate::resident::reduce::masked_port::c1b_refused_byte(self.st.sb14().get(8).copied().unwrap_or(0), crate::resident::reduce::masked_port::ClearPart::RowscaleLinkOff)?;
            if !final_rf.is_empty() {
                return no(V4Site::Input, NAME_RS_FINAL_CLEAR);
            }
            let (_, s, l) = self.st.shape;
            let ok = |v: &Vec<crate::goldilocks::Goldilocks>| {
                v.len() == s as usize && crate::resident::attn::sound::row_scales_are_positive_dyadics(v)
            };
            if attn_r.len() != l as usize || mlp_rf.len() != l as usize || !attn_r.iter().all(ok) || !mlp_rf.iter().all(ok) {
                return no(V4Site::Input, NAME_RS_SHAPE);
            }
            return Ok(());
        }
        if !self.rs_open() {
            if !final_rf.is_empty() || attn_r.iter().any(|v| !v.is_empty()) || mlp_rf.iter().any(|v| !v.is_empty()) {
                return no(V4Site::Input, NAME_RS_PRIVATE);
            }
            return Ok(());
        }
        let (_, s, l) = self.st.shape;
        v4port::rs14_record(l as usize, s as usize, final_rf, attn_r, mlp_rf)
            .map(|_| ())
            .map_err(|w| Refused { site: V4Site::Input, why: format!("{NAME_RS_SHAPE}: {w}") })
    }

    /// `RS14`, right after `BR14` (E-14 (1)): the verifier builds the record
    /// from the proof's plaintext fields and the statement's shape and absorbs
    /// it in ONE call; it never reads a record from the proof. Absent at the
    /// private profile.
    pub fn absorb_rs14<T: TChain>(
        &mut self,
        t: &mut T,
        final_rf: &[crate::goldilocks::Goldilocks],
        attn_r: &[Vec<crate::goldilocks::Goldilocks>],
        mlp_rf: &[Vec<crate::goldilocks::Goldilocks>],
    ) -> Result<(), Refused> {
        self.check_row_scales(final_rf, attn_r, mlp_rf)?;
        if !self.rs_open() {
            return Ok(());
        }
        self.step(Head::Br14, Head::Rs14)?;
        let (_, s, l) = self.st.shape;
        let rec = v4port::rs14_record(l as usize, s as usize, final_rf, attn_r, mlp_rf)
            .map_err(|w| Refused { site: V4Site::Input, why: format!("{NAME_RS_SHAPE}: {w}") })?;
        t.absorb_bytes(&rec);
        self.rs14 = Some(RsCopy { final_rf: final_rf.to_vec(), attn_r: attn_r.to_vec(), mlp_rf: mlp_rf.to_vec() });
        Ok(())
    }

    /// The RS14 copy, once absorbed.
    pub fn rs14_copy(&self) -> Option<&RsCopy> {
        self.rs14.as_ref()
    }

    /// Code-path guard (E-14 (6)): a row-scale operand of slot `slot` (0 the
    /// final norm, `1 + 2 l` attention, `2 + 2 l` MLP) is the RS14 copy.
    pub fn check_rs14_operand(&self, slot: usize, v: &[crate::goldilocks::Goldilocks]) -> Result<(), Refused> {
        let Some(c) = self.rs14.as_ref() else {
            return order_no(NAME_RS_UNBOUND.to_string());
        };
        let want = match slot {
            0 => Some(&c.final_rf),
            n if n % 2 == 1 => c.attn_r.get(n / 2),
            n => c.mlp_rf.get(n / 2 - 1),
        };
        if want.map(|w| w.as_slice()) == Some(v) {
            Ok(())
        } else {
            no(V4Site::Input, NAME_RS_DIFFER)
        }
    }

    fn not_due(&self) -> Result<(), Refused> {
        match self.due {
            Some((l_b, _)) => order_no(format!("{NAME_GROUP_DUE}: layer {l_b}")),
            None => Ok(()),
        }
    }

    /// P2 of layer `l` (V-M2), after `BR14`.
    pub fn p2(&mut self, l: u32) -> Result<(), Refused> {
        self.challenge_ok()?;
        self.sched.p2(l as usize).map_err(|w| Refused { site: V4Site::TranscriptOrder, why: w })
    }

    /// P4 entry of layer `l`: select and begin (V-M3).
    pub fn begin(&mut self, l: u32) -> Result<(), Refused> {
        self.not_due()?;
        self.sched.select(l as usize).map_err(|w| Refused { site: V4Site::TranscriptOrder, why: w })?;
        self.sched.begin().map(|_| ()).map_err(|w| Refused { site: V4Site::TranscriptOrder, why: w })
    }

    /// Layer `l`'s derived T2 linear claims and slot groups (R14, d0 D20):
    /// its Record-door finish then runs the copy tie and opens on this list.
    /// An empty list or group list is refused; 1 list per layer.
    pub fn set_layer_lin(&mut self, l: u32, derived: Vec<LinClaim>, items: Vec<crate::fasr_next::msc::TieItem>, n_lin_sched: usize) -> Result<(), Refused> {
        if derived.is_empty() || items.is_empty() || self.layer_lin.is_some() {
            return no(V4Site::Input, format!("copy tie: layer {l} lin claims or groups empty, or a list is already set"));
        }
        self.layer_lin = Some((l, derived, items, n_lin_sched));
        Ok(())
    }

    /// The C2' wire of layer `l`'s section.
    pub fn layer_wire(&self, l: u32) -> &[u8] {
        &self.wires[l as usize]
    }

    /// The section entries for the port's layer state (their C2' wires are
    /// held here, not in the entries).
    pub fn take_entries(&mut self) -> Vec<FullSection> {
        std::mem::take(&mut self.f6.entries)
    }

    /// TestShapes and Kat with a Part F lin list: the Record bind, no statement door.
    #[cfg(any(test, feature = "test-support"))]
    #[allow(clippy::too_many_arguments)]
    fn test_lin_arm<C: FsChain>(&self, ch: &mut C, st: &Statement, p: &Params, cs: &[Commitment], claims: &[Vec<Claim>], x: &(u32, Vec<LinClaim>, Vec<crate::fasr_next::msc::TieItem>, usize), wire: &[u8], settled: bool, memo: Option<crate::resident::reduce::masked_port::ClosingMemo>, bwd: Option<&BwdOpen>, fwd: Option<&FwdTies>) -> Result<(), Refused> {
        if settled && st.params != cv::verify::SETTLED {
            return Err(Refused { site: V4Site::Statement, why: format!("Params {:?} are not the settled point", st.params) });
        }
        let (l, d, items, n_sched) = x;
        let d = cv::verify::canonical_lin(d);
        bind_port_closings_with(*l, cs, &d, items, memo)?;
        let (d, items, n_sched) = with_bwd(*l, cs, claims, &d, items, *n_sched, bwd)?;
        let (claims, d, n_sched) = with_fwd_ties(*l, cs, claims, d, n_sched, fwd)?;
        cv::v4::lin_tie_open(ch, st, p, cs, &claims, &d, &d, &items, n_sched, wire)?;
        Ok(())
    }

    /// TestShapes and Kat with no lin list: take the closings, then the policy.
    #[cfg(any(test, feature = "test-support"))]
    fn test_no_lin_policy(&self, l: u32, st: &Statement) -> Result<(), Refused> {
        let n = crate::resident::reduce::masked_port::take_layer_closings(l).len();
        crate::resident::reduce::masked_port::unbound_closings(n).map_err(|why| Refused { site: V4Site::Statement, why })?;
        let part_f = sb14_is_part_f(&self.st.sb14());
        layer_lin_policy(part_f, st.mode, false)
    }

    /// Layer `l`'s finish: its C2' opening on `C_l` (`n_g = 1`, CLOSED), or
    /// its prefix (DEFERRED); at `l_b` the group end follows on the same
    /// guard, right after ([`Self::group_end`]). Returns the guard of `l_b`.
    pub fn finish<'c>(
        &mut self,
        l: u32,
        ch: &'c mut Blake3Chain,
        st: &Statement,
        p: &Params,
        cs: &[Commitment],
        claims: &[Vec<Claim>],
    ) -> Result<Option<C2pGuard<&'c mut Blake3Chain>>, Refused> {
        self.not_due()?;
        let cur = self.sched.current().map_err(|w| Refused { site: V4Site::TranscriptOrder, why: w })?;
        if cur != l as usize || st.layer != l || cs.iter().any(|c| c.layer != l) {
            return order_no(format!("layer {l} is not the open layer {cur}"));
        }
        if cs.iter().any(|c| c.oracle == ORACLE_MODEL || c.oracle == ORACLE_BOUNDARY || c.oracle == ORACLE_END_MASK) {
            return no(V4Site::Input, format!("{NAME_ORACLE}: oracle 5, 6 or 7 in layer {l}'s opening"));
        }
        let bwd = match self.chain {
            true if self.c2s.n_g != 1 => return no(V4Site::Input, format!("{NAME_CHAIN_LAYER_OPEN}: n_g {} (layer {l})", self.c2s.n_g)),
            true => Some(self.bwd_layers.remove(&l).ok_or_else(|| Refused { site: V4Site::Statement, why: format!("{NAME_CHAIN_LAYER_OPEN}: layer {l} has no backward list") })?),
            false => None,
        };
        self.ledger.open(cs)?;
        let wire = self.layer_wire(l).to_vec();
        // Part F at n_g = 1: the lin list comes from the verifier's own closings
        // the claims kept for the bind: test-support builds only (the Record arm never reads them)
        #[cfg(any(test, feature = "test-support"))]
        let mut memo = None;
        if self.layer_lin.is_none() && self.c2s.n_g == 1 {
            let part_f = sb14_is_part_f(&self.st.sb14());
            #[cfg(any(test, feature = "test-support"))]
            let found = part_f_layer_lin_with_claims(part_f, st.mode, l, cs)?.map(|(ll, m)| {
                memo = Some(m);
                ll
            });
            #[cfg(not(any(test, feature = "test-support")))]
            let found = part_f_layer_lin(part_f, st.mode, l, cs)?;
            if let Some((d, items, n_sched)) = found {
                self.set_layer_lin(l, d, items, n_sched)?;
            }
        }
        let lin = self.layer_lin.take();
        if lin.as_ref().is_some_and(|x| x.0 != l) {
            return no(V4Site::Input, format!("copy tie: lin claims set for another layer than {l}"));
        }
        if lin.is_some() && self.c2s.n_g != 1 {
            return no(V4Site::Input, format!("copy tie: lin claims at n_g {} (layer {l}): not wired", self.c2s.n_g));
        }
        if bwd.is_some() && lin.is_none() {
            return no(V4Site::Statement, format!("{NAME_CHAIN_FWD_LIN}: layer {l}"));
        }
        let n_bwd = bwd.as_ref().map_or(0, |b| b.0.len());
        let fwd = if self.chain { self.fwd_ties.remove(&l) } else { None };
        let n_normed = self.normed_p4_per_layer() * usize::from(fwd.is_some());
        let n_fwd = fwd.as_ref().map_or(0, |f| f.0.len() + f.1.len() - n_normed);
        #[cfg(feature = "field_k3")]
        let operand_copies = match self.b3_forward_operands.as_mut() {
            Some((copies, _)) => Some(copies.remove(&l)
                .ok_or_else(|| Refused { site: V4Site::Statement, why: format!("missing Nano forward operand joins for layer {l}") })?),
            None => None,
        };
        #[cfg(not(feature = "field_k3"))]
        let operand_copies: Option<Vec<LinClaim>> = None;
        let operand_opened = operand_copies.as_ref().map_or(0, Vec::len);
        if operand_opened != 0 && (self.doors != Doors::TrainingDev || lin.is_none()) {
            return no(V4Site::Statement, "Nano forward operand joins outside the layer opening");
        }
        if self.c2s.n_g == 1 {
            match self.doors {
                Doors::Record | Doors::TrainingDev => match &lin {
                    Some((_, d, items, n_sched)) => {
                        let d = cv::verify::canonical_lin(d);
                        bind_port_closings(l, cs, &d, items)?;
                        let (d, items, n_sched) = with_bwd(l, cs, claims, &d, items, *n_sched, bwd.as_ref())?;
                        let (claims, mut d, mut n_sched) = with_fwd_ties(l, cs, claims, d, n_sched, fwd.as_ref())?;
                        if let Some(copies) = operand_copies {
                            n_sched += copies.len();
                            d.extend(copies);
                            d = cv::verify::canonical_lin(&d);
                        }
                        if self.doors == Doors::TrainingDev {
                            // The layer statement is derived from the registered Nano
                            // geometry in full::v_finish. Check the hiding layout and
                            // settled parameters, then run the full opening.
                            if st.mode != MODE_H1K3E || st.params != cv::verify::SETTLED {
                                return no(V4Site::Statement, "wrong Nano training layer mode or parameters");
                            }
                            cv::v4::check_layer_zk_e(st, None)?;
                            cv::v4::lin_tie_open(ch, st, p, cs, &claims, &d, &d, &items, n_sched, &wire)?;
                        } else {
                            cv::verify_layer_v4_lin(ch, st, p, cs, &claims, &d, &d, &items, n_sched, &wire)?;
                        }
                    }
                    None => {
                        let n = crate::resident::reduce::masked_port::take_layer_closings(l).len();
                        crate::resident::reduce::masked_port::unbound_closings(n)
                            .map_err(|why| Refused { site: V4Site::Statement, why })?;
                        let part_f = sb14_is_part_f(&self.st.sb14());
                        layer_lin_policy(part_f, st.mode, false)?;
                        cv::verify_layer_v4(ch, st, p, cs, claims, &wire)?
                    }
                },
                #[cfg(any(test, feature = "test-support"))]
                Doors::TestShapes => {
                    v4_modes(st)?;
                    match &lin {
                        Some(x) => self.test_lin_arm(ch, st, p, cs, claims, x, &wire, true, memo, bwd.as_ref(), fwd.as_ref())?,
                        None => {
                            self.test_no_lin_policy(l, st)?;
                            cv::verify::verify_test(ch, st, p, cs, claims, &wire)?
                        }
                    }
                }
                #[cfg(any(test, feature = "test-support"))]
                Doors::Kat => {
                    v4_modes(st)?;
                    match &lin {
                        Some(x) => self.test_lin_arm(ch, st, p, cs, claims, x, &wire, false, memo, bwd.as_ref(), fwd.as_ref())?,
                        None => {
                            self.test_no_lin_policy(l, st)?;
                            kat_doors::layer(ch, st, p, cs, claims, &wire)?
                        }
                    }
                }
            }
            self.bwd_opened += n_bwd;
            #[cfg(feature = "field_k3")]
            if let Some((_, opened)) = self.b3_forward_operands.as_mut() {
                if let Some(derivatives) = self.b2_silu_prime_opened.as_mut() {
                    *opened += operand_opened - 1;
                    *derivatives += 1;
                } else {
                    *opened += operand_opened;
                }
            }
            if n_fwd > 0 && lin.is_some() {
                self.fwd_tied = (self.fwd_tied.0 + n_fwd, self.fwd_tied.1 + 1);
                self.normed_p4_opened += n_normed;
            }
            self.sched.finish().map_err(|w| Refused { site: V4Site::TranscriptOrder, why: w })?;
            return Ok(None);
        }
        let l_b = self.c2s.l_b(l);
        let pl = cv::prefix_len(st);
        if wire.len() < pl {
            return no(V4Site::C2p(cv::Site::Shape), format!("layer {l}: prefix wire {} of {pl} bytes", wire.len()));
        }
        if l != l_b && wire.len() != pl {
            return no(V4Site::C2p(cv::Site::Shape), format!("{NAME_LEFT}: {} after layer {l}'s prefix", wire.len() - pl));
        }
        let mut g = C2pGuard::new(ch);
        let rec = match self.doors {
            Doors::Record | Doors::TrainingDev => cv::verify_prefix(&mut g, st, p, cs, claims, &wire[..pl])?,
            #[cfg(any(test, feature = "test-support"))]
            Doors::TestShapes => {
                v4_modes(st)?;
                cv::v4::verify_prefix_test(&mut g, st, p, cs, claims, &wire[..pl])?
            }
            #[cfg(any(test, feature = "test-support"))]
            Doors::Kat => {
                v4_modes(st)?;
                kat_doors::prefix(&mut g, st, p, cs, claims, &wire[..pl])?
            }
        };
        let grec = g.open_record().ok_or_else(|| Refused {
            site: V4Site::TranscriptOrder,
            why: format!("layer {l}: the prefix forwarded no c2p/open record"),
        })?;
        self.store.put(l as usize, d2m_rec(&rec), grec).map_err(|w| Refused { site: V4Site::Input, why: w })?;
        self.recs[l as usize] = Some(rec);
        self.sched.finish().map_err(|w| Refused { site: V4Site::TranscriptOrder, why: w })?;
        if l == l_b {
            self.due = Some((l_b, pl));
            return Ok(Some(g));
        }
        Ok(None)
    }

    /// The group end of `l_b` on its guard (11.7 (d) item 3): V-M3 states,
    /// the store, 2 E1 builders that must agree, then RPCS-V E1-E5, T7-T11.
    pub fn group_end(&mut self, l_b: u32, mut g: C2pGuard<&mut Blake3Chain>) -> Result<(), Refused> {
        let pl = match self.due {
            Some((l, pl)) if l == l_b => pl,
            _ => return order_no(format!("no group end is due at layer {l_b}")),
        };
        self.due = None;
        let tv = |w: String| Refused { site: V4Site::TranscriptOrder, why: w };
        let group = self.sched.group_end(l_b as usize).map_err(tv)?;
        let (d2m, grecs) = self.store.take_group(&group).map_err(tv)?;
        let recs: Vec<DeferRecord> = group.iter().map(|&l| self.recs[l].take().expect("stored with its entry")).collect();
        if live_e1() && defer::e1_payload(&d2m) != cv::defer_payload(self.c2s.n_g, &recs) {
            return no(V4Site::Input, format!("{NAME_E1} at layer {l_b}"));
        }
        g.expect_defer(self.c2s.n_g, grecs);
        let wire = self.layer_wire(l_b)[pl..].to_vec();
        match self.doors {
            Doors::Record | Doors::TrainingDev => cv::verify_group_end(&mut g, &self.c2s, l_b, &recs, &wire)?,
            #[cfg(any(test, feature = "test-support"))]
            Doors::TestShapes | Doors::Kat => cv::verify_group_end(&mut g, &self.c2s, l_b, &recs, &wire)?,
        }
        if let Some(tag) = g.fault() {
            return order_no(format!("tag {}: roots required", String::from_utf8_lossy(tag)));
        }
        Ok(())
    }

    /// A producer's single claim on oracle 5 or 6 (O-D4).
    pub fn claim(&mut self, oracle: u32, c: Claim) -> Result<(), Refused> {
        self.ledger.claim(oracle)?;
        if self.end_done {
            return no(V4Site::Input, NAME_CLAIM_AFTER);
        }
        match oracle {
            ORACLE_MODEL => self.lambda.model.push(c),
            ORACLE_BOUNDARY => self.lambda.boundary.push(c),
            _ => return no(V4Site::Input, format!("{NAME_ORACLE}: claim on oracle {oracle} in Lambda")),
        }
        Ok(())
    }

    /// A producer's single claim on a named slot of the statement's layout
    /// (11.4 (g)); the point has the slot's own `log_size` variables.
    pub fn slot_claim(&mut self, name: &str, point: Vec<cv::gf::E>, value: cv::gf::E) -> Result<(), Refused> {
        let o = self.pe_opts_ex();
        let slots = model_slots_opts(self.st.shape, o.pe).into_iter().chain(boundary_slots_opts(self.st.shape, o).unwrap_or_default());
        let Some(sl) = slots.into_iter().find(|x| x.name == name) else {
            return no(V4Site::Input, format!("no slot {name} in the layout"));
        };
        if point.len() != sl.log_size as usize {
            return no(V4Site::Input, format!("slot {name}: {} coordinates, {} variables", point.len(), sl.log_size));
        }
        self.claim(sl.oracle, Claim { offset: sl.offset, log_size: sl.log_size, point, value })
    }

    /// A producer's linear claim (11.6 (b)); terms on oracles 5 and 6 only.
    pub fn lin_claim(&mut self, c: LinClaim) -> Result<(), Refused> {
        self.ledger.lin_claim()?;
        if self.end_done {
            return no(V4Site::Input, NAME_CLAIM_AFTER);
        }
        if let Some(t) = c.terms.iter().find(|t| t.oracle != ORACLE_MODEL && t.oracle != ORACLE_BOUNDARY) {
            return no(V4Site::Input, format!("{NAME_ORACLE}: linear term on oracle {}", t.oracle));
        }
        self.lambda.lin.push(c);
        Ok(())
    }

    /// Include the gradient output and round-mask claims in the scheduled
    /// BR14 opening of this exact boundary root.
    #[cfg(feature = "field_k3")]
    pub fn stage_br14_wgrad_end(&mut self, claims: crate::tv::b3_gemm_ver::Br14WgradEndClaims) -> Result<(), Refused> {
        self.ledger.lin_claim()?;
        let (root, claims) = claims.into_opening();
        if self.doors != Doors::TrainingDev || !self.chain || self.head < Head::Br14
            || self.br14_wgrad_end.is_some() || root != self.boundary_record().root
        {
            return no(V4Site::Statement, "BR14 gradient claims require the committed Nano boundary and one scheduled opening");
        }
        let lin = claims.iter().map(crate::tv::m1_bwd_chain::head_b3::head_b3_gf).collect::<Result<Vec<_>, _>>()?;
        self.br14_wgrad_end = Some(lin);
        Ok(())
    }

    /// The gradient claims discharged by the successful proof-end opening.
    #[cfg(feature = "field_k3")]
    pub fn br14_wgrad_end_opened(&self) -> usize {
        if self.end_done {
            self.br14_wgrad_end.as_ref().map_or(0, Vec::len)
        } else {
            0
        }
    }

    /// Add the floor and scatter claims after their producer openings pass.
    #[cfg(feature = "field_k3")]
    pub(crate) fn stage_br14_gradient_bridge(
        &mut self,
        root: [u8; 32],
        mut claims: Vec<crate::fasr_next::msc::LinClaim<crate::goldilocks::Ext>>,
    ) -> Result<(), Refused> {
        use crate::fasr_next::msc::{OpeningKind, check_forms_in};
        use crate::tv::b3_gradient_bridge::BR14_BRIDGE_CLAIMS;
        self.ledger.lin_claim()?;
        if self.br14_wgrad_end.is_none()
            || !self.br14_gradient_bridge.is_empty()
            || root != self.boundary_record().root
            || claims.len() != BR14_BRIDGE_CLAIMS
            || claims.iter().flat_map(|c| &c.terms).any(|t| t.oracle != ORACLE_BOUNDARY)
        {
            return no(V4Site::Statement, "invalid BR14 floor and scatter opening inventory");
        }
        claims.sort_by_cached_key(crate::fasr_next::msc::LinClaim::encode);
        if check_forms_in(OpeningKind::End, &claims).is_none() {
            return no(V4Site::Input, "invalid BR14 floor and scatter closing forms");
        }
        self.br14_gradient_bridge = claims.iter().map(crate::tv::m1_bwd_chain::head_b3::head_b3_gf).collect::<Result<Vec<_>, _>>()?;
        Ok(())
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn br14_gradient_bridge_opened(&self) -> usize {
        if self.end_done { self.br14_gradient_bridge.len() } else { 0 }
    }

    /// Add the masked B.3 joins to O_end with their own inventory. Their
    /// dedicated BR14 pads are outside the original backward MSC schedule.
    #[cfg(feature = "field_k3")]
    pub(crate) fn stage_br14_backward_joins(
        &mut self,
        root: [u8; 32],
        full: bool,
        claims: Vec<crate::fasr_next::msc::LinClaim<crate::goldilocks::Ext>>,
    ) -> Result<(), Refused> {
        self.ledger.lin_claim()?;
        if self.doors != Doors::TrainingDev
            || self.st.mode != MODE_H1K3E
            || !self.st.hiding.weights()
            || !self.chain
            || self.end_done
            || self.br14_wgrad_end.is_none()
            || self.br14_gradient_bridge.is_empty()
            || !self.br14_backward_joins.is_empty()
            || root != self.boundary_record().root
        {
            return no(V4Site::Statement, "Nano backward joins require the private chained gradient opening");
        }
        self.br14_backward_joins = checked_nano_backward_end_joins(
            self.st.shape, self.pe_opts_ex(), full, self.requires_b3_forward_operands(), claims,
        )?;
        Ok(())
    }

    /// Queue mirror openings whose L12 source claims already passed C2'.
    #[cfg(feature = "field_k3")]
    pub(crate) fn stage_br14_attention_numerators(
        &mut self,
        root: [u8; 32],
        mut claims: Vec<crate::fasr_next::msc::LinClaim<crate::goldilocks::Ext>>,
    ) -> Result<(), Refused> {
        use crate::fasr_next::msc::{OpeningKind, check_forms_in};
        use crate::tv::b3_attention_numerator::{ATTENTION_BR14_BASE, ATTENTION_BR14_LIMIT, NUMERATOR_HEADS};
        self.ledger.lin_claim()?;
        if root != self.boundary_record().root
            || self.br14_backward_joins.is_empty()
            || self.br14_attention_numerators.is_some()
            || claims.len() != NUMERATOR_HEADS
            || claims.iter().flat_map(|claim| &claim.terms).any(|term| {
                term.oracle != ORACLE_BOUNDARY
                    || !(ATTENTION_BR14_BASE..ATTENTION_BR14_LIMIT).contains(&term.offset)
                    || term.offset + (1 << term.log_size) > ATTENTION_BR14_LIMIT
            })
        {
            return no(V4Site::Statement, "invalid BR14 attention numerator opening inventory");
        }
        claims.sort_by_cached_key(crate::fasr_next::msc::LinClaim::encode);
        if check_forms_in(OpeningKind::End, &claims).is_none() {
            return no(V4Site::Input, "invalid BR14 attention numerator closing forms");
        }
        let backward = claims
            .iter()
            .map(crate::tv::m1_bwd_chain::head_b3::head_b3_gf)
            .collect::<Result<Vec<_>, _>>()?;
        self.br14_attention_numerators = Some(ForwardJoinOpenings {
            backward,
            forward: std::array::from_fn(|_| None),
        });
        Ok(())
    }

    /// P4 supplies the already disclosed exponential value at its own
    /// challenge point. The registered inventory requires every head.
    #[cfg(feature = "field_k3")]
    pub(crate) fn record_br14_forward_numerator(
        &mut self,
        layer: u32,
        head: usize,
        point: &[crate::goldilocks::Ext],
        value: crate::goldilocks::Ext,
    ) -> Result<(), Refused> {
        use crate::tv::b3_attention_numerator::{forward_claim, head_index};
        let Some(openings) = self.br14_attention_numerators.as_mut() else {
            return Ok(());
        };
        self.ledger.lin_claim()?;
        let index = head_index(layer, head)?;
        if openings.forward[index].is_some() {
            return no(V4Site::Input, "duplicate BR14 forward attention numerator");
        }
        let claim = forward_claim(layer, head, point, value)?;
        openings.forward[index] = Some(crate::tv::m1_bwd_chain::head_b3::head_b3_gf(&claim)?);
        Ok(())
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn br14_attention_numerators_opened(&self) -> usize {
        if self.end_done {
            self.br14_attention_numerators.as_ref().map_or(0, |openings| openings.backward.len())
        } else {
            0
        }
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn stage_br14_a17_scales(
        &mut self,
        root: [u8; 32],
        mut claims: [crate::fasr_next::msc::LinClaim<crate::goldilocks::Ext>; crate::tv::b3_dlogits_a17::exact::A17_SLICES],
    ) -> Result<(), Refused> {
        use crate::fasr_next::msc::{OpeningKind, check_forms_in};
        self.ledger.lin_claim()?;
        claims.sort_by_cached_key(crate::fasr_next::msc::LinClaim::encode);
        if root != self.boundary_record().root
            || self.br14_attention_numerators.is_none()
            || !self.br14_a17_scales.is_empty()
            || claims.iter().flat_map(|claim| &claim.terms).any(|term| term.oracle != ORACLE_BOUNDARY)
            || check_forms_in(OpeningKind::End, &claims).is_none()
        {
            return no(V4Site::Statement, "invalid BR14 A17 scale opening inventory");
        }
        self.br14_a17_scales = claims.iter().map(crate::tv::m1_bwd_chain::head_b3::head_b3_gf).collect::<Result<Vec<_>, _>>()?;
        Ok(())
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn br14_a17_scales_opened(&self) -> usize {
        if self.end_done { self.br14_a17_scales.len() } else { 0 }
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn require_gnf_a17(&mut self) -> Result<(), Refused> {
        if self.require_br14_gnf_a17 || self.end_done {
            return no(V4Site::Statement, "cannot start exact GNF A17 coverage");
        }
        self.require_br14_gnf_a17 = true;
        Ok(())
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn expects_gnf_a17(&self) -> bool {
        self.require_br14_gnf_a17
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn stage_gnf_a17(
        &mut self,
        root: [u8; 32],
        scale: bool,
        claim: crate::fasr_next::msc::LinClaim<crate::goldilocks::Ext>,
    ) -> Result<(), Refused> {
        use crate::fasr_next::msc::{OpeningKind, check_forms_in};
        use crate::tv::b3_dlogits_a17::exact::{GNF_A17_HOME, GNF_A17_LOG_LEN, GNF_A17_SOURCE};
        self.ledger.lin_claim()?;
        if !self.require_br14_gnf_a17
            || root != self.boundary_record().root
            || self.br14_gnf_a17.len() != usize::from(scale)
            || claim.terms.len() != 2
            || claim.terms.iter().any(|term| term.oracle != ORACLE_BOUNDARY)
            || !claim.terms.iter().any(|term| term.offset == GNF_A17_SOURCE && term.log_size == GNF_A17_LOG_LEN)
            || claim.terms.iter().any(|term| term.offset == GNF_A17_HOME) != scale
            || check_forms_in(OpeningKind::End, std::slice::from_ref(&claim)).is_none()
        {
            return no(V4Site::Statement, "invalid BR14 GNF A17 opening inventory");
        }
        self.br14_gnf_a17.push(crate::tv::m1_bwd_chain::head_b3::head_b3_gf(&claim)?);
        Ok(())
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn gnf_a17_opened(&self) -> usize {
        if self.end_done { self.br14_gnf_a17.len() } else { 0 }
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn require_x0_frac(&mut self, frac: u32, embedding_frac: u32) -> Result<(), Refused> {
        if !self.require_br14_gnf_a17 || self.x0_frac_policy.is_some() || self.end_done || !self.st.hiding.x0()
        {
            return no(V4Site::Statement, "invalid declared embedding fraction context");
        }
        self.x0_frac_policy = Some((frac, embedding_frac));
        Ok(())
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn x0_frac_context(&self, step: [u8; 32]) -> Option<crate::tv::x0_fraction::Context> {
        self.x0_frac_policy.map(|(frac, embedding_frac)| crate::tv::x0_fraction::Context {
            step, br14: self.boundary_record().root, frac, embedding_frac,
        })
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn stage_x0_frac(
        &mut self,
        root: [u8; 32],
        claim: crate::fasr_next::msc::LinClaim<crate::goldilocks::Ext>,
    ) -> Result<(), Refused> {
        use crate::fasr_next::msc::{OpeningKind, check_forms_in};
        use crate::tv::x0_fraction::{SOURCE_HOME, source};

        self.ledger.lin_claim()?;
        let slot = source()?;
        if self.x0_frac_policy.is_none()
            || root != self.boundary_record().root
            || self.br14_gnf_a17.len() != 2
            || self.br14_x0_frac.is_some()
            || claim.terms.len() != 2
            || claim.terms.iter().any(|term| term.oracle != ORACLE_BOUNDARY)
            || !claim.terms.iter().any(|term| term.oracle == slot.oracle && term.offset == slot.offset && term.log_size == slot.log_size)
            || !claim.terms.iter().any(|term| term.offset == SOURCE_HOME && term.log_size == 2)
            || check_forms_in(OpeningKind::End, std::slice::from_ref(&claim)).is_none()
        {
            return no(V4Site::Statement, "invalid BR14 embedding fraction opening inventory");
        }
        self.br14_x0_frac = Some(crate::tv::m1_bwd_chain::head_b3::head_b3_gf(&claim)?);
        Ok(())
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn x0_frac_opened(&self) -> usize {
        usize::from(self.end_done && self.br14_x0_frac.is_some())
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn stage_br14_layer_row_scales(
        &mut self,
        root: [u8; 32],
        mut claims: Vec<crate::fasr_next::msc::LinClaim<crate::goldilocks::Ext>>,
    ) -> Result<(), Refused> {
        use crate::fasr_next::msc::{OpeningKind, check_forms_in};
        self.ledger.lin_claim()?;
        claims.sort_by_cached_key(crate::fasr_next::msc::LinClaim::encode);
        if root != self.boundary_record().root
            || self.br14_a17_scales.is_empty()
            || !self.br14_layer_row_scales.is_empty()
            || claims.len() != crate::tv::b3_layer_row_scale::ROW_SCALE_VALUES
            || claims.iter().flat_map(|claim| &claim.terms).any(|term| term.oracle != ORACLE_BOUNDARY)
            || check_forms_in(OpeningKind::End, &claims).is_none()
        {
            return no(V4Site::Statement, "invalid BR14 layer row scale opening inventory");
        }
        self.br14_layer_row_scales = claims.iter().map(crate::tv::m1_bwd_chain::head_b3::head_b3_gf).collect::<Result<Vec<_>, _>>()?;
        Ok(())
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn br14_layer_row_scales_opened(&self) -> usize {
        if self.end_done { self.br14_layer_row_scales.len() } else { 0 }
    }

    /// Include each mirror claim whose N1b source already passed its layer opening.
    #[cfg(feature = "field_k3")]
    pub(crate) fn stage_br14_mlp_up(
        &mut self,
        root: [u8; 32],
        mut claims: Vec<crate::fasr_next::msc::LinClaim<crate::goldilocks::Ext>>,
    ) -> Result<(), Refused> {
        use crate::fasr_next::msc::{OpeningKind, check_forms_in};
        use crate::tv::b3_mlp_up::{UP_BR14_BASE, UP_BR14_LIMIT, UP_VALUES};
        self.ledger.lin_claim()?;
        if root != self.boundary_record().root
            || self.br14_layer_row_scales.is_empty()
            || self.br14_mlp_up.is_some()
            || claims.len() != UP_VALUES
            || claims.iter().flat_map(|claim| &claim.terms).any(|term| {
                term.oracle != ORACLE_BOUNDARY
                    || !(UP_BR14_BASE..UP_BR14_LIMIT).contains(&term.offset)
                    || term.offset + (1 << term.log_size) > UP_BR14_LIMIT
            })
        {
            return no(V4Site::Statement, "invalid BR14 MLP Up opening inventory");
        }
        claims.sort_by_cached_key(crate::fasr_next::msc::LinClaim::encode);
        if check_forms_in(OpeningKind::End, &claims).is_none() {
            return no(V4Site::Input, "invalid BR14 MLP Up closing forms");
        }
        let backward = claims.iter().map(crate::tv::m1_bwd_chain::head_b3::head_b3_gf).collect::<Result<Vec<_>, _>>()?;
        self.br14_mlp_up = Some(ForwardJoinOpenings { backward, forward: std::array::from_fn(|_| None) });
        Ok(())
    }

    /// Reuse the P4 Up evaluation already disclosed by SwiGLU.
    #[cfg(feature = "field_k3")]
    pub(crate) fn record_br14_forward_up(
        &mut self,
        layer: u32,
        weight_frac: Option<u32>,
        point: &[crate::goldilocks::Ext],
        value: crate::goldilocks::Ext,
    ) -> Result<(), Refused> {
        let Some(openings) = self.br14_mlp_up.as_mut() else { return Ok(()) };
        self.ledger.lin_claim()?;
        let Some(frac) = weight_frac else {
            return no(V4Site::Input, "missing forward MLP Up weight fraction");
        };
        let Some(slot) = openings.forward.get_mut(layer as usize) else {
            return no(V4Site::Input, "unexpected forward MLP Up layer");
        };
        if slot.is_some() {
            return no(V4Site::Input, "duplicate forward MLP Up opening");
        }
        let claim = crate::tv::b3_mlp_up::forward_claim(layer, frac, point, value)?;
        *slot = Some(crate::tv::m1_bwd_chain::head_b3::head_b3_gf(&claim)?);
        Ok(())
    }

    #[cfg(feature = "field_k3")]
    pub(crate) fn br14_mlp_up_opened(&self) -> usize {
        if self.end_done {
            self.br14_mlp_up.as_ref().map_or(0, |openings| openings.backward.len())
        } else {
            0
        }
    }

    /// Open the loss and dgrad joins alongside the original O_end schedule.
    #[cfg(feature = "field_k3")]
    pub(crate) fn stage_extended_backward_end(
        &mut self,
        root: [u8; 32],
        mut loss: Vec<crate::fasr_next::msc::LinClaim<crate::goldilocks::Ext>>,
        mut dgrad: Vec<crate::fasr_next::msc::LinClaim<crate::goldilocks::Ext>>,
    ) -> Result<(), Refused> {
        use crate::fasr_next::msc::{OpeningKind, check_forms_in};
        use crate::tv::b3_dgrad::{DGRAD_BR14_END, DGRAD_BR14_START, NANO_DGRAD_MODEL_CLAIMS};
        let want_loss = if self.br14_mlp_up.is_some() { 2 } else { 0 };
        let want_dgrad = if self.requires_b3_forward_operands() { NANO_DGRAD_MODEL_CLAIMS } else { 0 };
        if loss.len() != want_loss || dgrad.len() != want_dgrad {
            return no(V4Site::Input, "wrong Nano extended backward proof-end join count");
        }
        if loss.is_empty() && dgrad.is_empty() {
            return Ok(());
        }
        self.ledger.lin_claim()?;
        if self.doors != Doors::TrainingDev || self.end_done
            || root != self.boundary_record().root || self.br14_backward_joins.is_empty()
            || !self.br14_extended_backward_joins.is_empty()
            || loss.iter().any(|claim| {
                claim.terms.len() != 2 || claim.terms.iter().any(|term| term.oracle != ORACLE_BOUNDARY)
            })
            || dgrad.iter().any(|claim| {
                claim.terms.len() != 2
                    || claim.terms.iter().filter(|term| term.oracle == ORACLE_MODEL).count() != 1
                    || claim.terms.iter().filter(|term| {
                        term.oracle == ORACLE_BOUNDARY
                            && (DGRAD_BR14_START..DGRAD_BR14_END).contains(&term.offset)
                    }).count() != 1
            })
        {
            return no(V4Site::Input, "invalid Nano extended backward proof-end join inventory");
        }
        loss.append(&mut dgrad);
        loss.sort_by_cached_key(crate::fasr_next::msc::LinClaim::encode);
        if check_forms_in(OpeningKind::End, &loss).is_none() {
            return no(V4Site::Input, "invalid Nano extended backward proof-end join forms");
        }
        self.br14_extended_backward_joins = loss.iter()
            .map(crate::tv::m1_bwd_chain::head_b3::head_b3_gf)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(())
    }

    /// The MSC slot of the statement's own layout (never a caller's choice).
    pub fn msc_layout(&self) -> Result<crate::fasr_next::msc::MscLayout, Refused> {
        let (b, s, l) = self.st.shape;
        crate::fasr_next::msc::MscLayout::pe_opts(s, l, self.pe_opts_ex())
            .filter(|_| b == 1)
            .ok_or_else(|| Refused { site: V4Site::Input, why: format!("{NAME_MSC_LAYOUT}: PE({b}, {s}, {l})") })
    }

    /// E-18 (b)(4): the port's pad count equals the E-12 table.
    pub fn pad_check(&self, which: crate::skel::v4port::Joined, port: usize) -> Result<(), Refused> {
        use crate::skel::v4port::Joined;
        let want = match which {
            Joined::RowScale => cv::v4::n_pad_vars_rowscale(self.st.shape),
            Joined::LogitRow => cv::v4::n_pad_vars_logit(self.st.shape),
        };
        if want != u32::try_from(port).ok() {
            return no(V4Site::Input, format!("{NAME_PAD_DIFFER}: {which:?} port {port}, table {want:?}"));
        }
        Ok(())
    }

    /// The row-scale joined opening of the port batch (11.4 (c2) row 1) as 1
    /// linear claim: `z_star` and `y` are the port batch's own point and final,
    /// the pad count and the slots are the statement layout's (C2-2).
    pub fn rowscale_joined(&mut self, z_star: &[cv::gf::E], y: cv::gf::E) -> Result<(), Refused> {
        let c = cv::v4::rowscale_claim_opts(self.st.shape, self.pe_opts_ex(), z_star, y)?;
        let c = self.head_final("rowscale_batch", c, y)?;
        self.lin_claim(c)
    }

    /// The committed logit row's joined opening (11.4 (c2) row 2) as 1 linear
    /// claim with 5 terms; the value is `y`.
    pub fn logit_joined(&mut self, z_star: &[cv::gf::E], y: cv::gf::E) -> Result<(), Refused> {
        let c = cv::v4::logit_claim_opts(self.st.shape, self.pe_opts_ex(), z_star, y)?;
        let c = self.head_final("logit_row_batch", c, y)?;
        self.lin_claim(c)
    }

    /// The closing claim of 1 masked sum-check (11.6 (d), D2's
    /// `msc::verify_instance`) into `Lambda`: D2's per-claim form checks
    /// (`LinFewTerms`, `LinRepeat`, `LinOnMask`), then the claim in RPCS-V's
    /// type, whose T2 bytes must equal D2's canonical encoding.
    pub fn msc_claim<C: crate::fasr_next::field::ChallengeField>(&mut self, c: &crate::fasr_next::msc::LinClaim<C>) -> Result<(), Refused> {
        use crate::fasr_next::msc;
        let canon = c.canonical();
        // the MSC slot is the statement's: every oracle-6 term lies inside it
        // (enforce under Doors::Record AND on every bwd statement, even under TestShapes)
        if matches!(self.doors, Doors::Record | Doors::TrainingDev) || self.st.bwd() {
            let lay = self.msc_layout()?;
            let (lo, hi) = (lay.base(), lay.base() + lay.cells());
            let off_slot = |t: &msc::LinTerm<C>| {
                t.oracle == ORACLE_BOUNDARY && (t.offset < lo || t.offset.saturating_add(1u64 << t.log_size) > hi)
            };
            if canon.terms.iter().any(off_slot) {
                return no(V4Site::Input, NAME_MSC_LAYOUT);
            }
        }
        clear_site();
        if msc::check_forms(std::slice::from_ref(&canon)).is_none() {
            return no(V4Site::Input, format!("linear claim form: {}", last_site()));
        }
        let e = |x: &C| -> Result<cv::gf::E, Refused> {
            let mut b = vec![0u8; 8 * C::DEGREE];
            x.write_le(&mut b);
            cv::gf::E::from_bytes(&b).ok_or_else(|| Refused { site: V4Site::Statement, why: "version 4 is GF(p^3)".into() })
        };
        let mut terms = Vec::with_capacity(canon.terms.len());
        for t in &canon.terms {
            let point = t.point.iter().map(e).collect::<Result<Vec<_>, _>>()?;
            terms.push(cv::LinTerm { oracle: t.oracle, offset: t.offset, log_size: t.log_size, point, coef: e(&t.coef)? });
        }
        let lc = LinClaim { terms, value: e(&canon.value)? };
        if live_e1() && lc.bytes() != canon.encode() {
            return no(V4Site::Input, NAME_LIN_ENC);
        }
        self.lin_claim(lc)
    }

    pub fn lambda(&self) -> &Lambda {
        &self.lambda
    }

    /// The `O_end` commitments: T1 in ascending oracle, mask last (11.4 (d)).
    /// The roots are `MR14`'s, `BR14`'s and the format-8 mask root.
    pub fn end_commitments(&self, model: (u32, u32), boundary: (u32, u32)) -> Vec<Commitment> {
        let m = self.st.mode;
        let mut cs = vec![
            Commitment { root: self.model_record().root, log_n: model.0, log_m: model.1, layer: END_LAYER_FIELD, oracle: ORACLE_MODEL, mode: m },
            Commitment { root: self.f6.boundary_root, log_n: boundary.0, log_m: boundary.1, layer: END_LAYER_FIELD, oracle: ORACLE_BOUNDARY, mode: m },
        ];
        if let (Some(root), true) = (self.f6.mask_root, is_hiding(m)) {
            let st = self.st.end_statement(model, boundary);
            let Shape { log_n, log_m, .. } = st.shapes[2];
            cs.push(Commitment { root, log_n, log_m, layer: END_LAYER_FIELD, oracle: ORACLE_END_MASK, mode: m });
        }
        cs
    }

    /// `O_end` (11.4 (f)), once, after every layer is CLOSED and the last
    /// claim on oracle 5 or 6: `C_end` from `t`'s digest, RPCS-V's T1-T11,
    /// then `t` absorbs `C_end`'s digest. `want`: the schedule's count.
    pub fn o_end<T: TChain>(&mut self, t: &mut T, p: &Params, want: Option<usize>) -> Result<(), Refused> {
        self.o_end_with(t, p, want, None, None).map(|_| ())
    }

    /// [`Self::o_end`] with the model and boundary shapes and the chain of
    /// a test door (`C_end` from `t` when `test_ch` is `None`). Returns
    /// `C_end`'s digest.
    pub fn o_end_with<T: TChain>(
        &mut self,
        t: &mut T,
        p: &Params,
        want: Option<usize>,
        test_shapes: Option<((u32, u32), (u32, u32))>,
        test_ch: Option<Blake3Chain>,
    ) -> Result<[u8; 32], Refused> {
        if (test_shapes.is_some() || test_ch.is_some()) && matches!(self.doors, Doors::Record | Doors::TrainingDev) {
            return no(V4Site::Statement, "test shapes need a test door");
        }
        self.challenge_ok()?;
        self.not_due()?;
        if self.end_done {
            return no(V4Site::Input, format!("{NAME_2ND_OPEN}: O_end"));
        }
        if !self.sched.done() {
            return order_no(NAME_NOT_CLOSED.to_string());
        }
        if let Some(n) = want {
            if n != self.lambda.len() {
                return no(V4Site::Input, format!("{NAME_COUNT_SCHED}: {} claims, schedule {n}", self.lambda.len()));
            }
        }
        if bwd::bwd_opts(self.st.design) != crate::fasr_next::c2p_verify::v4::PeOpts::FWD {
            self.check_no_clear_grad()?;
        }
        let (mo, bo) = test_shapes.unwrap_or((self.model, self.boundary));
        let cs = self.end_commitments(mo, bo);
        let st = match test_shapes {
            Some(_) => Statement { params: *p, ..self.st.end_statement(mo, bo) },
            None => self.st.end_statement(mo, bo),
        };
        let mr = self.model_record();
        let est = EndStatement { st, model_root: mr.root, boundary_root: self.f6.boundary_root, weights_hidden: self.st.hiding.weights() };
        let singles: Vec<Vec<Claim>> = cs
            .iter()
            .map(|c| match c.oracle {
                ORACLE_MODEL => self.lambda.model.clone(),
                ORACLE_BOUNDARY => self.lambda.boundary.clone(),
                _ => Vec::new(),
            })
            .collect();
        self.ledger.open(&cs)?;
        let mut ch = test_ch.unwrap_or_else(|| end_chain(&t.digest(), &est.st, p, self.st.hiding.0, &self.st.sb14()));
        let w = self.f6.end_wire.clone();
        #[cfg(feature = "field_k3")]
        if self.br14_attention_numerators.as_ref().is_some_and(|openings| openings.forward.iter().any(Option::is_none)) {
            return no(V4Site::Input, "missing BR14 forward attention numerator openings");
        }
        #[cfg(feature = "field_k3")]
        if self.br14_mlp_up.as_ref().is_some_and(|openings| openings.forward.iter().any(Option::is_none)) {
            return no(V4Site::Input, "missing BR14 forward MLP Up openings");
        }
        #[cfg(feature = "field_k3")]
        if self.require_br14_gnf_a17 && (self.br14_gnf_a17.len() != 2 || self.br14_wgrad_end.is_none()) {
            return no(V4Site::Input, "missing BR14 GNF operand or exact A17 scale opening");
        }
        #[cfg(feature = "field_k3")]
        if self.x0_frac_policy.is_some() && (self.br14_x0_frac.is_none() || self.br14_wgrad_end.is_none()) {
            return no(V4Site::Input, "missing BR14 embedding fraction opening");
        }
        #[cfg(feature = "field_k3")]
        let joined_lin = self.br14_wgrad_end.as_ref().map(|batch| {
            let mut lin = self.lambda.lin.clone();
            lin.extend_from_slice(batch);
            lin.extend_from_slice(&self.br14_gradient_bridge);
            lin.extend_from_slice(&self.br14_backward_joins);
            lin.extend_from_slice(&self.br14_extended_backward_joins);
            lin.extend_from_slice(&self.br14_a17_scales);
            lin.extend_from_slice(&self.br14_gnf_a17);
            lin.extend(self.br14_x0_frac.iter().cloned());
            lin.extend_from_slice(&self.br14_layer_row_scales);
            if let Some(openings) = self.br14_attention_numerators.as_ref() {
                lin.extend_from_slice(&openings.backward);
                lin.extend(openings.forward.iter().flatten().cloned());
            }
            if let Some(openings) = self.br14_mlp_up.as_ref() {
                lin.extend_from_slice(&openings.backward);
                lin.extend(openings.forward.iter().flatten().cloned());
            }
            cv::verify::canonical_lin(&lin)
        });
        #[cfg(feature = "field_k3")]
        let lin = joined_lin.as_deref().unwrap_or(&self.lambda.lin);
        #[cfg(not(feature = "field_k3"))]
        let lin = &self.lambda.lin;
        match self.doors {
            Doors::Record | Doors::TrainingDev => {
                cv::v4::check_end_at(&est, self.st.shape)?;
                cv::verify_end(&mut ch, &est, p, &cs, &singles, lin, &w)?;
            }
            #[cfg(any(test, feature = "test-support"))]
            Doors::TestShapes => cv::v4::verify_end_test(&mut ch, &est, p, &cs, &singles, lin, &w)?,
            #[cfg(any(test, feature = "test-support"))]
            Doors::Kat => kat_doors::end(&mut ch, &est, p, &cs, &singles, lin, &w)?,
        }
        let d = ch.digest();
        t.absorb_bytes(SYNC);
        t.absorb_bytes(&d);
        self.end_done = true;
        Ok(d)
    }

    /// V-M4: every layer CLOSED, no group end due, `O_end` ran once.
    pub fn done(&self) -> Result<(), Refused> {
        self.not_due()?;
        if !self.sched.done() {
            return order_no(NAME_NOT_CLOSED.to_string());
        }
        if !self.end_done {
            return order_no("the proof ended before O_end".to_string());
        }
        Ok(())
    }
}

/// The site of the last `fasr_next` refusal (named in test builds only).
fn last_site() -> String {
    #[cfg(any(test, feature = "test-support"))]
    {
        format!("{:?}", crate::fasr_next::site::last_reject())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        "msc::check_forms".to_string()
    }
}

fn clear_site() {
    #[cfg(any(test, feature = "test-support"))]
    crate::fasr_next::site::clear_reject();
}

/// A version-4 opening is mode 0 or 7: modes 1 and 3 by name (11.1).
#[cfg(any(test, feature = "test-support"))]
fn v4_modes(st: &Statement) -> Result<(), Refused> {
    match st.mode {
        1 | 3 => cv::check_layer_v4(st).map_err(Refused::from),
        _ => Ok(()),
    }
}

/// RPCS's KAT `Params` (no statement door): the test build's doors.
#[cfg(test)]
mod kat_doors {
    use super::*;

    pub fn layer<C: FsChain>(ch: &mut C, st: &Statement, p: &Params, cs: &[Commitment], cl: &[Vec<Claim>], w: &[u8]) -> Result<(), Refusal> {
        cv::verify::verify_rec(ch, st, p, cs, cl, w, None)
    }

    pub fn prefix<C: FsChain>(ch: &mut C, st: &Statement, p: &Params, cs: &[Commitment], cl: &[Vec<Claim>], w: &[u8]) -> Result<DeferRecord, Refusal> {
        cv::v4::verify_prefix_rec(ch, st, p, cs, cl, w)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn end<C: FsChain>(ch: &mut C, est: &EndStatement, p: &Params, cs: &[Commitment], s: &[Vec<Claim>], lin: &[LinClaim], w: &[u8]) -> Result<(), Refusal> {
        cv::v4::verify_end_rec(ch, est, p, cs, s, lin, w, None)
    }
}

/// Outside `cargo test` the KAT door refuses (its doors are test-only).
#[cfg(all(feature = "test-support", not(test)))]
mod kat_doors {
    use super::*;

    fn none<T>() -> Result<T, Refusal> {
        Err(Refusal { site: cv::Site::Statement, why: "the KAT door runs in test builds only".into() })
    }

    pub fn layer<C: FsChain>(_: &mut C, _: &Statement, _: &Params, _: &[Commitment], _: &[Vec<Claim>], _: &[u8]) -> Result<(), Refusal> {
        none()
    }

    pub fn prefix<C: FsChain>(_: &mut C, _: &Statement, _: &Params, _: &[Commitment], _: &[Vec<Claim>], _: &[u8]) -> Result<DeferRecord, Refusal> {
        none()
    }

    #[allow(clippy::too_many_arguments)]
    pub fn end<C: FsChain>(_: &mut C, _: &EndStatement, _: &Params, _: &[Commitment], _: &[Vec<Claim>], _: &[LinClaim], _: &[u8]) -> Result<(), Refusal> {
        none()
    }
}

#[cfg(any(test, feature = "test-support"))]
pub mod kill {
    use std::cell::Cell;
    thread_local! {
        /// The cross-author E1 check off (kill tests only).
        pub static E1_OFF: Cell<bool> = const { Cell::new(false) };
        /// The E-19 SiLU-field refusal off (kill tests only; in-process harnesses).
        pub static E19_OFF: Cell<bool> = const { Cell::new(false) };
    }
}

fn live_e1() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        !kill::E1_OFF.with(|c| c.get())
    }
    #[cfg(not(any(test, feature = "test-support")))]
    true
}

// ---- the file route (zkml_verify_file at statement version 4)

/// Decode the port part of a version-4 file: the masked-port switch is set from the
/// statement byte first, because the decode reads the tails and runs before `absorb_sb14`.
pub fn open_decode(
    path: &str,
    stmt_byte: u8,
    end: u64,
) -> std::io::Result<(zkml_verifier::sound_inference::SoundInferenceStatement, crate::proof_wire::StreamedProof)> {
    crate::resident::reduce::masked_port::set_statement_byte(stmt_byte);
    crate::proof_wire::open_proof_file_bounded(path, Some(end))
}

/// Open a version-4 file for the port body: the section is read and the
/// statement screened and parsed (V-M1) before any event, every refusal by
/// name and never a panic. On success the section entries are installed for
/// the port's layer state and the [`V4Verifier`] is installed as the body
/// driver ([`crate::skel::v4drv`]); the caller then runs the port body, which
/// ends in `O_end`. `pins` are the auditor's (the expectation's `V4Pins`).
pub fn open_v4(
    path: &str,
    sv: &StatementVersion,
    design: Option<LayerDesign>,
    pins: Option<&zkml_verifier::expectation::V4Pins>,
    doors: Doors,
) -> Result<(zkml_verifier::sound_inference::SoundInferenceStatement, crate::proof_wire::StreamedProof), Refused> {
    // The decoder key is SB14[8] = the adopted version, set before any decode.
    crate::resident::reduce::masked_port::set_statement_byte(sv.stmt_version);
    // base_version(0xF4 and 0xF5) is 4: refuse DEV by name before any version-keyed use.
    if let Some(name) = zkml_verifier::fasr_next::dev_refusal(sv.stmt_version) {
        return no(V4Site::Statement, name);
    }
    let io = |e: std::io::Error| Refused { site: V4Site::Shape, why: format!("undecodable: {e}") };
    let (sec, end) = crate::skel::read_section_file(path).map_err(io)?;
    let (stmt, sp) = open_decode(path, sv.stmt_version, end).map_err(io)?;
    let shape = |n: usize| u32::try_from(n).ok();
    let (Some(s_vars), Some(l)) = (shape(stmt.dims.n_s_vars), shape(stmt.layers.len())) else {
        return no(V4Site::Shape, "statement shape out of range");
    };
    if s_vars >= 32 {
        return no(V4Site::Shape, "statement shape out of range");
    }
    if zkml_verifier::fasr_next::base_version(sv.stmt_version) >= STMT_V14 {
        refuse_v4_silu_fields(&stmt)?;
    }
    let Some(pins) = pins else {
        return no(V4Site::Statement, NAME_NO_V4_PINS);
    };
    let hiding = stmt.hiding;
    dev_door(hiding.weights(), pins.mode, doors)?;
    response_len_ok_v4(
        hiding.weights(),
        design,
        1usize << s_vars,
        stmt.prompt_len,
        stmt.response.len(),
        stmt.eos_ids.is_empty(),
    )?;
    let mode = if hiding.weights() { MODE_H1K3E } else { MODE_OPEN };
    let open = mode == MODE_OPEN;
    let st = V4Stmt {
        sv: sv.clone(),
        design,
        shape: (1, 1u32 << s_vars, l),
        mode,
        hiding,
        token_ids: stmt.token_ids.is_some(),
        model_root: open.then_some(pins.model.root),
        boundary_root: open.then_some(pins.boundary.root),
        pins: Some(pins.clone()),
    };
    let mut v = V4Verifier::new(st, &sec, doors)?;
    crate::skel::full::check_layer_count(v.f6.entries.len(), stmt.layers.len())
        .map_err(|w| Refused { site: V4Site::Shape, why: w })?;
    crate::skel::full::install_sections(v.take_entries());
    crate::skel::v4drv::install(v);
    crate::skel::v4drv::set_heads(stmt.dims.n_q_heads, stmt.dims.n_kv_heads);
    crate::skel::v4drv::set_tokens(stmt.token_ids.clone());
    Ok((stmt, sp))
}

/// Restrict the standalone training route to the registered private Nano layout.
fn check_training_dev_scope(version: u8, design: Option<LayerDesign>, shape: (u32, u32, u32), private: bool, mode: u8) -> Result<(), Refused> {
    use zkml_verifier::fasr_next::{is_part_f, is_m1_chain_design, DEV_BUILD};
    let nano = crate::tv::f8_contract::NANO_SHAPE;
    if !DEV_BUILD
        || !is_part_f(version)
        || !design.is_some_and(|d| is_m1_chain_design(d.0))
        || shape != (u32::from(nano.batch_seqs), u32::from(nano.seq), u32::from(nano.n_layers))
        || !private
        || mode != MODE_H1K3E
    {
        return no(V4Site::Statement, "standalone DEV training accepts only the registered private Nano chain layout");
    }
    Ok(())
}

/// Generic record verification refuses private-weights files. The training
/// entry has its own development policy, checked above before any event.
pub fn dev_door(file_private: bool, pin_mode: u8, doors: Doors) -> Result<(), Refused> {
    if (file_private || pin_mode == MODE_H1K3E) && doors == Doors::Record {
        return no(V4Site::Statement, NAME_PRIVATE_DEV);
    }
    Ok(())
}

/// Check `response.len()` at v4 entry: inference stays fail-closed on empty
/// response (`R == 1` when private), while training (`LD_BWD`) admits `R == 0`
/// only with full `prompt_len == s_len` and empty `eos_ids`.
pub fn response_len_ok_v4(
    hiding_weights: bool,
    design: Option<LayerDesign>,
    s_len: usize,
    prompt_len: u32,
    response_len: usize,
    eos_empty: bool,
) -> Result<(), Refused> {
    if response_len == 0 {
        if !design_has_bwd(design) {
            return no(V4Site::Statement, NAME_R_NOT_1);
        }
        if prompt_len as usize != s_len || !eos_empty {
            return no(V4Site::Statement, NAME_TRAINING_RESPONSE);
        }
        return Ok(());
    }
    if hiding_weights && response_len != 1 {
        return no(V4Site::Statement, NAME_R_NOT_1);
    }
    Ok(())
}

/// Everything of [`open_v4`] and nothing of the body: `Ok` means the file
/// passed the checks that run before any event.
pub fn preflight_v4(
    path: &str,
    sv: &StatementVersion,
    design: Option<LayerDesign>,
    pins: Option<&zkml_verifier::expectation::V4Pins>,
) -> Result<(), Refused> {
    open_v4(path, sv, design, pins, Doors::Record).map(|_| {
        crate::skel::v4drv::take();
    })
}

pub mod mlph;
pub mod masked_arm;
pub mod msc_ds;
pub mod head_a;
pub mod bwd;
pub mod bwd_head;
pub mod bwd_layer;
pub mod bwd_graph;

#[cfg(all(test, feature = "field_k3"))]
mod msc_ds_tests;

#[cfg(all(test, feature = "field_k3"))]
mod msc_raised_kat;

#[cfg(all(test, feature = "field_k3"))]
mod private_tests;

#[cfg(test)]
mod e19_tests;

#[cfg(all(test, feature = "field_k3"))]
mod e2e;

#[cfg(all(test, feature = "field_k3"))]
mod c1a_tests;
#[cfg(all(test, feature = "field_k3", feature = "stmt_dev"))]
mod head_a_tests;
#[cfg(all(test, feature = "field_k3"))]
mod minput_tests;
#[cfg(all(test, feature = "field_k3"))]
mod clr67_tests;
#[cfg(all(test, feature = "field_k3"))]
mod cver_tests;
#[cfg(test)]
mod lin_door_tests;
#[cfg(test)]
mod port_tests;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod writer_tests;

#[cfg(test)]
mod section_values {
    use crate::skel::full::{FULL_VERSION, FULL_VERSION_C2P, FULL_VERSION_C2P_H, FULL_VERSION_H, FULL_VERSION_MULTI};

    #[test]
    fn section_first_u32_values_3_to_8_are_distinct() {
        let v = [FULL_VERSION, FULL_VERSION_C2P, FULL_VERSION_H, FULL_VERSION_C2P_H, FULL_VERSION_MULTI, super::FORMAT_V4];
        assert_eq!(v, [3, 4, 5, 6, 7, 8]);
        let mut s = v.to_vec();
        s.dedup();
        assert_eq!(s.len(), v.len());
    }
}

/// T-E19-10 (entry (i)) sits here: the tcb_scan refuses an include path with `..`.
#[cfg(test)]
mod e19_source_text {
    /// T-E19-10 (entry (i)): open_v4 calls the refusal before NAME_NO_V4_PINS and
    /// before dev_door, and only for version 4 and later.
    #[test]
    fn open_v4_calls_the_silu_refusal_first() {
        let src = include_str!("v4v.rs");
        let body = src.split("\npub fn open_v4(").nth(1).expect("open_v4");
        let body = body.split("\npub fn dev_door(").next().unwrap();
        let call = body.find("refuse_v4_silu_fields(&stmt)?").expect("the call");
        assert!(body.contains("zkml_verifier::fasr_next::base_version(sv.stmt_version) >= STMT_V14"), "version gate");
        assert!(!body.contains("skel::stmt_version"), "open_v4 reads the version parameter, never the adopted global");
        assert!(call < body.find("NAME_NO_V4_PINS").expect("pins refusal"), "before NAME_NO_V4_PINS");
        assert!(call < body.find("dev_door(").expect("dev_door"), "before dev_door");
        assert!(call > body.find("statement shape out of range").expect("shape refusals"), "after the shape checks");
    }
}

#[cfg(test)]
mod layer_lin_policy_tests {
    #[test]
    fn p_mc7_layer_lin_policy_refuses_a_masked_part_f_layer_with_no_list() {
        use super::layer_lin_policy;
        use crate::fasr_next::site::{clear_reject, last_reject, mutate, Site};
        clear_reject();
        assert!(layer_lin_policy(true, 7, false).is_err());
        assert_eq!(last_reject(), Some(Site::LayerLinMissing));
        assert!(layer_lin_policy(false, 7, false).is_ok(), "v4 private keeps its path");
        assert!(layer_lin_policy(true, 7, true).is_ok(), "list set");
        let _k = mutate(Site::LayerLinMissing);
        assert!(layer_lin_policy(true, 7, false).is_ok(), "kill");
    }
}

#[cfg(test)]
mod training_mode_response_tests {
    use super::{response_len_ok_v4, NAME_R_NOT_1, NAME_TRAINING_RESPONSE};
    use zkml_verifier::statement_v13::{LayerDesign, LD_BWD, LD_C2P, LD_CHAIN, LD_FULL, LD_OPT};

    #[test]
    fn v4_response_gate_refuses_empty_on_inference_and_accepts_on_training() {
        let inf = Some(LayerDesign(LD_FULL | LD_C2P));
        let bwd = Some(LayerDesign(LD_FULL | LD_C2P | LD_BWD));
        let b2 = Some(LayerDesign(LD_FULL | LD_C2P | LD_BWD | LD_CHAIN));
        let f8 = Some(LayerDesign(LD_FULL | LD_C2P | LD_BWD | LD_OPT | LD_CHAIN));

        // Inference MUST refuse R == 0 (both private and open).
        for hiding in [true, false] {
            for d in [None, Some(LayerDesign::PORT), inf] {
                let err = response_len_ok_v4(hiding, d, 256, 256, 0, true).unwrap_err();
                assert_eq!(err.why, NAME_R_NOT_1);
            }
        }
        // Inference private still accepts R == 1 and refuses R == 2.
        assert!(response_len_ok_v4(true, inf, 256, 256, 1, true).is_ok());
        assert_eq!(response_len_ok_v4(true, inf, 256, 256, 2, true).unwrap_err().why, NAME_R_NOT_1);

        // Training (0x38, 0xB8, 0xF8) accepts R == 0 when full prompt and empty eos_ids.
        for hiding in [true, false] {
            for d in [bwd, b2, f8] {
                assert!(response_len_ok_v4(hiding, d, 256, 256, 0, true).is_ok());
                let bad_len = response_len_ok_v4(hiding, d, 256, 255, 0, true).unwrap_err();
                assert_eq!(bad_len.why, NAME_TRAINING_RESPONSE);
                let bad_eos = response_len_ok_v4(hiding, d, 256, 256, 0, false).unwrap_err();
                assert_eq!(bad_eos.why, NAME_TRAINING_RESPONSE);
            }
        }
        // Legacy private B2 with R == 1 remains accepted; R == 2 still refused.
        assert!(response_len_ok_v4(true, b2, 256, 256, 1, true).is_ok());
        assert_eq!(response_len_ok_v4(true, b2, 256, 256, 2, true).unwrap_err().why, NAME_R_NOT_1);
    }
}
