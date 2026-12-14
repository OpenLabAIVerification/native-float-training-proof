//! MV2a (DEV, not of record): the masked arms of the Rowscale, Hadamard and
//! Batch verifiers, bound to MV2's unit core (`masked_arm`) on the port
//! transcript through the `TView` framing. The arm runs only when the
//! masked-port switch is on or the proof carries a masked block: a proof with
//! a block under a switch that is off is refused by name.
use super::masked_arm::{MaskRefusal, MaskedOut, MaskedUnit};
use super::{absorb_row_scales, eq_at, eq_weights_ext, lift, B, E};
use crate::matmul::EvalClaim;
use crate::skel::v4v::{Refused, V4Site};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use std::cell::{Cell, RefCell};

/// What a masked port unit sends after the clear fields are emptied (D23 (2),
/// (4), (5)): `mu_t`, the form (b) rounds, the masked finals.
#[derive(Clone, Debug, PartialEq)]
pub struct MaskedPort {
    pub mu_t: E,
    pub rounds: Vec<Vec<E>>,
    pub finals: Vec<E>,
}

pub const NAME_CLEAR_ROUNDS: &str = "clear rounds in a masked unit";
pub const NAME_ARITY: &str = "masked unit claim arity";
pub const NAME_RS_LINK: &str = "masked rowscale with committed scales";
/// C1a (M-X81 a, CC-47): the one statement byte at which the row scales stay in clear and
/// the committed-scale link is off. Never read from the environment.
pub const RS_LINK_OFF_BYTE: u8 = zkml_verifier::fasr_next::STMT_DEV;
/// Z2-A1: the C1b byte at which the same clear-scale form stands, while part 5 is on CLEAR_AT_C1B.
pub const RS_LINK_OFF_BYTE_C1B: u8 = zkml_verifier::fasr_next::STMT_DEV_C1B;
/// True only when the adopted statement byte is `RS_LINK_OFF_BYTE` (C1a, frozen on 0xF4 alone).
pub fn rs_link_off(stmt: u8) -> bool {
    stmt == RS_LINK_OFF_BYTE
}
/// True only at `RS_LINK_OFF_BYTE_C1B` (0xF5).
pub fn rs_link_off_c1b(stmt: u8) -> bool {
    stmt == RS_LINK_OFF_BYTE_C1B
}
/// The clear-scale form stands at 0xF4 and at 0xF5 (where [`c1b_gate`] on part 5 refuses it by
/// name once the part is off CLEAR_AT_C1B). The verifier call sites key on this one.
pub fn rs_link_off_part_f(stmt: u8) -> bool {
    rs_link_off(stmt) || rs_link_off_c1b(stmt)
}
/// The prove-log line of the no-link form.
pub const RS_LINK_OFF_LINE: &str = "[V4] C1a: row scales in clear, committed-scale link off at 0xF4 (CC-47)";
pub const NAME_FINALS_LEN: &str = "masked unit finals count";

/// The closing of one verified masked unit, for the layer T2 (D20, MLIN).
#[derive(Clone, Debug, PartialEq)]
pub struct Closing {
    pub site: &'static str,
    pub eps: E,
    pub point: Vec<E>,
    pub v: E,
    pub sigma: E,
    pub kappas: Vec<E>,
    /// The masked finals as sent (1 scalar claim each, P-CLAIM-99).
    pub finals: Vec<E>,
    /// The layer of the port body that holds the unit (v4port::set_layer).
    pub layer: Option<u32>,
    /// Form (b) inputs bound to earlier finals: (source index in the layer, final, alpha^i).
    pub edges: Vec<(usize, usize, E)>,
    /// Form (b): final `a` is the bound input of a later unit (no scalar claim of its own).
    pub bound: Vec<bool>,
    /// Form (b): the first refusal of `bind_inputs` at this receiver (read at layer end).
    pub edge_err: Option<String>,
    /// C1a class A: the call site (the kind when unsited), the clear value per final, and
    /// the unit's fold challenge (zero when no final is clear).
    pub call: &'static str,
    pub clear: Vec<Option<E>>,
    pub fold: E,
    /// d'_j of each round (degs_ts): the block form of round j (MSCDEG layout).
    pub degs: Vec<usize>,
}

/// Head counts of the layer shape the port lists follow: `(n_q_heads, n_kv_heads)`.
pub const HEADS_1B: (usize, usize) = (32, 8);
/// Llama Nano 8M: 4 query heads, 1 key/value group (PLAN D14; sprint spec section 1.1).
pub const HEADS_NANO: (usize, usize) = (4, 1);
/// Refusal text of a head shape the port lists cannot follow.
pub const NAME_HEADS: &str = "masked port: head shape (n_q, n_kv) with n_kv >= 1 and n_kv dividing n_q";
/// Causal blocks of each head's scores (CAUSAL_BLOCK_DEPTH = 3 gives 4 for every ns >= 4): a
/// cover count, not a head count, so it does not move with the head shape.
pub const CAUSAL_BLOCKS: usize = 4;

thread_local! {
    /// The head shape in force on this thread (the port lists below are functions of it).
    /// The default is the 1B shape, so a caller that never sets it keeps every 1B list; a
    /// Nano proof or verify run that does not set it fails closed on the count refusals.
    static HEADS: Cell<(usize, usize)> = const { Cell::new(HEADS_1B) };
}

/// Check a head shape: `n_kv >= 1` and `n_kv` divides `n_q` (the group size `n_q / n_kv` is whole).
pub fn check_heads(n_q: usize, n_kv: usize) -> Result<(), String> {
    if n_q == 0 || n_kv == 0 || n_q % n_kv != 0 {
        return Err(format!("{NAME_HEADS}: ({n_q}, {n_kv})"));
    }
    Ok(())
}

/// Set the head shape of this thread. Refused by name (and left unchanged) on a bad shape.
pub fn set_heads(n_q: usize, n_kv: usize) -> Result<(), String> {
    check_heads(n_q, n_kv)?;
    HEADS.with(|h| h.set((n_q, n_kv)));
    Ok(())
}

/// The head shape in force on this thread.
pub fn heads() -> (usize, usize) {
    HEADS.with(|h| h.get())
}

/// Back to the 1B shape on this thread.
pub fn reset_heads() {
    HEADS.with(|h| h.set(HEADS_1B));
}

/// Scope guard of a head shape: the previous shape comes back at drop.
pub struct HeadsGuard(Option<(usize, usize)>);

impl HeadsGuard {
    /// Set `(n_q, n_kv)` until the guard drops. Refused by name on a bad shape.
    pub fn new(n_q: usize, n_kv: usize) -> Result<Self, String> {
        check_heads(n_q, n_kv)?;
        let prev = heads();
        HEADS.with(|h| h.set((n_q, n_kv)));
        Ok(HeadsGuard(Some(prev)))
    }
}

impl Drop for HeadsGuard {
    fn drop(&mut self) {
        if let Some(p) = self.0.take() {
            HEADS.with(|h| h.set(p));
        }
    }
}

/// Class A clear finals of `(n_q, n_kv)`: 2 n_q + 2 n_kv + 5 (85 at 1B, 15 at Nano).
pub fn vf_at_c1a_for(n_q: usize, n_kv: usize) -> [(&'static str, &'static str, usize, usize); 9] {
    [
        ("av_mm", "mm", 0, n_q),
        ("q_join", "batch", 0, n_q),
        ("k_batch", "batch", 0, n_kv),
        ("v_batch", "batch", 0, n_kv),
        ("n1_batch", "batch", 0, 1),
        ("normed_batch", "batch", 0, 1),
        ("swiglu", "hadamard", 0, 1),
        ("x2_batch", "batch", 0, 1),
        ("x_batch", "batch", 0, 1),
    ]
}

/// Class C clear finals of `(n_q, n_kv)`: n_q + n_kv + 1 (41 at 1B, 6 at Nano).
pub fn vf_c_at_c1a_for(n_q: usize, n_kv: usize) -> [(&'static str, &'static str, usize, usize); 3] {
    [("q_rope", "rope", 0, n_q), ("k_rope", "rope", 0, n_kv), ("swiglu", "hadamard", 1, 1)]
}

/// Clear class A finals per layer of a shape: 2 n_q + 2 n_kv + 5.
pub fn vf_class_a_for(n_q: usize, n_kv: usize) -> usize {
    2 * n_q + 2 * n_kv + 5
}

/// Clear class C finals per layer of a shape: n_q + n_kv + 1.
pub fn vf_class_c_for(n_q: usize, n_kv: usize) -> usize {
    n_q + n_kv + 1
}

/// All clear finals per layer of a shape: 3 n_q + 3 n_kv + 6 (126 at 1B, 21 at Nano).
pub fn vf_all_per_layer_for(n_q: usize, n_kv: usize) -> usize {
    vf_class_a_for(n_q, n_kv) + vf_class_c_for(n_q, n_kv)
}

/// Finals (home scalars) per layer of a shape: 12 n_q + 3 n_kv + 9 (417 at 1B, 60 at Nano).
pub fn finals_per_layer_for(n_q: usize, n_kv: usize) -> usize {
    12 * n_q + 3 * n_kv + 9
}

/// Class B edges per layer of a shape: 9 n_q + 3 (291 at 1B, 39 at Nano).
pub fn formb_b_per_layer_for(n_q: usize) -> usize {
    CAUSAL_BLOCKS * 2 * n_q + n_q + 3
}

/// Port units per layer of a shape, every optional unit present: 7 n_q + 3 n_kv + 8
/// (256 at 1B, 39 at Nano).
pub fn port_unit_count_for(n_q: usize, n_kv: usize) -> usize {
    5 + 7 * n_q + 3 * n_kv + 3
}

/// C1a clear class A finals (M-X85, M-X86, M-X91): (call site, kind, final, units per layer).
/// The list is closed: 85 clear finals per layer, each folded into its unit's sigma claim.
/// This constant is the 1B list; the verifier reads [`vf_list`], which follows [`heads`].
pub const VF_AT_C1A: [(&str, &str, usize, usize); 9] = [
    ("av_mm", "mm", 0, 32),
    ("q_join", "batch", 0, 32),
    ("k_batch", "batch", 0, 8),
    ("v_batch", "batch", 0, 8),
    ("n1_batch", "batch", 0, 1),
    ("normed_batch", "batch", 0, 1),
    ("swiglu", "hadamard", 0, 1),
    ("x2_batch", "batch", 0, 1),
    ("x_batch", "batch", 0, 1),
];
pub const VF_PER_LAYER: usize = 85;
/// C1a clear part 8 (D-15I, CLASSC-FINAL-CLEAR-C1A): the class C finals (into a weight
/// matmul) sent clear in the class A fold form, at byte 0xF4 only. 32 + 8 + 1 = 41.
pub const VF_C_AT_C1A: [(&str, &str, usize, usize); 3] = [
    ("q_rope", "rope", 0, 32),
    ("k_rope", "rope", 0, 8),
    ("swiglu", "hadamard", 1, 1),
];
pub const VF_C_PER_LAYER: usize = 41;
/// All clear finals of a layer at C1a: 85 class A + 41 class C, of 417 finals.
pub const VF_ALL_PER_LAYER: usize = VF_PER_LAYER + VF_C_PER_LAYER;
pub const FINALS_PER_LAYER: usize = 417;
pub const NAME_VF_BYTE: &str = "clear class A or C final outside the DEV statement byte";
pub const NAME_VF_SITE: &str = "clear final at a site not in the C1a class A or C list";
pub const NAME_VF_COUNT: &str = "C1a clear class A and C final list of the layer";
pub const NAME_VF_BOUND: &str = "C1a clear final also bound as a form (b) input";
pub const NAME_VF_FOLD: &str = "C1a folded clear final cell not in exactly 1 term";
#[cfg(test)]
thread_local! {
    pub(crate) static VF_PER_LAYER_TEST: Cell<Option<usize>> = const { Cell::new(None) };
    /// Planted fault for the SHIFT test: every fold weight is 1.
    pub(crate) static FOLD_W_ONE: Cell<bool> = const { Cell::new(false) };
    pub(crate) static VF_UNITS_TEST: std::cell::RefCell<Option<Vec<&'static str>>> = const { std::cell::RefCell::new(None) };
}
/// The closed clear list of byte 0xF4 for the head shape in force: class A, then class C.
pub fn vf_list() -> Vec<(&'static str, &'static str, usize, usize)> {
    let (h, kv) = heads();
    vf_list_for(h, kv)
}
/// [`vf_list`] of an explicit head shape.
pub fn vf_list_for(n_q: usize, n_kv: usize) -> Vec<(&'static str, &'static str, usize, usize)> {
    let mut v = vf_at_c1a_for(n_q, n_kv).to_vec();
    v.extend(vf_c_at_c1a_for(n_q, n_kv));
    v
}
/// The clear finals of call `site`, ascending (the C1A_VF absorb order).
pub fn vf_atoms(site: &str) -> Vec<usize> {
    let mut a: Vec<usize> = vf_list().iter().filter(|x| x.0 == site).map(|x| x.2).collect();
    a.sort_unstable();
    a
}
/// The clear count a layer must hold: 126 at 1B, 21 at Nano (a unit test may set its toy
/// layer's count).
pub fn vf_per_layer() -> usize {
    #[cfg(test)]
    if let Some(n) = VF_PER_LAYER_TEST.with(|c| c.get()) {
        return n;
    }
    // a toy layer that sets its class B count holds no class A list unless it sets one
    #[cfg(test)]
    if B_PER_LAYER_TEST.with(|c| c.get()).is_some() {
        return 0;
    }
    let (h, kv) = heads();
    vf_all_per_layer_for(h, kv)
}

/// Is final `atom` of a `kind` unit at call `site` clear (class A or C)? At byte 0xF4 a listed
/// final is always clear; a nonzero clear field elsewhere is refused by name. An unsited
/// call (site == kind) keeps the arm's ClearFinal refusal.
pub fn vf_gate(site: &str, kind: &str, atom: usize, nonzero: bool) -> Result<bool, Refused> {
    let listed = vf_list().iter().any(|&(s, k, a, _)| s == site && k == kind && a == atom);
    match (statement(), listed) {
        // Z2-A1: at 0xF5 a listed final is clear only while its part is on CLEAR_AT_C1B.
        (true, true) => match vf_part(site, kind, atom).map_or(Ok(()), c1b_gate) {
            Ok(()) => Ok(true),
            Err(n) => Err(Refused { site: V4Site::Statement, why: n.to_string() }),
        },
        _ if !nonzero || site == kind => Ok(false),
        (false, _) => Err(Refused { site: V4Site::Statement, why: NAME_VF_BYTE.to_string() }),
        (true, false) => Err(Refused { site: V4Site::Statement, why: NAME_VF_SITE.to_string() }),
    }
}

/// The C1a fold challenge of 1 unit: absorb its clear finals, then draw alpha in GF(p^3).
/// Called after SC_FINALS (fa fixed), before the consumer absorbs vf as its claim.
pub fn c1a_fold(t: &mut Transcript, vf: &[E]) -> E {
    use crate::fasr_next::field::ChallengeField;
    let mut view = crate::fasr_next::tview::TView::new(t);
    crate::fasr_next::fs::absorb_ext(&mut view, crate::fasr_next::tags::C1A_VF, vf);
    <E as ChallengeField>::challenge(&mut view, crate::fasr_next::tags::C1A_FOLD)
}

/// Fold weight of final `atom` of a unit with challenge `alpha`: alpha^(atom + 1).
pub fn fold_weight(alpha: E, atom: usize) -> E {
    #[cfg(test)]
    if FOLD_W_ONE.with(|c| c.get()) {
        return E::one();
    }
    let mut w = alpha;
    for _ in 0..atom {
        w *= alpha;
    }
    w
}

/// Mark the clear finals (atom, vf) of the last closing, ascending, and draw 1 fold challenge.
fn mark_clear(t: &mut Transcript, site: &str, vf: &[(usize, E)]) {
    let site = vf_list().iter().find(|x| x.0 == site).map_or("unlisted", |x| x.0);
    let vals: Vec<E> = vf.iter().map(|x| x.1).collect();
    let alpha = c1a_fold(t, &vals);
    CLOSINGS.with(|c| {
        if let Some(last) = c.borrow_mut().last_mut() {
            last.call = site;
            for &(atom, v) in vf {
                last.clear[atom] = Some(v);
            }
            last.fold = alpha;
        }
    });
}

/// The public unit name of each place of the layer: port_units order (a unit test sets its
/// toy layer, else its form (b) sites stand in).
pub fn vf_units() -> Vec<&'static str> {
    #[cfg(test)]
    {
        if let Some(u) = VF_UNITS_TEST.with(|c| c.borrow().clone()) {
            return u;
        }
        if let Some((sites, _)) = EDGES_TEST.with(|c| c.borrow().clone()) {
            return sites;
        }
    }
    port_units()
}

/// The closed class A list of 1 layer, by public tuple: the closing at place i holds a clear
/// final a iff (unit i, a) is on VF_AT_C1A, under that unit's call tag; nothing else is clear.
pub fn vf_check(cl: &[Closing]) -> Result<usize, String> {
    let units = vf_units();
    let list = vf_list();
    if units.len() != cl.len() {
        return Err(format!("{NAME_VF_COUNT}: {} closings, {} public units", cl.len(), units.len()));
    }
    let mut n = 0;
    for (i, (c, &u)) in cl.iter().zip(&units).enumerate() {
        let want: Vec<usize> = list.iter().filter(|x| x.0 == u && x.1 == c.site).map(|x| x.2).collect();
        for (a, v) in c.clear.iter().enumerate() {
            if v.is_some() != want.contains(&a) || (v.is_some() && c.call != u) {
                return Err(format!("{NAME_VF_COUNT}: place {i} ({u}, call {}) final {a} clear {}", c.call, v.is_some()));
            }
            // Z2-A1: at 0xF5 each clear final's part must be on CLEAR_AT_C1B.
            if v.is_some() {
                if let Some(p) = vf_part(u, c.site, a) {
                    c1b_gate(p).map_err(str::to_string)?;
                }
            }
            n += usize::from(v.is_some());
        }
    }
    if n != vf_per_layer() {
        return Err(format!("{NAME_VF_COUNT}: {n} clear finals, expected {}", vf_per_layer()));
    }
    Ok(n)
}

/// Class B finals of 1 layer (128 scores_mm.0, 128 scores_mm.1, 32 av_mm.1, 3 norm edges).
/// Cross-check only: the count a layer binds is the length of `formb_edge_list`.
pub const FORMB_B_PER_LAYER: usize = 291;
pub const NAME_EDGE_COUNT: &str = "form (b): class B final count of the layer";
pub const NAME_EDGE_TWICE: &str = "form (b): a bound final cell is not in exactly 1 claim";
pub const NAME_EDGE_SITE: &str = "form (b): a unit is not the public unit of its place";
pub const NAME_EDGE_UNBOUND: &str = "form (b): a class B final is not bound by its receiving unit";

/// 1 class B edge: (source unit, final, receiving unit, input port), units by place in layer.
pub type FormbEdge = (usize, usize, usize, usize);

#[cfg(test)]
thread_local! {
    pub(crate) static B_PER_LAYER_TEST: Cell<Option<usize>> = const { Cell::new(None) };
    /// A toy layer's public units (verifier sites) and edge list.
    pub(crate) static EDGES_TEST: RefCell<Option<(Vec<&'static str>, Vec<FormbEdge>)>> = const { RefCell::new(None) };
}
/// The class B count cross-check: 291 at 1B, 39 at Nano (a unit test may set its toy layer's
/// count).
pub fn formb_b_per_layer() -> usize {
    #[cfg(test)]
    if let Some(n) = B_PER_LAYER_TEST.with(|c| c.get()) {
        return n;
    }
    formb_b_per_layer_for(heads().0)
}

/// The port units of 1 layer in the public order of msc_route::port_layer_list, every
/// optional unit present (256 at 1B, 39 at Nano): the shared list; msc_route tests that both
/// are equal. It follows the head shape in force ([`heads`]).
pub fn port_units() -> Vec<&'static str> {
    let (h, kv) = heads();
    port_units_for(h, kv)
}

/// [`port_units`] of an explicit head shape: 5 head-free units, `n_q` head blocks of 7,
/// `n_kv` group blocks of 3, then the 3 tail units.
pub fn port_units_for(n_q: usize, n_kv: usize) -> Vec<&'static str> {
    let mut v = vec!["swiglu", "normed_batch", "normed_wide_join", "mlp_norm", "x2_batch"];
    for _ in 0..n_q {
        v.extend(["av_mm", "scores_mm", "scores_mm", "scores_mm", "scores_mm", "q_join", "q_rope"]);
    }
    for _ in 0..n_kv {
        v.extend(["k_batch", "k_rope", "v_batch"]);
    }
    v.extend(["n1_batch", "n1_norm", "x_batch"]);
    v
}

/// The verifier site of a port unit (the `site` of its Closing).
pub fn verifier_site(unit: &str) -> &'static str {
    match unit {
        "swiglu" => "hadamard",
        "av_mm" | "scores_mm" => "mm",
        "q_rope" | "k_rope" => "rope",
        "mlp_norm" | "n1_norm" => "rowscale",
        _ => "batch",
    }
}

/// The public class B edges of 1 full layer (291 at 1B, 39 at Nano), for the head shape in
/// force ([`heads`]). Head h reads kv group h / g with g = n_q / n_kv (4 in both shapes).
/// Ports: q_join of h reads scores_mm j at j; k_batch of the group reads scores_mm j of head h
/// at 4 (h mod g) + j; v_batch of the group reads av_mm.1 of h at h mod g; mlp_norm reads
/// normed_wide_join.0 at 0; x2_batch and x_batch read their norm at 1 (after the residual).
pub fn formb_edge_list_full() -> Vec<FormbEdge> {
    let (h, kv) = heads();
    formb_edge_list_for(h, kv)
}

/// [`formb_edge_list_full`] of an explicit head shape. `kv = 5 + 7 n_q + 3 g`; the tail edge
/// is (n1_norm, 0, x_batch, 1) at `(5 + 7 n_q + 3 n_kv + 1, 0, +2, 1)`: (254, 0, 255, 1) at
/// 1B, (37, 0, 38, 1) at Nano. A shape that fails [`check_heads`] gives an empty list, so a
/// verifier that kept a bad shape refuses at the count check.
pub fn formb_edge_list_for(n_q: usize, n_kv: usize) -> Vec<FormbEdge> {
    if check_heads(n_q, n_kv).is_err() {
        return Vec::new();
    }
    let gs = n_q / n_kv;
    let head = |h: usize| 5 + 7 * h;
    let kv = |g: usize| 5 + 7 * n_q + 3 * g;
    let tail = 5 + 7 * n_q + 3 * n_kv + 1;
    let mut e = vec![(2, 0, 3, 0), (3, 0, 4, 1), (tail, 0, tail + 1, 1)];
    for h in 0..n_q {
        for j in 0..CAUSAL_BLOCKS {
            e.push((head(h) + 1 + j, 0, head(h) + 5, j));
            e.push((head(h) + 1 + j, 1, kv(h / gs), CAUSAL_BLOCKS * (h % gs) + j));
        }
        e.push((head(h), 1, kv(h / gs) + 2, h % gs));
    }
    e
}

/// The public units (verifier sites) and edges of the layer.
pub fn formb_layer() -> (Vec<&'static str>, Vec<FormbEdge>) {
    #[cfg(test)]
    if let Some(x) = EDGES_TEST.with(|c| c.borrow().clone()) {
        return x;
    }
    (port_units().iter().map(|u| verifier_site(u)).collect(), formb_edge_list_full())
}

/// Form (b): bind the inputs (claim value, alpha^i) of the unit just closed at `dest` by
/// tuple: each listed edge into this place binds its port to its source final, which
/// must equal the input value (else NAME_EDGE_SITE). A final not in the list is never bound.
fn bind_inputs(dest: &str, inputs: &[(E, E)]) {
    if !statement() {
        return;
    }
    let (sites, list) = formb_layer();
    CLOSINGS.with(|c| {
        let mut cl = c.borrow_mut();
        let Some(me) = cl.len().checked_sub(1) else { return };
        let layer = cl[me].layer;
        // a head unit (Z2-B) has no form (b) edge: its inputs are the claims of the head proof
        if layer.is_none() || layer == Some(crate::skel::mask_slot::HEAD_PORT_LAYER) {
            return;
        }
        let idx: Vec<usize> = (0..=me).filter(|&i| cl[i].layer == layer).collect();
        let place = idx.len() - 1;
        let mut err = None;
        if sites.get(place) != Some(&dest) {
            err = Some(format!("{NAME_EDGE_SITE}: place {place} is {dest}"));
        }
        let mut got: Vec<(usize, usize, E)> = Vec::new();
        for &(s, a, _, p) in list.iter().filter(|x| x.2 == place) {
            if err.is_some() {
                break;
            }
            let Some(&(value, w)) = inputs.get(p) else { continue };
            let src = idx.get(s).filter(|_| s < place).map(|&i| &cl[i]);
            match src.and_then(|x| x.finals.get(a).map(|f| (*f, x.bound[a] || x.clear[a].is_some()))) {
                Some((f, false)) if f == value => got.push((s, a, w)),
                Some((_, true)) => err = Some(format!("{NAME_EDGE_TWICE}: final {s}.{a}")),
                _ => err = Some(format!("{NAME_EDGE_SITE}: input {place}.{p} is not the final {s}.{a} of its tuple")),
            }
        }
        for &(s, a, _) in &got {
            cl[idx[s]].bound[a] = true;
        }
        cl[me].edges = got;
        cl[me].edge_err = err;
    });
}

/// Form (b) at layer end: every closing is the public unit of its place, no receiver
/// refused, every listed edge is bound, and the list has its cross-check count.
pub fn formb_layer_check(cl: &[Closing]) -> Result<usize, String> {
    let (sites, list) = formb_layer();
    if let Some(e) = cl.iter().find_map(|c| c.edge_err.clone()) {
        return Err(e);
    }
    let have: Vec<&str> = cl.iter().map(|c| c.site).collect();
    if have != sites {
        return Err(format!("{NAME_EDGE_SITE}: {} units, list has {}", have.len(), sites.len()));
    }
    if let Some(&(s, a, d, p)) = list.iter().find(|&&(s, a, _, _)| cl[s].bound.get(a) != Some(&true)) {
        return Err(format!("{NAME_EDGE_UNBOUND}: {s}.{a} -> {d}.{p}"));
    }
    let nb = bound_count(cl);
    if nb != list.len() || list.len() != formb_b_per_layer() {
        return Err(format!("{NAME_EDGE_COUNT}: {nb} bound, list {}, expected {}", list.len(), formb_b_per_layer()));
    }
    Ok(nb)
}

/// Count of bound finals in `cl` (1 layer).
pub fn bound_count(cl: &[Closing]) -> usize {
    cl.iter().map(|c| c.bound.iter().filter(|&&b| b).count()).sum()
}

thread_local! {
    static ON: Cell<bool> = const { Cell::new(false) };
    static BYTE: Cell<u8> = const { Cell::new(0) };
    static CLOSINGS: RefCell<Vec<Closing>> = const { RefCell::new(Vec::new()) };
}

/// The masked-port statement switch (default off: flag-off bytes and paths
/// are unchanged). Keyed on is_part_f via `set_statement_byte` (OWED: call at the verify entry).
pub fn set_statement(on: bool) {
    ON.with(|c| c.set(on));
}
/// Switch from the statement byte (SB14[8]): on only at the Part F DEV byte.
pub fn set_statement_byte(b: u8) {
    BYTE.with(|c| c.set(b));
    set_statement(zkml_verifier::fasr_next::is_part_f(b));
}
pub fn statement() -> bool {
    ON.with(|c| c.get())
}
/// The adopted statement byte as set by `set_statement_byte`.
pub fn statement_byte() -> u8 {
    BYTE.with(|c| c.get())
}
/// C1a (CC-40, M-X73 B): the sites whose batch stays clear under Part F (closed list, P-CLAIM-191).
pub const CLEAR_AT_C1A: &[&str] = &["logit_row_batch", "rowscale_batch"];
/// C1a (P-CLAIM-293): the B1 stub units of `mlp.h`, decoded plain (no tail), keyed on the
/// public statement (form B1 at version 4), never on a tag in the bytes.
pub const EMPTY_STUB_AT_C1A: &[&str] = &["mlp.h.exhibit_join", "mlp.h.down", "mlp.h.up"];
pub const NAME_TAIL_OMITTED: &str = "masked tail omitted at a unit the closed list marks masked";
/// The prover adopted the Part F statement byte (SB14 byte 8); no read of the switch.
pub fn adopted_part_f() -> bool {
    crate::skel::sb13().is_some_and(|s| s.get(8).copied().is_some_and(zkml_verifier::fasr_next::is_part_f))
}
/// Put-time key: the verifier's switch or the prover's adopted byte.
pub fn put_armed() -> bool {
    statement() || adopted_part_f()
}
/// Reader key of a B1 stub unit: plain decode, no tail (public statement only).
pub fn stub_decode() -> bool {
    statement() && crate::skel::silu_swap_on()
}
/// Reader key of a clear site: plain decode, no tail (closed list CLEAR_AT_C1A). At 0xF5 a site
/// whose part is off CLEAR_AT_C1B is a masked head unit (Z2-B): it has a tail.
pub fn clear_decode(site: &str) -> bool {
    statement() && CLEAR_AT_C1A.contains(&site) && !head_masked_at(statement_byte(), site)
}
/// Z2-B (D-27F, E-32 form A): is the head batch at `site` a masked head port unit at statement
/// byte `stmt`? Only at 0xF5, only for a site of parts 1 and 2, only once its part is off
/// CLEAR_AT_C1B. Inert at 0xF4 and at every other byte.
pub fn head_masked_at(stmt: u8, site: &str) -> bool {
    zkml_verifier::fasr_next::is_c1b(stmt) && part_of_clear_site(site).is_some_and(|p| !c1b_listed(p))
}
/// [`head_masked_at`] at the byte in force: the verifier's switch, else the prover's adopted byte.
pub fn head_masked(site: &str) -> bool {
    let b = if statement() { Some(statement_byte()) } else { crate::skel::sb13().and_then(|s| s.get(8).copied()) };
    b.is_some_and(|b| head_masked_at(b, site))
}
/// The head site as the static name of the codec (closing tag), `None` for a layer site.
pub fn head_site_static(site: &str) -> Option<&'static str> {
    crate::skel::mask_slot::HEAD_SITE_NAMES.iter().copied().find(|s| *s == site)
}
/// Mark the last closing of the thread as the head unit of `site` (Z2-B): the closing took the
/// head layer key during `batch_at`, this names its call so the O_end binder can place it.
pub fn tag_last_closing(site: &'static str) -> bool {
    CLOSINGS.with(|c| match c.borrow_mut().last_mut() {
        Some(x) if x.layer == Some(crate::skel::mask_slot::HEAD_PORT_LAYER) => {
            x.call = site;
            true
        }
        _ => false,
    })
}
pub const NAME_MASKED_AT_CLEAR_SITE: &str = "masked batch at a C1a clear site";
pub const NAME_CLEAR_BYTE: &str = "clear batch outside the DEV statement byte";
pub const NAME_CLEAR_SITE: &str = "clear batch at a site not in the C1a clear list";
pub const NAME_CLEAR_LAYER: &str = "clear batch inside a layer scope";
/// Is a clear batch at `site` allowed? Byte must be 0xF4 or 0xF5, site in the list, no layer
/// current; at 0xF5 the part of the site (1 or 2) must also be on CLEAR_AT_C1B (by its name).
pub fn clear_site_check(stmt: u8, site: &str, layer: Option<u32>) -> Result<(), &'static str> {
    if !zkml_verifier::fasr_next::is_part_f(stmt) {
        return Err(NAME_CLEAR_BYTE);
    }
    if !CLEAR_AT_C1A.contains(&site) {
        return Err(NAME_CLEAR_SITE);
    }
    if let Some(p) = part_of_clear_site(site) {
        c1b_gate_byte(stmt, p)?;
    }
    if layer.is_some() {
        return Err(NAME_CLEAR_LAYER);
    }
    Ok(())
}
/// Statement bytes 5 and 6 refuse the clear form by name (M-X73 (a)).
pub fn bytes_5_6() -> bool {
    matches!(BYTE.with(|c| c.get()), 5 | 6)
}
/// The thread's statement byte (set at SB14), the layer in scope from v4port.
pub fn clear_site_ok(site: &str) -> Result<(), &'static str> {
    clear_site_check(BYTE.with(|c| c.get()), site, crate::skel::v4port::current_layer())
}
pub const NAME_CLOSING_UNBOUND: &str = "masked port closings not bound to the layer slot";
/// A shape-only refusal: the public main oracle size has no layer slot.
pub const NAME_SLOT_SHAPE: &str = "masked port main oracle has no layer slot";

/// Until MLIN's D20 map turns a closing into its linear claim (sigma = S(g) at
/// weight 1 + 1 scalar claim per final, P-CLAIM-99), a closing is refused.
pub fn unbound_closings(n: usize) -> Result<(), String> {
    if n == 0 { Ok(()) } else { Err(format!("{NAME_CLOSING_UNBOUND}: {n}")) }
}

/// The layer slot base of a `2^log_n` main oracle; no slot is refused by name.
pub fn layer_slot_base(log_n: u32) -> Result<u64, String> {
    crate::skel::mask_slot::slot_base_checked(log_n).ok_or_else(|| format!("{NAME_SLOT_SHAPE}: 2^{log_n} cells"))
}

/// The oracle of the layer main commitment in a layer linear claim (D20).
pub const ORACLE_LAYER_MAIN: u32 = 1;
pub const NAME_CLOSING_LAYER: &str = "masked port closing outside a layer body";
pub const NAME_CLOSING_NONE: &str = "a masked layer has no linear claims (RED-MC1)";
pub const NAME_CLOSING_SHAPE: &str = "masked port closing shape";
/// A round degree with no mask block form (d0 D13 table: 2..=7).
pub const NAME_MASK_DEGREE: &str = "mask block degree has no form";
/// Top round degree with a mask block form (d0 D13).
pub const MASK_DEGREE_TOP: usize = 7;

/// Refuses by name a round degree outside 2..=MASK_DEGREE_TOP.
pub fn check_mask_degrees(degs: &[usize]) -> Result<(), String> {
    match degs.iter().position(|d| !(2..=MASK_DEGREE_TOP).contains(d)) {
        Some(j) => Err(format!("{NAME_MASK_DEGREE}: round {j} degree {}", degs[j])),
        None => Ok(()),
    }
}

/// Closing terms of the round block at `at` of degree `d` (MSCDEG layout):
/// form D at 2; at 3..=7 the degree-aware block, checked by `check_block`.
pub fn round_block(g: E, d: usize, at: u64) -> Result<Vec<crate::fasr_next::msc::LinTerm<E>>, String> {
    round_block_with(&mut None, g, d, at)
}

/// [`round_block`] with the form D constants kept in `kc` by the caller: the
/// first round of degree 2 makes them (and refuses as `round_block` does when
/// it cannot), the later rounds reuse them.
pub fn round_block_with(
    kc: &mut Option<crate::fasr_next::msc::BlockConsts<E>>,
    g: E,
    d: usize,
    at: u64,
) -> Result<Vec<crate::fasr_next::msc::LinTerm<E>>, String> {
    use super::masked_arm::block;
    check_mask_degrees(&[d])?;
    if d == 2 {
        if kc.is_none() {
            *kc = crate::fasr_next::msc::block_consts::<E>();
        }
        let mut t = kc
            .as_ref()
            .and_then(|k| crate::fasr_next::msc::block_terms_with(k, g, at))
            .ok_or("masked port closing: block term")?;
        for x in t.iter_mut() {
            x.oracle = ORACLE_LAYER_MAIN;
        }
        return Ok(t);
    }
    let (ne, _) = block::block_shape(d).map_err(|w| format!("{NAME_MASK_DEGREE}: {w}"))?;
    let terms = block::block_terms(g, ne);
    crate::skel::v4v::masked_arm::check_block(g, d, &terms).map_err(|r| r.why)?;
    Ok(terms
        .into_iter()
        .map(|(point, coef)| crate::fasr_next::msc::LinTerm { oracle: ORACLE_LAYER_MAIN, offset: at, log_size: (ne + 2) as u32, point, coef })
        .collect())
}

/// Copy tie kind of a round block of degree `d`: 16 cells up to 3, else 32.
pub fn round_tie_kind(d: usize) -> crate::fasr_next::msc::TieKind {
    if d <= 3 {
        crate::fasr_next::msc::TieKind::Block
    } else {
        crate::fasr_next::msc::TieKind::Block32
    }
}

/// The scalar claim of 1 masked final (Z-L7, P-CLAIM-99): the home cell is
/// scalar group `q` of the layer slot; the claim `V~ + kappa m = value` still
/// needs the consumer's `V~` term (MLIN / MGLUE hook, OWED).
#[derive(Clone, Debug, PartialEq)]
pub struct FinalScalar {
    pub layer: u32,
    pub q: u64,
    pub cell: u64,
    pub kappa: E,
    pub value: E,
}

/// Verifier-built layer claims of the closings (D20 order), per layer:
/// 1 linear claim per unit, `sigma` at weight 1 on the block terms of its
/// rounds (frame cells of oracle 1), and 1 scalar record per final. Round and
/// scalar indices count over the units of the layer in verify order.
pub struct ClosingClaims {
    pub lin: Vec<(u32, crate::fasr_next::msc::LinClaim<E>)>,
    pub finals: Vec<FinalScalar>,
    /// Form (b): (layer, scalar cell) of each bound final; its term sits in the receiver's sigma.
    pub bound: Vec<(u32, u64)>,
    /// C1a: (layer, scalar cell) of each clear class A final; its term sits in its own sigma.
    pub folded: Vec<(u32, u64)>,
}

pub const NAME_FINAL_NO_CONSUMER: &str = "masked final consumer claim missing";
pub const NAME_FINAL_NO_CELL: &str = "masked final scalar cell not opened";
pub const NAME_FINAL_CELL: &str = "masked final scalar cell is not group q of the layer slot";
pub const NAME_FINAL_MISMATCH: &str = "masked final scalar claim mismatch";
pub const NAME_FINAL_NONE: &str = "masked finals: nothing to check";
pub const NAME_FINAL_EXTRA: &str = "masked final extra scalar claim not owned by a final";
pub const NAME_FINAL_PARTITION: &str = "masked finals of the layer not split once into folded, bound and residual";

/// Finals of 1 layer of the public port schedule: 2 per mm and hadamard unit, else 1 (417).
pub fn finals_per_layer() -> usize {
    formb_layer().0.iter().map(|s| if matches!(*s, "mm" | "hadamard") { 2 } else { 1 }).sum()
}

/// Per layer, every final q of the public schedule is in exactly 1 of folded, bound
/// and finals, and nothing else is. Returns the count of finals checked.
pub fn final_partition(cc: &ClosingClaims, log_n: u32) -> Result<usize, String> {
    use crate::skel::mask_slot::scal_group_cell;
    let n = finals_per_layer();
    let mut by: std::collections::BTreeMap<u32, Vec<u64>> = Default::default();
    for f in &cc.finals {
        by.entry(f.layer).or_default().push(f.cell);
    }
    for &(l, cell) in cc.bound.iter().chain(&cc.folded) {
        by.entry(l).or_default().push(cell);
    }
    if by.is_empty() || n == 0 {
        return Err(format!("{NAME_FINAL_PARTITION}: no final"));
    }
    layer_slot_base(log_n)?;
    let mut want: Vec<u64> = (0..n as u64).map(|q| scal_group_cell(log_n, q)).collect();
    want.sort_unstable();
    for (l, have) in by.iter_mut() {
        have.sort_unstable();
        if *have != want {
            return Err(format!("{NAME_FINAL_PARTITION}: layer {l} has {} cells, {n} public finals", have.len()));
        }
    }
    Ok(n * by.len())
}

/// Check `value == V~ + kappa m` for every final (Z-L7, P-CLAIM-99). `consumer`
/// gives `V~` from the claim that reads the final; `opened(layer, cell)` gives
/// the opened scalar cell `m` of that layer's slot. Returns the count checked.
pub fn check_final_scalars(
    cc: &ClosingClaims,
    log_n: u32,
    consumer: impl Fn(&FinalScalar) -> Option<E>,
    opened: impl Fn(u32, u64) -> Option<E>,
) -> Result<usize, String> {
    if cc.finals.is_empty() {
        return Err(NAME_FINAL_NONE.into());
    }
    layer_slot_base(log_n)?;
    for f in &cc.finals {
        if f.cell != crate::skel::mask_slot::scal_group_cell(log_n, f.q) {
            return Err(format!("{NAME_FINAL_CELL}: layer {} q {}", f.layer, f.q));
        }
        let v = consumer(f)
            .ok_or_else(|| format!("{NAME_FINAL_NO_CONSUMER}: layer {} q {}", f.layer, f.q))?;
        let m = opened(f.layer, f.cell)
            .ok_or_else(|| format!("{NAME_FINAL_NO_CELL}: layer {} q {}", f.layer, f.q))?;
        if f.value != v + f.kappa * m {
            return Err(format!("{NAME_FINAL_MISMATCH}: layer {} q {}", f.layer, f.q));
        }
    }
    Ok(cc.finals.len())
}

/// `2^-k` in the extension (`k < 64`): the table of base inverses; the same element as the inverse of `E::from(2^k)`.
fn inv_two_pow(k: usize) -> Result<E, String> {
    use ark_ff::Field;
    match crate::fasr_next::field::inv_pow2_base(k as u64) {
        Some(b) => Ok(crate::goldilocks::lift(b)),
        None => E::from(1u64 << k).inverse().ok_or("2^k not invertible".to_string()),
    }
}

pub fn closing_claims(log_n: u32, cl: &[Closing]) -> Result<ClosingClaims, String> {
    use crate::skel::mask_slot::{round_frame_cell, scal_group_cell};
    if cl.is_empty() {
        return Err(NAME_CLOSING_NONE.into());
    }
    layer_slot_base(log_n)?;
    use ark_ff::Field;
    let mut next: std::collections::BTreeMap<u32, (u64, u64)> = Default::default();
    let mut out = ClosingClaims { lin: Vec::new(), finals: Vec::new(), bound: Vec::new(), folded: Vec::new() };
    // Form (b): per layer, (closing position in `cl`, first scalar q) in layer order.
    let mut q_of: std::collections::BTreeMap<u32, Vec<(usize, u64)>> = Default::default();
    {
        let mut qn: std::collections::BTreeMap<u32, u64> = Default::default();
        for (i, c) in cl.iter().enumerate() {
            let layer = c.layer.ok_or(NAME_CLOSING_LAYER)?;
            let q = qn.entry(layer).or_default();
            q_of.entry(layer).or_default().push((i, *q));
            *q += c.finals.len() as u64;
        }
    }
    let one = E::one();
    let x = <E as crate::fasr_next::field::ChallengeField>::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or("1 + X not invertible")?;
    let z2 = x2 * (one + x2).inverse().ok_or("1 + X^2 not invertible")?;
    let tail = (one + x) * (one + x2);
    let mut kc = None;
    for c in cl {
        let layer = c.layer.ok_or(NAME_CLOSING_LAYER)?;
        if c.kappas.len() != c.finals.len()
            || c.point.is_empty()
            || c.degs.len() != c.point.len()
            || c.bound.len() != c.finals.len()
            || c.clear.len() != c.finals.len()
        {
            return Err(format!("{NAME_CLOSING_SHAPE}: {} kappas, {} finals, {} rounds, {} degrees", c.kappas.len(), c.finals.len(), c.point.len(), c.degs.len()));
        }
        check_mask_degrees(&c.degs)?;
        let (r_i, q0) = *next.entry(layer).or_default();
        let mut terms = Vec::new();
        for (j, g) in c.point.iter().enumerate() {
            let at = round_frame_cell(log_n, r_i, j as u64);
            terms.extend(round_block_with(&mut kc, *g, c.degs[j], at)?);
        }
        // Form (b): eps_P alpha^i / 2^k_P on the source final's scalar group (A4, A5).
        let inv2k = inv_two_pow(c.point.len())?;
        for &(li, a, w) in &c.edges {
            let &(si, sq) = q_of[&layer].get(li).ok_or_else(|| format!("{NAME_CLOSING_SHAPE}: edge source {li}"))?;
            let src = &cl[si];
            let kappa = *src.kappas.get(a).ok_or_else(|| format!("{NAME_CLOSING_SHAPE}: edge final {a}"))?;
            terms.push(crate::fasr_next::msc::LinTerm {
                oracle: ORACLE_LAYER_MAIN,
                offset: scal_group_cell(log_n, sq + a as u64),
                log_size: 2,
                point: vec![z1, z2],
                coef: c.eps * w * inv2k * kappa * tail,
            });
        }
        // C1a fold (M-X91): clear final i adds w_i kappa_i m_i on its own cell, value w_i (fa_i - vf_i).
        let mut value = c.sigma;
        for (i, vf) in c.clear.iter().enumerate() {
            let Some(vf) = vf else { continue };
            if c.bound[i] {
                return Err(format!("{NAME_VF_BOUND}: layer {layer} q {}", q0 + i as u64));
            }
            let w = fold_weight(c.fold, i);
            terms.push(crate::fasr_next::msc::LinTerm {
                oracle: ORACLE_LAYER_MAIN,
                offset: scal_group_cell(log_n, q0 + i as u64),
                log_size: 2,
                point: vec![z1, z2],
                coef: w * c.kappas[i] * tail,
            });
            value += w * (c.finals[i] - *vf);
        }
        out.lin.push((layer, crate::fasr_next::msc::LinClaim { terms, value }.canonical()));
        for (i, (k, f)) in c.kappas.iter().zip(&c.finals).enumerate() {
            let q = q0 + i as u64;
            if c.clear[i].is_some() {
                out.folded.push((layer, scal_group_cell(log_n, q)));
                continue;
            }
            if c.bound[i] {
                out.bound.push((layer, scal_group_cell(log_n, q)));
                continue;
            }
            out.finals.push(FinalScalar { layer, q, cell: scal_group_cell(log_n, q), kappa: *k, value: *f });
        }
        next.insert(layer, (r_i + c.point.len() as u64, q0 + c.finals.len() as u64));
    }
    Ok(out)
}

pub const NAME_CLOSING_DROPPED: &str = "masked port closing dropped from the layer linear claims";
pub const NAME_CLOSING_EXTRA: &str = "layer linear claim on round blocks with no masked port closing";
pub const NAME_CLOSING_ITEM: &str = "masked port closing round block missing from the layer groups";

/// The closings of layer `l`, in verify order; the others stay.
pub fn take_layer_closings(l: u32) -> Vec<Closing> {
    CLOSINGS.with(|c| {
        let (mine, rest): (Vec<_>, Vec<_>) = std::mem::take(&mut *c.borrow_mut()).into_iter().partition(|x| x.layer == Some(l));
        *c.borrow_mut() = rest;
        mine
    })
}

/// The closings of layer `l`, in verify order, left in place for the finish.
pub fn layer_closings(l: u32) -> Vec<Closing> {
    CLOSINGS.with(|c| c.borrow().iter().filter(|x| x.layer == Some(l)).cloned().collect())
}

/// How many closings no layer finish has bound yet.
pub fn leftover_closings() -> usize {
    CLOSINGS.with(|c| c.borrow().len())
}

/// One layer's binding (part A, P-CLAIM-99 / D20): every closing's linear
/// claim (`closing_claims`) is in the layer list `have` (canonical encodings,
/// with a flag for a claim whose terms all lie in the round-block region), once;
/// no round-block claim is left over; every round block is a group of the
/// layer (`block_cells`, cells above the slot base). The scalar claims
/// (`finals`) are FINSC's.
pub fn bind_layer_lin(log_n: u32, cl: &[Closing], have: &[(Vec<u8>, bool)], block_cells: &[u64]) -> Result<(), String> {
    let cc = closing_claims(log_n, cl)?;
    bind_layer_lin_with(log_n, cl, &cc, have, block_cells)
}

/// The layer's closings, their `log_n`, and the `closing_claims` of both: what
/// the layer's first reader keeps for the finish (same inputs, same value).
/// Test-support builds only: the verifier of record keeps no claims.
#[cfg(any(test, feature = "test-support"))]
pub type ClosingMemo = (u32, Vec<Closing>, ClosingClaims);

/// `closing_claims(log_n, cl)`, or the claims of `memo` when it was made from
/// this very `log_n` and these very closings (every field equal).
#[cfg(any(test, feature = "test-support"))]
pub fn closing_claims_memo(memo: Option<ClosingMemo>, log_n: u32, cl: &[Closing]) -> Result<ClosingClaims, String> {
    match memo {
        Some((n, c0, cc)) if n == log_n && c0 == cl => Ok(cc),
        _ => closing_claims(log_n, cl),
    }
}

/// [`bind_layer_lin`] after `cc = closing_claims(log_n, cl)`, made by the caller.
pub fn bind_layer_lin_with(log_n: u32, cl: &[Closing], cc: &ClosingClaims, have: &[(Vec<u8>, bool)], block_cells: &[u64]) -> Result<(), String> {
    use crate::skel::mask_slot::round_frame_cell;
    let base = layer_slot_base(log_n)?;
    let mut left: Vec<(Vec<u8>, bool)> = have.to_vec();
    for (_, c) in &cc.lin {
        let enc = c.canonical().encode();
        match left.iter().position(|(h, _)| *h == enc) {
            Some(i) => {
                left.remove(i);
            }
            None => return Err(format!("{NAME_CLOSING_DROPPED}: {} claims for {} closings", have.len(), cl.len())),
        }
    }
    if left.iter().any(|(_, rb)| *rb) {
        return Err(NAME_CLOSING_EXTRA.into());
    }
    let mut r_i = 0u64;
    for c in cl {
        for j in 0..c.point.len() as u64 {
            let cell = round_frame_cell(log_n, r_i, j) - base;
            if !block_cells.contains(&cell) {
                return Err(format!("{NAME_CLOSING_ITEM}: cell {cell}"));
            }
        }
        r_i += c.point.len() as u64;
    }
    Ok(())
}

pub fn take_closings() -> Vec<Closing> {
    CLOSINGS.with(|c| std::mem::take(&mut *c.borrow_mut()))
}

/// Does the masked arm run for this proof?
pub fn arm_runs(masked: &Option<MaskedPort>) -> bool {
    statement() || masked.is_some()
}

/// Report a refusal the way the DS arm does, then the caller returns None.
pub fn report<T>(site: &str, r: Result<T, Refused>) -> Option<T> {
    match r {
        Ok(v) => Some(v),
        Err(e) => {
            eprintln!("[V4] REFUSED {} ({site})", e.why);
            None
        }
    }
}

fn shape(why: &str) -> Refused {
    Refused { site: V4Site::Shape, why: why.to_string() }
}

/// d_j = `d` everywhere; D10 v4: each masked atom is its own group, atom g on
/// t_g = r_(n-1-g), round t_g raised to d + 1. `groups` = atoms (finals count).
fn degs_ts(n: usize, d: usize, groups: usize) -> Option<(Vec<usize>, Vec<usize>)> {
    if n < groups {
        return None;
    }
    let mut degs = vec![d; n];
    let ts: Vec<usize> = (0..groups).map(|g| n - 1 - g).collect();
    for &t in &ts {
        degs[t] = d + 1;
    }
    Some((degs, ts))
}

#[allow(clippy::too_many_arguments)]
fn run(
    t: &mut Transcript,
    site: &'static str,
    mp: &Option<MaskedPort>,
    clear_empty: bool,
    claim: E,
    n: usize,
    d: usize,
    finals_len: usize,
    phi: impl Fn(&[E], &[E]) -> E,
) -> Result<MaskedOut, Refused> {
    let st = statement();
    // The gate comes before any event (and before the clear-field screens).
    let mu_t = mp.as_ref().map(|m| m.mu_t);
    super::masked_arm::require_masked(st, mu_t)
        .map_err(|r| Refused { site: V4Site::Statement, why: r.name().to_string() })?;
    let m = mp.as_ref().expect("require_masked passed");
    if !clear_empty {
        return Err(Refused { site: V4Site::Statement, why: MaskRefusal::ClearFinal.name().to_string() });
    }
    if m.finals.len() != finals_len {
        return Err(shape(NAME_FINALS_LEN));
    }
    let (degs, ts) = degs_ts(n, d, finals_len)
        .ok_or_else(|| shape(MaskRefusal::RoundCount.name()))?;
    check_mask_degrees(&degs).map_err(|w| shape(&w))?;
    let unit = MaskedUnit { mu_t, rounds: &m.rounds, finals: &m.finals };
    let mut view = crate::fasr_next::tview::TView::new(t);
    let out = crate::skel::v4v::masked_arm::verify_unit(&mut view, st, claim, &degs, &ts, &unit, phi)?;
    // The prover absorbs the masked finals as 1 frame after the rounds.
    #[cfg(test)]
    let skip = tests::ABSORB_OFF.with(|c| c.get());
    #[cfg(not(test))]
    let skip = false;
    if !skip {
        crate::fasr_next::fs::absorb_ext(&mut view, crate::fasr_next::tags::SC_FINALS, &m.finals);
    }
    CLOSINGS.with(|c| {
        c.borrow_mut().push(Closing {
            site,
            eps: out.eps,
            point: out.point.clone(),
            v: out.v,
            sigma: out.sigma,
            kappas: out.kappas.clone(),
            finals: m.finals.clone(),
            layer: crate::skel::v4port::current_layer(),
            edges: Vec::new(),
            bound: vec![false; m.finals.len()],
            edge_err: None,
            call: site,
            clear: vec![None; m.finals.len()],
            fold: E::zero(),
            degs: degs.clone(),
        })
    });
    Ok(out)
}

pub fn rowscale(
    scale: &[B],
    link: Option<crate::committed_rowscale::RowScaleRef<'_>>,
    n_row_vars: usize,
    n_col_vars: usize,
    n_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &super::RowscaleReduceProof,
) -> Result<EvalClaim<E>, Refused> {
    super::masked_arm::require_masked(statement(), proof.masked.as_ref().map(|m| m.mu_t))
        .map_err(|r| Refused { site: V4Site::Statement, why: r.name().to_string() })?;
    // The link is kept only at RS_LINK_OFF_BYTE: scales are in clear and the
    // site claim is derived from them (CC-47); elsewhere it is refused.
    if link.is_some() && !rs_link_off_part_f(statement_byte()) {
        return Err(shape(NAME_RS_LINK));
    }
    // Z2-A1: the clear-scale form is part 5; at 0xF5 it passes only while on CLEAR_AT_C1B.
    if rs_link_off_part_f(statement_byte()) {
        c1b_refused(ClearPart::RowscaleLinkOff)?;
    }
    if n_claim.point.len() != n_row_vars + n_col_vars || scale.len() != 1usize << n_row_vars {
        return Err(shape(NAME_ARITY));
    }
    let clear_empty =
        proof.sumcheck.round_polys.is_empty() && proof.u_final.is_zero() && proof.x_final.is_zero();
    if !clear_empty {
        return Err(Refused { site: V4Site::Statement, why: MaskRefusal::ClearFinal.name().to_string() });
    }
    absorb_row_scales(t, scale);
    let (r_c, r_r) = n_claim.point.split_at(n_col_vars);
    let eq_r = eq_weights_ext(r_r);
    let u: Vec<E> = eq_r.iter().zip(scale).map(|(&e, &s)| e * lift(s)).collect();
    let phi = |pt: &[E], f: &[E]| crate::sumcheck_ext::eval_ext_mle(&u, pt) * f[0];
    let out = run(t, "rowscale", &proof.masked, true, n_claim.value, n_row_vars, 2, 1, phi)?;
    bind_inputs("rowscale", &[(n_claim.value, E::one())]);
    let m = proof.masked.as_ref().expect("gated");
    if let Some(rs) = link {
        if rs.n_row_vars != n_row_vars {
            return Err(shape(NAME_ARITY));
        }
        // Derived claim scale_slot~(z) from the clear scales, same point as the
        // old link push (push_u_final); the batch discharges it on the commitment.
        let u_final = crate::sumcheck_ext::eval_ext_mle(&u, &out.point);
        rs.push_u_final(r_r, &out.point, u_final).ok_or_else(|| shape(NAME_ARITY))?;
    }
    let point: Vec<E> = r_c.iter().chain(&out.point).copied().collect();
    Ok(EvalClaim { point, value: m.finals[0] })
}

pub fn hadamard(
    n_vars: usize,
    h_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &super::HadamardReduceProof,
) -> Result<(EvalClaim<E>, EvalClaim<E>), Refused> {
    hadamard_at("hadamard", n_vars, h_claim, t, proof)
}

/// The hadamard arm at call `site`: a C1a class A site sends final 0 clear in a_final (vf).
pub fn hadamard_at(
    site: &str,
    n_vars: usize,
    h_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &super::HadamardReduceProof,
) -> Result<(EvalClaim<E>, EvalClaim<E>), Refused> {
    super::masked_arm::require_masked(statement(), proof.masked.as_ref().map(|m| m.mu_t))
        .map_err(|r| Refused { site: V4Site::Statement, why: r.name().to_string() })?;
    if h_claim.point.len() != n_vars {
        return Err(shape(NAME_ARITY));
    }
    let clear = vf_gate(site, "hadamard", 0, !proof.a_final.is_zero())?;
    let clear_b = vf_gate(site, "hadamard", 1, !proof.b_final.is_zero())?;
    let clear_empty = proof.sumcheck.round_polys.is_empty()
        && (clear || proof.a_final.is_zero())
        && (clear_b || proof.b_final.is_zero());
    let phi = |pt: &[E], f: &[E]| eq_at(&h_claim.point, pt) * f[0] * f[1];
    let out = run(t, "hadamard", &proof.masked, clear_empty, h_claim.value, n_vars, 3, 2, phi)?;
    let m = proof.masked.as_ref().expect("gated");
    let vf: Vec<(usize, E)> = [(clear, 0, proof.a_final), (clear_b, 1, proof.b_final)]
        .into_iter()
        .filter_map(|(c, a, v)| c.then_some((a, v)))
        .collect();
    if !vf.is_empty() {
        mark_clear(t, site, &vf);
    }
    let a_value = if clear { proof.a_final } else { m.finals[0] };
    let b_value = if clear_b { proof.b_final } else { m.finals[1] };
    Ok((
        EvalClaim { point: out.point.clone(), value: a_value },
        EvalClaim { point: out.point, value: b_value },
    ))
}

pub fn batch(
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: &super::BatchClaimsProof,
) -> Result<EvalClaim<E>, Refused> {
    batch_at("batch", n_vars, claims, t, proof)
}

/// The batch arm at call `site`: a C1a class A site sends its final clear in f_final (vf).
pub fn batch_at(
    site: &str,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
    proof: &super::BatchClaimsProof,
) -> Result<EvalClaim<E>, Refused> {
    super::masked_arm::require_masked(statement(), proof.masked.as_ref().map(|m| m.mu_t))
        .map_err(|r| Refused { site: V4Site::Statement, why: r.name().to_string() })?;
    if claims.is_empty() || claims.iter().any(|c| c.point.len() != n_vars) {
        return Err(shape(NAME_ARITY));
    }
    let clear = vf_gate(site, "batch", 0, !proof.f_final.is_zero())?;
    let clear_empty = proof.sumcheck.round_polys.is_empty() && (clear || proof.f_final.is_zero());
    if !clear_empty {
        return Err(Refused { site: V4Site::Statement, why: MaskRefusal::ClearFinal.name().to_string() });
    }
    crate::stark::attn::ext::absorb_eval_claims(t, claims);
    let alpha = crate::goldilocks::challenge_goldilocks2(t);
    let mut power = E::one();
    let mut target = E::zero();
    let mut ins = Vec::with_capacity(claims.len());
    for c in claims {
        target += power * c.value;
        ins.push((c.value, power));
        power *= alpha;
    }
    let phi = |pt: &[E], f: &[E]| {
        let mut wp = E::zero();
        let mut pw = E::one();
        for c in claims {
            wp += pw * eq_at(&c.point, pt);
            pw *= alpha;
        }
        wp * f[0]
    };
    let out = run(t, "batch", &proof.masked, true, target, n_vars, 2, 1, phi)?;
    if clear {
        mark_clear(t, site, &[(0, proof.f_final)]);
    }
    bind_inputs("batch", &ins);
    let m = proof.masked.as_ref().expect("gated");
    let value = if clear { proof.f_final } else { m.finals[0] };
    Ok(EvalClaim { point: out.point, value })
}

pub mod rope;
pub mod mm;
mod c1b;
pub use c1b::*;

/// The first forms (7035e063) of `closing_claims` and `bind_layer_lin`, kept for test builds only: the
/// oracle of the old-against-new tests (VFAST). `round_block` is the current function (its own old-against-new
/// tests are `block_consts_tests` and `equiv_tests`). Not compiled outside `cfg(test)`.
#[cfg(test)]
pub(crate) mod first_forms {
    use super::*;

    /// Put closings back into the thread's list (test seam of the tamper tests).
    pub(crate) fn plant_closings(v: Vec<Closing>) {
        CLOSINGS.with(|c| c.borrow_mut().extend(v));
    }

    pub fn closing_claims(log_n: u32, cl: &[Closing]) -> Result<ClosingClaims, String> {
        use crate::skel::mask_slot::{round_frame_cell, scal_group_cell};
        if cl.is_empty() {
            return Err(NAME_CLOSING_NONE.into());
        }
        layer_slot_base(log_n)?;
        use ark_ff::Field;
        let mut next: std::collections::BTreeMap<u32, (u64, u64)> = Default::default();
        let mut out = ClosingClaims { lin: Vec::new(), finals: Vec::new(), bound: Vec::new(), folded: Vec::new() };
        // Form (b): per layer, (closing position in `cl`, first scalar q) in layer order.
        let mut q_of: std::collections::BTreeMap<u32, Vec<(usize, u64)>> = Default::default();
        {
            let mut qn: std::collections::BTreeMap<u32, u64> = Default::default();
            for (i, c) in cl.iter().enumerate() {
                let layer = c.layer.ok_or(NAME_CLOSING_LAYER)?;
                let q = qn.entry(layer).or_default();
                q_of.entry(layer).or_default().push((i, *q));
                *q += c.finals.len() as u64;
            }
        }
        let one = E::one();
        let x = <E as crate::fasr_next::field::ChallengeField>::basis(1);
        let x2 = x * x;
        let z1 = x * (one + x).inverse().ok_or("1 + X not invertible")?;
        let z2 = x2 * (one + x2).inverse().ok_or("1 + X^2 not invertible")?;
        let tail = (one + x) * (one + x2);
        for c in cl {
            let layer = c.layer.ok_or(NAME_CLOSING_LAYER)?;
            if c.kappas.len() != c.finals.len()
                || c.point.is_empty()
                || c.degs.len() != c.point.len()
                || c.bound.len() != c.finals.len()
                || c.clear.len() != c.finals.len()
            {
                return Err(format!("{NAME_CLOSING_SHAPE}: {} kappas, {} finals, {} rounds, {} degrees", c.kappas.len(), c.finals.len(), c.point.len(), c.degs.len()));
            }
            check_mask_degrees(&c.degs)?;
            let (r_i, q0) = *next.entry(layer).or_default();
            let mut terms = Vec::new();
            for (j, g) in c.point.iter().enumerate() {
                let at = round_frame_cell(log_n, r_i, j as u64);
                terms.extend(round_block(*g, c.degs[j], at)?);
            }
            // Form (b): eps_P alpha^i / 2^k_P on the source final's scalar group (A4, A5).
            let inv2k = inv_two_pow(c.point.len())?;
            for &(li, a, w) in &c.edges {
                let &(si, sq) = q_of[&layer].get(li).ok_or_else(|| format!("{NAME_CLOSING_SHAPE}: edge source {li}"))?;
                let src = &cl[si];
                let kappa = *src.kappas.get(a).ok_or_else(|| format!("{NAME_CLOSING_SHAPE}: edge final {a}"))?;
                terms.push(crate::fasr_next::msc::LinTerm {
                    oracle: ORACLE_LAYER_MAIN,
                    offset: scal_group_cell(log_n, sq + a as u64),
                    log_size: 2,
                    point: vec![z1, z2],
                    coef: c.eps * w * inv2k * kappa * tail,
                });
            }
            // C1a fold (M-X91): clear final i adds w_i kappa_i m_i on its own cell, value w_i (fa_i - vf_i).
            let mut value = c.sigma;
            for (i, vf) in c.clear.iter().enumerate() {
                let Some(vf) = vf else { continue };
                if c.bound[i] {
                    return Err(format!("{NAME_VF_BOUND}: layer {layer} q {}", q0 + i as u64));
                }
                let w = fold_weight(c.fold, i);
                terms.push(crate::fasr_next::msc::LinTerm {
                    oracle: ORACLE_LAYER_MAIN,
                    offset: scal_group_cell(log_n, q0 + i as u64),
                    log_size: 2,
                    point: vec![z1, z2],
                    coef: w * c.kappas[i] * tail,
                });
                value += w * (c.finals[i] - *vf);
            }
            out.lin.push((layer, crate::fasr_next::msc::LinClaim { terms, value }.canonical()));
            for (i, (k, f)) in c.kappas.iter().zip(&c.finals).enumerate() {
                let q = q0 + i as u64;
                if c.clear[i].is_some() {
                    out.folded.push((layer, scal_group_cell(log_n, q)));
                    continue;
                }
                if c.bound[i] {
                    out.bound.push((layer, scal_group_cell(log_n, q)));
                    continue;
                }
                out.finals.push(FinalScalar { layer, q, cell: scal_group_cell(log_n, q), kappa: *k, value: *f });
            }
            next.insert(layer, (r_i + c.point.len() as u64, q0 + c.finals.len() as u64));
        }
        Ok(out)
    }

    pub fn bind_layer_lin(log_n: u32, cl: &[Closing], have: &[(Vec<u8>, bool)], block_cells: &[u64]) -> Result<(), String> {
        use crate::skel::mask_slot::round_frame_cell;
        let cc = closing_claims(log_n, cl)?;
        let base = layer_slot_base(log_n)?;
        let mut left: Vec<(Vec<u8>, bool)> = have.to_vec();
        for (_, c) in &cc.lin {
            let enc = c.canonical().encode();
            match left.iter().position(|(h, _)| *h == enc) {
                Some(i) => {
                    left.remove(i);
                }
                None => return Err(format!("{NAME_CLOSING_DROPPED}: {} claims for {} closings", have.len(), cl.len())),
            }
        }
        if left.iter().any(|(_, rb)| *rb) {
            return Err(NAME_CLOSING_EXTRA.into());
        }
        let mut r_i = 0u64;
        for c in cl {
            for j in 0..c.point.len() as u64 {
                let cell = round_frame_cell(log_n, r_i, j) - base;
                if !block_cells.contains(&cell) {
                    return Err(format!("{NAME_CLOSING_ITEM}: cell {cell}"));
                }
            }
            r_i += c.point.len() as u64;
        }
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests;
#[cfg(test)]
mod clear_c1a_tests;
#[cfg(test)]
mod c1b_tests;
#[cfg(test)]
mod tail_list_tests;
#[cfg(test)]
mod shape_tests;
