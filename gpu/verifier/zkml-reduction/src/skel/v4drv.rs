//! **The version-4 body driver** (spec v1.4.5 11.1, 11.4, 11.5, 11.7 (b)).
//!
//! The port body of the verifier runs on `t` and calls the hooks here in the
//! spec order: `SB14`, `MR14` (before P1), `BR14` (first P2 event), P2 and the
//! P4 begin and finish of each layer, then, after the embed gather, the
//! collected port claims and `O_end`. Every hook forwards to the one
//! [`V4Verifier`] of the proof; the first refusal is kept with its site and
//! every later hook fails closed. No version-3 opening path is reachable
//! from here: the layer opening is RPCS-V's, the port has no Ligero.

use std::cell::RefCell;

use crate::fasr_next::c2p_verify::{Claim, Commitment, Statement};
use crate::fasr_next::fs::Blake3Chain;
use crate::skel::v4port;
use crate::skel::v4v::bwd::Root6;
use crate::skel::v4v::{msc_ds, Refused, V4Verifier};
use crate::transcript::Transcript;

thread_local! {
    static DRV: RefCell<Option<V4Verifier>> = const { RefCell::new(None) };
    static FIRST: RefCell<Option<Refused>> = const { RefCell::new(None) };
    static HEADS: std::cell::Cell<Option<(usize, usize)>> = const { std::cell::Cell::new(None) };
    static ROOT6: RefCell<Option<Root6>> = const { RefCell::new(None) };
    static BWD_PIN: std::cell::Cell<Option<[u8; 32]>> = const { std::cell::Cell::new(None) };
    static TOKENS: RefCell<Option<Vec<u32>>> = const { RefCell::new(None) };
    static FINAL_RF_FRAC: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    static FINAL_NORMED_FRAC: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
    static LAYER_OPERAND_FRACS: RefCell<Vec<LayerOperandFracs>> = const { RefCell::new(Vec::new()) };
    static BWD_RF_FRACS: RefCell<Option<(Vec<u32>, bool)>> = const { RefCell::new(None) };
    static NO_ARGMAX: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

pub(crate) struct LayerOperandFracs {
    pub normed_edge: Option<(u32, u32)>,
    pub up_weight: u32,
    pub h_shift: i32,
    pub h_s: u32,
    pub avn: Option<u32>,
    pub dgrad_weights: Option<[u32; 7]>,
}

#[cfg(feature = "field_k3")]
thread_local! {
    static BWD: RefCell<Option<crate::tv::m1_bwd_section::BwdRun>> = const { RefCell::new(None) };
    static BWD_DONE: RefCell<Option<crate::tv::m1_bwd_section::BwdSummary>> = const { RefCell::new(None) };
    static CHAIN: RefCell<Option<crate::tv::m1_bwd_section::ChainSummary>> = const { RefCell::new(None) };
    static CHAIN_DONE: RefCell<Option<crate::tv::m1_bwd_section::ChainSummary>> = const { RefCell::new(None) };
    static HEAD_TIE: RefCell<Option<crate::tv::m1_bwd_section::WireMaskedUnit>> = const { RefCell::new(None) };
    static HEAD_TIED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn bwd_clear() {
    #[cfg(feature = "field_k3")]
    {
        BWD.with(|b| *b.borrow_mut() = None);
        BWD_DONE.with(|b| *b.borrow_mut() = None);
        CHAIN.with(|b| *b.borrow_mut() = None);
        CHAIN_DONE.with(|b| *b.borrow_mut() = None);
        head_tie_clear();
    }
}

#[cfg(feature = "field_k3")]
fn head_tie_clear() {
    HEAD_TIE.with(|h| *h.borrow_mut() = None);
    HEAD_TIED.with(|h| h.set(false));
}

/// The head counts `(n_q, n_kv)` of the auditor's dims (private schedule). The port lists of the
/// verifier (`masked_port`) follow the same shape on this thread; a shape that is not one
/// (`n_kv` zero or not dividing `n_q`) leaves them at the 1B default, so a count check refuses.
pub fn set_heads(n_q: usize, n_kv: usize) {
    HEADS.with(|h| h.set(Some((n_q, n_kv))));
    if crate::resident::reduce::masked_port::set_heads(n_q, n_kv).is_err() {
        crate::resident::reduce::masked_port::reset_heads();
    }
}

/// Private schedule (11.4 (g) after (c2)): (model, boundary, linear) claims. Forward weight DS
/// only (the M1-fwd statement); [`private_schedule_ex`] adds the backward DS list.
pub fn private_schedule(layers: u32, n_q: usize, n_kv: usize) -> (usize, usize, usize) {
    private_schedule_ex(layers, n_q, n_kv, false)
}

/// Masked backward weight DS instances (sprint spec 2.5): per layer `wq^T` x `n_q`, `wk^T` and
/// `wv^T` x `n_kv`, `wo^T` x `n_q`, `gate^T`, `up^T`, `down^T`, then the head `unembed^T`:
/// `L (3 + 2 n_q + 2 n_kv) + 1` (105 at Nano, 1,329 at 1B with 16 layers).
pub fn bwd_ds_count(layers: u32, n_q: usize, n_kv: usize) -> usize {
    1 + layers as usize * (3 + 2 * n_q + 2 * n_kv)
}

/// Set training no-argmax mode on this thread (cleared on install/take).
pub fn set_no_argmax(on: bool) {
    NO_ARGMAX.with(|n| n.set(on));
}

/// True when the active verifier proof is in training no-argmax mode.
pub fn no_argmax() -> bool {
    NO_ARGMAX.with(|n| n.get())
}

/// [`private_schedule_ex`] with explicit `no_argmax`: under `bwd` + `no_argmax`,
/// logit-row proofs do not run, dropping 2 `LimbMult` and 1 `logit_joined`.
pub fn private_schedule_ex_opt(
    layers: u32,
    n_q: usize,
    n_kv: usize,
    bwd: bool,
    no_argmax: bool,
) -> (usize, usize, usize) {
    let mut msc = 2 + layers as usize * (3 + 2 * n_q + 2 * n_kv);
    if bwd {
        msc += bwd_ds_count(layers, n_q, n_kv);
    }
    if bwd && no_argmax {
        (0, 2, msc + 1)
    } else {
        (0, 4, msc + 2)
    }
}

/// [`private_schedule`] with the backward weight DS list when `bwd`: the linear claims grow by
/// [`bwd_ds_count`]. The gradient-slot claims (D-s, oracle 6) of the backward are not counted
/// here: the composed verifier owns them.
pub fn private_schedule_ex(layers: u32, n_q: usize, n_kv: usize, bwd: bool) -> (usize, usize, usize) {
    private_schedule_ex_opt(layers, n_q, n_kv, bwd, bwd && no_argmax())
}

/// Claims of the open profile at `L` layers: 7 per layer (`wq`, `wo`, `wk`,
/// `wv`, gate, up, down), unembedding, embedding and `x0` (P4A map).
pub fn open_claim_count(layers: u32) -> usize {
    7 * layers as usize + 3
}

/// Start the body of 1 proof: the verifier is built (screen and parse done)
/// and the claim sink is cleared.
pub fn install(v: V4Verifier) {
    FIRST.with(|f| *f.borrow_mut() = None);
    HEADS.with(|h| h.set(None));
    ROOT6.with(|r| *r.borrow_mut() = None);
    BWD_PIN.with(|p| p.set(None));
    TOKENS.with(|x| *x.borrow_mut() = None);
    FINAL_RF_FRAC.with(|f| f.set(None));
    FINAL_NORMED_FRAC.with(|f| f.set(None));
    LAYER_OPERAND_FRACS.with(|fracs| fracs.borrow_mut().clear());
    BWD_RF_FRACS.with(|f| *f.borrow_mut() = None);
    NO_ARGMAX.with(|n| n.set(false));
    bwd_clear();
    crate::skel::full::fwd_ties_clear();
    v4port::begin();
    crate::skel::v4v::head_a::reset();
    // Private weights: the masked weight DS arm and its closing claims.
    msc_ds::clear();
    if v.st.hiding.weights() {
        if let Err(e) = msc_ds::begin_opts(v.st.shape, v.pe_opts_ex()) {
            keep(e);
        }
    }
    DRV.with(|d| *d.borrow_mut() = Some(v));
}

/// Remove the driver (the end of a proof, or a test).
pub fn take() -> Option<V4Verifier> {
    msc_ds::clear();
    crate::skel::v4v::head_a::reset();
    ROOT6.with(|r| *r.borrow_mut() = None);
    BWD_PIN.with(|p| p.set(None));
    TOKENS.with(|x| *x.borrow_mut() = None);
    FINAL_RF_FRAC.with(|f| f.set(None));
    FINAL_NORMED_FRAC.with(|f| f.set(None));
    LAYER_OPERAND_FRACS.with(|fracs| fracs.borrow_mut().clear());
    BWD_RF_FRACS.with(|f| *f.borrow_mut() = None);
    NO_ARGMAX.with(|n| n.set(false));
    #[cfg(feature = "field_k3")]
    BWD.with(|b| *b.borrow_mut() = None);
    #[cfg(feature = "field_k3")]
    head_tie_clear();
    crate::skel::full::fwd_ties_clear();
    DRV.with(|d| d.borrow_mut().take())
}

/// Is a chained verifier (`TVBWDCH2`) installed on this thread?
pub fn chain_on() -> bool {
    DRV.with(|d| d.borrow().as_ref().is_some_and(|v| v.chain()))
}

/// The Nano geometry of the installed chained verifier.
pub fn chain_geo() -> Option<crate::fasr_next::c2p_verify::v4::PeGeo> {
    DRV.with(|d| d.borrow().as_ref().filter(|v| v.chain()).and_then(|v| crate::fasr_next::c2p_verify::v4::PeGeo::of_shape(v.st.shape)).filter(|g| g.nano))
}

/// Layer `l`'s forward-point ties, before its finish.
pub fn set_layer_fwd_ties(l: u32, singles: Vec<Claim>, copies: Vec<crate::fasr_next::c2p_verify::LinClaim>) -> Option<()> {
    with(|v| v.set_layer_fwd_ties(l, singles, copies))
}

/// The chained section's `head_normed_fwd_tie` unit, kept for the forward head.
#[cfg(feature = "field_k3")]
pub fn set_head_tie(u: Option<crate::tv::m1_bwd_section::WireMaskedUnit>) {
    HEAD_TIE.with(|h| *h.borrow_mut() = u);
    HEAD_TIED.with(|h| h.set(false));
}

/// A chained verifier is installed and its head tie has not run.
pub fn head_tie_owed() -> bool {
    #[cfg(feature = "field_k3")]
    return chain_on() && !HEAD_TIED.with(|h| h.get());
    #[cfg(not(feature = "field_k3"))]
    false
}

/// `head_normed_fwd_tie` on `t` at the forward unembed's activation claim
/// `(point, c)`; refused without its unit or a 2nd time.
#[cfg(feature = "field_k3")]
pub fn tie_head_normed(point: &[crate::goldilocks::Ext], c: crate::goldilocks::Ext, t: &mut Transcript) -> Option<()> {
    use crate::tv::m1_bwd_chain::{verify_head_normed_tie, NAME_HEAD_TIE};
    with(|v| {
        let u = HEAD_TIE.with(|h| h.borrow_mut().take());
        let Some(u) = u.filter(|_| !HEAD_TIED.with(|h| h.get())) else {
            return Err(Refused { site: crate::skel::v4v::V4Site::Statement, why: format!("{NAME_HEAD_TIE}: no unit left on the chained section") });
        };
        verify_head_normed_tie(v, t, &u, point, c)?;
        HEAD_TIED.with(|h| h.set(true));
        Ok(())
    })
}

/// Keep a refusal of a producer (the masked weight DS): later hooks fail closed.
pub fn refuse(r: Refused) {
    keep(r);
}

/// Is a driver installed on this thread?
pub fn installed() -> bool {
    DRV.with(|d| d.borrow().is_some())
}

/// The first refusal of the body, if any.
pub fn refusal() -> Option<Refused> {
    FIRST.with(|f| f.borrow().clone())
}

fn keep(r: Refused) {
    eprintln!("[V4] {}", r.line());
    FIRST.with(|f| {
        let mut f = f.borrow_mut();
        if f.is_none() {
            *f = Some(r);
        }
    });
}

/// Run `f` on the driver. A refusal is kept and ends in `None`; after the
/// first refusal no hook runs.
pub fn with<R>(f: impl FnOnce(&mut V4Verifier) -> Result<R, Refused>) -> Option<R> {
    if refusal().is_some() {
        return None;
    }
    let r = DRV.with(|d| match d.borrow_mut().as_mut() {
        Some(v) => f(v),
        None => Err(Refused {
            site: crate::skel::v4v::V4Site::Input,
            why: "no version-4 verifier (the body ran without the file route)".into(),
        }),
    });
    match r {
        Ok(x) => Some(x),
        Err(e) => {
            keep(e);
            None
        }
    }
}

/// First event on `t`: `SB14`. It must be the statement block adopted with
/// the layer design (the 2 builders of the bytes agree).
pub fn absorb_sb14(t: &mut Transcript) -> Option<()> {
    absorb_sb14_with(t, crate::skel::sb13())
}

/// [`absorb_sb14`] against the bytes `adopted` with the layer design.
pub fn absorb_sb14_with(t: &mut Transcript, adopted: Option<&[u8]>) -> Option<()> {
    with(|v| {
        if adopted != Some(v.st.sb14().as_slice()) {
            return Err(Refused {
                site: crate::skel::v4v::V4Site::Statement,
                why: "the 2 SB14 builders differ".into(),
            });
        }
        v.absorb_sb14(t)
    })
}

/// `MR14`, right after `SB14` and before P1.
pub fn absorb_mr14(t: &mut Transcript) -> Option<()> {
    with(|v| v.absorb_mr14(t))
}

/// `BR14`, the first P2 event. Private weights: `msc/root6` is 1 frame on `t`
/// right after it (spec v1.4.7 E-11), before the first `msc/mu_t`; its token
/// waits for the D-s run ([`take_root6`]).
pub fn absorb_br14(t: &mut Transcript) -> Option<()> {
    with(|v| {
        v.absorb_br14(t)?;
        let tok = crate::skel::v4v::bwd::absorb_root6(v, &mut crate::fasr_next::tview::TView::new(t))?;
        ROOT6.with(|r| *r.borrow_mut() = tok);
        Ok(())
    })
}

/// The `msc/root6` token of this proof's `BR14`, once (`None` in the open
/// profile, before `BR14`, or once taken).
pub fn take_root6() -> Option<Root6> {
    ROOT6.with(|r| r.borrow_mut().take())
}

/// The auditor's digest of the backward statement, after [`install`].
pub fn pin_bwd_statement(d: [u8; 32]) {
    BWD_PIN.with(|p| p.set(Some(d)));
}

/// The statement's public token ids, after [`install`] (`None`: private prompt).
pub fn set_tokens(t: Option<Vec<u32>>) {
    TOKENS.with(|x| *x.borrow_mut() = t);
}

/// The public token ids of this proof (the chained head's one-hot MLE).
pub fn tokens() -> Option<Vec<u32>> {
    TOKENS.with(|x| x.borrow().clone())
}

/// Set `rowscale_fracs[SLOT_FINAL]` for the chained head RMSNorm VJP.
pub fn set_final_rf_frac(frac: Option<u32>) {
    FINAL_RF_FRAC.with(|f| f.set(frac));
}

/// The committed final row-scale fraction exponent of this proof (`SLOT_FINAL`).
pub fn final_rf_frac() -> Option<u32> {
    FINAL_RF_FRAC.with(|f| f.get())
}

/// Set the final normalized activation's precision from the verified
/// forward exponent ledger and the certified final row-scale fraction.
pub fn set_final_normed_frac(frac: Option<u32>) {
    FINAL_NORMED_FRAC.with(|f| f.set(frac));
}

/// The final normalized activation fraction for the current proof.
pub fn final_normed_frac() -> Option<u32> {
    FINAL_NORMED_FRAC.with(|f| f.get())
}

/// Capture the checked forward operand fracs before the backward verifier runs.
pub(crate) fn set_layer_operand_fracs(fracs: Vec<LayerOperandFracs>) {
    LAYER_OPERAND_FRACS.with(|saved| *saved.borrow_mut() = fracs);
}

#[cfg(feature = "field_k3")]
pub(crate) fn layer_normed_edge(layer: usize) -> Option<(u32, u32)> {
    LAYER_OPERAND_FRACS.with(|fracs| fracs.borrow().get(layer).and_then(|f| f.normed_edge))
}

#[cfg(feature = "field_k3")]
pub(crate) fn layer_up_weight_frac(layer: usize) -> Option<u32> {
    LAYER_OPERAND_FRACS.with(|fracs| fracs.borrow().get(layer).map(|f| f.up_weight))
}

#[cfg(feature = "field_k3")]
pub(crate) fn layer_dgrad_weights(layer: usize) -> Option<[u32; 7]> {
    LAYER_OPERAND_FRACS.with(|fracs| fracs.borrow().get(layer).and_then(|f| f.dgrad_weights))
}

#[cfg(feature = "field_k3")]
pub(crate) fn require_extended_operands() -> bool {
    with(|v| Ok(v.requires_b3_forward_operands())).unwrap_or(false)
}

#[cfg(feature = "field_k3")]
pub(crate) fn layer_operand_ledger(layer: usize) -> Option<crate::tv::b3_forward_operands::OperandLedger> {
    LAYER_OPERAND_FRACS.with(|fracs| fracs.borrow().get(layer).map(|f| {
        crate::tv::b3_forward_operands::OperandLedger { h_shift: f.h_shift, h_s: f.h_s, avn: f.avn }
    }))
}

#[cfg(feature = "field_k3")]
pub(crate) fn layer_h_shift(layer: usize) -> Option<i32> {
    LAYER_OPERAND_FRACS.with(|fracs| fracs.borrow().get(layer).map(|f| f.h_shift))
}

/// The chained section's layer row-scale fracs (`rowscale_vec_v`, `v < 2L`),
/// owed a check against the committed row scales before the end.
pub fn set_bwd_rf_fracs(fracs: Vec<u32>) {
    BWD_RF_FRACS.with(|f| *f.borrow_mut() = Some((fracs, false)));
}

/// The head's committed row-scale fracs (`2L + 1`, slot order): each layer
/// frac of the chained section must be `fracs[v + 1]`. True with no section.
pub fn check_bwd_rf_fracs(fracs: &[u32]) -> bool {
    BWD_RF_FRACS.with(|f| match f.borrow_mut().as_mut() {
        None => true,
        Some((want, done)) => {
            let ok = fracs.len() == want.len() + 1 && fracs[1..] == want[..];
            *done = ok;
            if !ok {
                eprintln!("[V4] REFUSED: chained layer row-scale fracs off rowscale_fracs");
            }
            ok
        }
    })
}

/// TV M1, design `full,c2p,bwd`: the backward section on `t`, after the P2
/// of every layer and before the head (`tv::m1_bwd_section`). It takes the
/// `msc/root6` token. A forward statement: no event.
pub fn bwd_section(t: &mut Transcript) -> Option<()> {
    if !with(|v| Ok(v.st.bwd()))? {
        return Some(());
    }
    #[cfg(feature = "field_k3")]
    {
        let tok = take_root6();
        let pin = BWD_PIN.with(|p| p.get());
        if with(|v| Ok(v.chain()))? {
            let s = with(|v| crate::tv::m1_bwd_section::verify_bwd_chain(v, t, tok, pin))?;
            CHAIN.with(|b| *b.borrow_mut() = Some(s));
            return Some(());
        }
        let run = with(|v| crate::tv::m1_bwd_section::verify_bwd_section(v, t, tok, pin))?;
        BWD.with(|b| *b.borrow_mut() = Some(run));
        Some(())
    }
    #[cfg(not(feature = "field_k3"))]
    {
        let _ = t;
        with(|_| {
            Err(Refused {
                site: crate::skel::v4v::V4Site::Statement,
                why: format!("{}: a GF(p^3) build only", crate::skel::v4v::bwd::NAME_BWD_PAYLOAD),
            })
        })
    }
}

/// What the passed bwd step of this thread leaves open (after [`end`]).
#[cfg(feature = "field_k3")]
pub fn bwd_summary() -> Option<crate::tv::m1_bwd_section::BwdSummary> {
    BWD_DONE.with(|b| b.borrow().clone())
}

/// [`bwd_summary`] as the verdict-line qualifier (`None`: no bwd step passed);
/// a passed chained step gives its DEV line with the conditions still open.
pub fn bwd_open_line() -> Option<String> {
    #[cfg(feature = "field_k3")]
    {
        if let Some(s) = CHAIN_DONE.with(|b| b.borrow().clone()) {
            return s.open_line();
        }
        bwd_summary().map(|s| s.open_line())
    }
    #[cfg(not(feature = "field_k3"))]
    None
}

/// Challenges on `t` need both roots first (O-1): the masked DS asks.
pub fn challenge_ok() -> Option<()> {
    with(|v| v.challenge_ok())
}

/// Profile and shape screen of the plaintext row scales, before any event
/// (E-14 (6)).
pub fn check_row_scales(
    final_rf: &[crate::goldilocks::Goldilocks],
    attn_r: &[Vec<crate::goldilocks::Goldilocks>],
    mlp_rf: &[Vec<crate::goldilocks::Goldilocks>],
) -> Option<()> {
    with(|v| v.check_row_scales(final_rf, attn_r, mlp_rf))
}

/// `RS14`, right after `BR14` (open profile; absent at the private profile).
pub fn absorb_rs14(
    t: &mut Transcript,
    final_rf: &[crate::goldilocks::Goldilocks],
    attn_r: &[Vec<crate::goldilocks::Goldilocks>],
    mlp_rf: &[Vec<crate::goldilocks::Goldilocks>],
) -> Option<()> {
    with(|v| v.absorb_rs14(t, final_rf, attn_r, mlp_rf))
}

/// Code-path guard: the operands the reduces use are the RS14 copy.
pub fn check_rs14_operands(
    final_rf: &[crate::goldilocks::Goldilocks],
    attn_r: &[Vec<crate::goldilocks::Goldilocks>],
    mlp_rf: &[Vec<crate::goldilocks::Goldilocks>],
) -> Option<()> {
    with(|v| {
        if !v.rs_open() {
            return Ok(());
        }
        v.check_rs14_operand(0, final_rf)?;
        for l in 0..attn_r.len() {
            v.check_rs14_operand(1 + 2 * l, &attn_r[l])?;
            v.check_rs14_operand(2 + 2 * l, &mlp_rf[l])?;
        }
        Ok(())
    })
}

/// P2 of layer `l` (V-M2).
pub fn p2(l: u32) -> Option<()> {
    with(|v| v.p2(l))
}

/// P4 entry of layer `l` (V-M3).
pub fn begin(l: u32) -> Option<()> {
    with(|v| v.begin(l))
}

/// Layer `l`'s derived T2 linear claims and slot groups, before its finish
/// (R14): the Record-door finish then runs the copy tie (d0 D14, D17, D20).
pub fn set_layer_lin(l: u32, derived: Vec<crate::fasr_next::c2p_verify::LinClaim>, items: Vec<crate::fasr_next::msc::TieItem>, n_lin_sched: usize) -> Option<()> {
    with(|v| v.set_layer_lin(l, derived, items, n_lin_sched))
}

/// The finish of layer `l`: its C2' opening on `C_l` (`n_g = 1`), or its
/// prefix and, at the last layer of a group, the group end right after.
pub fn finish_layer(l: u32, ch: &mut Blake3Chain, st: &Statement, cs: &[Commitment], claims: &[Vec<Claim>]) -> Option<()> {
    with(|v| {
        if let Some(g) = v.finish(l, ch, st, &st.params, cs, claims)? {
            v.group_end(l, g)?;
        }
        Ok(())
    })
}

/// E-18 (b)(4): the port's pad count of a joined column against E-12.
pub fn pad_check(which: crate::skel::v4port::Joined, port: usize) -> Option<()> {
    with(|v| v.pad_check(which, port))
}

/// A linear claim of a producer (mode 7: the masked sum-check closings).
pub fn lin_claim(c: crate::fasr_next::c2p_verify::LinClaim) -> Option<()> {
    with(|v| v.lin_claim(c))
}

/// The end of the body: the port's claims in producer order into `Lambda`,
/// then `O_end` on `t`, then V-M4 (every layer CLOSED, `O_end` ran once).
pub fn end(t: &mut Transcript) -> Option<()> {
    end_with(t, None).map(|_| ())
}

/// [`end`] with the parts a test door needs: the `C_end` chain, the `O_end`
/// shapes, the parameters and the claim count (`None`: no count check).
#[cfg(any(test, feature = "test-support"))]
pub struct EndDoor {
    pub p: crate::fasr_next::c2p_verify::Params,
    pub shapes: ((u32, u32), (u32, u32)),
    pub chain: Blake3Chain,
    pub want: Option<usize>,
}

#[cfg(any(test, feature = "test-support"))]
pub fn end_test(t: &mut Transcript, door: EndDoor) -> Option<[u8; 32]> {
    end_with(t, Some(door))
}

#[cfg(any(test, feature = "test-support"))]
type Door = EndDoor;
#[cfg(not(any(test, feature = "test-support")))]
type Door = std::convert::Infallible;

fn end_with(t: &mut Transcript, door: Option<Door>) -> Option<[u8; 32]> {
    let claims = match v4port::end() {
        Ok(c) => c,
        Err(w) => {
            keep(Refused { site: crate::skel::v4v::V4Site::Input, why: w });
            return None;
        }
    };
    let masked = msc_ds::take_claims();
    // Z2-B: the masked head units (0xF5) close at O_end; layer closings are all taken by now.
    let head = crate::resident::reduce::masked_port::take_layer_closings(crate::skel::mask_slot::HEAD_PORT_LAYER);
    let port_closings = crate::resident::reduce::masked_port::leftover_closings();
    crate::resident::reduce::masked_port::take_closings();
    #[cfg(feature = "field_k3")]
    let bwd_run = BWD.with(|b| b.borrow_mut().take());
    #[cfg(feature = "field_k3")]
    let chain_run = CHAIN.with(|b| b.borrow_mut().take());
    #[cfg(not(feature = "field_k3"))]
    let chain_run: Option<()> = None;
    with(|v| {
        crate::resident::reduce::masked_port::unbound_closings(port_closings)
            .map_err(|why| Refused { site: crate::skel::v4v::V4Site::Statement, why })?;
        let n_head = v.bind_head(head)?;
        v4port::feed(v, &claims)?;
        for c in &masked {
            v.msc_claim(c)?;
        }
        // TV M1: a bwd statement must have run its backward section
        #[cfg(feature = "field_k3")]
        let n_ds = match (v.st.bwd(), &bwd_run, &chain_run) {
            (false, None, None) => 0,
            (true, Some(r), None) => {
                r.finish(v)?;
                r.n_units
            }
            (true, None, Some(_)) if v.chain() => {
                if !BWD_RF_FRACS.with(|f| f.borrow().as_ref().is_some_and(|x| x.1)) {
                    let why = format!("{}: chained layer row-scale fracs not checked against rowscale_fracs", crate::skel::v4v::bwd::NAME_BWD_PAYLOAD);
                    return Err(Refused { site: crate::skel::v4v::V4Site::Statement, why });
                }
                msc_ds::wds_finish()?;
                if !HEAD_TIED.with(|h| h.get()) {
                    let why = format!("{}: not run at the forward head", crate::tv::m1_bwd_chain::NAME_HEAD_TIE);
                    return Err(Refused { site: crate::skel::v4v::V4Site::Statement, why });
                }
                v.check_bwd_count(n_head + crate::tv::m1_bwd_chain::HEAD_TIE_LIN)?;
                v.check_bwd_layers_opened()?;
                v.check_fwd_ties_done()?;
                v.check_bwd_o6_ties()?;
                0
            }
            (b, _, _) => {
                let why = format!("{}: bwd statement {b}, backward section run {}", crate::skel::v4v::bwd::NAME_BWD_PAYLOAD, !b);
                return Err(Refused { site: crate::skel::v4v::V4Site::TranscriptOrder, why });
            }
        };
        #[cfg(not(feature = "field_k3"))]
        let n_ds = 0usize;
        // T-O3 on the file route (a test door brings its own count); the chained count ran above.
        if v.st.hiding.weights() && door.is_none() && chain_run.is_none() {
            let Some((nq, nkv)) = HEADS.with(|h| h.get()) else {
                return Err(Refused { site: crate::skel::v4v::V4Site::Input, why: "private claim schedule: no head counts".into() });
            };
            // each masked head unit adds 1 sigma claim (the final claims keep their count)
            let mut want = private_schedule(v.st.layers(), nq, nkv);
            if v.st.bwd() && no_argmax() {
                want.1 -= 2;
                want.2 -= 1;
            }
            want.2 += n_head + n_ds;
            let l = v.lambda();
            let got = (l.model.len(), l.boundary.len(), l.lin.len());
            if got != want {
                return Err(Refused {
                    site: crate::skel::v4v::V4Site::Input,
                    why: format!("{}: (model, boundary, linear) {got:?}, schedule {want:?}", crate::skel::v4v::NAME_COUNT_SCHED),
                });
            }
        }
        let d = match door {
            #[cfg(any(test, feature = "test-support"))]
            Some(d) => v.o_end_with(t, &d.p, d.want, Some(d.shapes), Some(d.chain))?,
            #[cfg(not(any(test, feature = "test-support")))]
            Some(d) => match d {},
            None => {
                let want = (!v.st.hiding.weights()).then(|| open_claim_count(v.st.layers()));
                v.o_end_with(t, &crate::fasr_next::c2p_verify::verify::SETTLED, want, None, None)?
            }
        };
        v.done()?;
        #[cfg(feature = "field_k3")]
        if let Some(r) = &bwd_run {
            let absent = HEADS.with(|h| h.get()).map_or(0, |(nq, nkv)| bwd_ds_count(v.st.layers(), nq, nkv));
            BWD_DONE.with(|b| *b.borrow_mut() = Some(r.summary(absent)));
        }
        #[cfg(feature = "field_k3")]
        if let Some(mut s) = chain_run {
            s.layer_opened = v.bwd_opened();
            (s.fwd_ties, s.fwd_tie_layers) = v.fwd_tied();
            s.head_tied = HEAD_TIED.with(|h| h.get());
            CHAIN_DONE.with(|b| *b.borrow_mut() = Some(s));
        }
        Ok(d)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::reduce::masked_port as mp;
    use crate::skel::msc_prove::{schedule_ks_bwd_dims, schedule_ks_dims, SchedDims};

    /// 1B regression and the Nano counts of sprint spec 1.1 (author: Deepak Buddha).
    #[test]
    fn private_schedule_counts_1b_and_nano_with_and_without_the_backward_list() {
        assert_eq!(private_schedule(1, 32, 8), (0, 4, 87));
        assert_eq!(private_schedule(16, 32, 8), (0, 4, 1332));
        assert_eq!(private_schedule(1, 0, 0), (0, 4, 7));
        // forward only: 106 instances and the 2 fixed linear claims
        assert_eq!(private_schedule_ex(8, 4, 1, false), (0, 4, 106 + 2));
        assert_eq!(private_schedule_ex(8, 4, 1, false), private_schedule(8, 4, 1));
        // with the backward list: 105 more
        assert_eq!(bwd_ds_count(8, 4, 1), 105);
        assert_eq!(private_schedule_ex(8, 4, 1, true), (0, 4, 106 + 105 + 2));
        assert_eq!(bwd_ds_count(16, 32, 8), 16 * 83 + 1);
        // both counts are the lengths of the prover's schedules
        let n = SchedDims::nano();
        assert_eq!(schedule_ks_dims(&n, false).unwrap().len(), private_schedule_ex(8, 4, 1, false).2 - 2);
        assert_eq!(schedule_ks_bwd_dims(&n).unwrap().len(), bwd_ds_count(8, 4, 1));
        assert_eq!(schedule_ks_dims(&n, true).unwrap().len(), private_schedule_ex(8, 4, 1, true).2 - 2);
        let b = SchedDims::one_b(16);
        assert_eq!(schedule_ks_dims(&b, true).unwrap().len(), private_schedule_ex(16, 32, 8, true).2 - 2);
        // Training no-argmax drops 2 LimbMult singles and 1 logit_joined claim.
        assert_eq!(private_schedule_ex_opt(8, 4, 1, true, true), (0, 2, 106 + 105 + 1));
        assert_eq!(private_schedule_ex_opt(8, 4, 1, false, true), (0, 4, 106 + 2));
        set_no_argmax(true);
        assert_eq!(private_schedule_ex(8, 4, 1, true), (0, 2, 106 + 105 + 1));
        assert_eq!(private_schedule(8, 4, 1), (0, 4, 106 + 2));
        set_no_argmax(false);
    }

    #[test]
    fn set_heads_moves_the_port_lists_and_a_bad_shape_falls_back_to_1b() {
        mp::reset_heads();
        set_heads(4, 1);
        assert_eq!(mp::heads(), (4, 1));
        assert_eq!(mp::port_units().len(), 39);
        set_heads(0, 0);
        assert_eq!(mp::heads(), mp::HEADS_1B, "a shape that is not one leaves the 1B lists: the counts then refuse");
        assert_eq!(mp::port_units().len(), 256);
        mp::reset_heads();
    }

    /// Author: Deepak Buddha. The chained layer row-scale fracs bind to the
    /// committed `rowscale_fracs[1..]`: a forged frac, a short list or a
    /// missing check leaves the end guard flag down.
    #[test]
    fn layer_row_scale_fracs_bind_to_the_committed_fracs() {
        let done = || BWD_RF_FRACS.with(|f| f.borrow().as_ref().is_some_and(|x| x.1));
        let honest: Vec<u32> = (0..16).map(|v| 10 + v % 5).collect();
        let committed: Vec<u32> = std::iter::once(14).chain(honest.iter().copied()).collect();
        BWD_RF_FRACS.with(|f| *f.borrow_mut() = None);
        assert!(check_bwd_rf_fracs(&committed), "no chained section: nothing owed");
        assert!(!done());
        set_bwd_rf_fracs(honest.clone());
        assert!(!done(), "set but not checked: the end refuses");
        assert!(check_bwd_rf_fracs(&committed));
        assert!(done(), "honest fracs pass");
        let mut tested = 0;
        for v in 0..honest.len() {
            let mut forged = honest.clone();
            forged[v] += 1;
            set_bwd_rf_fracs(forged);
            assert!(!check_bwd_rf_fracs(&committed), "forged frac {v} passed");
            assert!(!done(), "forged frac {v} raised the flag");
            tested += 1;
        }
        set_bwd_rf_fracs(honest[1..].to_vec());
        assert!(!check_bwd_rf_fracs(&committed), "a short list passed");
        set_bwd_rf_fracs(honest.clone());
        assert!(!check_bwd_rf_fracs(&committed[1..]), "a list without the final slot passed");
        assert!(!done());
        BWD_RF_FRACS.with(|f| *f.borrow_mut() = None);
        assert_eq!(tested, 16);
    }
}
