//! **The port verifier's masked weight DS** (statement version 4, private
//! weights; spec v1.4.6 11.6 (d), (h); errata E-11 and E-17). Written from the
//! spec text, not from the prover.
//!
//! A weight sum-check of the port (`wq`, `wo`, `wk`, `wv`, `gate`, `up`,
//! `down`) runs the 391 form: the wire carries `mu_t`, the rounds in form (b)
//! (`s(0)`, `s(2)`) and the activation final `c`, in place of the open
//! profile's rounds, activation final and weight final. The verifier runs D2's
//! `msc::verify_instance` on the port transcript `t` through the E-11 `TView`
//! framing and turns the closing claim into one linear claim for `O_end`. The
//! weight claim of the open profile does not exist: the weight site gets a
//! placeholder claim that [`crate::skel::v4port::open`] takes and no other.
//!
//! The oracle-6 mask blocks of the instances follow in verification order, 1
//! block per round (11.6 (e)); the counter lives here.

use std::cell::RefCell;

use ark_ff::Zero;

use super::bwd_layer::{wds_bwd_verify_order, wds_key, FinalKey, TakeLedger};
use super::{clear_site, last_site, model_slots_opts, no, Refused, Slot, V4Site};
use crate::fasr_next::c2p_verify::v4::{PeGeo, PeOpts, PeOptsEx};
use crate::fasr_next::msc::{self, LinClaim, LinTerm, MscCtx, MscLayout, MscProof, MscRaisedOut, MscRaisedProof, MscSpec};
use crate::skel::msc_prove::{schedule_ks_m1_exec_dims, WdsExecEntry};
use crate::fasr_next::tview::TView;
use crate::goldilocks::Ext as E;
use crate::matmul::EvalClaim;
use crate::resident::reduce::MatmulReduceProof;
use crate::skel::v4drv;
use crate::skel::v4port::{self, Site};
use crate::transcript::Transcript;
use zkml_verifier::wire::Reader;

/// Refusal names (spec 11.6 (h), v1.4.7 E-17).
pub const NAME_NO_MU_T: &str = "masked instance without mu_t";
pub const NAME_WEIGHT_FINAL: &str = "weight final in a masked instance";
pub const NAME_AFTER_C: &str = "bytes after the activation final in a masked instance";
pub const NAME_IN_CLEAR: &str = "weight claim in clear";
pub const NAME_OPEN_STMT: &str = "masked instance in an open statement";
pub const NAME_FUSED: &str = "fused head batch in a masked statement";
pub const NAME_ROUNDS: &str = "masked instance round count";
pub const NAME_SLOT: &str = "masked instance weight slot";
pub const NAME_MSC: &str = "masked sum-check refused at";
pub const NAME_EXEC_ORDER: &str = "weight DS out of the chained execution order";
pub const NAME_WDS_LEDGER: &str = "backward weight DS ledger";

/// A raised backward weight-DS final as its receiver takes it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WdsFinal {
    pub point: Vec<E>,
    pub value: E,
    pub kappa: E,
}

/// The 105 raised finals at Nano, owed in execution order, taken once.
pub type WdsBwdLedger = TakeLedger<WdsFinal>;

/// The forward entries run in list order on 1 cursor; the backward section
/// runs before the layers, so each backward entry is taken by its key, once.
struct Chain {
    exec: Vec<WdsExecEntry>,
    fwd: usize,
    bwd_ran: Vec<bool>,
    ledger: WdsBwdLedger,
}

impl Chain {
    fn new(exec: Vec<WdsExecEntry>, ledger: WdsBwdLedger) -> Self {
        let n = exec.len();
        let mut c = Chain { exec, fwd: 0, bwd_ran: vec![false; n], ledger };
        c.skip_bwd();
        c
    }

    fn skip_bwd(&mut self) {
        while self.exec.get(self.fwd).is_some_and(|e| e.is_bwd) {
            self.fwd += 1;
        }
    }

    fn ran(&self) -> usize {
        let fwd = self.exec[..self.fwd.min(self.exec.len())].iter().filter(|e| !e.is_bwd).count();
        fwd + self.bwd_ran.iter().filter(|&&b| b).count()
    }
}

struct State {
    lay: MscLayout,
    slots: Vec<Slot>,
    /// Proof-wide round index of the next instance's first round.
    next_round: u64,
    claims: Vec<LinClaim<E>>,
    /// `PeOpts::M1_BWD_CHAIN`: every instance takes its entry of the frozen list.
    chain: Option<Chain>,
}

thread_local! {
    static ST: RefCell<Option<State>> = const { RefCell::new(None) };
}

/// Is the masked arm in force (a private-weights statement, driver installed)?
pub fn active() -> bool {
    ST.with(|s| s.borrow().is_some())
}

/// End of a proof, or a test.
pub fn clear() {
    ST.with(|s| *s.borrow_mut() = None);
}

/// Start the arm for `PE(1, S, L)`: the layout's MSC slot and the model slots.
pub fn begin(shape: (u32, u32, u32)) -> Result<(), Refused> {
    begin_opts(shape, PeOpts::FWD)
}

/// [`begin`] at the slot options `o` of the statement's design: the M1 step
/// moves the MSC slot and adds the norm gains of oracle 5; the chained step
/// also takes the frozen execution list and its ledger.
pub fn begin_opts(shape: (u32, u32, u32), o: impl Into<PeOptsEx>) -> Result<(), Refused> {
    let o: PeOptsEx = o.into();
    let (_, s, l) = shape;
    clear_site();
    let Some(lay) = MscLayout::pe_opts(s, l, o) else {
        return no(V4Site::Statement, format!("{}: PE(1, {s}, {l}) has no MSC slot", super::NAME_LAYOUT));
    };
    set(lay, model_slots_opts(shape, o.pe));
    if o.chain {
        let Some(g) = PeGeo::of_shape(shape).filter(|g| g.nano) else {
            return no(V4Site::Shape, format!("{}: PE{shape:?}", super::bwd::NAME_BWD_LAYOUT));
        };
        let exec = schedule_ks_m1_exec_dims(&super::bwd::sched_dims_of(&g)).map_err(|why| Refused { site: V4Site::Shape, why })?;
        let keys: Vec<FinalKey> = wds_bwd_verify_order(&exec).iter().map(wds_key).collect();
        let ledger = WdsBwdLedger::new(NAME_WDS_LEDGER, keys).map_err(|why| Refused { site: V4Site::Statement, why })?;
        ST.with(|st| {
            if let Some(st) = st.borrow_mut().as_mut() {
                st.chain = Some(Chain::new(exec, ledger));
            }
        });
    }
    Ok(())
}

/// The chained list is in force on this thread.
pub fn chained() -> bool {
    ST.with(|s| s.borrow().as_ref().is_some_and(|st| st.chain.is_some()))
}

/// The next forward entry of the chained list (`None`: not chained, or every
/// forward entry ran).
pub fn next_exec() -> Option<WdsExecEntry> {
    ST.with(|s| s.borrow().as_ref().and_then(|st| st.chain.as_ref().and_then(|c| c.exec.get(c.fwd).copied())))
}

/// Entries of the chained list not run yet (both sides).
pub fn exec_left() -> usize {
    ST.with(|s| s.borrow().as_ref().and_then(|st| st.chain.as_ref().map(|c| c.exec.len() - c.ran())).unwrap_or(0))
}

/// The next forward entry, which must have `k` rounds.
fn take_fwd(st: &State, k: usize) -> Result<Option<WdsExecEntry>, Refused> {
    let Some(c) = st.chain.as_ref() else {
        return Ok(None);
    };
    match c.exec.get(c.fwd) {
        Some(e) if !e.is_bwd && e.k == k => Ok(Some(*e)),
        e => no(V4Site::TranscriptOrder, format!("{NAME_EXEC_ORDER}: at {}, forward k {k}, list {e:?}", c.fwd)),
    }
}

/// The backward entry `(site, layer, head)` with `k` rounds, not run yet: its index.
fn take_bwd(st: &State, site: &str, layer: Option<u32>, head: u32, k: usize) -> Result<usize, Refused> {
    let Some(c) = st.chain.as_ref() else {
        return no(V4Site::Statement, format!("{NAME_EXEC_ORDER}: a raised instance off the chained list"));
    };
    let at = c.exec.iter().position(|e| e.is_bwd && (e.site, e.layer, e.head) == (site, layer, head));
    match at {
        Some(i) if c.bwd_ran[i] => no(V4Site::TranscriptOrder, format!("{NAME_EXEC_ORDER}: {site} {layer:?} {head} ran twice")),
        Some(i) if c.exec[i].k == k => Ok(i),
        e => no(V4Site::TranscriptOrder, format!("{NAME_EXEC_ORDER}: {site} {layer:?} {head} k {k}, list {:?}", e.map(|i| c.exec[i]))),
    }
}

/// 1 raised backward weight DS of the chained list (Stage B.2 spec 2.5): `site`,
/// `layer` and `head` name the entry the list holds next; `w` is its oracle-5
/// slot, `mu` the incoming claim and `input` the mask terms it carries. The
/// closing claim goes to `O_end`; the masked final is owed to the ledger.
#[allow(clippy::too_many_arguments)]
pub fn verify_raised_ds(
    site: &str,
    layer: Option<u32>,
    head: u32,
    w: (u64, u32),
    w_point: &dyn Fn(&[E]) -> Vec<E>,
    mu: E,
    input: &[LinTerm<E>],
    t: &mut Transcript,
    pf: &MscRaisedProof<E>,
) -> Result<MscRaisedOut<E>, Refused> {
    if v4drv::installed() && v4drv::challenge_ok().is_none() {
        return Err(v4drv::refusal().expect("a kept refusal"));
    }
    raised_core(site, layer, head, w, w_point, mu, input, t, pf)
}

/// [`verify_raised_ds`] inside a driver hook, where `v` is the borrowed verifier.
#[allow(clippy::too_many_arguments)]
pub fn verify_raised_ds_on(
    v: &super::V4Verifier,
    site: &str,
    layer: Option<u32>,
    head: u32,
    w: (u64, u32),
    w_point: &dyn Fn(&[E]) -> Vec<E>,
    mu: E,
    input: &[LinTerm<E>],
    t: &mut Transcript,
    pf: &MscRaisedProof<E>,
) -> Result<MscRaisedOut<E>, Refused> {
    v.challenge_ok()?;
    raised_core(site, layer, head, w, w_point, mu, input, t, pf)
}

#[allow(clippy::too_many_arguments)]
fn raised_core(
    site: &str,
    layer: Option<u32>,
    head: u32,
    w: (u64, u32),
    w_point: &dyn Fn(&[E]) -> Vec<E>,
    mu: E,
    input: &[LinTerm<E>],
    t: &mut Transcript,
    pf: &MscRaisedProof<E>,
) -> Result<MscRaisedOut<E>, Refused> {
    let k = pf.rounds.len();
    let (lay, i, e) = ST.with(|s| -> Result<_, Refused> {
        let g = s.borrow();
        let Some(st) = g.as_ref() else {
            return no(V4Site::Input, "raised weight DS without the private-weights arm");
        };
        let i = take_bwd(st, site, layer, head, k)?;
        let e = st.chain.as_ref().map(|c| c.exec[i]).expect("checked by take_bwd");
        Ok((st.lay, i, e))
    })?;
    let sp = MscSpec { first_round: e.first_round, k, mu, w_offset: w.0, w_log: w.1, w_point };
    let mut view = TView::new(t);
    let mut ctx = MscCtx::resumed(&mut view, lay);
    let out = msc::verify_instance_raised(&mut ctx, &sp, input, pf).map_err(|why| Refused { site: V4Site::Input, why })?;
    ST.with(|s| -> Result<(), Refused> {
        let mut g = s.borrow_mut();
        let st = g.as_mut().expect("checked above");
        let c = st.chain.as_mut().expect("checked above");
        c.ledger
            .owe(&wds_key(&e), WdsFinal { point: out.g.clone(), value: pf.a, kappa: out.kappa })
            .map_err(|why| Refused { site: V4Site::Statement, why })?;
        c.bwd_ran[i] = true;
        st.next_round = st.next_round.max(e.first_round + k as u64);
        st.claims.push(out.claim.clone());
        Ok(())
    })?;
    Ok(out)
}

/// The receiver of a raised final takes it once.
pub fn wds_take(key: &FinalKey) -> Result<WdsFinal, Refused> {
    ST.with(|s| match s.borrow_mut().as_mut().and_then(|st| st.chain.as_mut()) {
        Some(c) => c.ledger.take(key).map_err(|why| Refused { site: V4Site::Input, why }),
        None => no(V4Site::Input, format!("{NAME_WDS_LEDGER}: not chained")),
    })
}

/// The raised finals owed and not taken yet.
pub fn wds_left() -> Vec<FinalKey> {
    ST.with(|s| s.borrow().as_ref().and_then(|st| st.chain.as_ref()).map(|c| c.ledger.left_keys()).unwrap_or_default())
}

/// Every raised final of `layer` was owed and taken.
pub fn wds_finish_layer(layer: Option<u32>) -> Result<(), Refused> {
    ST.with(|s| match s.borrow().as_ref().and_then(|st| st.chain.as_ref()) {
        Some(c) => c.ledger.finish_layer(layer).map_err(|why| Refused { site: V4Site::Input, why }),
        None => no(V4Site::Input, format!("{NAME_WDS_LEDGER}: not chained")),
    })
}

/// Every entry of the list ran and every raised final was taken: `(taken, want)`.
pub fn wds_finish() -> Result<(usize, usize), Refused> {
    ST.with(|s| match s.borrow().as_ref().and_then(|st| st.chain.as_ref()) {
        Some(c) if c.ran() != c.exec.len() => no(V4Site::Input, format!("{NAME_EXEC_ORDER}: {} of {} entries ran", c.ran(), c.exec.len())),
        Some(c) => c.ledger.finish().map(|_| (c.ledger.taken(), c.ledger.want())).map_err(|why| Refused { site: V4Site::Input, why }),
        None => no(V4Site::Input, format!("{NAME_WDS_LEDGER}: not chained")),
    })
}

/// Every backward entry ran and every raised final was taken (the chained
/// section's closure: the forward entries run after it): `(taken, want)`.
pub fn wds_finish_bwd() -> Result<(usize, usize), Refused> {
    ST.with(|s| match s.borrow().as_ref().and_then(|st| st.chain.as_ref()) {
        Some(c) => {
            let bwd: Vec<bool> = c.exec.iter().zip(&c.bwd_ran).filter(|(e, _)| e.is_bwd).map(|(_, &r)| r).collect();
            let ran = bwd.iter().filter(|&&r| r).count();
            if ran != bwd.len() {
                return no(V4Site::Input, format!("{NAME_EXEC_ORDER}: {ran} of {} backward entries ran", bwd.len()));
            }
            c.ledger.finish().map(|_| (c.ledger.taken(), c.ledger.want())).map_err(|why| Refused { site: V4Site::Input, why })
        }
        None => no(V4Site::Input, format!("{NAME_WDS_LEDGER}: not chained")),
    })
}

/// Tests: the arm on small slots.
#[cfg(any(test, feature = "test-support"))]
pub fn begin_with(lay: MscLayout, slots: Vec<Slot>) {
    set(lay, slots);
}

fn set(lay: MscLayout, slots: Vec<Slot>) {
    ST.with(|s| *s.borrow_mut() = Some(State { lay, slots, next_round: 0, claims: Vec::new(), chain: None }));
}

/// The closing claims so far, in verification order (the driver hands them to
/// `Lambda` at the end); the state stays.
pub fn take_claims() -> Vec<LinClaim<E>> {
    ST.with(|s| s.borrow_mut().as_mut().map(|st| std::mem::take(&mut st.claims)).unwrap_or_default())
}

/// A copy of the closing claims so far (tests).
pub fn claims() -> Vec<LinClaim<E>> {
    ST.with(|s| s.borrow().as_ref().map(|st| st.claims.clone()).unwrap_or_default())
}

/// Rounds the masked instances of this proof used so far.
pub fn rounds_used() -> u64 {
    ST.with(|s| s.borrow().as_ref().map_or(0, |st| st.next_round))
}

/// The weight DS of `site` (head or group `head = (h, n)`): the masked arm
/// under a private-weights statement, else [`None`]-free fall through is the
/// caller's (see `resident::reduce::verify_matmul_reduce_w`). Returns the
/// activation claim and the placeholder weight claim; a refusal is kept in the
/// driver (`v4drv::refusal`) and ends in `None`.
#[allow(clippy::too_many_arguments)]
pub fn verify_weight_ds(
    site: Site,
    head: Option<(usize, usize)>,
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    pf: &MatmulReduceProof,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    let m = Masked { mu_t: pf.mu_t, rounds: &pf.sumcheck, c: pf.a_final, w_final: pf.b_final };
    verify_masked_ds(site, head, n_a_row_vars, n_k_vars, n_b_col_vars, WOrder::ColsFirst, c_claim, t, &m)
}

/// Where the contracted point `g` sits in the weight point.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WOrder {
    /// `[r_j | g]`: the port matmuls and the head unembed.
    ColsFirst,
    /// `[g | r_k]`: the embed gather (`verify_matmul_reduce_bt`).
    ContractedFirst,
}

/// The wire parts of 1 masked instance (E-17), whatever proof type holds them.
pub struct Masked<'a> {
    pub mu_t: Option<E>,
    pub rounds: &'a crate::sumcheck_ext::SumcheckExtProof,
    /// The activation-side final `c`.
    pub c: E,
    /// The weight-side final: zero, it is not on the masked wire.
    pub w_final: E,
}

/// 1 masked weight DS of any port shape: the claim `c_claim` on `[r_b | r_a]`
/// (`n_b` then `n_a` coordinates), `n_k` rounds. Returns the activation claim
/// at `[g | r_a]` and the placeholder weight claim; a refusal is kept in the
/// driver and ends in `None`.
#[allow(clippy::too_many_arguments)]
pub fn verify_masked_ds(
    site: Site,
    head: Option<(usize, usize)>,
    n_a: usize,
    n_k: usize,
    n_b: usize,
    order: WOrder,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    m: &Masked<'_>,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    match run(site, head, n_a, n_k, n_b, order, c_claim, t, m) {
        Ok(x) => Some(x),
        Err(e) => {
            eprintln!("[V4] {}", e.line());
            v4drv::refuse(e);
            None
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn run(
    site: Site,
    head: Option<(usize, usize)>,
    na: usize,
    nk: usize,
    nb: usize,
    order: WOrder,
    c_claim: &EvalClaim<E>,
    t: &mut Transcript,
    pf: &Masked<'_>,
) -> Result<(EvalClaim<E>, EvalClaim<E>), Refused> {
    if !cfg!(feature = "field_k3") {
        return no(V4Site::Statement, "version 4 is GF(p^3)");
    }
    // Z2-A1 (C1b, part 13): the activation final `c` is sent in clear; at 0xF5 it passes only
    // while part 13 is on CLEAR_AT_C1B (inert at every other byte).
    crate::resident::reduce::masked_port::c1b_refused(crate::resident::reduce::masked_port::ClearPart::WdsActFinal)?;
    // Both roots (and `msc/root6`) come before every challenge on `t`.
    if v4drv::installed() && v4drv::challenge_ok().is_none() {
        return Err(v4drv::refusal().expect("a kept refusal"));
    }
    let Some(mu_t) = pf.mu_t else {
        return no(V4Site::Shape, NAME_NO_MU_T);
    };
    if !pf.w_final.is_zero() {
        return no(V4Site::Shape, NAME_WEIGHT_FINAL);
    }
    if c_claim.point.len() != nb + na {
        return no(V4Site::Shape, format!("{site:?}: claim has {} coordinates, shape {}", c_claim.point.len(), nb + na));
    }
    let rounds_n = pf.rounds.round_polys.len();
    if nk == 0 || rounds_n != nk {
        return no(V4Site::Shape, format!("{NAME_ROUNDS}: {rounds_n} rounds, {nk} variables"));
    }
    let Some(name) = site.slot(v4port::current_layer()) else {
        return no(V4Site::Input, format!("{site:?}: no layer selected"));
    };
    let (lay, first, w_offset, w_log) = ST.with(|s| -> Result<_, Refused> {
        let g = s.borrow();
        let Some(st) = g.as_ref() else {
            return no(V4Site::Input, "masked weight DS without the private-weights arm");
        };
        let Some(sl) = st.slots.iter().find(|x| x.name == name) else {
            return no(V4Site::Input, format!("no slot {name} in the layout"));
        };
        let (off, log) = match head {
            None => (sl.offset, sl.log_size),
            Some((h, n)) => {
                let sub = (n != 0 && n.is_power_of_two() && h < n)
                    .then(|| sl.log_size.checked_sub(n.trailing_zeros()))
                    .flatten();
                let Some(sub) = sub else {
                    return no(V4Site::Input, format!("{NAME_SLOT}: head {h} of {n} in {name}"));
                };
                (sl.offset + ((h as u64) << sub), sub)
            }
        };
        if log as usize != nb + nk {
            return no(V4Site::Shape, format!("{NAME_SLOT}: {name} has {log} variables, the DS has {}", nb + nk));
        }
        let first = take_fwd(st, nk)?.map_or(st.next_round, |e| e.first_round);
        Ok((st.lay, first, off, log))
    })?;
    let (r_j, r_i) = c_claim.point.split_at(nb);
    let rj: Vec<E> = r_j.to_vec();
    let w_point = move |g: &[E]| -> Vec<E> {
        match order {
            WOrder::ColsFirst => rj.iter().chain(g).copied().collect(),
            WOrder::ContractedFirst => g.iter().chain(&rj).copied().collect(),
        }
    };
    let sp = MscSpec { first_round: first, k: nk, mu: c_claim.value, w_offset, w_log, w_point: &w_point };
    // Form (b): `s(0)` and `s(2)` are the message; slot 1 is never read.
    let rounds: Vec<Vec<E>> = pf.rounds.round_polys.iter().map(|rp| vec![rp[0], rp[2]]).collect();
    let mp = MscProof { mu_t, rounds, c: pf.c };
    clear_site();
    let mut view = TView::new(t);
    let mut ctx = MscCtx::resumed(&mut view, lay);
    let Some((claim, g)) = msc::verify_instance_pt(&mut ctx, &sp, &mp) else {
        return no(V4Site::Input, format!("{NAME_MSC} {}", last_site()));
    };
    ST.with(|s| {
        if let Some(st) = s.borrow_mut().as_mut() {
            st.next_round = st.next_round.max(first + nk as u64);
            if let Some(c) = st.chain.as_mut() {
                c.fwd += 1;
                c.skip_bwd();
            }
            st.claims.push(claim);
        }
    });
    let a_point: Vec<E> = g.iter().chain(r_i).copied().collect();
    Ok((EvalClaim { point: a_point, value: pf.c }, EvalClaim { point: Vec::new(), value: E::zero() }))
}

/// The exact reader of 1 masked instance (E-17): `mu_t`, the rounds, `c`, and
/// nothing after. Bytes after `c` are refused by name: 1 `E` is a weight-side
/// final. In a stream the next field would swallow them; this is the parser
/// of an instance on its own.
pub fn parse_masked_instance(b: &[u8]) -> Result<MatmulReduceProof, Refused> {
    let mut r = Reader::new(b);
    let p = MatmulReduceProof::get_masked(&mut r).map_err(|e| Refused { site: V4Site::Shape, why: format!("masked instance: {e}") })?;
    match r.remaining() {
        0 => Ok(p),
        24 => no(V4Site::Shape, NAME_WEIGHT_FINAL),
        n => no(V4Site::Shape, format!("{NAME_AFTER_C}: {n} bytes")),
    }
}

/// Under MSC the fused head batches do not run (11.6 (d)): each of the 4
/// openings of the half must be the empty one the writer sends.
pub fn fused_is_empty(w: &crate::resident::attn::sound::FusedWeightOpenings) -> Result<(), Refused> {
    for (n, f) in [("wq", &w.wq), ("wo", &w.wo), ("wk", &w.wk), ("wv", &w.wv)] {
        let b = &f.batch.batch;
        if !(b.round_polys.is_empty() && b.f_finals.is_empty() && b.g_finals.is_empty() && f.open.is_empty()) {
            return no(V4Site::Shape, format!("{NAME_FUSED}: {n}"));
        }
    }
    Ok(())
}
