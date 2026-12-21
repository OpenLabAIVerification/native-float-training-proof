//! Statement version 4, private weights: the masked weight sum-checks of the port
//! (spec 11.6 (a), (d)). The route holds the per-proof schedule, derives each
//! instance's masks from the attempt's seed, and collects the closing linear
//! claims (for `O_end`) and the messages (`mu_t`, rounds, `c`) of every instance.

use ark_ff::{Field, One};
use std::cell::RefCell;
use zkml_reduction::fasr_next::msc::{
    LinClaim, LinTerm, MscRaisedProof, BLOCK_CELLS, MSC_SLOT_CELLS, NAME_DROP_RAISE,
    NAME_RAISED_SHAPE,
};
use zkml_reduction::goldilocks::Ext as E;
use zkml_reduction::skel::mask_slot::{bwd_rb_frame, bwd_space, BwdSpaceKind};
use zkml_reduction::skel::msc_prove::{
    block_cells, cell_in_block, mask_counter, schedule_ks, schedule_ks_dims,
    schedule_ks_m1_exec_dims, MaskedSc, SchedDims, WdsExecEntry,
};
#[cfg(feature = "field_k3")]
use zkml_reduction::tv::m1_bwd_section::WireRaisedWds;

/// What 1 instance sends (spec 11.6 (d)): `mu_t`, the form (b) rounds, the activation final.
#[derive(Clone, Debug)]
pub struct Msg {
    pub inst: u32,
    pub mu_t: E,
    pub rounds: Vec<[E; 2]>,
    pub c: E,
}

/// What 1 raised degree-3 backward weight-DS instance sends (Stage B.2 spec 2.5).
#[derive(Clone, Debug)]
pub struct RaisedMsg {
    pub entry: WdsExecEntry,
    pub proof: MscRaisedProof<E>,
}

#[cfg(feature = "field_k3")]
impl RaisedMsg {
    /// Convert to wire v2 `WireRaisedWds` for `M1BwdChainPayload::wds_bwd`.
    pub fn to_wire(&self) -> WireRaisedWds {
        WireRaisedWds {
            mu_t: self.proof.mu_t,
            rounds: self.proof.rounds.clone(),
            a: self.proof.a,
        }
    }
}

/// The masks and place of 1 instance.
pub struct Inst {
    pub inst: u32,
    pub first_round: u64,
    pub k: usize,
    pub effs: MaskEffs,
}

/// The masks and execution-schedule placement of 1 raised backward W-DS instance.
pub struct RaisedInst {
    pub entry: WdsExecEntry,
    pub degs: Vec<usize>,
    pub effs: MaskEffs,
}

/// The mask form of a route instance: device-filled (`Dev`) with a cuda build.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub use crate::gpu_ntt::MaskEffs;

/// Without a device there are no masks (the route is built for its schedule only).
#[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
#[derive(Default)]
pub struct MaskEffs;

struct St {
    ks: Vec<usize>,
    first: Vec<u64>,
    exec: Option<Vec<WdsExecEntry>>,
    done: Vec<bool>,
    msc_base: u64,
    next: usize,
    lin: Vec<LinClaim<E>>,
    msgs: Vec<Msg>,
    raised_msgs: Vec<RaisedMsg>,
}

thread_local! {
    static ST: RefCell<Option<St>> = const { RefCell::new(None) };
    static LAST: RefCell<Vec<Msg>> = const { RefCell::new(Vec::new()) };
    static LAST_RAISED: RefCell<Vec<RaisedMsg>> = const { RefCell::new(Vec::new()) };
}

/// The messages of the last finished proof (for the proof writer).
pub fn last_messages() -> Vec<Msg> {
    LAST.with(|l| l.borrow().clone())
}

/// The raised backward weight-DS messages of the last finished chained proof.
pub fn last_raised_messages() -> Vec<RaisedMsg> {
    LAST_RAISED.with(|l| l.borrow().clone())
}

/// Start the route of 1 proof: the schedule of `layers` layers and the layout's MSC base.
/// The 1B shape (32 q heads, 8 groups), as before; `begin_dims` takes the shape.
pub fn begin(layers: u32, msc_base: u64) -> Result<(), String> {
    begin_ks(schedule_ks(layers), layers, msc_base)
}

/// Start the route of 1 proof of the public dims `dims`: the head shape of the port lists
/// (`masked_port::set_heads`, this thread), the forward schedule and with `bwd` the backward
/// schedule after it (sprint spec 2.5), and the layout's MSC base. Refused by name: dims that are
/// not a shape, a schedule over the MSC slot. Nano forward: 804 rounds, 106 instances; with
/// `bwd`: 1,584 rounds, 211 instances.
pub fn begin_dims(dims: &SchedDims, bwd: bool, msc_base: u64) -> Result<(), String> {
    let ks = schedule_ks_dims(dims, bwd)?;
    zkml_reduction::resident::reduce::masked_port::set_heads(dims.n_q_heads as usize, dims.n_kv_heads as usize)?;
    begin_ks(ks, dims.layers, msc_base)
}

/// [`begin_dims`] for an M1 step (`full,c2p,bwd`): the forward instances only (the backward
/// weight list is not in the proof yet), with the head frame after the rounds of both lists,
/// where the verifier's D-s frame puts it (Nano: round 1,584).
pub fn begin_dims_m1(dims: &SchedDims, msc_base: u64) -> Result<(), String> {
    let ks = schedule_ks_dims(dims, false)?;
    let round0: u64 = schedule_ks_dims(dims, true)?.iter().map(|&k| k as u64).sum();
    if round0 * BLOCK_CELLS > MSC_SLOT_CELLS {
        return Err(format!("the M1 MSC schedule of {} layers needs {round0} rounds: over the MSC slot", dims.layers));
    }
    zkml_reduction::resident::reduce::masked_port::set_heads(dims.n_q_heads as usize, dims.n_kv_heads as usize)?;
    begin_ks(ks, dims.layers, msc_base)?;
    HEAD_GEO.with(|g| {
        if let Some(h) = g.borrow_mut().as_mut() {
            h.round0 = round0;
        }
    });
    Ok(())
}

/// Start the Stage B.2 chained M1 weight-DS route (`schedule_ks_m1_exec_dims`):
/// `211` entries at Nano (`106` forward in space `0` + `105` backward raised degree-3
/// in `bwd_space(BwdSpaceKind::WdsBwd)` = `2051`, `1,584` total rounds in `[0, 25,344)`).
/// Leaves `begin_dims` and `begin_dims_m1` untouched for `M1-fwd` and Stage A.
pub fn begin_dims_m1_chain(dims: &SchedDims, o6_msc_base: u64) -> Result<(), String> {
    let exec = schedule_ks_m1_exec_dims(dims)?;
    let bwd_wds_sp = bwd_space(BwdSpaceKind::WdsBwd)?;
    let mut ks = Vec::with_capacity(exec.len());
    let mut first = Vec::with_capacity(exec.len());
    let mut at = 0u64;
    for e in &exec {
        if e.first_round != at {
            return Err(format!("M1 chain W-DS schedule gap at inst {}: {} != {at}", e.inst_id, e.first_round));
        }
        if e.is_bwd {
            if e.prf_space != bwd_wds_sp {
                return Err(format!("M1 chain backward inst {} has space {}, expected {bwd_wds_sp}", e.inst_id, e.prf_space));
            }
            if e.raised_round != Some(e.k.saturating_sub(1)) {
                return Err(format!("M1 chain backward inst {} raised_round {:?} != Some({})", e.inst_id, e.raised_round, e.k.saturating_sub(1)));
            }
        } else if e.prf_space != 0 || e.raised_round.is_some() {
            return Err(format!("M1 chain forward inst {} has invalid space/raise ({}, {:?})", e.inst_id, e.prf_space, e.raised_round));
        }
        ks.push(e.k);
        first.push(e.first_round);
        at += e.k as u64;
    }
    if at * BLOCK_CELLS > MSC_SLOT_CELLS {
        return Err(format!("the M1 chain MSC schedule of {} layers needs {at} rounds: over the MSC slot", dims.layers));
    }
    zkml_reduction::resident::reduce::masked_port::set_heads(dims.n_q_heads as usize, dims.n_kv_heads as usize)?;
    let geo = HeadGeo { base: o6_msc_base, cells: MSC_SLOT_CELLS, round0: at };
    HEAD_GEO.with(|g| *g.borrow_mut() = Some(geo));
    PORT.with(|m| m.borrow_mut().remove(&HEAD_PORT_LAYER));
    port_phi_clear(HEAD_PORT_LAYER);
    HEAD_FRAME.with(|f| *f.borrow_mut() = None);
    BWD_LIN.with(|l| l.borrow_mut().clear());
    let n_exec = exec.len();
    ST.with(|s| {
        *s.borrow_mut() = Some(St {
            ks,
            first,
            exec: Some(exec),
            done: vec![false; n_exec],
            msc_base: o6_msc_base,
            next: 0,
            lin: Vec::new(),
            msgs: Vec::new(),
            raised_msgs: Vec::new(),
        })
    });
    Ok(())
}

/// True iff the active MSC route was started in Stage B.2 chained mode (`begin_dims_m1_chain`).
pub fn chained() -> bool {
    ST.with(|s| s.borrow().as_ref().is_some_and(|st| st.exec.is_some()))
}

/// Next scheduled entry in chained mode (None if unchained or complete).
pub fn next_exec() -> Option<WdsExecEntry> {
    ST.with(|s| {
        s.borrow().as_ref().and_then(|st| {
            let exec = st.exec.as_ref()?;
            let idx = (st.next..exec.len()).find(|&i| !st.done[i])?;
            exec.get(idx).copied()
        })
    })
}

thread_local! {
    /// The closing claims of the M1 backward D-s units of this proof (for `O_end`).
    static BWD_LIN: RefCell<Vec<LinClaim<E>>> = const { RefCell::new(Vec::new()) };
}

/// Hand the backward D-s closing claims of this proof to `O_end`.
pub fn push_bwd_lin(v: Vec<LinClaim<E>>) {
    BWD_LIN.with(|l| l.borrow_mut().extend(v));
}

/// The backward D-s closing claims of this proof (empty without `bwd`); ends them.
pub fn take_bwd_lin() -> Vec<LinClaim<E>> {
    BWD_LIN.with(|l| std::mem::take(&mut *l.borrow_mut()))
}

fn begin_ks(ks: Vec<usize>, layers: u32, msc_base: u64) -> Result<(), String> {
    let mut first = Vec::with_capacity(ks.len());
    let mut at = 0u64;
    for &k in &ks {
        first.push(at);
        at += k as u64;
    }
    if at * BLOCK_CELLS > MSC_SLOT_CELLS {
        return Err(format!("the MSC schedule of {layers} layers needs {at} rounds: over the MSC slot"));
    }
    // Z2-B: the head frame of this proof, and no head unit of an earlier attempt
    let geo = HeadGeo { base: msc_base, cells: MSC_SLOT_CELLS, round0: at };
    HEAD_GEO.with(|g| *g.borrow_mut() = Some(geo));
    PORT.with(|m| m.borrow_mut().remove(&HEAD_PORT_LAYER));
    port_phi_clear(HEAD_PORT_LAYER);
    HEAD_FRAME.with(|f| *f.borrow_mut() = None);
    BWD_LIN.with(|l| l.borrow_mut().clear());
    let n_ks = ks.len();
    ST.with(|s| {
        *s.borrow_mut() = Some(St {
            ks,
            first,
            exec: None,
            done: vec![false; n_ks],
            msc_base,
            next: 0,
            lin: Vec::new(),
            msgs: Vec::new(),
            raised_msgs: Vec::new(),
        })
    });
    Ok(())
}

thread_local! {
    static HEAD_GEO: RefCell<Option<HeadGeo>> = const { RefCell::new(None) };
}

/// The O_end frame of the head units of this proof (set by [`begin`]).
pub fn head_geo() -> Result<HeadGeo, String> {
    HEAD_GEO.with(|g| *g.borrow()).ok_or_else(|| "head frame: the MSC route is not started".to_string())
}

pub fn on() -> bool {
    ST.with(|s| s.borrow().is_some())
}

/// DEV knob `ZKML_MSC_EFFS_HOST`: the trunk host form of the mask words, the reference
/// of the Dev-vs-Host proof byte check (a build without `stmt_dev` has no such path).
#[cfg(all(feature = "stmt_dev", any(feature = "cuda", feature = "cuda_kernels")))]
fn host_effs_knob() -> bool {
    std::env::var_os("ZKML_MSC_EFFS_HOST").is_some()
}

#[cfg(all(not(feature = "stmt_dev"), any(feature = "cuda", feature = "cuda_kernels")))]
fn host_effs_knob() -> bool {
    false
}

#[cfg(all(not(feature = "stmt_dev"), any(feature = "cuda", feature = "cuda_kernels")))]
fn host_effs_ref(_: &crate::c2p_gpu::GpuSeed, _: u32, _: u32, _: usize, _: &[usize], _: bool) -> Result<MaskEffs, String> {
    Err("host mask form: only in a stmt_dev build".into())
}

/// The trunk host form: words to the host, `eff_from_words` / `port_effs`, source zeroed.
#[cfg(all(feature = "stmt_dev", any(feature = "cuda", feature = "cuda_kernels")))]
fn host_effs_ref(seed: &crate::c2p_gpu::GpuSeed, space: u32, inst: u32, nw: usize, degs: &[usize], flat: bool) -> Result<MaskEffs, String> {
    use zkml_reduction::skel::msc_prove::eff_from_words;
    let mut words = if flat { seed.msc_masks(inst, nw / 9) } else { seed.msc_masks_in(space, inst, 0, nw) }
        .map_err(|e| format!("MSC masks: {e:?}"))?;
    let effs: Result<Vec<Vec<E>>, String> = if flat {
        Ok((0..nw / 9).map(|j| eff_from_words::<E>(&words[9 * j..9 * j + 9]).to_vec()).collect())
    } else {
        port_effs(&words, degs)
    };
    for w in words.iter_mut() {
        // SAFETY: `w` is a valid `&mut u64`; the raw mask words are secret.
        unsafe { std::ptr::write_volatile(w, 0) };
    }
    Ok(MaskEffs::Host(effs?))
}

/// Refusal of an instance whose round count is not the schedule's: "MSC schedule mismatch at
/// instance i" (the site of the mutants M2-a and M2-c of the sprint spec 3.2).
pub fn check_instance_k(ks: &[usize], i: usize, k: usize) -> Result<(), String> {
    match ks.get(i) {
        Some(&want) if want == k => Ok(()),
        other => Err(format!("MSC schedule mismatch at instance {i}: schedule {other:?}, sum-check has {k} rounds")),
    }
}

/// The next forward instance (`k` rounds): refused by name if the schedule differs.
/// In chained mode (`begin_dims_m1_chain`), takes the next unused forward entry in
/// `schedule_ks_m1_exec_dims` (space `0`, `prf_inst`, `first_round`).
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn next(k: usize) -> Result<Inst, String> {
    let (space, prf_inst, first_round) = ST.with(|s| -> Result<(u32, u32, u64), String> {
        let mut g = s.borrow_mut();
        let st = g.as_mut().ok_or("MSC route not started")?;
        if let Some(exec) = st.exec.as_ref() {
            let idx = (0..exec.len())
                .find(|&i| !st.done[i] && !exec[i].is_bwd)
                .ok_or("MSC chain route: no forward instances left")?;
            let e = exec[idx];
            if e.k != k {
                return Err(format!(
                    "MSC schedule mismatch at instance {}: schedule Some({}), sum-check has {k} rounds",
                    e.inst_id, e.k
                ));
            }
            st.done[idx] = true;
            while st.next < exec.len() && st.done[st.next] {
                st.next += 1;
            }
            return Ok((e.prf_space, e.prf_inst, e.first_round));
        }
        let i = st.next;
        check_instance_k(&st.ks, i, k)?;
        st.done[i] = true;
        st.next += 1;
        Ok((0, i as u32, st.first[i]))
    })?;
    let seed = crate::skel::attempt::seed()?;
    if host_effs_knob() {
        return Ok(Inst { inst: prf_inst, first_round, k, effs: host_effs_ref(&seed, space, prf_inst, 9 * k, &vec![2; k], space == 0)? });
    }
    // The words stay on the device (flat counter u = 9j + 3e + t = the effs layout).
    let buf = seed.msc_masks_dev(space, prf_inst, 0, 9 * k).map_err(|e| format!("MSC masks: {e:?}"))?;
    let effs = MaskEffs::Dev { buf, degs: vec![2; k] };
    Ok(Inst { inst: prf_inst, first_round, k, effs })
}

#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
fn draw_raised_entry(entry: WdsExecEntry) -> Result<RaisedInst, String> {
    let bwd_sp = bwd_space(BwdSpaceKind::WdsBwd)?;
    if !entry.is_bwd || entry.prf_space != bwd_sp {
        return Err(format!(
            "MSC chain raised draw: entry {} ({}) is not in WdsBwd space {bwd_sp}",
            entry.inst_id, entry.site
        ));
    }
    if entry.raised_round != Some(entry.k.saturating_sub(1)) {
        return Err(format!("{NAME_DROP_RAISE}: entry {} ({}) not raised at last round", entry.inst_id, entry.site));
    }
    let degs = entry.degs();
    let nw = MaskEffs::words_for(&degs);
    let seed = crate::skel::attempt::seed()?;
    let effs = if host_effs_knob() {
        host_effs_ref(&seed, entry.prf_space, entry.prf_inst, nw, &degs, false)?
    } else {
        let buf = seed
            .msc_masks_dev(entry.prf_space, entry.prf_inst, 0, nw)
            .map_err(|e| format!("MSC raised masks: {e:?}"))?;
        MaskEffs::Dev { buf, degs: degs.clone() }
    };
    Ok(RaisedInst { entry, degs, effs })
}

/// Draw the next unused raised backward W-DS instance (`degs = [2; k-1] ++ [3]`) in
/// `schedule_ks_m1_exec_dims` order from `bwd_space(BwdSpaceKind::WdsBwd)` (`2051`).
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn next_raised(k: usize) -> Result<RaisedInst, String> {
    let entry = ST.with(|s| -> Result<WdsExecEntry, String> {
        let mut g = s.borrow_mut();
        let st = g.as_mut().ok_or("MSC route not started")?;
        let exec = st.exec.as_ref().ok_or("MSC raised draw requires begin_dims_m1_chain")?;
        let idx = (0..exec.len())
            .find(|&i| !st.done[i] && exec[i].is_bwd)
            .ok_or("MSC chain route: no backward raised instances left")?;
        let e = exec[idx];
        if e.k != k {
            return Err(format!(
                "MSC raised schedule mismatch at instance {} ({}): schedule {}, got {k} rounds",
                e.inst_id, e.site, e.k
            ));
        }
        st.done[idx] = true;
        while st.next < exec.len() && st.done[st.next] {
            st.next += 1;
        }
        Ok(e)
    })?;
    draw_raised_entry(entry)
}

/// Draw the specific raised backward W-DS instance `(site, layer, head)` from the chained
/// execution schedule (enforcing take-once and exact round count `k`).
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn next_raised_for(
    site: &str,
    layer: Option<u32>,
    head: u32,
    k: usize,
) -> Result<RaisedInst, String> {
    let entry = ST.with(|s| -> Result<WdsExecEntry, String> {
        let mut g = s.borrow_mut();
        let st = g.as_mut().ok_or("MSC route not started")?;
        let exec = st.exec.as_ref().ok_or("MSC raised draw requires begin_dims_m1_chain")?;
        let idx = exec
            .iter()
            .position(|e| e.is_bwd && e.site == site && e.layer == layer && e.head == head)
            .ok_or_else(|| format!("MSC chain route: no backward W-DS entry ({site}, {layer:?}, {head})"))?;
        if st.done[idx] {
            return Err(format!("MSC chain route: backward W-DS entry ({site}, {layer:?}, {head}) already drawn"));
        }
        let e = exec[idx];
        if e.k != k {
            return Err(format!(
                "MSC raised schedule mismatch at ({site}, {layer:?}, {head}): schedule {}, got {k} rounds",
                e.k
            ));
        }
        st.done[idx] = true;
        while st.next < exec.len() && st.done[st.next] {
            st.next += 1;
        }
        Ok(e)
    })?;
    draw_raised_entry(entry)
}

/// Build the `O_end` closing `LinClaim` and validated `MscRaisedProof` for 1 raised backward
/// W-DS instance (`degs = [2; k-1] ++ [3]`), matching `msc::verify_instance_raised`.
#[allow(clippy::too_many_arguments)]
pub fn build_raised_closing(
    entry: &WdsExecEntry,
    msc_base: u64,
    eps: E,
    mu_t: E,
    rounds: &[Vec<E>],
    point: &[E],
    a: E,
    v: E,
    w_offset: u64,
    w_log: u32,
    w_point: Vec<E>,
    input_terms: &[LinTerm<E>],
) -> Result<(LinClaim<E>, MscRaisedProof<E>), String> {
    let k = entry.k;
    if k == 0 || rounds.len() != k || point.len() != k {
        return Err(format!("{NAME_RAISED_SHAPE}: expected {k} rounds, got {} rounds / {} point", rounds.len(), point.len()));
    }
    for (j, r) in rounds.iter().enumerate() {
        let want = if j + 1 == k { 3 } else { 2 };
        if r.len() != want {
            if j + 1 == k && r.len() == 2 {
                return Err(format!("{NAME_DROP_RAISE}: {} round {j} has 2 coefficients, expected 3", entry.site));
            }
            return Err(format!("{NAME_RAISED_SHAPE}: {} round {j} has {} coefficients, expected {want}", entry.site, r.len()));
        }
    }
    let degs = entry.degs();
    let offs: Vec<u64> = (0..k as u64).map(|j| msc_base + BLOCK_CELLS * (entry.first_round + j)).collect();
    let mut claim = MaskedSc::<E>::closing_d(
        eps,
        point,
        a,
        v,
        &degs,
        &offs,
        w_offset,
        w_log,
        &|_: &[E]| w_point.clone(),
    )?;
    if !input_terms.is_empty() {
        let inv = E::from(1u64 << k).inverse().ok_or("MSC raised closing: 2^-k not invertible")?;
        let scale = eps * inv;
        for t in input_terms {
            claim.terms.push(LinTerm { coef: scale * t.coef, ..t.clone() });
        }
        claim = claim.canonical();
    }
    let proof = MscRaisedProof { mu_t, rounds: rounds.to_vec(), a };
    Ok((claim, proof))
}

/// Record 1 finished raised backward W-DS instance (`degs = [2; k-1] ++ [3]`): pushes its
/// `O_end` closing `LinClaim` and `RaisedMsg` into the active chained route.
#[allow(clippy::too_many_arguments)]
pub fn finish_raised(
    it: &RaisedInst,
    eps: E,
    mu_t: E,
    rounds: &[Vec<E>],
    point: &[E],
    a: E,
    v: E,
    w_offset: u64,
    w_log: u32,
    w_point: Vec<E>,
    input_terms: &[LinTerm<E>],
) -> Result<MscRaisedProof<E>, String> {
    ST.with(|s| -> Result<MscRaisedProof<E>, String> {
        let mut g = s.borrow_mut();
        let st = g.as_mut().ok_or("MSC route not started")?;
        if st.exec.is_none() {
            return Err("MSC finish_raised requires begin_dims_m1_chain".into());
        }
        let (claim, proof) = build_raised_closing(
            &it.entry,
            st.msc_base,
            eps,
            mu_t,
            rounds,
            point,
            a,
            v,
            w_offset,
            w_log,
            w_point,
            input_terms,
        )?;
        st.lin.push(claim);
        st.raised_msgs.push(RaisedMsg { entry: it.entry, proof: proof.clone() });
        Ok(proof)
    })
}

/// Record 1 finished instance: its closing claim on the weight slot and its messages.
/// `w_point` is the weight point built from the sum-check point.
pub fn finish(
    it: &Inst,
    eps: E,
    mu_t: E,
    rounds: &[[E; 3]],
    point: &[E],
    c: E,
    v: E,
    w_offset: u64,
    w_log: u32,
    w_point: Vec<E>,
) -> Result<(), String> {
    ST.with(|s| -> Result<(), String> {
        let mut g = s.borrow_mut();
        let st = g.as_mut().ok_or("MSC route not started")?;
        let claim = MaskedSc::<E>::closing(eps, point, c, v, st.msc_base, it.first_round, w_offset, w_log, &|_: &[E]| w_point.clone())
            .ok_or("MSC closing terms")?;
        st.lin.push(claim);
        st.msgs.push(Msg { inst: it.inst, mu_t, rounds: rounds.iter().map(|h| [h[0], h[2]]).collect(), c });
        Ok(())
    })
}

/// The proof's closing claims and messages; ends the route. Refuses if the schedule is not complete.
pub fn take() -> Result<(Vec<LinClaim<E>>, Vec<Msg>), String> {
    ST.with(|s| {
        let st = s.borrow_mut().take().ok_or("MSC route not started")?;
        if st.next != st.ks.len() {
            return Err(format!("MSC route ended after {} of {} instances", st.next, st.ks.len()));
        }
        LAST.with(|l| *l.borrow_mut() = st.msgs.clone());
        LAST_RAISED.with(|l| *l.borrow_mut() = st.raised_msgs.clone());
        Ok((st.lin, st.msgs))
    })
}

/// End a chained route (`begin_dims_m1_chain`): verifies all `211` entries ran once each,
/// returns `(lin_claims, fwd_msgs, bwd_raised_msgs_in_exec_order)` and updates `LAST`/`LAST_RAISED`.
pub fn take_chain() -> Result<(Vec<LinClaim<E>>, Vec<Msg>, Vec<RaisedMsg>), String> {
    ST.with(|s| {
        let mut st = s.borrow_mut().take().ok_or("MSC route not started")?;
        let exec = st.exec.as_ref().ok_or("MSC take_chain requires begin_dims_m1_chain")?;
        let ran = st.done.iter().filter(|&&d| d).count();
        if ran != exec.len() {
            return Err(format!("MSC chain route ended after {ran} of {} instances", exec.len()));
        }
        st.raised_msgs.sort_by_key(|m| m.entry.prf_inst);
        LAST.with(|l| *l.borrow_mut() = st.msgs.clone());
        LAST_RAISED.with(|l| *l.borrow_mut() = st.raised_msgs.clone());
        Ok((st.lin, st.msgs, st.raised_msgs))
    })
}

/// Host copy of Secret-class words (L-056, R-284), as a slice only: no method can grow it, so no
/// reallocation frees an unscrubbed buffer. It is zeroed with volatile stores when it drops, so
/// every early `?` return and every panic unwind scrubs it. A test build logs, per drop, whether
/// the buffer read back as 0 (`SKIP_HOST_SCRUB` is the mutant that skips the zero).
pub struct HostSecret(Vec<u64>);

impl HostSecret {
    pub fn new(v: Vec<u64>) -> Self {
        HostSecret(v)
    }

    /// Test: the capacity of the buffer (a buffer allocated at its final size has `len == capacity`).
    #[cfg(test)]
    fn capacity(&self) -> usize {
        self.0.capacity()
    }
}

impl std::ops::Deref for HostSecret {
    type Target = [u64];
    fn deref(&self) -> &[u64] {
        &self.0
    }
}

impl std::ops::DerefMut for HostSecret {
    fn deref_mut(&mut self) -> &mut [u64] {
        &mut self.0
    }
}

impl Drop for HostSecret {
    fn drop(&mut self) {
        #[cfg(test)]
        if SKIP_HOST_SCRUB.with(|c| c.get()) {
            HOST_SCRUB_LOG.with(|l| l.borrow_mut().push(self.0.iter().all(|&w| w == 0)));
            return;
        }
        for w in self.0.iter_mut() {
            // SAFETY: `w` is a valid `&mut u64`; the words are secret.
            unsafe { std::ptr::write_volatile(w, 0) };
        }
        #[cfg(test)]
        HOST_SCRUB_LOG.with(|l| l.borrow_mut().push(self.0.iter().all(|&w| w == 0)));
    }
}

#[cfg(test)]
thread_local! {
    /// Test: per dropped `HostSecret`, whether it read back as 0 after the drop scrub.
    static HOST_SCRUB_LOG: RefCell<Vec<bool>> = const { RefCell::new(Vec::new()) };
    /// Test mutant: the drop does not zero (control of the scrub tests).
    static SKIP_HOST_SCRUB: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The cells of the MSC slot of oracle 6 (spec 11.6 (e)): 1 block of 16 cells per round, in
/// schedule order, cell `pos(e) + 4 t` of round `j` of instance `i` = mask word `[9 j + 3 e + t]`
/// (the 7 other cells of a block are 0). Derived from the attempt's seed; the raw words are
/// zeroed. The slot data is secret: the buffer scrubs itself when it drops.
/// `slot_cells`: the final length when the proof adds head cells after the weight rounds (the
/// buffer is allocated once at that length, so nothing is ever reallocated); `None`: the rounds
/// only (every byte but 0xF5). Refused by name: a length below the weight rounds.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn mask_slot_cells(layers: u32, slot_cells: Option<usize>) -> Result<HostSecret, String> {
    let seed = crate::skel::attempt::seed()?;
    mask_slot_cells_with(layers, slot_cells, |i, k| seed.msc_masks(i, k).map_err(|e| format!("MSC masks: {e:?}")))
}

/// The device-free core of [`mask_slot_cells`]: `masks(i, k)` gives the `9 k` mask words of
/// instance `i` (Secret-class; each buffer is held in a [`HostSecret`]).
pub fn mask_slot_cells_with(
    layers: u32,
    slot_cells: Option<usize>,
    masks: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
) -> Result<HostSecret, String> {
    mask_slot_cells_ks(&schedule_ks(layers), slot_cells, masks)
}

/// [`mask_slot_cells`] of the public dims `dims` (forward, and with `bwd` the backward list).
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn mask_slot_cells_dims(dims: &SchedDims, bwd: bool, slot_cells: Option<usize>) -> Result<HostSecret, String> {
    let seed = crate::skel::attempt::seed()?;
    mask_slot_cells_ks(&schedule_ks_dims(dims, bwd)?, slot_cells, |i, k| seed.msc_masks(i, k).map_err(|e| format!("MSC masks: {e:?}")))
}

/// The device-free core of [`mask_slot_cells_dims`] and [`mask_slot_cells_with`]: the schedule
/// `ks` is given.
pub fn mask_slot_cells_ks(
    ks: &[usize],
    slot_cells: Option<usize>,
    mut masks: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
) -> Result<HostSecret, String> {
    const POS: [usize; 3] = [0, 1, 3];
    let rounds: usize = ks.iter().sum();
    let need = rounds * BLOCK_CELLS as usize;
    let len = match slot_cells {
        Some(n) if n < need => return Err(format!("MSC slot of {n} cells is below the {need} cells of the weight rounds")),
        Some(n) => n,
        None => need,
    };
    let mut cells = HostSecret::new(vec![0u64; len]);
    let mut at = 0usize;
    for (i, &k) in ks.iter().enumerate() {
        let words = HostSecret::new(masks(i as u32, k)?);
        if words.len() != 9 * k {
            return Err(format!("MSC masks: {} words, instance {i} wants {}", words.len(), 9 * k));
        }
        for j in 0..k {
            let blk = (at + j) * BLOCK_CELLS as usize;
            for e in 0..3 {
                for t in 0..3 {
                    cells[blk + POS[e] + 4 * t] = words[9 * j + 3 * e + t];
                }
            }
        }
        at += k;
    }
    Ok(cells)
}

/// Populate all `1,584` chained W-DS round blocks (`[0, 25,344)` at Nano) of `schedule_ks_m1_exec_dims`
/// (`211` entries: `106` forward in space `0` deg 2 + `105` backward in `bwd_space(WdsBwd)` = `2051`
/// raised deg 3 at round `k - 1`) using exact `cell_in_block` and `mask_counter` packing.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn mask_slot_cells_m1_chain(dims: &SchedDims, slot_cells: Option<usize>) -> Result<HostSecret, String> {
    let exec = schedule_ks_m1_exec_dims(dims)?;
    let seed = crate::skel::attempt::seed()?;
    mask_slot_cells_exec(&exec, slot_cells, |space, inst, nw| {
        seed.msc_masks_in(space, inst, 0, nw).map_err(|e| format!("MSC chain masks: {e:?}"))
    })
}

/// Device-free core of [`mask_slot_cells_m1_chain`]: packs every entry of `exec` into 16-cell
/// round blocks at `entry.first_round + j` using `cell_in_block(d, e, t)` and `mask_counter(&degs, j, e, t)`.
/// Forward entries draw `9 * k` words from space `0`; backward raised entries draw `9 * k + 3`
/// words from `bwd_space(BwdSpaceKind::WdsBwd)` (`2051`) with round `k - 1` packed at degree `3`.
pub fn mask_slot_cells_exec(
    exec: &[WdsExecEntry],
    slot_cells: Option<usize>,
    mut masks: impl FnMut(u32, u32, usize) -> Result<Vec<u64>, String>,
) -> Result<HostSecret, String> {
    let bwd_sp = bwd_space(BwdSpaceKind::WdsBwd)?;
    let rounds: usize = exec.iter().map(|e| e.k).sum();
    let need = rounds * BLOCK_CELLS as usize;
    let len = match slot_cells {
        Some(n) if n < need => {
            return Err(format!("MSC chain slot of {n} cells is below the {need} cells of the weight rounds"));
        }
        Some(n) => n,
        None => need,
    };
    let mut cells = HostSecret::new(vec![0u64; len]);
    let mut expected_round = 0u64;
    for e in exec {
        if e.first_round != expected_round {
            return Err(format!("MSC chain exec gap at inst {}: {} != {expected_round}", e.inst_id, e.first_round));
        }
        let want_sp = if e.is_bwd { bwd_sp } else { 0 };
        if e.prf_space != want_sp {
            return Err(format!("MSC chain inst {} ({}) space {} != {want_sp}", e.inst_id, e.site, e.prf_space));
        }
        let degs = e.degs();
        let nw: usize = degs.iter().map(|&d| 3 * (d + 1)).sum();
        let words = HostSecret::new(masks(e.prf_space, e.prf_inst, nw)?);
        if words.len() != nw {
            return Err(format!(
                "MSC chain masks: {} words for inst {} ({}), want {nw}",
                words.len(),
                e.inst_id,
                e.site
            ));
        }
        for (j, &d) in degs.iter().enumerate() {
            let bc = block_cells(d)?;
            if bc != BLOCK_CELLS as usize {
                return Err(format!("MSC chain inst {} round {j} degree {d} needs {bc} cells != {BLOCK_CELLS}", e.inst_id));
            }
            let blk = (e.first_round as usize + j) * BLOCK_CELLS as usize;
            for coeff_idx in 0..=d {
                for t in 0..3 {
                    let pos = cell_in_block(d, coeff_idx, t)?;
                    let w_idx = mask_counter(&degs, j, coeff_idx, t)? as usize;
                    cells[blk + pos] = words[w_idx];
                }
            }
        }
        expected_round += e.k as u64;
    }
    Ok(cells)
}

/// The mask slot of layer `layer` in oracle 1 (d0 D17), for the layer's main commitment: refused
/// by name if the data reaches it. Prints the data end, the slot start, the margin and the
/// ColSlot count (`[MGLUE]` line, shape only). The mask words come from the attempt's seed on
/// the device and are zeroed after use. Returns `(slot start, cells)`; the caller writes the
/// cells into the main cells and zeroes them after the commitment (secret).
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn layer_slot(
    layer: u32,
    log_n: u32,
    log_m: u32,
    data_end: u64,
    col_slots: usize,
    units: &[zkml_reduction::skel::mask_slot::Unit],
    groups: &[[u64; 4]],
    ftsc: &[[u64; 4]],
    ft: &[u64],
) -> Result<(u64, Vec<u64>), String> {
    use zkml_reduction::skel::mask_slot::layer_slot_cells;
    let seed = crate::skel::attempt::seed()?;
    let r = layer_slot_cells(layer, log_n, log_m, data_end, units, groups, ftsc, ft, &mut |space, inst, n| {
        seed.msc_masks_in(space, inst, 0, n as usize).map_err(|e| format!("MSC masks: {e:?}"))
    });
    let top = 1u64 << log_n;
    eprintln!(
        "[MGLUE] layer {layer} data end {data_end} slot start {} margin {} colslots {col_slots} units {} (2^{log_n}, m = 2^{log_m})",
        top - (1 << 20),
        (top - (1 << 20)) as i64 - data_end as i64,
        units.len()
    );
    r
}

/// A device-scatter unit of the layer mask slot (d0 D17): shapes only, no mask word.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SlotUnit {
    /// Round-mask blocks of 1 instance: `space`, `deg[j]`, `base[j]` (cells inside the slot).
    Rounds { space: u32, deg: Vec<u32>, base: Vec<u32> },
    /// FT blinds c, d of stack `f` (2^k entries) at `frame` (R-C).
    Ftbl { space: u32, k: u32, frame: u32 },
}

/// Stash key: (layer, kind, instance). Never a heap pointer; cleared at layer end.
pub type SlotKey = (u32, u32, u32);
pub const KIND_ROUNDS: u32 = 0;
pub const KIND_FTBL: u32 = 1;
/// Cells of the mask slot window (d0 D17: [2^log_n - 2^20, 2^log_n - 2^19)).
pub const SLOT_WINDOW: u64 = 1 << 19;

thread_local! {
    static UNITS: RefCell<std::collections::BTreeMap<SlotKey, SlotUnit>> =
        const { RefCell::new(std::collections::BTreeMap::new()) };
    /// Home scalar groups of each scheduled layer (R-S), set with the schedule.
    static HOME_Q: RefCell<std::collections::BTreeMap<u32, u32>> =
        const { RefCell::new(std::collections::BTreeMap::new()) };
}

pub const NAME_SCALAR_COUNT: &str = "home scalar groups: registered units differ from the schedule";

/// Home scalar groups of the schedule of `layer` (sum of atoms over its port list); None when
/// no schedule is registered.
pub fn layer_home_scalars(layer: u32) -> Option<u32> {
    HOME_Q.with(|m| m.borrow().get(&layer).copied())
}

/// Home scalar groups of the round units registered for `layer`, by site atoms (not the schedule).
fn registered_home_scalars(layer: u32) -> u32 {
    let list = port_layer_list();
    UNITS.with(|m| {
        m.borrow().keys().filter(|k| k.0 == layer && k.1 == KIND_ROUNDS).filter_map(|k| list.get(k.2 as usize)).map(|x| x.1).sum()
    })
}

/// Register 1 unit of a layer's slot. A key twice is refused by name.
pub fn register_unit(key: SlotKey, u: SlotUnit) -> Result<(), String> {
    UNITS.with(|m| match m.borrow_mut().insert(key, u) {
        None => Ok(()),
        Some(_) => Err(format!("slot unit {key:?} registered twice")),
    })
}

/// Units registered for `layer`.
pub fn layer_units(layer: u32) -> usize {
    UNITS.with(|m| m.borrow().keys().filter(|k| k.0 == layer).count())
}

/// Drop the units of `layer` (stash only, no device call).
pub fn drop_layer(layer: u32) {
    UNITS.with(|m| m.borrow_mut().retain(|k, _| k.0 != layer));
    HOME_Q.with(|m| m.borrow_mut().remove(&layer));
}

/// Drop every unit (proof start and abort scrub).
pub fn drop_all() {
    UNITS.with(|m| m.borrow_mut().clear());
    HOME_Q.with(|m| m.borrow_mut().clear());
    SCHED.with(|m| m.borrow_mut().clear());
    SCHED_REQUIRED.with(|c| c.set(false));
}

/// End of the first main commit: the units stay when a redo or restore follows.
pub fn end_first_commit(layer: u32, redo_follows: bool) {
    if !redo_follows {
        drop_layer(layer);
    }
}

/// The round-mask unit of 1 port instance for the device scatter: `space` of the layer, the mask
/// degree of every round (`degs`, from `degree_table`), `base[j]` = the R-B frame of round
/// `first_round + j` inside the slot (d0 D17, `round_frame_cell`). Shapes only, no mask word.
/// Refused by name: a degree off the table or a frame past R-B.
pub fn port_slot_unit(layer: u32, first_round: u64, degs: &[usize]) -> Result<SlotUnit, String> {
    use zkml_reduction::skel::mask_slot::{layer_space, R_B_CELLS, R_B_START, ROUND_FRAME};
    let mut base = Vec::with_capacity(degs.len());
    for (j, &d) in degs.iter().enumerate() {
        zkml_reduction::skel::msc_prove::block_cells(d).map_err(|e| format!("slot unit: round {j}: {e}"))?;
        let at = R_B_START + ROUND_FRAME * (first_round + j as u64);
        if at + ROUND_FRAME > R_B_START + R_B_CELLS {
            return Err(format!("slot unit: round {} is past region R-B", first_round + j as u64));
        }
        base.push(at as u32);
    }
    Ok(SlotUnit::Rounds { space: layer_space(layer), deg: degs.iter().map(|&d| d as u32).collect(), base })
}

/// The round-mask unit of 1 backward port instance on Layer `layer` Oracle 1:
/// uses `bwd_space(BwdSpaceKind::LayerBlocks(layer))` (`1024 + layer`) and
/// `bwd_rb_frame(rel_first_round + j)` (`BWD_RB_BASE + 32 * (rel_first_round + j)`),
/// strictly disjoint from forward `R_B` and forward spaces `1..=8`.
pub fn bwd_layer_slot_unit(layer: u32, rel_first_round: u64, degs: &[usize]) -> Result<SlotUnit, String> {
    let sp = bwd_space(BwdSpaceKind::LayerBlocks(layer))?;
    let mut base = Vec::with_capacity(degs.len());
    for (j, &d) in degs.iter().enumerate() {
        block_cells(d).map_err(|e| format!("bwd layer slot unit: round {j}: {e}"))?;
        let at = bwd_rb_frame(rel_first_round + j as u64)?;
        base.push(at as u32);
    }
    Ok(SlotUnit::Rounds { space: sp, deg: degs.iter().map(|&d| d as u32).collect(), base })
}

/// Register the round masks of the port instance `it` (degrees `degs`, 1 per round) under
/// (layer, KIND_ROUNDS, instance), so [`scatter_layer`] writes its cells.
/// With a schedule (P-CLAIM-228) this checks the unit registered before the main commit
/// and inserts nothing; a degree, round or instance mismatch is refused by name.
pub fn register_port_unit(it: &PortInst, degs: &[usize]) -> Result<(), String> {
    if degs.len() != it.k {
        return Err(format!("slot unit: {} degrees for {} rounds", degs.len(), it.k));
    }
    let u = port_slot_unit(it.layer, it.place.first_round, degs)?;
    let key = (it.layer, KIND_ROUNDS, it.place.inst);
    match sched_unit(it.layer, it.place.inst) {
        Some(sh) => {
            if sh.first_round != it.place.first_round || sh.degs != degs {
                return Err(format!(
                    "{NAME_SHAPE_MISMATCH}: layer {} unit {} ({}) arm rounds {} degs {:?}, schedule rounds {} degs {:?}",
                    it.layer, it.place.inst, sh.site, it.place.first_round, degs, sh.first_round, sh.degs
                ));
            }
            // The unit may be gone after a first commit with no redo; if held it must be equal.
            match UNITS.with(|m| m.borrow().get(&key).cloned()) {
                Some(held) if held != u => Err(format!("{NAME_SHAPE_MISMATCH}: layer {} unit {} slot unit differs", it.layer, it.place.inst)),
                _ => Ok(()),
            }
        }
        None if SCHED.with(|m| m.borrow().contains_key(&it.layer)) => {
            Err(format!("{NAME_SHAPE_MISMATCH}: layer {} unit {} is past the schedule", it.layer, it.place.inst))
        }
        None if SCHED_REQUIRED.with(|c| c.get()) => {
            Err(format!("{NAME_NO_SCHEDULE}: layer {} unit {}", it.layer, it.place.inst))
        }
        None => register_unit(key, u),
    }
}

// ---- P0 shape schedule (P-CLAIM-227/-228): the units exist before the first main commit ----

pub const NAME_SHAPE_MISMATCH: &str = "port shape schedule: arm differs from the registered unit";
pub const NAME_ABSENT_UNIT: &str = "port shape schedule: absent optional unit";
pub const NAME_NO_SCHEDULE: &str = "port shape schedule: no schedule registered before the main commit";

/// Public layer dims of the schedule: (n_s_vars, n_model_vars, n_dim_vars, n_ff_vars).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayerDims {
    pub ns: usize,
    pub nm: usize,
    pub nd: usize,
    pub nf: usize,
}

/// 1 port unit of the public shape schedule: site, instance, first round, round degrees.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnitShape {
    pub site: &'static str,
    pub inst: u32,
    pub first_round: u64,
    pub degs: Vec<usize>,
}

fn raised(k: usize, d: usize, up: &[usize]) -> Vec<usize> {
    (0..k).map(|j| if up.contains(&j) { d + 1 } else { d }).collect()
}

/// Round degrees of 1 unit of `site` from the public dims (the degree rule of its arm).
pub fn site_degs(site: &str, d: LayerDims) -> Result<Vec<usize>, String> {
    let two = |k: usize| -> Result<Vec<usize>, String> {
        if k < 2 {
            return Err(format!("port shape schedule: {site} needs k >= 2, k = {k}"));
        }
        Ok(raised(k, 2, &[k - 2, k - 1]))
    };
    let one = |k: usize| -> Result<Vec<usize>, String> {
        if k < 1 {
            return Err(format!("port shape schedule: {site} has 0 rounds"));
        }
        Ok(raised(k, 2, &[k - 1]))
    };
    match site {
        "swiglu" => {
            let k = d.ns + d.nf;
            if k < 2 {
                return Err(format!("port shape schedule: swiglu needs k >= 2, k = {k}"));
            }
            Ok(raised(k, 3, &[k - 2, k - 1]))
        }
        "normed_batch" | "normed_wide_join" | "x2_batch" | "n1_batch" | "x_batch" => one(d.ns + d.nm),
        "mlp_norm" | "n1_norm" => one(d.ns),
        "av_mm" => two(d.ns),
        "scores_mm" => two(d.nd),
        "q_join" | "k_batch" | "v_batch" | "q_rope" | "k_rope" => one(d.ns + d.nd),
        _ => Err(format!("port shape schedule: unknown site {site}")),
    }
}

/// The 256 units of 1 layer, every optional unit present, in port_layer_list order.
pub fn layer_shapes(d: LayerDims) -> Result<Vec<UnitShape>, String> {
    let mut r = 0u64;
    port_layer_list()
        .into_iter()
        .enumerate()
        .map(|(i, (site, _, _))| {
            let degs = site_degs(site, d)?;
            let u = UnitShape { site, inst: i as u32, first_round: r, degs };
            r += u.degs.len() as u64;
            Ok(u)
        })
        .collect()
}

thread_local! {
    static SCHED: RefCell<std::collections::BTreeMap<u32, Vec<UnitShape>>> =
        const { RefCell::new(std::collections::BTreeMap::new()) };
    static SCHED_REQUIRED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

fn sched_unit(layer: u32, inst: u32) -> Option<UnitShape> {
    SCHED.with(|m| m.borrow().get(&layer).and_then(|v| v.get(inst as usize).cloned()))
}

/// Register every port unit of `layer` from the public schedule, before its first main
/// commit; from then on an arm in a layer with no schedule is refused by name.
pub fn register_layer_schedule(layer: u32, d: LayerDims) -> Result<usize, String> {
    if SCHED.with(|m| m.borrow().contains_key(&layer)) || layer_units(layer) != 0 {
        return Err(format!("port shape schedule: layer {layer} has units already"));
    }
    let shapes = layer_shapes(d)?;
    for sh in &shapes {
        register_unit((layer, KIND_ROUNDS, sh.inst), port_slot_unit(layer, sh.first_round, &sh.degs)?)?;
    }
    let n = shapes.len();
    let q: u32 = port_layer_list().iter().map(|x| x.1).sum();
    HOME_Q.with(|m| m.borrow_mut().insert(layer, q));
    SCHED.with(|m| m.borrow_mut().insert(layer, shapes));
    SCHED_REQUIRED.with(|c| c.set(true));
    Ok(n)
}

/// Mask cells that [`scatter_layer`] writes for `layer` in region R-B: `3 (d' + 1)` per round
/// of every registered round unit (D17). 0 when none is registered.
pub fn layer_round_cells(layer: u32) -> u64 {
    UNITS.with(|m| {
        m.borrow()
            .iter()
            .filter(|(k, _)| k.0 == layer)
            .map(|(_, u)| match u {
                SlotUnit::Rounds { deg, .. } => deg.iter().map(|&d| 3 * (d as u64 + 1)).sum(),
                SlotUnit::Ftbl { .. } => 0,
            })
            .sum()
    })
}

/// The oracle of the layer main commitment in a layer linear claim (D20: layer claims use 1 to 3).
pub const ORACLE_LAYER_MAIN: u32 = 1;

/// The layer's linear claims from its port closings (S11, d0 D14 closing line): 1 claim per
/// closing, `sigma = v - eps phi` at weight 1 on the mask-sum terms of its rounds, the block terms
/// of round `j` at the frame cell `round_frame_cell(log_n, first_round, j)` of oracle 1. `phi`
/// is the arm's value of `phi(point, finals)` (the caller's masked finals). Refused by name
/// (RED-MC1): no closings, a point of other length than `k`, or a block term that fails.
pub fn layer_lin_claims(
    closings: &[PortClosing],
    log_n: u32,
    phi: &dyn Fn(&PortClosing) -> E,
    column: &dyn Fn(&PortClosing, usize) -> Result<Vec<LinTerm<E>>, String>,
) -> Result<Vec<LinClaim<E>>, String> {
    layer_lin_claims_formb(closings, &PortEdges::default(), log_n, phi, column)
}

/// [`layer_lin_claims`] with the form (b) edges (P-PROOF-481 (3)): the sigma claim of a
/// receiving unit P gains 1 term per incoming edge on the source final's scalar group, weight
/// `eps_P alpha^i / 2^k_P` (A4, A5: value unchanged); a bound final has no scalar claim and no
/// column term (its binding is P's sigma claim).
pub fn layer_lin_claims_formb(
    closings: &[PortClosing],
    edges: &PortEdges,
    log_n: u32,
    phi: &dyn Fn(&PortClosing) -> E,
    column: &dyn Fn(&PortClosing, usize) -> Result<Vec<LinTerm<E>>, String>,
) -> Result<Vec<LinClaim<E>>, String> {
    use ark_ff::Field;
    use zkml_reduction::skel::mask_slot::round_frame_cell;
    if closings.is_empty() {
        return Err("RED-MC1: a masked layer has no linear claims (lin would be None)".into());
    }
    let mut out = Vec::with_capacity(closings.len());
    for c in closings {
        if c.point.len() != c.k {
            return Err(format!("RED-MC1: closing of unit {} has {} challenges for {} rounds", c.place.inst, c.point.len(), c.k));
        }
        if c.finals.is_empty() {
            return Err(format!("RED-MC1: closing of unit {} has no final", c.place.inst));
        }
        if c.degs.len() != c.k {
            return Err(format!("RED-MC1: closing of unit {} has {} degrees for {} rounds", c.place.inst, c.degs.len(), c.k));
        }
        let mut block = Vec::new();
        for (j, gj) in c.point.iter().enumerate() {
            let at = round_frame_cell(log_n, c.place.first_round, j as u64);
            block.extend(zkml_reduction::resident::reduce::masked_port::round_block(*gj, c.degs[j], at)?);
        }
        let inv2k = E::from(1u64 << c.k).inverse().ok_or("RED-MC1: 2^k not invertible")?;
        for &(si, a, w) in edges.incoming(c.place.inst) {
            let src = closings.iter().find(|x| x.place.inst == si).ok_or_else(|| format!("{NAME_EDGE_SITE}: source unit {si} has no closing"))?;
            let t = port_scalar_terms(src, a + 1, log_n, c.eps * w * inv2k, 1)?.pop().ok_or("RED-MC1: edge term")?;
            block.push(t);
        }
        // d0 v8 D14 (d), E-27 S11: 1 sigma claim at weight 1 (block terms only, phi over all
        // finals) plus 1 Z-L7 scalar claim per masked final at its g/offset cell. ASSUMED:
        // f_C = 1 (committed atom; the E-2 factor of a virtual atom is OWED), value = the sent
        // final (the atom's column term is the layer-lin owner's); S_O offset q (P-CLAIM-84).
        // C1a fold (M-X91): a clear final adds w kappa m on its own cell to this claim,
        // value w (fa - vf); it has no Z-L7 residual claim (E-5: exactly 1 claim holds m).
        let mut value = c.v - c.eps * phi(c);
        for a in 0..c.finals.len() {
            let Some((vf, w)) = edges.clear_of(c.place.inst, a) else { continue };
            if edges.is_bound(c.place.inst, a) {
                return Err(format!("{NAME_VF_COUNT}: unit {} final {a} clear and bound", c.place.inst));
            }
            let t = port_scalar_terms(c, a + 1, log_n, w, 1)?.pop().ok_or("RED-MC1: fold term")?;
            block.push(t);
            value += w * (c.finals[a] - vf);
        }
        out.push(LinClaim { terms: block, value }.canonical());
        for a in 0..c.finals.len() {
            if edges.is_bound(c.place.inst, a) || edges.clear_of(c.place.inst, a).is_some() {
                continue;
            }
            // coef = f_C kappa(r_(t_g)) (1+X)(1+X^2), f_C = 1 (port_scalar_terms weight).
            let term = port_scalar_terms(c, a + 1, log_n, E::one(), 1)?.pop().ok_or("RED-MC1: scalar term")?;
            // The atom's column at the final point (Z-L7 residual): the consumer's terms
            // (layer-lin owner), or its refusal by name for a virtual atom (E-2 OWED).
            let col = column(c, a)?;
            if col.is_empty() {
                return Err(format!("RED-MC1: final {a} of unit {} has no column term", c.place.inst));
            }
            let mut terms = col;
            terms.push(term);
            out.push(LinClaim { terms, value: c.finals[a] }.canonical());
        }
    }
    Ok(out)
}

/// The list reaches the wire only whole: per closing 1 sigma claim and 1 scalar claim per final. The
/// caller sets `lin = Some(list)` after this check.
pub fn check_layer_lin(expected: usize, finals: &[usize], lin: &[LinClaim<E>]) -> Result<(), String> {
    let want: usize = finals.iter().map(|f| 1 + f).sum();
    if expected == 0 || finals.len() != expected || lin.len() != want || lin.iter().any(|c| c.terms.is_empty()) {
        return Err(format!("RED-MC1: layer lin has {} claims, expected {want} (1 sigma + 1 scalar per final of {expected} closings, none empty)", lin.len()));
    }
    // Each closing: a sigma claim (block terms, log_size 4, or 5 for d' >= 4) then scalar claims.
    let mut at = 0;
    for f in finals {
        let sg = &lin[at];
        if sg.terms.iter().any(|t| t.log_size != 4 && t.log_size != 5) {
            return Err("RED-MC1: the closing sigma claim carries a scalar term (per-atom form refused)".into());
        }
        for sc in &lin[at + 1..at + 1 + f] {
            if sc.terms.len() < 2 || sc.terms.iter().filter(|t| t.log_size == 2).count() != 1 {
                return Err("RED-MC1: a masked final has no scalar claim (per-atom form refused)".into());
            }
        }
        at += 1 + f;
    }
    Ok(())
}

/// [`check_layer_lin`] under form (b): per closing 1 sigma claim with exactly its incoming
/// edge terms (log_size 2), then 1 scalar claim per unbound final.
pub fn check_layer_lin_formb(closings: &[PortClosing], edges: &PortEdges, lin: &[LinClaim<E>]) -> Result<(), String> {
    let own = |c: &PortClosing, a: usize| !edges.is_bound(c.place.inst, a) && edges.clear_of(c.place.inst, a).is_none();
    let want: usize = closings.iter().map(|c| 1 + (0..c.finals.len()).filter(|&a| own(c, a)).count()).sum();
    if closings.is_empty() || lin.len() != want || lin.iter().any(|c| c.terms.is_empty()) {
        return Err(format!("RED-MC1: layer lin has {} claims, expected {want} (1 sigma + 1 scalar per unbound final of {} closings, none empty)", lin.len(), closings.len()));
    }
    let mut at = 0;
    for c in closings {
        let sg = &lin[at];
        let n_clear = (0..c.finals.len()).filter(|&a| edges.clear_of(c.place.inst, a).is_some()).count();
        let n_edge = edges.incoming(c.place.inst).len() + n_clear;
        let blk = |l: u32| l == 4 || (l == 5 && c.degs.iter().any(|&d| d >= 4));
        if sg.terms.iter().filter(|t| t.log_size == 2).count() != n_edge || sg.terms.iter().any(|t| t.log_size != 2 && !blk(t.log_size)) {
            return Err(format!("RED-MC1: the sigma claim of unit {} carries other than its {n_edge} edge and fold terms", c.place.inst));
        }
        let f = (0..c.finals.len()).filter(|&a| own(c, a)).count();
        for sc in &lin[at + 1..at + 1 + f] {
            if sc.terms.len() < 2 || sc.terms.iter().filter(|t| t.log_size == 2).count() != 1 {
                return Err("RED-MC1: a masked final has no scalar claim (per-atom form refused)".into());
            }
        }
        at += 1 + f;
    }
    Ok(())
}

#[cfg(test)]
mod lin_tests {
    use super::*;
    use zkml_reduction::fasr_next::field::{ChallengeField, B};

    fn e(n: u64) -> E {
        <E as ChallengeField>::from_base(B::from(n)) + <E as ChallengeField>::basis(1) * <E as ChallengeField>::from_base(B::from(n + 3))
    }
    /// Test column term: the atom's column at the final point, oracle 1, 16 cells.
    fn col(c: &PortClosing, a: usize) -> Result<Vec<LinTerm<E>>, String> {
        Ok(vec![LinTerm { oracle: 1, offset: 16 * (c.place.inst as u64 * 2 + a as u64), log_size: 4, point: vec![e(1); 4], coef: e(1) }])
    }
    fn closings(n: usize, k: usize) -> Vec<PortClosing> {
        (0..n)
            .map(|i| PortClosing {
                layer: 3,
                // 2 atoms per unit: q runs on as port_place numbers it
                place: PortPlace { inst: i as u32, first_round: (i * k) as u64, first_q: (2 * i) as u32 },
                k,
                eps: e(5 + i as u64),
                point: (0..k).map(|j| e(20 + (i * k + j) as u64)).collect(),
                finals: vec![e(9), e(10)],
                v: e(100 + i as u64),
                degs: vec![2; k],
            })
            .collect()
    }

    /// MSCDEG prover half: a raised round writes all d'+1 mask coefficients through the slot
    /// writer and closes at its own degree; the verifier's row check accepts. Controls: the
    /// pre-fix form D closing (degree 2 for every round) and a top coefficient left 0 are refused.
    #[cfg(feature = "field_k3")]
    #[test]
    fn mscdeg_prover_raised_rounds_write_every_coefficient_and_verify() {
        use ark_ff::{Field, Zero};
        use zkml_reduction::fasr_next::msc::{check_rows, CellSource};
        use zkml_reduction::goldilocks::Goldilocks;
        use zkml_reduction::skel::mask_slot::{layer_slot_cells, round_frame_cell, Unit};
        use zkml_reduction::skel::msc_prove::{cell_in_block, mask_counter};
        struct Cells(u64, Vec<u64>);
        impl CellSource for Cells {
            fn cell(&self, oracle: u32, idx: u64) -> Goldilocks {
                assert_eq!(oracle, ORACLE_LAYER_MAIN);
                let w = idx.checked_sub(self.0).and_then(|i| self.1.get(i as usize)).copied().unwrap_or(0);
                Goldilocks::from(w)
            }
        }
        let (ln, layer) = (22u32, 7u32);
        let (mut accepted, mut top_nonzero, mut old_refused, mut top_refused, mut log5) = (0, 0, 0, 0, 0);
        for degs in [vec![2usize, 3], vec![3, 4], vec![2, 3, 4, 5, 6, 7], vec![4, 3, 3, 3]] {
            let k = degs.len();
            let nw = port_mask_words(&degs).unwrap();
            assert_eq!(nw, 3 * degs.iter().map(|d| d + 1).sum::<usize>(), "all d'+1 coefficients drawn");
            let mut st = 0x5eed_u64 + k as u64;
            let words: Vec<u64> = (0..nw)
                .map(|_| {
                    st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    st >> 8
                })
                .collect();
            let effs = port_effs(&words, &degs).unwrap();
            let units = [Unit { inst: 0, degs: degs.clone() }];
            let mut src = |_: u32, _: u32, n: u64| -> Result<Vec<u64>, String> {
                assert_eq!(n as usize, nw);
                Ok(words.clone())
            };
            let (start, cells) = layer_slot_cells(layer, ln, 6, 0, &units, &[], &[], &[], &mut src).unwrap();
            let pts: Vec<E> = (0..k).map(|j| e(31 + 7 * j as u64) + e(2 + j as u64) * e(5)).collect();
            let mut sigma = E::zero();
            for (j, (&d, g)) in degs.iter().zip(&pts).enumerate() {
                assert_eq!(effs[j].len(), d + 1);
                if d >= 3 && !effs[j][d].is_zero() {
                    top_nonzero += 1;
                }
                let at = round_frame_cell(ln, 0, j as u64) - start;
                for t in 0..3 {
                    let w = words[mask_counter(&degs, j, d, t).unwrap() as usize];
                    assert_eq!(cells[at as usize + cell_in_block(d, d, t).unwrap()], w, "top cell written");
                }
                sigma += (0..=d).map(|x| effs[j][x] * g.pow([x as u64])).sum::<E>();
            }
            let phi = e(13);
            let mk = |dg: Vec<usize>| PortClosing {
                layer,
                place: PortPlace { inst: 0, first_round: 0, first_q: 0 },
                k,
                eps: e(4),
                point: pts.clone(),
                finals: vec![e(9)],
                v: sigma + e(4) * phi,
                degs: dg,
            };
            let lin = layer_lin_claims_formb(&[mk(degs.clone())], &PortEdges::default(), ln, &|_| phi, &col).unwrap();
            assert_eq!(lin[0].value, sigma);
            check_layer_lin_formb(&[mk(degs.clone())], &PortEdges::default(), &lin).unwrap();
            let src = Cells(start, cells.clone());
            if check_rows(&src, &lin[..1]).is_some() {
                accepted += 1;
            }
            if lin[0].terms.iter().any(|t| t.log_size == 5) {
                log5 += 1;
                // a 32-cell block under degrees <= 3 is not the closing of this unit
                assert!(check_layer_lin_formb(&[mk(vec![3; k])], &PortEdges::default(), &lin).is_err());
            }
            // control 1: the pre-fix closing (form D at every round) on the same cells
            let old = layer_lin_claims_formb(&[mk(vec![2; k])], &PortEdges::default(), ln, &|_| phi, &col).unwrap();
            if check_rows(&src, &old[..1]).is_none() {
                old_refused += 1;
            }
            // control 2: the top coefficient of each raised round left 0, sigma as drawn
            let mut zt = cells.clone();
            for (j, &d) in degs.iter().enumerate().filter(|x| *x.1 >= 3) {
                let at = (round_frame_cell(ln, 0, j as u64) - start) as usize;
                for t in 0..3 {
                    zt[at + cell_in_block(d, d, t).unwrap()] = 0;
                }
            }
            if check_rows(&Cells(start, zt), &lin[..1]).is_none() {
                top_refused += 1;
            }
        }
        assert_eq!((accepted, top_nonzero, old_refused, top_refused, log5), (4, 12, 4, 4, 3));
    }

    /// RED-MC1, d0 v8 D14 (d): per closing 1 sigma claim (block terms, 1 per round on oracle 1,
    /// value v - eps phi over all finals) and 1 scalar claim per final (1 group term at its cell).
    /// A dropped scalar claim of atom 1, an empty list and a per-atom form are refused by name.
    #[cfg(feature = "field_k3")]
    #[test]
    fn layer_lin_has_a_sigma_and_a_scalar_claim_per_final() {
        let cl = closings(256, 5);
        let lin = layer_lin_claims(&cl, 26, &|c| c.finals[0] * e(2) + c.finals[1], &col).unwrap();
        assert_eq!(lin.len(), 256 * 3);
        check_layer_lin(256, &cl.iter().map(|c| c.finals.len()).collect::<Vec<_>>(), &lin).unwrap();
        let top = zkml_reduction::skel::mask_slot::slot_base(26);
        for (i, c) in cl.iter().enumerate() {
            let (sg, s0, s1) = (&lin[3 * i], &lin[3 * i + 1], &lin[3 * i + 2]);
            assert_eq!(sg.value, c.v - c.eps * (c.finals[0] * e(2) + c.finals[1]), "sigma = v - eps phi(all finals)");
            assert!(sg.terms.iter().all(|t| t.log_size == 4 && t.oracle == ORACLE_LAYER_MAIN && t.offset >= top));
            let frames: std::collections::BTreeSet<u64> = sg.terms.iter().map(|t| t.offset).collect();
            assert_eq!(frames.len(), 5, "1 frame per round");
            assert_eq!((s0.terms.len(), s1.terms.len()), (2, 2));
            assert_eq!((s0.value, s1.value), (c.finals[0], c.finals[1]));
            assert_eq!(s0.terms.iter().filter(|t| t.log_size == 2).count(), 1, "1 group term");
            let g = |l: &LinClaim<E>| l.terms.iter().find(|t| t.log_size == 2).unwrap().offset;
            assert_ne!(g(s0), g(s1), "1 group per atom");
        }
        // Controls: the scalar claim of atom 1 dropped, a per-atom list (2 sigma-like claims, no scalar), empty list.
        let mut lost = lin.clone();
        lost.remove(2);
        assert!(check_layer_lin(256, &cl.iter().map(|c| c.finals.len()).collect::<Vec<_>>(), &lost).unwrap_err().contains("RED-MC1"));
        let mut per_atom = lin.clone();
        per_atom[1].terms = lin[0].terms.clone();
        assert!(check_layer_lin(256, &cl.iter().map(|c| c.finals.len()).collect::<Vec<_>>(), &per_atom).unwrap_err().contains("per-atom"));
        assert!(layer_lin_claims(&[], 26, &|_| e(1), &col).unwrap_err().contains("RED-MC1"));
        let mut bad = closings(1, 5);
        bad[0].point.pop();
        assert!(layer_lin_claims(&bad, 26, &|_| e(1), &col).unwrap_err().contains("RED-MC1"));
        let mut nof = closings(1, 5);
        nof[0].finals.clear();
        assert!(layer_lin_claims(&nof, 26, &|_| e(1), &col).unwrap_err().contains("no final"));
        // A virtual atom (consumer refuses, E-2 OWED) and an empty column are refused by name.
        let virt = |_: &PortClosing, _: usize| Err("virtual atom: E-2 factor OWED".to_string());
        assert!(layer_lin_claims(&cl, 26, &|_| e(1), &virt).unwrap_err().contains("virtual atom"));
        let none = |_: &PortClosing, _: usize| Ok(Vec::new());
        assert!(layer_lin_claims(&cl, 26, &|_| e(1), &none).unwrap_err().contains("no column term"));
        let other = layer_lin_claims(&cl, 26, &|c| c.finals[0] * e(3), &col).unwrap();
        assert_ne!(other[0].value, lin[0].value);
    }

    /// A unit with 2 atoms (swiglu) closes only with both finals: the atom-1 final dropped is refused.
    #[test]
    fn a_unit_with_two_atoms_is_refused_with_one_final() {
        let place = port_place("swiglu", 41, 2).unwrap();
        let it = PortInst { effs: Default::default(), layer: 41, k: 2, atoms: 2, place, degs: vec![2; 2] };
        let pt = vec![e(1), e(2)];
        let err = port_finish(&it, e(3), e(4), &pt, &[e(5)], e(6)).unwrap_err();
        assert!(err.contains("every final is bound"), "{err}");
        port_finish(&it, e(3), e(4), &pt, &[e(5), e(7)], e(6)).unwrap();
        let _ = port_layer_end(41);
    }

    /// Form (b), Z-GKR E-5: a bound final's mask cell is in exactly 1 claim, the receiver's
    /// sigma claim; its Z-L7 residual claim is gone. Both forms together and a class B final
    /// with no edge are refused by name.
    #[cfg(feature = "field_k3")]
    #[test]
    fn port_list_is_the_verifier_public_unit_list() {
        use zkml_reduction::resident::reduce::masked_port as mp;
        let l: Vec<&str> = super::port_layer_list().iter().map(|x| x.0).collect();
        assert_eq!(l.len(), 256);
        assert_eq!(l, mp::port_units(), "msc_route::port_layer_list == masked_port::port_units");
        let kinds: Vec<(&str, usize, &str)> =
            mp::formb_edge_list_full().iter().map(|&(s, a, d, _)| (l[s], a, l[d])).collect();
        assert!(kinds.iter().all(|k| super::FORMB_EDGES.contains(k)), "edge kinds in FORMB_EDGES");
    }

    #[test]
    fn formb_bound_final_cell_is_in_exactly_one_claim() {
        let cl = closings(4, 5);
        let mut ed = PortEdges { sites: vec!["mlp_norm", "x2_batch", "scores_mm", "q_join"], ..Default::default() };
        ed.bound = vec![(0, 0), (2, 0)];
        ed.into.insert(1, vec![(0, 0, e(1))]);
        ed.into.insert(3, vec![(2, 0, e(7))]);
        assert_eq!(formb_check(&ed, &cl), Ok(2));
        let phi = |c: &PortClosing| c.finals[0] * e(2) + c.finals[1];
        let lin = layer_lin_claims_formb(&cl, &ed, 26, &phi, &col).unwrap();
        assert_eq!(lin.len(), 4 * 3 - 2, "n_lin falls by the bound count");
        check_layer_lin_formb(&cl, &ed, &lin).unwrap();
        let cell = |c: &PortClosing, a: usize| port_scalar_terms(c, a + 1, 26, e(1), 1).unwrap().pop().unwrap().offset;
        let holders = |l: &[LinClaim<E>], at: u64| -> Vec<usize> {
            (0..l.len()).filter(|&i| l[i].terms.iter().any(|t| t.log_size == 2 && t.offset == at)).collect()
        };
        let mut n = 0;
        for c in &cl {
            for a in 0..2 {
                assert_eq!(holders(&lin, cell(c, a)).len(), 1, "unit {} final {a}", c.place.inst);
                n += 1;
            }
        }
        assert_eq!(n, 8);
        assert_eq!(holders(&lin, cell(&cl[0], 0)), vec![2], "in the x2_batch sigma claim");
        assert_eq!(holders(&lin, cell(&cl[2], 0)), vec![7], "in the q_join sigma claim");
        // Control: the clear-form list keeps the residual claim; with the edge, m is in 2 claims.
        let both = {
            let mut l = lin.clone();
            l.insert(1, layer_lin_claims(&cl, 26, &phi, &col).unwrap()[1].clone());
            l
        };
        assert_eq!(holders(&both, cell(&cl[0], 0)).len(), 2);
        assert!(check_layer_lin_formb(&cl, &ed, &both).unwrap_err().contains("RED-MC1"));
        let fin: Vec<usize> = cl.iter().map(|c| c.finals.len()).collect();
        assert!(check_layer_lin(4, &fin, &lin).unwrap_err().contains("RED-MC1"), "1 + finals count refuses form (b)");
        // A class B final with no edge: refused by name, and its list does not pass the count.
        let mut lost = ed.clone();
        lost.bound.retain(|x| *x != (0, 0));
        lost.into.remove(&1);
        assert!(formb_check(&lost, &cl).unwrap_err().starts_with(NAME_EDGE_UNBOUND));
        assert!(check_layer_lin_formb(&cl, &lost, &lin).is_err());
    }
}

#[cfg(test)]
mod producer_tests {
    use super::*;
    use zkml_reduction::skel::mask_slot::{layer_slot_cells, Unit, ROUND_FRAME};

    /// Register 1 layer with fake instance data, compare with the CPU reference (mask_slot).
    fn run(layer: u32, units: usize, k: usize, d: usize) -> (u64, Vec<usize>, Vec<u32>) {
        drop_layer(layer);
        let degs = vec![d; k];
        let mut places = Vec::new();
        for i in 0..units {
            let it = PortInst { effs: Default::default(), layer, k, atoms: 1, place: PortPlace { inst: i as u32, first_round: (i * k) as u64, first_q: 0 }, degs: vec![2; k] };
            register_port_unit(&it, &degs).unwrap();
            places.push(it.place);
        }
        let n = layer_round_cells(layer);
        let us: Vec<Unit> = (0..units).map(|i| Unit { inst: i as u32, degs: degs.clone() }).collect();
        // Nonzero words, 1 + counter: the cells written are exactly the nonzero cells.
        let (_, cells) = layer_slot_cells(layer, 26, 6, 0, &us, &[], &[], &[], &mut |_, _, w| Ok((1..=w).collect())).unwrap();
        let nz: Vec<usize> = cells.iter().enumerate().filter(|(_, c)| **c != 0).map(|(i, _)| i).collect();
        let bases: Vec<u32> = UNITS.with(|m| {
            m.borrow()
                .iter()
                .filter(|(kk, _)| kk.0 == layer)
                .flat_map(|(_, u)| match u {
                    SlotUnit::Rounds { base, .. } => base.clone(),
                    _ => vec![],
                })
                .collect()
        });
        drop_layer(layer);
        (n, nz, bases)
    }

    /// D17 count gate: the cells the units write equal the cells of the CPU reference, each in
    /// the frame the unit names; 0 units give 0 cells.
    #[test]
    fn registered_units_write_the_d17_cell_count_in_their_frames() {
        let (n, nz, bases) = run(93, 256, 5, 3);
        assert_eq!(n, 256 * 5 * 12, "count of registered cells");
        assert_eq!(nz.len() as u64, n, "reference writes the same count");
        assert!(n > 0);
        assert_eq!(bases.len(), 256 * 5);
        for c in &nz {
            let f = (*c as u64 / ROUND_FRAME) as u32 * ROUND_FRAME as u32;
            assert!(bases.contains(&f), "cell {c} is outside every named frame");
        }
        // Control: 0 units give 0 cells, and a reference run over 0 units writes none.
        let (n0, nz0, b0) = run(94, 0, 5, 3);
        assert_eq!((n0, nz0.len(), b0.len()), (0, 0, 0));
        assert_eq!(layer_units(94), 0);
    }

    #[test]
    fn a_unit_twice_or_past_the_region_is_refused() {
        drop_layer(95);
        let it = PortInst { effs: Default::default(), layer: 95, k: 2, atoms: 1, place: PortPlace { inst: 0, first_round: 0, first_q: 0 }, degs: vec![2; 2] };
        register_port_unit(&it, &[3, 3]).unwrap();
        assert!(register_port_unit(&it, &[3, 3]).unwrap_err().contains("twice"));
        assert!(register_port_unit(&it, &[3]).is_err(), "round count differs");
        assert!(port_slot_unit(95, 12_288, &[3]).unwrap_err().contains("R-B"), "frame 12288 is past R-B");
        assert!(port_slot_unit(95, 12_287, &[3]).is_ok());
        drop_layer(95);
    }
}

#[cfg(test)]
mod lifetime_tests {
    use super::*;
    fn unit() -> SlotUnit {
        SlotUnit::Rounds { space: 1, deg: vec![3], base: vec![0] }
    }
    /// O6: the units outlive the first commit when a redo follows; the redo ends them.
    #[test]
    fn units_survive_first_commit_until_redo_ends() {
        drop_all();
        register_unit((91, KIND_ROUNDS, 0), unit()).unwrap();
        assert_eq!(layer_units(91), 1, "control: registered");
        end_first_commit(91, true);
        assert_eq!(layer_units(91), 1, "redo needs the units");
        end_first_commit(91, false);
        assert_eq!(layer_units(91), 0, "no redo: dropped at once");
        register_unit((91, KIND_ROUNDS, 0), unit()).unwrap();
        drop_layer(91);
        assert_eq!(layer_units(91), 0, "redo end drops");
        // Control (the old behaviour): a drop after the first commit leaves 0 for the redo.
        register_unit((92, KIND_ROUNDS, 0), unit()).unwrap();
        drop_layer(92);
        assert_eq!(layer_units(92), 0);
        drop_all();
    }
}

/// Write the units of `layer` into the main cells on the device (no host mask word). Returns the
/// number of units written; 0 and no device call when none is registered. `cells` is the device
/// cell array of 2^log_n words; `data_end` is the end of the data columns: a slot that starts
/// below it is refused by name (it would overwrite data). The caller calls [`clear_layer`] after
/// the commitment.
///
/// # Safety
/// `cells` points to 2^log_n device words, valid for the call.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub unsafe fn scatter_layer_guarded(layer: u32, cells: *mut u64, log_n: u32, data_end: u64) -> Result<usize, String> {
    let units: Vec<(SlotKey, SlotUnit)> =
        UNITS.with(|m| m.borrow().iter().filter(|(k, _)| k.0 == layer).map(|(k, u)| (*k, u.clone())).collect());
    if units.is_empty() {
        return Ok(0);
    }
    if log_n < 20 {
        return Err(format!("mask slot: 2^{log_n} cells is under the slot start"));
    }
    let start = (1u64 << log_n) - (1 << 20);
    if start < data_end {
        return Err(format!("mask slot: slot start {start} lies below the data end {data_end} (overlap refused)"));
    }
    if layer_home_scalars(layer).is_none() && registered_home_scalars(layer) > 0 {
        #[cfg(test)]
        let allowed = ALLOW_UNSCHEDULED.with(|c| c.get());
        #[cfg(not(test))]
        let allowed = false;
        if !allowed {
            return Err(format!("{NAME_NO_SCHEDULE}: layer {layer} has port units with scalar-cell terms and no schedule"));
        }
    }
    let seed = crate::skel::attempt::seed()?;
    // SAFETY: the slot window lies inside the 2^log_n cells of the caller.
    let slot = unsafe { crate::c2p_gpu::MaskSlot::borrowed(cells.add(start as usize), SLOT_WINDOW) }
        .map_err(|e| format!("mask slot: {e:?}"))?;
    for ((_, kind, inst), u) in &units {
        match u {
            SlotUnit::Rounds { space, deg, base } => {
                debug_assert_eq!(*kind, KIND_ROUNDS);
                seed.msc_scatter(&slot, *space, *inst, deg, base)
            }
            SlotUnit::Ftbl { space, k, frame } => {
                debug_assert_eq!(*kind, KIND_FTBL);
                seed.ftbl_scatter(&slot, *space, *inst, *k, *frame)
            }
        }
        .map_err(|e| format!("mask slot scatter {:?}: {e:?}", (layer, kind, inst)))?;
    }
    scatter_home_scalars(&seed, &slot, layer)?;
    Ok(units.len())
}

#[cfg(test)]
thread_local! {
    pub(crate) static SKIP_HOME_SCALARS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    /// Slot-frame tests that register units with no schedule (they read no scalar cell).
    pub(crate) static ALLOW_UNSCHEDULED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Write the home scalar groups of a scheduled layer into R-S (the cells the edge terms of the
/// layer claim read). The count is the schedule's; registered units that differ refuse by name.
/// No-op without a schedule. Under cfg(test) only, `SKIP_HOME_SCALARS` skips the write (the control).
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub(crate) fn scatter_home_scalars(seed: &crate::c2p_gpu::GpuSeed, slot: &crate::c2p_gpu::MaskSlot, layer: u32) -> Result<(), String> {
    let Some(nq) = layer_home_scalars(layer) else { return Ok(()) };
    let reg = registered_home_scalars(layer);
    if nq == 0 || reg != nq {
        return Err(format!("{NAME_SCALAR_COUNT}: layer {layer} schedule {nq} registered {reg}"));
    }
    crate::skel::mask_audit::scalar_groups_expected(nq as u64);
    #[cfg(test)]
    if SKIP_HOME_SCALARS.with(|c| c.get()) {
        return Ok(());
    }
    seed.scal_scatter(slot, zkml_reduction::skel::mask_slot::layer_space(layer), 0, nq).map_err(|e| format!("mask slot scal scatter layer {layer}: {e:?}"))?;
    crate::skel::mask_audit::scalar_groups_written(nq as u64);
    Ok(())
}

/// Test-only 3-argument form: no data end known, so the overlap guard sees 0.
///
/// # Safety
/// As [`scatter_layer_guarded`].
#[cfg(all(test, any(feature = "cuda", feature = "cuda_kernels")))]
#[allow(dead_code)]
pub unsafe fn scatter_layer(layer: u32, cells: *mut u64, log_n: u32) -> Result<usize, String> {
    // SAFETY: forwarded.
    unsafe { scatter_layer_guarded(layer, cells, log_n, 0) }
}

/// Layer end: zero the slot window on the device (when units were written) and drop the layer's
/// units. `cells` as for [`scatter_layer`]; a null pointer only drops the stash.
///
/// # Safety
/// As [`scatter_layer`].
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub unsafe fn clear_layer(layer: u32, cells: *mut u64, log_n: u32) -> Result<(), String> {
    let n = layer_units(layer);
    UNITS.with(|m| m.borrow_mut().retain(|k, _| k.0 != layer));
    HOME_Q.with(|m| m.borrow_mut().remove(&layer));
    if n == 0 || cells.is_null() {
        return Ok(());
    }
    let start = (1u64 << log_n) - (1 << 20);
    // SAFETY: as in scatter_layer.
    let slot = unsafe { crate::c2p_gpu::MaskSlot::borrowed(cells.add(start as usize), SLOT_WINDOW) }
        .map_err(|e| format!("mask slot: {e:?}"))?;
    slot.zero().map_err(|e| format!("mask slot zero: {e:?}"))
}

// ---- Port-unit schedule (P-CLAIM-79): d0 D7 unit list, D8 home scalars, D20 closings sink ----

/// Sent finals (masked atoms, 1 home scalar each) of 1 port instance, by site: D8.
/// `(site, atoms, optional)`: the site name is the codec field (proof_wire.rs).
const PORT_ATOMS: [(&str, u32, bool); 12] = [
    ("swiglu", 2, false),
    ("normed_batch", 1, false),
    ("normed_wide_join", 1, true),
    ("mlp_norm", 1, false),
    ("x2_batch", 1, false),
    ("av_mm", 2, false),
    ("scores_mm", 2, false),
    ("q_join", 1, true),
    ("q_rope", 1, false),
    ("k_batch", 1, true),
    ("k_rope", 1, false),
    ("v_batch", 1, true),
];
const PORT_TAIL: [(&str, u32, bool); 3] = [("n1_batch", 1, false), ("n1_norm", 1, false), ("x_batch", 1, false)];

/// The port units of 1 layer in the public D7 order of space 1 + l: the wire order of
/// LayerProof (proof_wire.rs: MLP half, then the attention half): swiglu, normed_batch,
/// normed_wide_join (opt), mlp_norm, x2_batch; per head h of 32: av_mm, 4 scores_mm, q_join
/// (opt), q_rope; per kv group g of 8: k_batch (opt), k_rope, v_batch (opt); n1_batch,
/// n1_norm, x_batch. 256 units when no optional one is absent [M, RZK/w1_port_count_r2 1].
/// Port units take instance numbers 0.. of the layer space; layer DS units follow them, and
/// the port scalars take q = 0.. of S_O (DS scalars follow). RULED here, spec text OWED.
pub fn port_layer_list() -> Vec<(&'static str, u32, bool)> {
    let (h, kv) = zkml_reduction::resident::reduce::masked_port::heads();
    port_layer_list_for(h, kv)
}

/// [`port_layer_list`] of an explicit head shape (`n_q` heads, `n_kv` groups): `8 + 7 n_q + 3 n_kv`
/// units (256 at 1B, 39 at Nano), `9 + 12 n_q + 3 n_kv` scalars (417 at 1B, 60 at Nano).
pub fn port_layer_list_for(n_q: usize, n_kv: usize) -> Vec<(&'static str, u32, bool)> {
    let a = |n: &str| *PORT_ATOMS.iter().find(|x| x.0 == n).expect("site");
    let mut v = vec![a("swiglu"), a("normed_batch"), a("normed_wide_join"), a("mlp_norm"), a("x2_batch")];
    for _ in 0..n_q {
        v.push(a("av_mm"));
        v.extend([a("scores_mm"); 4]);
        v.extend([a("q_join"), a("q_rope")]);
    }
    for _ in 0..n_kv {
        v.extend([a("k_batch"), a("k_rope"), a("v_batch")]);
    }
    v.extend(PORT_TAIL);
    v
}

/// How many units of a [`BwdUnitKind`] a layer holds (head-major order inside a kind).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BwdMult {
    /// 1 per layer.
    One,
    /// 1 per q head.
    PerHead,
    /// 1 per kv group.
    PerGroup,
    /// 1 per q head and causal block (`CAUSAL_BLOCKS` = 4: the score-sized units).
    PerHeadBlock,
}

/// Sent finals of a [`BwdUnitKind`] unit.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BwdAtoms {
    Fixed(u32),
    /// `n_q + 2 n_kv`: the legs of the Q/K/V split.
    Legs,
    /// `n_q / n_kv`: the heads of 1 kv group (the GQA fan-in).
    GroupSize,
}

/// 1 line of the backward port list: the unit kind (Lane 3's port name), its role in the T7/T11
/// graph, how many a layer holds and how many finals each sends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BwdUnitKind {
    pub site: &'static str,
    pub role: &'static str,
    pub mult: BwdMult,
    pub atoms: BwdAtoms,
}

const fn bk(site: &'static str, role: &'static str, mult: BwdMult, atoms: BwdAtoms) -> BwdUnitKind {
    BwdUnitKind { site, role, mult, atoms }
}

/// The masked activation units of the layer backward, in the order of the T7 graph
/// (`resident/mlp/sound.rs:2872-2890`, MLP half) and then the T11 graph
/// (`resident/attn/backward_sound.rs:24-50`, attention half), by sprint spec 2.5. [I] Lane 2 draft
/// for the joint freeze with Lane 3 at H14: the weight units (dgrad, in the weight DS schedule)
/// are not in it, the wgrad units (`outer_reduce_ds`) are, and every score-sized unit is split per
/// causal block (x4). The list has 11 + 24 kinds; a layer holds 116 units at Nano (H = 4,
/// KV = 1) and 823 at 1B [D], not the 140 of the spec's estimate: Lane 3 settles each kind.
pub const BWD_PORT_LIST: &[BwdUnitKind] = &[
    // T7: the MLP half (11)
    bk("drms_port", "drms_mlp", BwdMult::One, BwdAtoms::Fixed(2)),
    bk("split_port", "split_gate_up", BwdMult::One, BwdAtoms::Fixed(2)),
    bk("outer_reduce_ds", "wgrad_down", BwdMult::One, BwdAtoms::Fixed(2)),
    bk("outer_reduce_ds", "wgrad_gate", BwdMult::One, BwdAtoms::Fixed(2)),
    bk("outer_reduce_ds", "wgrad_up", BwdMult::One, BwdAtoms::Fixed(2)),
    bk("batch", "batch_grad_gate", BwdMult::One, BwdAtoms::Fixed(1)),
    bk("batch", "batch_grad_up", BwdMult::One, BwdAtoms::Fixed(1)),
    bk("dsilu_port", "dsilu", BwdMult::One, BwdAtoms::Fixed(2)),
    bk("dmul_port", "dmul", BwdMult::One, BwdAtoms::Fixed(3)),
    bk("batch", "batch_grad_out", BwdMult::One, BwdAtoms::Fixed(1)),
    bk("batch", "batch_normed", BwdMult::One, BwdAtoms::Fixed(1)),
    // T11: the attention half (24)
    bk("drms_port", "drms_attn", BwdMult::One, BwdAtoms::Fixed(2)),
    bk("split_port", "split_qkv", BwdMult::One, BwdAtoms::Legs),
    bk("outer_reduce_ds", "wgrad_wo", BwdMult::PerHead, BwdAtoms::Fixed(2)),
    bk("outer_reduce_ds", "wgrad_wq", BwdMult::PerHead, BwdAtoms::Fixed(2)),
    bk("outer_reduce_ds", "wgrad_wk", BwdMult::PerGroup, BwdAtoms::Fixed(2)),
    bk("outer_reduce_ds", "wgrad_wv", BwdMult::PerGroup, BwdAtoms::Fixed(2)),
    bk("batch", "batch_q_pre", BwdMult::PerHead, BwdAtoms::Fixed(1)),
    bk("batch", "batch_k_pre", BwdMult::PerGroup, BwdAtoms::Fixed(1)),
    bk("batch", "batch_v", BwdMult::PerGroup, BwdAtoms::Fixed(1)),
    bk("rope_vjp_port", "rope_vjp_q", BwdMult::PerHead, BwdAtoms::Fixed(1)),
    bk("rope_vjp_port", "rope_vjp_k", BwdMult::PerGroup, BwdAtoms::Fixed(1)),
    bk("bwd_mm_port", "grad_scores_1", BwdMult::PerHeadBlock, BwdAtoms::Fixed(2)),
    bk("split_port", "split_k_contrib", BwdMult::PerGroup, BwdAtoms::GroupSize),
    bk("bwd_mm_port", "grad_scores_2", BwdMult::PerHeadBlock, BwdAtoms::Fixed(2)),
    bk("dsoftmax_port", "dsoftmax", BwdMult::PerHeadBlock, BwdAtoms::Fixed(2)),
    bk("bwd_mm_port", "grad_av_1", BwdMult::PerHeadBlock, BwdAtoms::Fixed(2)),
    bk("split_port", "split_v_contrib", BwdMult::PerGroup, BwdAtoms::GroupSize),
    bk("bwd_mm_port", "grad_av_2", BwdMult::PerHead, BwdAtoms::Fixed(2)),
    bk("bwd_mm_port", "p_3", BwdMult::PerHead, BwdAtoms::Fixed(2)),
    bk("batch", "batch_p", BwdMult::PerHead, BwdAtoms::Fixed(1)),
    bk("batch", "batch_k_join", BwdMult::PerGroup, BwdAtoms::Fixed(1)),
    bk("batch", "batch_v_join", BwdMult::PerGroup, BwdAtoms::Fixed(1)),
    bk("batch", "batch_n1", BwdMult::One, BwdAtoms::Fixed(1)),
    bk("batch", "batch_grad_attn", BwdMult::One, BwdAtoms::Fixed(1)),
];

/// The backward port units of 1 layer for `(n_q, n_kv)`, in [`BWD_PORT_LIST`] order, each kind
/// expanded by its multiplicity (head-major, then block): `(site, finals, optional = false)`.
/// Refused by name: a head shape that is not one.
pub fn bwd_port_layer_list_for(n_q: usize, n_kv: usize) -> Result<Vec<(&'static str, u32, bool)>, String> {
    zkml_reduction::resident::reduce::masked_port::check_heads(n_q, n_kv)?;
    let blocks = zkml_reduction::resident::reduce::masked_port::CAUSAL_BLOCKS;
    let mut v = Vec::new();
    for k in BWD_PORT_LIST {
        let atoms = match k.atoms {
            BwdAtoms::Fixed(a) => a,
            BwdAtoms::Legs => (n_q + 2 * n_kv) as u32,
            BwdAtoms::GroupSize => (n_q / n_kv) as u32,
        };
        let n = match k.mult {
            BwdMult::One => 1,
            BwdMult::PerHead => n_q,
            BwdMult::PerGroup => n_kv,
            BwdMult::PerHeadBlock => n_q * blocks,
        };
        v.extend(std::iter::repeat((k.site, atoms, false)).take(n));
    }
    Ok(v)
}

/// [`bwd_port_layer_list_for`] at the head shape in force.
pub fn bwd_port_layer_list() -> Vec<(&'static str, u32, bool)> {
    let (h, kv) = zkml_reduction::resident::reduce::masked_port::heads();
    bwd_port_layer_list_for(h, kv).expect("the head shape in force is a shape")
}

/// Instances and home scalars of 1 layer with every optional unit present.
/// These 2 constants are the 1B values; [`port_units_per_layer`] and [`port_scalars_per_layer`]
/// follow the head shape in force.
pub const PORT_UNITS_PER_LAYER: u32 = 256;
pub const PORT_SCALARS_PER_LAYER: u32 = 417;

/// Port units of 1 layer at the head shape in force: 256 at 1B, 39 at Nano (B13).
pub fn port_units_per_layer() -> u32 {
    let (h, kv) = zkml_reduction::resident::reduce::masked_port::heads();
    zkml_reduction::resident::reduce::masked_port::port_unit_count_for(h, kv) as u32
}

/// Home scalars of 1 layer at the head shape in force: 417 at 1B, 60 at Nano (B13).
pub fn port_scalars_per_layer() -> u32 {
    let (h, kv) = zkml_reduction::resident::reduce::masked_port::heads();
    zkml_reduction::resident::reduce::masked_port::finals_per_layer_for(h, kv) as u32
}

// ---- Head form A (Z2-B, E-32): the head port space at C1b (0xF5) ----

pub use zkml_reduction::skel::mask_slot::{HeadGeo, HEAD_INST0, HEAD_PORT_LAYER, HEAD_Q0};
/// Sites of the head port space in wire order: the logit-row batch (always), the committed
/// row-scale batch (optional, last). The names are the call sites of `batch_claims_at`.
pub const HEAD_SITE_LOGIT: &str = "logit_row_batch";
pub const HEAD_SITE_ROWSCALE: &str = "rowscale_batch";
const HEAD_ATOMS: [(&str, u32, bool); 2] = [(HEAD_SITE_LOGIT, 1, false), (HEAD_SITE_ROWSCALE, 1, true)];

/// The head sites that are masked units at the statement byte in force (0xF5 and the part off
/// `CLEAR_AT_C1B`), in wire order. Empty at 0xF4 and at every other byte.
pub fn head_masked_sites() -> Vec<&'static str> {
    HEAD_ATOMS.iter().map(|x| x.0).filter(|s| zkml_reduction::resident::reduce::masked_port::head_masked(s)).collect()
}

/// The public unit list of a port layer: the head space has its own (masked sites only).
pub fn port_list_of(layer: u32) -> Vec<(&'static str, u32, bool)> {
    if layer == HEAD_PORT_LAYER {
        HEAD_ATOMS.iter().copied().filter(|x| head_masked_sites().contains(&x.0)).collect()
    } else {
        port_layer_list()
    }
}

/// The mask space of a port layer: the head key is O_end (space 0), layer `l` is `1 + l`.
pub fn port_space(layer: u32) -> u32 {
    if layer == HEAD_PORT_LAYER {
        0
    } else {
        zkml_reduction::skel::mask_slot::layer_space(layer)
    }
}

/// The place of 1 port unit in its layer: instance number, first round (R_i of D17) and
/// first home scalar q. Pure function of the public list and the rounds of earlier units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PortPlace {
    pub inst: u32,
    pub first_round: u64,
    pub first_q: u32,
}

/// A closing of 1 port unit for the layer's T2 (D20): the layer linear claim is built from it
/// when the layer opening starts. The terms need the layer-slot geometry (OWED, body step 2).
#[derive(Clone, Debug)]
pub struct PortClosing {
    pub layer: u32,
    pub place: PortPlace,
    pub k: usize,
    pub eps: E,
    pub point: Vec<E>,
    /// The masked finals of the unit, one per atom (swiglu has 2): all are bound.
    pub finals: Vec<E>,
    pub v: E,
    /// d'_j of each round: the closing block form of round j (MSCDEG layout).
    pub degs: Vec<usize>,
}

pub struct PortInst {
    /// Round `j` holds `degs[j] + 1` coefficients (d0 D7 counter order).
    pub effs: MaskEffs,
    pub layer: u32,
    pub k: usize,
    pub place: PortPlace,
    /// Masked atoms of the unit (its finals): from the public site table.
    pub atoms: u32,
    /// d'_j of each round (`k` entries), from the unit's degree table.
    pub degs: Vec<usize>,
}

#[derive(Default)]
struct PortLayer {
    pos: usize,
    inst: u32,
    rounds: u64,
    q: u32,
    done: Vec<PortClosing>,
    /// Site of each unit by instance number (form (b) edge kinds).
    sites: Vec<&'static str>,
    edges: PortEdges,
}

thread_local! {
    static PORT: RefCell<std::collections::BTreeMap<u32, PortLayer>> =
        const { RefCell::new(std::collections::BTreeMap::new()) };
}

/// Words of the unit's masks: `3 * sum (d'_j + 1)` (d0 D7: `c = 3 (D_j + e) + t`).
/// Refused by name: an empty table, or a degree outside 2..=7.
pub fn port_mask_words(degs: &[usize]) -> Result<usize, String> {
    if degs.is_empty() {
        return Err("port masks: a unit with 0 rounds".into());
    }
    if let Some(d) = degs.iter().find(|&&d| !(2..=7).contains(&d)) {
        return Err(format!("port masks: round degree {d} outside 2..=7"));
    }
    Ok(3 * degs.iter().map(|d| d + 1).sum::<usize>())
}

/// Split the words of `degs` into per-round coefficient vectors (pure).
pub fn port_effs(words: &[u64], degs: &[usize]) -> Result<Vec<Vec<E>>, String> {
    use zkml_reduction::skel::msc_prove::eff_from_words;
    let n = port_mask_words(degs)?;
    if words.len() != n {
        return Err(format!("port masks: {} words, degree table wants {n}", words.len()));
    }
    let mut at = 0;
    Ok(degs
        .iter()
        .map(|&d| {
            let w = &words[at..at + 3 * (d + 1)];
            at += 3 * (d + 1);
            // coefficient e = sum_t w[3e+t] X^t, as eff_from_words but any e count
            (0..=d).map(|e| eff_from_words::<E>(&[w[3 * e], w[3 * e + 1], w[3 * e + 2], 0, 0, 0, 0, 0, 0])[0]).collect()
        })
        .collect())
}

/// Take the next port unit of `layer`, which must be `site` in the public list (an absent
/// optional unit is skipped); refused by name otherwise. `degs` is the unit's D10 degree
/// table (`k` entries); the masks come from the seed.
pub fn port_next(site: &'static str, layer: u32, k: usize, degs: &[usize]) -> Result<PortInst, String> {
    if degs.len() != k {
        return Err(format!("port masks: degree table has {} rounds, unit has {k}", degs.len()));
    }
    let nw = port_mask_words(degs)?;
    let place = port_place(site, layer, k)?;
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    let effs = {
        let seed = crate::skel::attempt::seed()?;
        if host_effs_knob() {
            host_effs_ref(&seed, port_space(layer), place.inst, nw, degs, false)?
        } else {
            let buf = seed
                .msc_masks_dev(port_space(layer), place.inst, 0, nw)
                .map_err(|e| format!("MSC masks: {e:?}"))?;
            MaskEffs::Dev { buf, degs: degs.to_vec() }
        }
    };
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    let effs = {
        let _ = nw;
        MaskEffs

    };
    let atoms = PORT_ATOMS.iter().chain(PORT_TAIL.iter()).chain(HEAD_ATOMS.iter()).find(|x| x.0 == site).map_or(1, |x| x.1);
    Ok(PortInst { effs, layer, k, place, atoms, degs: degs.to_vec() })
}

/// The pure part of [`port_next`]: the place of the next unit, no mask.
pub fn port_place(site: &str, layer: u32, k: usize) -> Result<PortPlace, String> {
    let list = port_list_of(layer);
    PORT.with(|m| -> Result<PortPlace, String> {
        let mut m = m.borrow_mut();
        let st = m.entry(layer).or_insert_with(|| {
            if layer == HEAD_PORT_LAYER {
                PortLayer { inst: HEAD_INST0, q: HEAD_Q0, ..Default::default() }
            } else {
                PortLayer::default()
            }
        });
        let sched = SCHED.with(|s| s.borrow().contains_key(&layer));
        while st.pos < list.len() && list[st.pos].0 != site && list[st.pos].2 {
            if sched {
                return Err(format!("{NAME_ABSENT_UNIT}: layer {layer} unit {} {} (called {site})", st.inst, list[st.pos].0));
            }
            st.pos += 1;
        }
        match list.get(st.pos) {
            Some(&(name, atoms, _)) if name == site => {
                let p = PortPlace { inst: st.inst, first_round: st.rounds, first_q: st.q };
                if let Some(sh) = sched_unit(layer, st.inst).filter(|_| sched) {
                    if sh.site != site || sh.degs.len() != k || sh.first_round != st.rounds {
                        return Err(format!(
                            "{NAME_SHAPE_MISMATCH}: layer {layer} unit {} {site} k {k} round {}, schedule {} k {} round {}",
                            st.inst, st.rounds, sh.site, sh.degs.len(), sh.first_round
                        ));
                    }
                }
                st.sites.push(name);
                st.pos += 1;
                st.inst += 1;
                st.rounds += k as u64;
                st.q += atoms;
                Ok(p)
            }
            other => Err(format!("port schedule order: layer {layer} unit {} is {other:?}, called {site}", st.inst)),
        }
    })
}

/// The scalar-group terms of 1 port closing (C1, DEV draft). ASSUMED draft statements:
/// P-CLAIM-91 (D14 scalar group: 1 aligned 4-cell group per masked atom, point
/// (X/(1+X), X^2/(1+X^2)), coefficient c_claim (1+X)(1+X^2)); P-CLAIM-84 (S_O numbering,
/// ports first). The home-scalar case is PROPOSED (d0 :176). The S_O offset q is OWED (no d0
/// line, :177-178): group `q = first_q + g` at `scal_group_cell`. MULTIPLIED form (d0 :182-191):
/// `c_claim = weight * kappa(r_t)`, `weight` = the public weight of the scalar in the closing's
/// check equation, eps included (never divided out); `t = group_coord(k, g)`, `kappa(Y) =
/// Y (1 - Y)`. The D20 data term on oracles 1 to 3 is the caller's (layer-lin owner), not built here.
/// `atoms` is the number of masked atoms of the unit; `weight` is 1 only if the closing check
/// has no eps factor on the scalar.
pub fn port_scalar_terms(
    cl: &PortClosing,
    atoms: usize,
    log_n: u32,
    weight: E,
    oracle: u32,
) -> Result<Vec<zkml_reduction::fasr_next::msc::LinTerm<E>>, String> {
    use zkml_reduction::skel::mask_slot::{oend_scal_cell, OEND_SCAL_CELLS};
    if oracle != 1 && oracle != 6 {
        return Err(format!("port closing terms: scalar oracle {oracle} is not 1 (layer slot) or 6 (O_end slot)"));
    }
    use ark_ff::{Field, One};
    use zkml_reduction::fasr_next::field::ChallengeField;
    use zkml_reduction::skel::mask_slot::scal_group_cell;
    use zkml_reduction::skel::msc_prove::group_coord;
    if E::DEGREE != 3 {
        return Err("port closing terms: masked forms are GF(p^3) only (build with field_k3)".into());
    }
    if cl.point.len() != cl.k {
        return Err(format!("port closing: point has {} coordinates, unit has {} rounds", cl.point.len(), cl.k));
    }
    let one = E::one();
    let x = E::basis(1);
    let x2 = x * x;
    let z1 = x * (one + x).inverse().ok_or("port closing: 1 + X not invertible")?;
    let z2 = x2 * (one + x2).inverse().ok_or("port closing: 1 + X^2 not invertible")?;
    let tail = (one + x) * (one + x2);
    (0..atoms)
        .map(|g| {
            let t = group_coord(cl.k, g)?;
            let r = cl.point[t];
            let kappa = r * (one - r);
            Ok(zkml_reduction::fasr_next::msc::LinTerm {
                oracle,
                offset: {
                    let q = (cl.place.first_q as u64) + g as u64;
                    if oracle == 6 { oend_scal_cell(OEND_SCAL_CELLS, q, 0)? } else { scal_group_cell(log_n, q) }
                },
                log_size: 2,
                point: vec![z1, z2],
                coef: weight * kappa * tail,
            })
        })
        .collect()
}

/// Record the closing of 1 finished port unit in the layer's T2 sink.
pub fn port_finish(it: &PortInst, eps: E, mu_t: E, point: &[E], finals: &[E], v: E) -> Result<(), String> {
    if finals.len() != it.atoms as usize {
        return Err(format!("port closing: unit {} has {} finals, {} given (every final is bound)", it.place.inst, it.atoms, finals.len()));
    }
    let _ = mu_t; // goes to the wire field (MV2a), not to the closing
    PORT.with(|m| -> Result<(), String> {
        let mut m = m.borrow_mut();
        let st = m.get_mut(&it.layer).ok_or("port schedule: layer not started")?;
        st.done.push(PortClosing { layer: it.layer, place: it.place, k: it.k, eps, point: point.to_vec(), finals: finals.to_vec(), v, degs: it.degs.clone() });
        Ok(())
    })
}

thread_local! {
    static PHI: RefCell<std::collections::HashMap<(u32, u32), E>> = RefCell::new(Default::default());
}

/// Record phi(point, finals) of a finished unit, from the arm's public operands (public value).
pub fn port_phi_set(it: &PortInst, phi: E) {
    PHI.with(|m| m.borrow_mut().insert((it.layer, it.place.inst), phi));
}

/// phi of a closing, taken once; refused by name if its arm recorded none.
pub fn port_phi_take(c: &PortClosing) -> Result<E, String> {
    PHI.with(|m| m.borrow_mut().remove(&(c.layer, c.place.inst)))
        .ok_or_else(|| format!("port closing: unit {} of layer {} has no phi recorded by its arm", c.place.inst, c.layer))
}

/// Drop the recorded phi values of `layer` (an aborted attempt).
pub fn port_phi_clear(layer: u32) {
    PHI.with(|m| m.borrow_mut().retain(|k, _| k.0 != layer));
}

// ---- Head form A: the closing claims and the mask cells of the head units (Z2-B) ----

fn ceil_log2_u(x: u64) -> usize {
    x.next_power_of_two().trailing_zeros() as usize
}

/// Rounds of each masked head unit in wire order, from the public layout (the same `k` the
/// verifier reads off the batch arity): the logit-row batch `17 + 1 + 3 + pad`, the row-scale
/// batch `ceil_log2(seq) + ceil_log2(2 L + 1) + pad`.
pub fn head_unit_ks(seq: u32, layers: u32) -> Result<Vec<(&'static str, usize)>, String> {
    use zkml_reduction::fasr_next::c2p_verify::v4::{n_pad_vars_logit, n_pad_vars_rowscale};
    // the byte filter first: no head site masked (0xF4 and every other byte) reads no layout
    if head_masked_sites().is_empty() {
        return Ok(Vec::new());
    }
    let shape = (1, seq, layers);
    let pad_l = n_pad_vars_logit(shape).ok_or_else(|| format!("head units: PE{shape:?} is not a mode-7 layout"))? as usize;
    let pad_r = n_pad_vars_rowscale(shape).ok_or_else(|| format!("head units: PE{shape:?} is not a mode-7 layout"))? as usize;
    let k_logit = 17 + 1 + 3 + pad_l;
    let k_rows = ceil_log2_u(seq as u64) + ceil_log2_u(2 * layers as u64 + 1) + pad_r;
    Ok(head_masked_sites().into_iter().map(|s| (s, if s == HEAD_SITE_LOGIT { k_logit } else { k_rows })).collect())
}

/// D10 degrees of a head unit: 1 masked atom, the last round raised to 3.
pub fn head_degs(k: usize) -> Vec<usize> {
    let mut v = vec![2; k];
    if let Some(l) = v.last_mut() {
        *l = 3;
    }
    v
}

/// The scalar-group term the joined claim of the head unit at `site` gets (E-32 4.2): the
/// closing of the unit that just ran, at the home scalar cell of its group, coefficient
/// `kappa(r_t) (1 + X)(1 + X^2)`. `None` when the site is no masked head unit at this byte.
/// Refused by name: no closing for the site, or a value that is not the unit's masked final.
pub fn head_final_term(site: &str, value: E) -> Result<Option<LinTerm<E>>, String> {
    if !head_masked_sites().contains(&site) {
        return Ok(None);
    }
    let geo = head_geo()?;
    PORT.with(|m| -> Result<Option<LinTerm<E>>, String> {
        let m = m.borrow();
        let st = m.get(&HEAD_PORT_LAYER).ok_or_else(|| format!("head unit {site}: no head port unit ran"))?;
        let (Some(c), Some(&last)) = (st.done.last(), st.sites.last()) else {
            return Err(format!("head unit {site}: no closing"));
        };
        if last != site || c.finals.len() != 1 || c.finals[0] != value {
            return Err(format!("head unit {site}: the last closing is {last}, or its final is not the joined value"));
        }
        let end: u64 = st.done.iter().map(|x| x.k as u64).sum();
        let mut t = port_scalar_terms(c, 1, 0, E::one(), 6)?.pop().ok_or("head unit: scalar term")?;
        t.offset = geo.scal_cell(end, c.place.first_q as u64, 0)?;
        Ok(Some(t))
    })
}

/// End of the head port space: 1 sigma claim per masked head unit, `v - eps phi` on the round
/// blocks at the head frame of oracle 6 (the twin of the verifier's `head_a::sigma_claim`, written
/// from the closing of the prover). Empty when no head site is masked. Refused by name: a required
/// unit that did not run.
pub fn head_sigma_claims() -> Result<Vec<LinClaim<E>>, String> {
    let sites = head_masked_sites();
    if sites.is_empty() {
        return Ok(Vec::new());
    }
    if !port_layer(HEAD_PORT_LAYER) {
        if port_list_of(HEAD_PORT_LAYER).iter().any(|x| !x.2) {
            return Err("head port space: a required masked head unit did not run".into());
        }
        return Ok(Vec::new());
    }
    let geo = head_geo()?;
    let (done, _) = port_layer_end_formb(HEAD_PORT_LAYER)?;
    done.iter()
        .map(|c| {
            let mut terms = Vec::new();
            for (j, g) in c.point.iter().enumerate() {
                let at = geo.round_cell(c.place.first_round, j as u64);
                let mut t = zkml_reduction::resident::reduce::masked_port::round_block(*g, c.degs[j], at)?;
                for x in t.iter_mut() {
                    x.oracle = 6;
                }
                terms.extend(t);
            }
            let phi = port_phi_take(c)?;
            Ok(LinClaim { terms, value: c.v - c.eps * phi }.canonical())
        })
        .collect()
}

/// Home scalar key `(mask space, group q)` of atom `atom` of the unit placed at `place` of `layer`.
/// The prover's home scalar (`port_home_scalar`) and the committed scalar cell
/// ([`head_scalar_key`]) both read this space: a head unit is in the O_end space 0, never in
/// `layer_space(HEAD_PORT_LAYER)`.
pub fn home_scalar_key(layer: u32, place: &PortPlace, atom: u32) -> Result<(u32, u32), String> {
    let q = place.first_q.checked_add(atom).ok_or("home scalar: q overflow")?;
    Ok((port_space(layer), q))
}

/// Key `(space, q)` of the committed home scalar group of masked head unit `u` (wire order).
pub fn head_scalar_key(u: u32) -> (u32, u32) {
    (port_space(HEAD_PORT_LAYER), HEAD_Q0 + u)
}

/// Cells of the O_end MSC slot buffer the head units need: the whole slot of the head frame, so
/// the buffer is allocated once ([`mask_slot_cells`]). `None` when no head site is masked.
pub fn head_slot_cells(seq: u32, layers: u32) -> Result<Option<usize>, String> {
    if head_unit_ks(seq, layers)?.is_empty() {
        return Ok(None);
    }
    usize::try_from(head_geo()?.cells).map(Some).map_err(|_| "head frame: slot size".to_string())
}

/// The place of each masked head unit in the head frame that the commitment holds (wire order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HeadFrameUnit {
    pub site: &'static str,
    pub k: usize,
    pub place: PortPlace,
}

/// The head frame from the public unit list: instance `HEAD_INST0 + u`, first round = the rounds
/// of the earlier units, first home scalar `HEAD_Q0 + u`. Pure.
pub fn head_frame_plan(ks: &[(&'static str, usize)]) -> Vec<HeadFrameUnit> {
    let mut first = 0u64;
    ks.iter()
        .enumerate()
        .map(|(u, &(site, k))| {
            let place = PortPlace { inst: HEAD_INST0 + u as u32, first_round: first, first_q: HEAD_Q0 + u as u32 };
            first += k as u64;
            HeadFrameUnit { site, k, place }
        })
        .collect()
}

thread_local! {
    /// The head frame of the oracle 6 commitment of this proof (set by [`head_fill_cells`], cleared
    /// by [`begin`]): what the head arms are checked against.
    static HEAD_FRAME: RefCell<Option<Vec<HeadFrameUnit>>> = const { RefCell::new(None) };
}

/// Refused by name: a head arm that differs from the committed head frame.
pub const NAME_HEAD_ARM_MISMATCH: &str = "head port unit: arm differs from the committed head frame";

/// Replaces `register_port_unit` for the head units (R-201): a head unit has no layer slot and
/// no P0 schedule, so its arm is checked against the frame that [`head_fill_cells`] committed:
/// the site is in the frame, `k` equals the committed `k`, the place (instance, first round,
/// first scalar) equals the committed place and the degrees are the D10 table of that `k`.
/// Fails closed when no head frame was committed.
pub fn check_head_unit(site: &str, k: usize, place: &PortPlace, degs: &[usize]) -> Result<(), String> {
    HEAD_FRAME.with(|f| {
        let f = f.borrow();
        let plan = f.as_ref().ok_or_else(|| format!("{NAME_HEAD_ARM_MISMATCH}: no head frame was committed (unit {site})"))?;
        let u = plan.iter().find(|u| u.site == site).ok_or_else(|| format!("{NAME_HEAD_ARM_MISMATCH}: {site} is not in the committed frame"))?;
        if u.k != k || u.place != *place || degs != head_degs(k).as_slice() {
            return Err(format!(
                "{NAME_HEAD_ARM_MISMATCH}: {site} arm k {k} at {place:?} degrees {degs:?}, committed k {} at {:?}",
                u.k, u.place
            ));
        }
        Ok(())
    })
}

/// The head mask cells of oracle 6 for the commitment (E-32 1.4, 1.5): the round blocks of each
/// masked head unit at the head frame (stride 16) and its home scalar group at the top-relative
/// scalar region, written into the slot buffer `cells` (exactly the whole slot, allocated once
/// by [`mask_slot_cells`]). From the seed only, never from the transcript. SECRET-class host
/// copy: every raw word buffer is a [`HostSecret`], zeroed when it drops (also on an early `?`
/// return and on a panic); the caller's `cells` is one too. No-op when no head site is masked.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub fn head_slot_fill(seq: u32, layers: u32, cells: &mut [u64]) -> Result<(), String> {
    let ks = head_unit_ks(seq, layers)?;
    if ks.is_empty() {
        return Ok(());
    }
    let seed = crate::skel::attempt::seed()?;
    head_fill_cells(
        &ks,
        layers,
        cells,
        |u, nw| seed.msc_masks_in(0, HEAD_INST0 + u, 0, nw).map_err(|e| format!("head masks: {e:?}")),
        |u| {
            let (space, q) = head_scalar_key(u);
            seed.scal_words(space, q, 1).map_err(|e| format!("head scalar: {e:?}"))
        },
    )
}

/// The device-free core of [`head_slot_fill`]: `masks(u, n)` gives the `n` mask words of unit `u`
/// and `scal(u)` its 4 home scalar words (both Secret-class; each is held in a [`HostSecret`]).
pub fn head_fill_cells(
    ks: &[(&'static str, usize)],
    layers: u32,
    cells: &mut [u64],
    mut masks: impl FnMut(u32, usize) -> Result<Vec<u64>, String>,
    mut scal: impl FnMut(u32) -> Result<Vec<u64>, String>,
) -> Result<(), String> {
    use zkml_reduction::skel::msc_prove::{cell_in_block, mask_counter};
    if ks.is_empty() {
        return Ok(());
    }
    let n_weight = ST.with(|s| s.borrow().as_ref().map(|st| st.ks.len())).unwrap_or_else(|| schedule_ks(layers).len());
    if n_weight as u64 > HEAD_INST0 as u64 {
        return Err(format!("head units: instance {HEAD_INST0} is taken by the weight schedule of {layers} layers"));
    }
    let geo = head_geo()?;
    let total: u64 = ks.iter().map(|x| x.1 as u64).sum();
    geo.scal_cell(total, HEAD_Q0 as u64 + ks.len() as u64 - 1, 3)?;
    if cells.len() as u64 != geo.cells {
        return Err(format!("head units: the slot buffer has {} cells, the MSC slot {}", cells.len(), geo.cells));
    }
    HEAD_FRAME.with(|f| *f.borrow_mut() = Some(head_frame_plan(ks)));
    let mut first = 0u64;
    for (u, &(_, k)) in ks.iter().enumerate() {
        let degs = head_degs(k);
        let nw = port_mask_words(&degs)?;
        let words = HostSecret::new(masks(u as u32, nw)?);
        if words.len() != nw {
            return Err(format!("head masks: {} words, unit {u} wants {nw}", words.len()));
        }
        for (j, &d) in degs.iter().enumerate() {
            let at = (geo.round_cell(first, j as u64) - geo.base) as usize;
            for e in 0..=d {
                for t in 0..3 {
                    cells[at + cell_in_block(d, e, t)?] = words[mask_counter(&degs, j, e, t)? as usize];
                }
            }
        }
        let sw = HostSecret::new(scal(u as u32)?);
        if sw.len() < 4 {
            return Err(format!("head scalar: {} words, 4 wanted", sw.len()));
        }
        let at = (geo.scal_cell(total, HEAD_Q0 as u64 + u as u64, 0)? - geo.base) as usize;
        cells[at..at + 4].copy_from_slice(&sw[..4]);
        first += k as u64;
    }
    Ok(())
}

/// True once a port unit of `layer` ran (the layer has a port schedule to close).
pub fn port_layer(layer: u32) -> bool {
    PORT.with(|m| m.borrow().contains_key(&layer))
}

thread_local! {
    static CUR_LAYER: std::cell::Cell<Option<u32>> = const { std::cell::Cell::new(None) };
}

/// The layer driver names the layer it proves; port units read it (never the open map).
pub fn set_cur_layer(layer: Option<u32>) {
    CUR_LAYER.with(|c| c.set(layer));
}

/// Layer the driver set. Refused by name if none; refused if a port layer is open and differs.
pub fn take_cur_layer() -> Option<u32> {
    CUR_LAYER.with(|c| c.take())
}
pub fn no_layer_current() -> bool {
    CUR_LAYER.with(|c| c.get()).is_none()
}
pub fn cur_layer() -> Result<u32, String> {
    let l = CUR_LAYER.with(|c| c.get()).ok_or("port layer: the layer driver set no current layer")?;
    // The head port space opens at its 1st unit and stays open to O_end, across every layer. It is a space of
    // its own, so a layer unit does not read it as an open layer. Any other open layer still refuses.
    let open: Vec<u32> =
        PORT.with(|m| m.borrow().keys().copied().filter(|&k| l == HEAD_PORT_LAYER || k != HEAD_PORT_LAYER).collect());
    if let [o] = open[..] {
        if o != l {
            return Err(format!("port layer: current layer {l} but layer {o} has the open port units"));
        }
    }
    Ok(l)
}

/// Layer of the open port unit: the one layer with a started port schedule.
/// Refused by name if none is open or more than 1 is open.
pub fn open_port_layer() -> Result<u32, String> {
    PORT.with(|m| {
        let m = m.borrow();
        let mut k = m.keys();
        match (k.next(), k.next()) {
            (Some(&l), None) => Ok(l),
            (None, _) => Err("port layer: no open port unit".into()),
            (Some(_), Some(_)) => Err(format!("port layer: {} port layers open, expected 1", m.len())),
        }
    })
}

/// End of the port part of `layer`: refused by name if a non-optional unit was not run.
/// Returns the closings in list order (for the layer's T2) and clears the layer.
pub fn port_layer_end(layer: u32) -> Result<Vec<PortClosing>, String> {
    port_layer_end_formb(layer).map(|x| x.0)
}

/// [`port_layer_end`] plus the form (b) edges of the layer.
pub fn port_layer_end_formb(layer: u32) -> Result<(Vec<PortClosing>, PortEdges), String> {
    let list = port_list_of(layer);
    PORT.with(|m| -> Result<(Vec<PortClosing>, PortEdges), String> {
        let st = m.borrow_mut().remove(&layer).ok_or("port schedule: layer not started")?;
        if list[st.pos..].iter().any(|x| !x.2) {
            return Err(format!("port schedule: layer {layer} ended after {} of the units", st.inst));
        }
        if SCHED.with(|s| s.borrow_mut().remove(&layer)).is_some() && st.pos < list.len() {
            return Err(format!("{NAME_ABSENT_UNIT}: layer {layer} ended at unit {} {}", st.inst, list[st.pos].0));
        }
        let mut e = st.edges;
        e.sites = st.sites;
        Ok((st.done, e))
    })
}

/// Form (b) of P-PROOF-481, class B: a masked final read as the input claim of a masked port
/// unit of the same layer (source site, final index, receiving site). Closed list; class C
/// (into a weight matmul) is not in it and keeps the named refusal of the column term.
pub const FORMB_EDGES: [(&str, usize, &str); 7] = [
    ("scores_mm", 0, "q_join"),
    ("scores_mm", 1, "k_batch"),
    ("av_mm", 1, "v_batch"),
    ("normed_wide_join", 0, "mlp_norm"),
    ("normed_batch", 0, "mlp_norm"),
    ("mlp_norm", 0, "x2_batch"),
    ("n1_norm", 0, "x_batch"),
];
/// Class B finals of 1 layer with every optional unit present at 1B: 128 + 128 + 32 + 3.
/// [`formb_b_per_layer`] follows the head shape in force: `9 n_q + 3` (39 at Nano, B14).
pub const FORMB_B_PER_LAYER: usize = 291;

/// Class B finals of 1 layer at the head shape in force: 291 at 1B, 39 at Nano.
pub fn formb_b_per_layer() -> usize {
    zkml_reduction::resident::reduce::masked_port::formb_b_per_layer_for(zkml_reduction::resident::reduce::masked_port::heads().0)
}
pub const NAME_EDGE_UNBOUND: &str = "form (b): a class B final is not bound by its receiving unit";
pub const NAME_EDGE_SITE: &str = "form (b): an edge outside the closed class B list";
pub const NAME_EDGE_COUNT: &str = "form (b): class B final count of the layer";

/// Form (b) edges of 1 layer: the bound source finals and, per receiving unit, its incoming
/// edges (source instance, final index, public weight alpha^i of the input claim).
#[derive(Clone, Debug, Default)]
pub struct PortEdges {
    pub sites: Vec<&'static str>,
    pub bound: Vec<(u32, usize)>,
    pub into: std::collections::BTreeMap<u32, Vec<(u32, usize, E)>>,
    /// C1a class A: (instance, final, clear value vf, fold weight w) of each clear final.
    pub clear: Vec<(u32, usize, E, E)>,
}

impl PortEdges {
    pub fn clear_of(&self, inst: u32, atom: usize) -> Option<(E, E)> {
        self.clear.iter().find(|x| (x.0, x.1) == (inst, atom)).map(|x| (x.2, x.3))
    }
    pub fn is_bound(&self, inst: u32, atom: usize) -> bool {
        self.bound.contains(&(inst, atom))
    }
    pub fn incoming(&self, inst: u32) -> &[(u32, usize, E)] {
        self.into.get(&inst).map_or(&[], |v| v.as_slice())
    }
}

/// Bind the inputs of receiving unit `it` at `dest` (form (b)): each input (claim value,
/// weight alpha^i) that equals an unbound masked final of a closed-list source of the layer
/// becomes 1 edge (first unbound match in list order). Returns the edge count; with 1 or
/// more the caller sets the input claim of the arm (`gpu_ntt::set_msc_input_claim`).
pub fn port_edges_in(it: &PortInst, dest: &str, inputs: &[(E, E)]) -> Result<usize, String> {
    // a head unit (Z2-B) has no form (b) edge: its inputs are the claims of the head proof
    if it.layer == HEAD_PORT_LAYER {
        return Ok(0);
    }
    PORT.with(|m| -> Result<usize, String> {
        let mut m = m.borrow_mut();
        let st = m.get_mut(&it.layer).ok_or("port schedule: layer not started")?;
        if st.sites.get(it.place.inst as usize) != Some(&dest) {
            return Err(format!("{NAME_EDGE_SITE}: unit {} is not {dest}", it.place.inst));
        }
        // By position, as the verifier (masked_port.rs bind_inputs): each listed edge into
        // this place reads input p and must equal the final a of its source place.
        let place = it.place.inst as usize;
        let mut got: Vec<(u32, usize, E)> = Vec::new();
        for &(s, a, _, p) in zkml_reduction::resident::reduce::masked_port::formb_edge_list_full().iter().filter(|x| x.2 == place) {
            let Some(&(value, w)) = inputs.get(p) else { continue };
            let src = st.done.iter().find(|c| c.place.inst as usize == s).filter(|_| s < place);
            let Some(c) = src.filter(|c| a < c.finals.len()) else {
                return Err(format!("{NAME_EDGE_SITE}: input {place}.{p} has no source final {s}.{a}"));
            };
            let used = st.edges.is_bound(c.place.inst, a) || st.edges.clear_of(c.place.inst, a).is_some();
            if used {
                return Err(format!("{NAME_EDGE_SITE}: final {s}.{a} is bound twice"));
            }
            if c.finals[a] != value {
                return Err(format!("{NAME_EDGE_SITE}: input {place}.{p} is not the final {s}.{a} of its tuple"));
            }
            got.push((c.place.inst, a, w));
        }
        let n = got.len();
        for &(i, a, _) in &got {
            st.edges.bound.push((i, a));
        }
        if n > 0 {
            st.edges.into.insert(it.place.inst, got);
        }
        Ok(n)
    })
}

/// The class B finals the layer must bind: every final of a closed-list source whose
/// receiving site ran (normed_batch.0 only when normed_wide_join is absent).
pub fn formb_expected(e: &PortEdges, closings: &[PortClosing]) -> Vec<(u32, usize)> {
    let has = |s: &str| e.sites.contains(&s);
    let mut out = Vec::new();
    for c in closings {
        let Some(&src) = e.sites.get(c.place.inst as usize) else { continue };
        for a in 0..c.finals.len() {
            let want = FORMB_EDGES.iter().any(|&(s, x, d)| s == src && x == a && has(d))
                && !(src == "normed_batch" && has("normed_wide_join"));
            if want {
                out.push((c.place.inst, a));
            }
        }
    }
    out
}

/// The site list of form (b) is closed: every expected class B final is bound exactly once
/// and nothing else is. Returns the count bound (291 in a full layer).
pub fn formb_check(e: &PortEdges, closings: &[PortClosing]) -> Result<usize, String> {
    let mut want = formb_expected(e, closings);
    let mut have = e.bound.clone();
    want.sort_unstable();
    have.sort_unstable();
    if let Some(x) = want.iter().find(|x| !have.contains(x)) {
        return Err(format!("{NAME_EDGE_UNBOUND}: unit {} final {}", x.0, x.1));
    }
    if have.len() != want.len() || have.windows(2).any(|w| w[0] == w[1]) {
        return Err(format!("{NAME_EDGE_SITE}: {} bound, {} expected", have.len(), want.len()));
    }
    let n_in: usize = e.into.values().map(Vec::len).sum();
    if n_in != have.len() {
        return Err(format!("{NAME_EDGE_SITE}: {n_in} incoming edges for {} bound finals", have.len()));
    }
    Ok(have.len())
}

/// C1a clear finals of a listed site, ascending, by the verifier's closed list in force.
pub fn vf_atoms(site: &str) -> Vec<usize> {
    zkml_reduction::resident::reduce::masked_port::vf_atoms(site)
}
pub const NAME_VF_COUNT: &str = "C1a clear class A and C final list of the layer";

/// Record final `atom` of unit `it` as clear: value `vf`, fold weight `w` (alpha^(atom + 1)).
pub fn port_clear_set(it: &PortInst, atom: usize, vf: E, w: E) -> Result<(), String> {
    PORT.with(|m| -> Result<(), String> {
        let mut m = m.borrow_mut();
        let st = m.get_mut(&it.layer).ok_or("port schedule: layer not started")?;
        let inst = it.place.inst;
        if atom >= it.atoms as usize || st.edges.is_bound(inst, atom) || st.edges.clear_of(inst, atom).is_some() {
            return Err(format!("{NAME_VF_COUNT}: unit {inst} final {atom} is bound, set twice or out of range"));
        }
        st.edges.clear.push((inst, atom, vf, w));
        Ok(())
    })
}

/// The class A list is closed: per listed site every unit has its clear final, nothing
/// else is clear, and a full layer holds 85. Returns the count.
pub fn vf_check(e: &PortEdges, closings: &[PortClosing]) -> Result<usize, String> {
    let site_of = |inst: u32| e.sites.get(inst as usize).copied();
    let mut n = 0;
    for c in closings {
        let want = site_of(c.place.inst).map(vf_atoms).unwrap_or_default();
        for a in 0..c.finals.len() {
            let clear = e.clear_of(c.place.inst, a).is_some();
            if clear != want.contains(&a) {
                return Err(format!("{NAME_VF_COUNT}: unit {} ({:?}) final {a} clear {clear}", c.place.inst, site_of(c.place.inst)));
            }
            n += usize::from(clear);
        }
    }
    if n != e.clear.len() {
        return Err(format!("{NAME_VF_COUNT}: {} recorded, {n} on closings", e.clear.len()));
    }
    Ok(n)
}

#[cfg(test)]
mod port_schedule_tests {
    #[cfg(feature = "field_k3")]
    #[test]
    fn scalar_terms_use_the_multiplied_form() {
        use super::{port_scalar_terms, PortClosing, PortPlace};
        use ark_ff::One;
        use zkml_reduction::fasr_next::field::ChallengeField;
        use zkml_reduction::goldilocks::Ext as E;
        let pt: Vec<E> = (0..3).map(|i| E::basis(1) * E::from_base(2u64.into()) + E::from_base((i as u64 + 3).into())).collect();
        let cl = |eps: E| PortClosing {
            layer: 0,
            place: PortPlace { inst: 0, first_round: 0, first_q: 5 },
            k: 3,
            eps,
            point: pt.clone(),
            finals: vec![E::one()],
            v: E::one(),
            degs: vec![2; 3],
        };
        let eps = E::from_base(7u64.into());
        let w1 = port_scalar_terms(&cl(eps), 2, 31, eps, 1).unwrap();
        let w0 = port_scalar_terms(&cl(eps), 2, 31, E::one(), 1).unwrap();
        assert_eq!(w1.len(), 2);
        assert_eq!((w1[0].log_size, w1[0].point.len(), w1[0].oracle), (2, 2, 1));
        assert_eq!(w1[1].offset - w1[0].offset, 4);
        assert!(w1[0].coef != w0[0].coef); // control: the weight enters the coefficient
        assert_eq!(w1[0].coef, w0[0].coef * eps);
        let r = pt[2];
        let x = E::basis(1);
        assert_eq!(w0[0].coef, r * (E::one() - r) * (E::one() + x) * (E::one() + x * x)); // g=0 -> t=k-1
        assert!(port_scalar_terms(&cl(eps), 4, 31, eps, 1).unwrap_err().contains("no fresh coordinate"));
        // oracle 6: a head scalar at the O_end scalar cell, same coefficient; other oracles refused
        let h = port_scalar_terms(&cl(eps), 2, 31, E::one(), 6).unwrap();
        assert_eq!((h[0].oracle, h[0].coef), (6, w0[0].coef));
        assert_eq!(h[0].offset, zkml_reduction::skel::mask_slot::oend_scal_cell(2_156, 5, 0).unwrap());
        assert_eq!(h[1].offset - h[0].offset, 4);
        assert!(h[0].offset != w0[0].offset);
        assert!(port_scalar_terms(&cl(eps), 2, 31, E::one(), 2).unwrap_err().contains("scalar oracle 2"));
    }

    #[cfg(not(feature = "field_k3"))]
    #[test]
    fn scalar_terms_refuse_gf2() {
        use super::{port_scalar_terms, PortClosing, PortPlace};
        use ark_ff::One;
        use zkml_reduction::goldilocks::Ext as E;
        let cl = PortClosing {
            layer: 0,
            place: PortPlace { inst: 0, first_round: 0, first_q: 0 },
            k: 1,
            eps: E::one(),
            point: vec![E::one()],
            finals: vec![E::one()],
            v: E::one(),
            degs: vec![2],
        };
        assert!(port_scalar_terms(&cl, 1, 31, E::one(), 1).unwrap_err().contains("GF(p^3) only"));
    }

    #[test]
    fn port_words_follow_the_degree_table() {
        use super::{port_effs, port_mask_words};
        assert_eq!(port_mask_words(&[2, 2, 2]).unwrap(), 27);
        assert_eq!(port_mask_words(&[2, 2, 3]).unwrap(), 30); // raised last round: 9k + 3
        assert!(port_mask_words(&[]).is_err() && port_mask_words(&[2, 8]).is_err());
        let w: Vec<u64> = (0..30).collect();
        let e = port_effs(&w, &[2, 2, 3]).unwrap();
        assert_eq!((e[0].len(), e[1].len(), e[2].len()), (3, 3, 4));
        assert!(port_effs(&w[..27], &[2, 2, 3]).is_err());
        let a = port_effs(&w[..27], &[2, 2, 2]).unwrap();
        assert!(a[0] != a[1] && a[2] == e[2][..3].to_vec()); // same words, same low coefficients
    }

    use super::*;

    #[test]
    fn the_list_has_256_units_and_417_scalars() {
        let l = port_layer_list();
        assert_eq!(l.len() as u32, PORT_UNITS_PER_LAYER);
        assert_eq!(l.iter().map(|x| x.1).sum::<u32>(), PORT_SCALARS_PER_LAYER);
    }

    // D7a presence (P-CLAIM-84, P-CLAIM-91 assumed). The deciding value of each optional unit
    // is a statement or arm value, never W or the input (verifier cites):
    //   normed_wide_join: mlp/sound.rs:1726-1742 (edge on and wide_claims.len() > 1);
    //   q_join: attn/sound.rs:1397 (verify_join_extra, 1 + extras count);
    //   k_batch, v_batch: attn/sound.rs:882-893 verify_join_claims (claims.len() > 1).
    // `port_layer_list` and `port_place` take no W: presence is the arm's `port_next` calls.
    fn place_layer(layer: u32, k: usize, skip: &[&str]) -> (u32, u32) {
        let (mut units, mut scalars) = (0, 0);
        for (site, atoms, _) in port_layer_list() {
            if skip.contains(&site) {
                continue;
            }
            port_place(site, layer, k).unwrap();
            units += 1;
            scalars += atoms;
        }
        port_layer_end(layer).unwrap();
        (units, scalars)
    }

    #[test]
    fn open_port_layer_is_the_one_open_layer_or_refused_by_name() {
        let _ = (3u32..9).for_each(|l| {
            let _ = port_layer_end(l);
        });
        let e = open_port_layer().unwrap_err();
        assert!(e.contains("no open port unit"), "{e}");
        port_place("swiglu", 5, 2).unwrap();
        assert_eq!(open_port_layer().unwrap(), 5);
        port_place("swiglu", 6, 2).unwrap();
        let e = open_port_layer().unwrap_err();
        assert!(e.contains("2 port layers open"), "{e}");
        let _ = port_layer_end(5);
        assert_eq!(open_port_layer().unwrap(), 6);
        let _ = port_layer_end(6);
        assert!(open_port_layer().is_err());
    }

    #[test]
    fn presence_does_not_move_with_w_but_moves_with_the_arm() {
        // W enters only through `k` (rounds) and the layer: a different W shape at a fixed
        // statement leaves the units and scalars as they were.
        let a = place_layer(21, 3, &[]);
        let b = place_layer(22, 11, &[]);
        assert_eq!(a, (PORT_UNITS_PER_LAYER, PORT_SCALARS_PER_LAYER));
        assert_eq!(a, b);
        // Control: an arm flag change (the edge off, joins single-claim) moves both counts.
        let c = place_layer(23, 3, &["normed_wide_join"]);
        assert_eq!(c, (255, 417 - 1), "normed_wide_join has 1 atom");
        assert!(c.0 != a.0 && c.1 != a.1, "both counts move");
        let d = place_layer(24, 3, &["q_join", "k_batch", "v_batch"]);
        assert_eq!(d, (256 - 32 - 16, 417 - 32 - 16));
    }

    #[test]
    fn finals_per_layer_is_the_route_scalar_count() {
        // the 0xF4 partition count is a verifier constant, never read from a proof
        use zkml_reduction::resident::reduce::masked_port as mp;
        let n = mp::finals_per_layer();
        assert_eq!((n, PORT_SCALARS_PER_LAYER as usize, mp::FINALS_PER_LAYER), (417, 417, 417));
    }

    #[test]
    fn order_is_checked_and_places_add_up() {
        let l = port_layer_list();
        assert!(port_place("x2_batch", 7, 3).is_err(), "swiglu is first");
        assert!(port_layer_end(7).is_err(), "ended early");
        let (mut rounds, mut q) = (0u64, 0u32);
        for (i, (site, atoms, _)) in l.iter().enumerate() {
            if *site == "q_join" && i % 2 == 0 {
                continue; // an optional unit absent: skipped without a number
            }
            let p = port_place(site, 9, 5).unwrap();
            assert_eq!((p.first_round, p.first_q), (rounds, q));
            rounds += 5;
            q += atoms;
        }
        assert!(port_place("swiglu", 9, 5).is_err(), "list is over");
        assert!(port_layer_end(9).is_ok());
        assert!(port_layer_end(9).is_err(), "layer cleared");
    }

    #[test]
    fn a_skipped_required_unit_is_refused() {
        port_place("swiglu", 11, 1).unwrap();
        assert!(port_place("mlp_norm", 11, 1).is_err(), "normed_batch is required");
    }
}

/// Part F switch on SB14[8]: STDEV's helper (zkml-verifier fasr_next), never an env flag alone.
pub fn is_part_f(stmt: &[u8]) -> bool {
    stmt.get(8).is_some_and(|&b| zkml_verifier::fasr_next::is_part_f(b))
}

#[cfg(test)]
mod part_f_tests {
    use super::*;

    #[test]
    fn part_f_follows_the_statement_byte() {
        let mut sb = [0u8; 16];
        assert!(!is_part_f(&sb));
        sb[8] = zkml_verifier::fasr_next::STMT_DEV;
        assert!(is_part_f(&sb));
        sb[8] = zkml_verifier::fasr_next::STMT_DEV_C1B;
        assert!(is_part_f(&sb), "0xF5 (C1b) is Part F too");
        sb[8] = 0xF6;
        assert!(!is_part_f(&sb));
        sb[8] = 4;
        assert!(!is_part_f(&sb));
        assert!(!is_part_f(&sb[..8]));
        assert!(!is_part_f(&[]));
    }
}

#[cfg(all(test, feature = "c2p_test_seed", any(feature = "cuda", feature = "cuda_kernels")))]
mod device_redo_tests {
    use super::*;
    use zkml_reduction::skel::msc_prove::{cell_in_block, mask_counter, mask_value_in};
    use zkml_reduction::skel::mask_slot::{layer_space, R_B_START, ROUND_FRAME};

    /// End to end on the GPU: registered port units scatter into the main cells at their frames,
    /// equal the CPU reference value for value, a redo scatters the same cells, the layer end
    /// zeroes the window and drops the units (a scatter after it writes 0 units).
    #[test]
    fn device_scatter_layer_redo_equals_the_cpu_reference() {
        use crate::c2p_gpu::{MaskSlot, TestDeviceCells};
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
        let _s = crate::skel::attempt::test_serial();
        let _ = crate::skel::attempt::wipe();
        crate::skel::attempt::new_attempt();
        crate::skel::attempt::set_test_seed(key);
        let (log_n, layer) = (20u32, 7u32);
        let host = vec![0u64; 1 << log_n];
        let dev = TestDeviceCells::new(&host).expect("device cells");
        let cells = dev.ptr() as *mut u64;
        let window = || -> Vec<u64> {
            let s = unsafe { MaskSlot::borrowed(cells, SLOT_WINDOW) }.expect("window");
            s.read_for_test().expect("read")
        };
        ALLOW_UNSCHEDULED.with(|c| c.set(true));
        drop_layer(layer);
        let degs_of = |i: usize| -> Vec<usize> { (0..4).map(|j| 2 + (i + j) % 3).collect() };
        let (units, k) = (6usize, 4usize);
        for i in 0..units {
            let it = PortInst { effs: Default::default(), layer, k, atoms: 1, place: PortPlace { inst: i as u32, first_round: (i * k) as u64, first_q: 0 }, degs: vec![2; k] };
            register_port_unit(&it, &degs_of(i)).unwrap();
        }
        assert_eq!(layer_units(layer), units);
        let mut want = vec![0u64; SLOT_WINDOW as usize];
        let mut expect_cells = 0usize;
        for i in 0..units {
            let degs = degs_of(i);
            for (j, &d) in degs.iter().enumerate() {
                let base = (R_B_START + ROUND_FRAME * (i * k + j) as u64) as usize;
                for e in 0..=d {
                    for t in 0..3 {
                        let c = mask_counter(&degs, j, e, t).unwrap();
                        want[base + cell_in_block(d, e, t).unwrap()] = mask_value_in(&key, layer_space(layer), i as u32, c);
                        expect_cells += 1;
                    }
                }
            }
        }
        assert!(window().iter().all(|&w| w == 0), "control: window starts zero");
        // D2H probe: scatter, redo and layer end make 0 device-to-host copies; the read is the control.
        // Y2: no production path can write the slot without data_end (3-arg form is cfg(test)).
        // Y2 control: data that reaches the slot start is refused by name, nothing is written.
        let e = unsafe { scatter_layer_guarded(layer, cells, log_n, 1) }.expect_err("overlapping slot");
        assert!(e.contains("lies below the data end") && e.contains("overlap refused"), "{e}");
        assert!(window().iter().all(|&w| w == 0), "a refused scatter wrote cells");
        let d0 = crate::c2p_gpu::d2h_count_thread_for_test();
        let n = unsafe { scatter_layer_guarded(layer, cells, log_n, 0) }.expect("scatter");
        assert_eq!(n, units);
        let d1 = crate::c2p_gpu::d2h_count_thread_for_test();
        assert_eq!(d1 - d0, 0, "scatter_layer made a D2H copy");
        // The probe counts this thread only: a read on another thread (parallel tests) is not seen.
        let (cu, d_o) = (cells as usize, crate::c2p_gpu::d2h_count_thread_for_test());
        std::thread::spawn(move || {
            let s = unsafe { MaskSlot::borrowed(cu as *mut u64, SLOT_WINDOW) }.expect("window");
            s.read_for_test().expect("read")
        })
        .join()
        .unwrap();
        assert_eq!(crate::c2p_gpu::d2h_count_thread_for_test() - d_o, 0, "another thread's D2H leaked into the probe");
        let got = window();
        assert_eq!(crate::c2p_gpu::d2h_count_thread_for_test() - d1, 1, "control: the read makes 1 D2H and the probe sees it");
        assert!(got == want, "device window differs from the CPU reference");
        assert_eq!(got.iter().filter(|&&w| w != 0).count(), expect_cells, "cells written");
        // redo: same units, same cells
        let r0 = crate::c2p_gpu::d2h_count_thread_for_test();
        let n2 = unsafe { scatter_layer_guarded(layer, cells, log_n, 0) }.expect("redo");
        assert_eq!(n2, units);
        assert_eq!(crate::c2p_gpu::d2h_count_thread_for_test() - r0, 0, "redo made a D2H copy");
        assert!(window() == want, "redo wrote other cells");
        // layer end
        let c0 = crate::c2p_gpu::d2h_count_thread_for_test();
        unsafe { clear_layer(layer, cells, log_n) }.expect("clear");
        assert_eq!(crate::c2p_gpu::d2h_count_thread_for_test() - c0, 0, "clear_layer made a D2H copy");
        assert_eq!(layer_units(layer), 0);
        assert!(window().iter().all(|&w| w == 0), "window zero after the layer end");
        assert_eq!(unsafe { scatter_layer_guarded(layer, cells, log_n, 0) }.unwrap(), 0, "control: no units after the end");
        assert!(window().iter().all(|&w| w == 0));
    }

    /// Stop 12: the home scalar groups of a scheduled layer are written to R-S by the layer scatter and
    /// equal the seed's scalars, per site arm. Controls: a skipped scatter leaves 0 and the audit check
    /// FAILs; registered units that differ from the schedule refuse by name.
    #[test]
    fn home_scalar_cells_equal_the_seed_scalars_per_site() {
        use crate::c2p_gpu::{MaskSlot, TestDeviceCells};
        use zkml_reduction::skel::mask_slot::{layer_space, R_S_START};
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(11).wrapping_add(5));
        let _s = crate::skel::attempt::test_serial();
        let _ = crate::skel::attempt::wipe();
        crate::skel::attempt::new_attempt();
        crate::skel::attempt::set_test_seed(key);
        let (log_n, layer) = (20u32, 9u32);
        drop_layer(layer);
        let d = LayerDims { ns: 3, nm: 2, nd: 3, nf: 2 };
        assert_eq!(register_layer_schedule(layer, d).unwrap(), PORT_UNITS_PER_LAYER as usize);
        assert_eq!(layer_home_scalars(layer), Some(PORT_SCALARS_PER_LAYER));
        let host = vec![0u64; 1 << log_n];
        let dev = TestDeviceCells::new(&host).expect("device cells");
        let cells = dev.ptr() as *mut u64;
        let window = || -> Vec<u64> {
            let s = unsafe { MaskSlot::borrowed(cells, SLOT_WINDOW) }.expect("window");
            s.read_for_test().expect("read")
        };
        let seed = crate::skel::attempt::seed().expect("seed");
        let r_s = |w: &[u64], q: u32, t: u64| w[(R_S_START + 4 * q as u64 + t) as usize];
        let words = seed.scal_words(layer_space(layer), 0, PORT_SCALARS_PER_LAYER).expect("scal words");
        let list = port_layer_list();
        // identity of every home scalar cell with the seed scalar; returns the groups per site
        let identity = |w: &[u64]| -> Result<std::collections::BTreeMap<&'static str, u32>, String> {
            let (mut q, mut per_site) = (0u32, std::collections::BTreeMap::<&'static str, u32>::new());
            for (site, atoms, _) in &list {
                for a in 0..*atoms {
                    let m: Vec<u64> = (0..3).map(|t| r_s(w, q + a, t)).collect();
                    if m != words[4 * (q + a) as usize..4 * (q + a) as usize + 3].to_vec() || m.iter().all(|&x| x == 0) || r_s(w, q + a, 3) != 0 {
                        return Err(format!("{site} group {}: cell differs from the seed scalar", q + a));
                    }
                    *per_site.entry(*site).or_default() += 1;
                }
                q += atoms;
            }
            if q != PORT_SCALARS_PER_LAYER {
                return Err(format!("{q} groups"));
            }
            Ok(per_site)
        };
        // control: a scatter that never ran (the behaviour of 8c296433) leaves R-S zero: the
        // identity FAILs and the audit check reads FAIL
        crate::skel::mask_audit::reset();
        {
            let slot = unsafe { MaskSlot::borrowed(cells, SLOT_WINDOW) }.expect("slot");
            SKIP_HOME_SCALARS.with(|c| c.set(true));
            scatter_home_scalars(&seed, &slot, layer).expect("skip");
            SKIP_HOME_SCALARS.with(|c| c.set(false));
        }
        let w0 = window();
        assert!((0..PORT_SCALARS_PER_LAYER).all(|q| (0..4).all(|t| r_s(&w0, q, t) == 0)), "control: R-S starts zero");
        assert!(identity(&w0).unwrap_err().contains("differs from the seed scalar"), "control: skipped scatter must FAIL the identity");
        assert!(crate::skel::mask_audit::scalar_groups_check(PORT_SCALARS_PER_LAYER as u64, 0).is_err());
        // refusal by name: a registered unit missing from the schedule's list
        let gone = UNITS.with(|m| m.borrow_mut().remove(&(layer, KIND_ROUNDS, 3))).expect("unit 3");
        let e = unsafe { scatter_layer_guarded(layer, cells, log_n, 0) }.expect_err("count differs");
        assert!(e.contains(NAME_SCALAR_COUNT), "{e}");
        UNITS.with(|m| m.borrow_mut().insert((layer, KIND_ROUNDS, 3), gone));
        // the real path
        let n = unsafe { scatter_layer_guarded(layer, cells, log_n, 0) }.expect("scatter");
        assert_eq!(n, PORT_UNITS_PER_LAYER as usize);
        let got = window();
        let per_site = identity(&got).expect("identity with the patch");
        assert_eq!(per_site.len(), 15, "arm sites covered");
        // redo writes the same cells
        unsafe { scatter_layer_guarded(layer, cells, log_n, 0) }.expect("redo");
        assert!(window() == got, "redo wrote other cells");
        unsafe { clear_layer(layer, cells, log_n) }.expect("clear");
        assert_eq!(layer_home_scalars(layer), None);
    }

    /// Stop 12 condition (ii): the sigma claim of a receiving unit carries 1 edge term (source final
    /// group) and 1 fold term (own clear final group). The slot cell each term reads equals the seed
    /// scalar of that group. Control: the scalar scatter skipped (cfg(test) switch SKIP_HOME_SCALARS) FAILs the same check.
    #[test]
    fn claim_edge_and_fold_terms_read_the_seed_scalar_cells() {
        use crate::c2p_gpu::{MaskSlot, TestDeviceCells};
        use zkml_reduction::fasr_next::field::{ChallengeField, B};
        use zkml_reduction::skel::mask_slot::{layer_space, scal_group_cell, slot_base};
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(7).wrapping_add(3));
        let _s = crate::skel::attempt::test_serial();
        let _ = crate::skel::attempt::wipe();
        crate::skel::attempt::new_attempt();
        crate::skel::attempt::set_test_seed(key);
        let (log_n, layer, k) = (20u32, 8u32, 8usize);
        drop_layer(layer);
        let d = LayerDims { ns: 3, nm: 2, nd: 3, nf: 2 };
        register_layer_schedule(layer, d).unwrap();
        let list = port_layer_list();
        let e = |n: u64| <E as ChallengeField>::from_base(B::from(n)) + <E as ChallengeField>::basis(1) * <E as ChallengeField>::from_base(B::from(n + 3));
        let (a0, a1) = (list[0].1 as usize, list[1].1 as usize);
        let mk = |inst: u32, first_q: u32, n: usize| PortClosing {
            layer,
            place: PortPlace { inst, first_round: (inst as u64) * k as u64, first_q },
            k,
            eps: e(5 + inst as u64),
            point: (0..k).map(|j| e(20 + (inst as usize * k + j) as u64)).collect(),
            finals: vec![e(9); n],
            degs: vec![2; k],
            v: e(77),
        };
        let cl = vec![mk(0, 0, a0), mk(1, a0 as u32, a1)];
        let a_src = a0 - 1;
        let mut ed = PortEdges::default();
        ed.into.insert(1, vec![(0, a_src, e(3))]);
        ed.clear.push((1, 0, e(4), e(6)));
        let col = |c: &PortClosing, a: usize| -> Result<Vec<LinTerm<E>>, String> {
            Ok(vec![LinTerm { oracle: 1, offset: 16 * (c.place.inst as u64 * 64 + a as u64), log_size: 4, point: vec![e(1); 4], coef: e(1) }])
        };
        let lin = layer_lin_claims_formb(&cl, &ed, log_n, &|_| e(13), &col).expect("claims");
        check_layer_lin_formb(&cl, &ed, &lin).expect("shape");
        // sigma claim of unit 1: after unit 0's sigma claim and its scalar claims
        let at1 = 1 + a0;
        let sg = &lin[at1];
        let mut offs: Vec<u64> = sg.terms.iter().filter(|t| t.log_size == 2).map(|t| t.offset).collect();
        offs.sort();
        let mut want_q = [a_src as u64, a0 as u64];
        want_q.sort();
        let want_offs: Vec<u64> = want_q.iter().map(|&q| scal_group_cell(log_n, q)).collect();
        assert_eq!(offs, want_offs, "edge term on the source group, fold term on the own group 0");
        let host = vec![0u64; 1 << log_n];
        let dev = TestDeviceCells::new(&host).expect("device cells");
        let cells = dev.ptr() as *mut u64;
        let window = || -> Vec<u64> { unsafe { MaskSlot::borrowed(cells, SLOT_WINDOW) }.expect("window").read_for_test().expect("read") };
        let seed = crate::skel::attempt::seed().expect("seed");
        let words = seed.scal_words(layer_space(layer), 0, PORT_SCALARS_PER_LAYER).expect("scal words");
        let base = slot_base(log_n);
        let read = |w: &[u64]| -> Result<usize, String> {
            let mut n = 0;
            for &o in &offs {
                let (i, q) = ((o - base) as usize, ((o - scal_group_cell(log_n, 0)) / 4) as usize);
                if w[i..i + 3] != words[4 * q..4 * q + 3] || w[i..i + 3].iter().all(|&x| x == 0) || w[i + 3] != 0 {
                    return Err(format!("term cell of group {q} differs from the seed scalar"));
                }
                n += 1;
            }
            Ok(n)
        };
        SKIP_HOME_SCALARS.with(|c| c.set(true));
        unsafe { scatter_layer_guarded(layer, cells, log_n, 0) }.expect("scatter, scalars skipped");
        SKIP_HOME_SCALARS.with(|c| c.set(false));
        assert!(read(&window()).unwrap_err().contains("differs from the seed scalar"), "control: scalar scatter skipped must FAIL");
        unsafe { scatter_layer_guarded(layer, cells, log_n, 0) }.expect("scatter");
        assert_eq!(read(&window()), Ok(2), "edge term and fold term cells equal the seed scalars");
        unsafe { clear_layer(layer, cells, log_n) }.expect("clear");
    }

    /// Stop 12 cycle 4 (ii), production frame: 1 claim with an edge term AND a fold term, built
    /// by the prover claim builder and the verifier claim builder on a layer with a registered
    /// schedule; the scalar part is read from the frame the production scatter wrote. Err when
    /// the frame scalar part differs from eps*w/2^k*kappa*m_src + w*kappa*m_rcv.
    fn production_frame_edge_fold(skip: bool) -> Result<usize, String> {
        use crate::c2p_gpu::{MaskSlot, TestDeviceCells};
        use ark_ff::{Field, Zero};
        use zkml_reduction::fasr_next::field::{ChallengeField, B};
        use zkml_reduction::fasr_next::msc::{eval_term, CellSource};
        use zkml_reduction::resident::reduce::masked_port as mp;
        use zkml_reduction::skel::mask_slot::{layer_space, scal_group_cell};
        struct Win(Vec<u64>);
        impl CellSource for Win {
            fn cell(&self, _o: u32, idx: u64) -> B {
                B::from(self.0.get(idx as usize).copied().unwrap_or(0))
            }
        }
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(11).wrapping_add(5));
        let _s = crate::skel::attempt::test_serial();
        let _ = crate::skel::attempt::wipe();
        crate::skel::attempt::new_attempt();
        crate::skel::attempt::set_test_seed(key);
        let (log_n, layer, k) = (20u32, 10u32, 4usize);
        drop_all();
        register_layer_schedule(layer, LayerDims { ns: 3, nm: 2, nd: 3, nf: 2 }).unwrap();
        let list = port_layer_list();
        let (a0, a1) = (list[0].1 as usize, list[1].1 as usize);
        assert_eq!((a0, a1), (2, 1), "swiglu has 2 atoms, normed_batch 1");
        let a_src = a0 - 1;
        let host = vec![0u64; 1 << log_n];
        let dev = TestDeviceCells::new(&host).expect("device cells");
        let cells = dev.ptr() as *mut u64;
        SKIP_HOME_SCALARS.with(|c| c.set(skip));
        let sc = unsafe { scatter_layer_guarded(layer, cells, log_n, 0) };
        SKIP_HOME_SCALARS.with(|c| c.set(false));
        assert_eq!(sc.expect("production scatter"), PORT_UNITS_PER_LAYER as usize);
        let win = unsafe { MaskSlot::borrowed(cells, SLOT_WINDOW) }.expect("window").read_for_test().expect("read");
        let seed = crate::skel::attempt::seed().expect("seed");
        let sw = seed.scal_words(layer_space(layer), 0, PORT_SCALARS_PER_LAYER).expect("scal words");
        let m = |q: usize| zkml_reduction::skel::msc_prove::scalar_from_words::<E>(&[sw[4 * q], sw[4 * q + 1], sw[4 * q + 2]]);
        let (m_s, m_r) = (m(a_src), m(a0));
        assert!(!m_s.is_zero() && !m_r.is_zero(), "seed scalars nonzero");
        let e = |n: u64| <E as ChallengeField>::from_base(B::from(n)) + <E as ChallengeField>::basis(1) * <E as ChallengeField>::from_base(B::from(n + 3));
        let pt_s: Vec<E> = (0..k).map(|j| e(20 + j as u64)).collect();
        let pt_r: Vec<E> = (0..k).map(|j| e(40 + j as u64)).collect();
        let kappa = |y: E| y * (E::one() - y);
        let kap_r = kappa(pt_r[k - 1]);
        let gc = |g: usize| zkml_reduction::skel::msc_prove::group_coord(k, g).expect("group coord");
        let kap_s: Vec<E> = (0..a0).map(|g| kappa(pt_s[gc(g)])).collect();
        let (eps_s, eps_r, w_e, alpha, vf, fin_s) = (e(3), e(4), e(5), e(7), e(21), e(31));
        let w_f = mp::fold_weight(alpha, 0);
        let inv2k = <E as ChallengeField>::from_base(B::from(1u64 << k)).inverse().unwrap();
        let degs = vec![2usize, 3, 4, 2];
        let f_r = vf + kap_r * m_r;
        let phi = |c: &PortClosing| c.finals.iter().fold(E::zero(), |s, x| s + *x);
        let col = |_c: &PortClosing, _a: usize| -> Result<Vec<LinTerm<E>>, String> {
            Ok(vec![LinTerm { oracle: 2, offset: 0, log_size: 0, point: vec![], coef: E::one() }])
        };
        let base = scal_group_cell(log_n, 0);
        let nsc = |c: &LinClaim<E>| c.terms.iter().filter(|t| t.offset >= base).count();
        let pick = |v: Vec<LinClaim<E>>| -> LinClaim<E> {
            let mut two = v.into_iter().filter(|c| nsc(c) == 2);
            let c = two.next().expect("a claim with 2 scalar terms");
            assert!(two.next().is_none(), "exactly 1 claim with an edge and a fold term");
            c
        };
        let mk = |sigma_r: E| -> (LinClaim<E>, LinClaim<E>) {
            let src = mp::Closing {
                site: "hadamard", eps: eps_s, point: pt_s.clone(), v: E::zero(), sigma: e(40), kappas: kap_s.clone(), finals: vec![fin_s; a0], layer: Some(layer),
                edges: vec![], bound: vec![false, true], edge_err: None, call: "", clear: vec![None; a0], fold: E::zero(), degs: degs.clone(),
            };
            let rcv = mp::Closing {
                site: "hadamard", eps: eps_r, point: pt_r.clone(), v: E::zero(), sigma: sigma_r, kappas: vec![kap_r], finals: vec![f_r], layer: Some(layer),
                edges: vec![(0, a_src, w_e)], bound: vec![false], edge_err: None, call: "", clear: vec![Some(vf)], fold: alpha, degs: degs.clone(),
            };
            let cc = mp::closing_claims(log_n, &[src, rcv]).expect("verifier claims");
            let pc = |inst: u32, first_q: u32, fr: usize, eps: E, pt: &Vec<E>, fin: Vec<E>, sg: E| {
                let mut c = PortClosing { layer, place: PortPlace { inst, first_round: fr as u64, first_q }, k, eps, point: pt.clone(), finals: fin, v: E::zero(), degs: degs.clone() };
                c.v = sg + eps * phi(&c);
                c
            };
            let mut pe = PortEdges::default();
            pe.bound.push((0, a_src));
            pe.into.insert(1, vec![(0, a_src, w_e)]);
            pe.clear.push((1, 0, vf, w_f));
            let cl = [pc(0, 0, 0, eps_s, &pt_s, vec![fin_s; a0], e(40)), pc(1, a0 as u32, k, eps_r, &pt_r, vec![f_r], sigma_r)];
            let pl = layer_lin_claims_formb(&cl, &pe, log_n, &phi, &col).expect("prover claims");
            (pick(cc.lin.iter().map(|x| x.1.clone()).collect()), pick(pl))
        };
        let fr = Win(win);
        let split = |cl: &LinClaim<E>| {
            let (mut b, mut s) = (E::zero(), E::zero());
            for t in &cl.terms {
                let v = eval_term(&fr, t).expect("term evaluates");
                if t.offset >= base {
                    s += v
                } else {
                    b += v
                }
            }
            (b, s)
        };
        let (probe, _) = mk(E::zero());
        let (b_frame, _) = split(&probe);
        let edge_exp = eps_r * w_e * inv2k * kap_s[a_src] * m_s;
        let (v, p) = mk(b_frame + edge_exp);
        assert_eq!(v, p, "prover and verifier build the same claim");
        assert_eq!(nsc(&v), 2, "1 edge term and 1 fold term");
        let (b, s) = split(&v);
        let want = edge_exp + w_f * kap_r * m_r;
        let res = if v.value != b + s || s != want {
            Err(format!("scalar part read from the production frame {s:?} differs from {want:?}"))
        } else {
            Ok(nsc(&v))
        };
        unsafe { clear_layer(layer, cells, log_n) }.expect("clear");
        drop_all();
        let _ = crate::skel::attempt::wipe();
        res
    }

    /// Pass on the fix; the control (scalar scatter skipped, SKIP_HOME_SCALARS) FAILs the same check.
    #[test]
    fn production_frame_edge_fold_claim_reads_the_seed_scalars() {
        let c = production_frame_edge_fold(true).unwrap_err();
        assert!(c.contains("read from the production frame"), "control must FAIL on the frame: {c}");
        assert_eq!(production_frame_edge_fold(false), Ok(2), "edge and fold term cells equal the seed scalars");
    }

    /// Units with scalar-cell terms and no registered schedule refuse by name; nothing is written.
    #[test]
    fn scatter_without_a_schedule_refuses_by_name() {
        use crate::c2p_gpu::{MaskSlot, TestDeviceCells};
        let key: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(11).wrapping_add(5));
        let _s = crate::skel::attempt::test_serial();
        let _ = crate::skel::attempt::wipe();
        crate::skel::attempt::new_attempt();
        crate::skel::attempt::set_test_seed(key);
        let (log_n, layer, k) = (20u32, 11u32, 4usize);
        drop_all();
        let degs = vec![2usize, 3, 4, 2];
        for (i, q) in [0u32, 1].into_iter().enumerate() {
            let it = PortInst { effs: Default::default(), layer, k, atoms: 1, place: PortPlace { inst: i as u32, first_round: (i * k) as u64, first_q: q }, degs: vec![2; k] };
            register_port_unit(&it, &degs).expect("register");
        }
        assert_eq!(layer_home_scalars(layer), None, "no schedule");
        let host = vec![0u64; 1 << log_n];
        let dev = TestDeviceCells::new(&host).expect("device cells");
        let cells = dev.ptr() as *mut u64;
        let window = || -> Vec<u64> { unsafe { MaskSlot::borrowed(cells, SLOT_WINDOW) }.expect("window").read_for_test().expect("read") };
        let e = unsafe { scatter_layer_guarded(layer, cells, log_n, 0) }.expect_err("no schedule");
        assert!(e.contains(NAME_NO_SCHEDULE) && e.contains("no schedule"), "{e}");
        assert!(window().iter().all(|&w| w == 0), "a refused scatter wrote cells");
        // control: the cfg(test) allowance that the slot-frame tests use lets the same units through
        ALLOW_UNSCHEDULED.with(|c| c.set(true));
        let n = unsafe { scatter_layer_guarded(layer, cells, log_n, 0) }.expect("allowed scatter");
        ALLOW_UNSCHEDULED.with(|c| c.set(false));
        assert_eq!(n, 2, "control: the refusal is what stopped the scatter");
        assert!(window().iter().any(|&w| w != 0), "control wrote the round cells");
        unsafe { clear_layer(layer, cells, log_n) }.expect("clear");
        drop_all();
        let _ = crate::skel::attempt::wipe();
    }
}

#[cfg(test)]
mod p0_schedule_tests {
    use super::*;
    use zkml_reduction::skel::mask_slot::{R_B_CELLS, ROUND_FRAME};

    const FULL: LayerDims = LayerDims { ns: 12, nm: 11, nd: 6, nf: 13 };

    fn inst(layer: u32, sh: &UnitShape) -> PortInst {
        let place = PortPlace { inst: sh.inst, first_round: sh.first_round, first_q: 0 };
        PortInst { effs: Default::default(), layer, k: sh.degs.len(), place, atoms: 1, degs: sh.degs.clone() }
    }

    #[test]
    fn layer_shapes_give_every_unit_from_the_public_dims() {
        drop_all();
        let sh = layer_shapes(FULL).unwrap();
        let list = port_layer_list();
        assert_eq!(sh.len(), 256);
        assert_eq!(sh.len(), list.len());
        let mut r = 0u64;
        for (i, (u, l)) in sh.iter().zip(&list).enumerate() {
            assert_eq!((u.site, u.inst, u.first_round), (l.0, i as u32, r));
            assert!(u.degs.len() >= 2, "{} has {} rounds", u.site, u.degs.len());
            r += u.degs.len() as u64;
        }
        assert!(list.iter().filter(|x| x.2).count() > 0, "the list has optional units");
        assert_eq!(sh.iter().filter(|u| u.site == "q_join").count(), 32);
        let k = FULL.ns + FULL.nd;
        assert_eq!(site_degs("q_join", FULL).unwrap(), raised(k, 2, &[k - 1]));
        assert_eq!(site_degs("scores_mm", FULL).unwrap(), raised(FULL.nd, 2, &[FULL.nd - 2, FULL.nd - 1]));
        assert_eq!(site_degs("swiglu", FULL).unwrap(), raised(FULL.ns + FULL.nf, 3, &[23, 24]));
        assert!(r * ROUND_FRAME <= R_B_CELLS, "{r} rounds overflow R-B");
        // control: a shape with too few rounds is refused, not padded
        assert!(site_degs("av_mm", LayerDims { ns: 1, ..FULL }).is_err());
        assert!(site_degs("no_such_site", FULL).is_err());
    }

    #[test]
    fn the_arm_check_refuses_a_planted_degree_mismatch() {
        drop_all();
        // control: before any schedule the legacy insert still works (old callers)
        let sh = layer_shapes(FULL).unwrap();
        register_port_unit(&inst(50, &sh[0]), &sh[0].degs).unwrap();
        assert_eq!(layer_units(50), 1);
        drop_all();
        assert_eq!(register_layer_schedule(51, FULL).unwrap(), 256);
        assert_eq!(layer_units(51), 256);
        assert!(register_layer_schedule(51, FULL).is_err(), "a second schedule is refused");
        let (mut ok, mut refused) = (0, 0);
        for u in &sh {
            register_port_unit(&inst(51, u), &u.degs).unwrap();
            ok += 1;
            let mut bad = u.degs.clone();
            bad[0] = if bad[0] == 2 { 3 } else { 2 };
            let e = register_port_unit(&inst(51, u), &bad).unwrap_err();
            assert!(e.contains(NAME_SHAPE_MISMATCH), "{e}");
            refused += 1;
            let mut moved = inst(51, u);
            moved.place.first_round += 1;
            assert!(register_port_unit(&moved, &u.degs).unwrap_err().contains(NAME_SHAPE_MISMATCH));
        }
        assert_eq!((ok, refused), (256, 256));
        assert_eq!(layer_units(51), 256, "the arm check inserts nothing");
        let past = UnitShape { inst: 256, first_round: 10_000, ..sh[0].clone() };
        assert!(register_port_unit(&inst(51, &past), &past.degs).unwrap_err().contains(NAME_SHAPE_MISMATCH));
        let e = register_port_unit(&inst(52, &sh[0]), &sh[0].degs).unwrap_err();
        assert!(e.contains(NAME_NO_SCHEDULE), "{e}");
        drop_all();
    }

    fn walk(layer: u32, skip: Option<usize>) -> Result<usize, String> {
        let sh = layer_shapes(FULL).unwrap();
        let mut n = 0;
        for (i, u) in sh.iter().enumerate() {
            if Some(i) == skip {
                continue;
            }
            port_place(u.site, layer, u.degs.len())?;
            n += 1;
        }
        port_layer_end(layer)?;
        Ok(n)
    }

    #[test]
    fn an_absent_optional_unit_is_refused_by_name() {
        drop_all();
        let list = port_layer_list();
        let opt: Vec<usize> = (0..list.len()).filter(|&i| list[i].2).collect();
        assert!(!opt.is_empty());
        // control: without a schedule an optional unit may be skipped
        assert_eq!(walk(60, Some(opt[0])).unwrap(), 255);
        register_layer_schedule(61, FULL).unwrap();
        assert_eq!(walk(61, None).unwrap(), 256);
        let mut refused = 0;
        for (j, &i) in [opt[0], *opt.last().unwrap()].iter().enumerate() {
            let l = 62 + j as u32;
            register_layer_schedule(l, FULL).unwrap();
            let e = walk(l, Some(i)).unwrap_err();
            assert!(e.contains(NAME_ABSENT_UNIT), "{e}");
            refused += 1;
        }
        assert_eq!(refused, 2);
        // a round count off the schedule at the place is refused too
        register_layer_schedule(64, FULL).unwrap();
        let e = port_place("swiglu", 64, 3).unwrap_err();
        assert!(e.contains(NAME_SHAPE_MISMATCH), "{e}");
        drop_all();
    }
}

/// R-b2 B12 to B16 and B19 (sprint spec 1.2): the schedules and port lists by head shape. The 1B
/// values stay the regression; the Nano values are the spec's formulas. Paired controls M2-a and
/// M2-c fail at the named refusal. Author: Deepak Buddha.
#[cfg(test)]
mod nano_shape_tests {
    use super::*;
    use zkml_reduction::resident::reduce::masked_port as mp;
    use zkml_reduction::skel::mask_slot::{layer_mask_slot, OEND_SCAL_CELLS, R_B_CELLS, ROUND_FRAME};

    const NANO: LayerDims = LayerDims { ns: 8, nm: 8, nd: 6, nf: 10 };

    fn first_mismatch(a: &[usize], b: &[usize]) -> Option<usize> {
        a.iter().zip(b).position(|(x, y)| x != y)
    }

    #[test]
    fn the_1b_port_list_is_unchanged_by_the_shape_tables() {
        mp::reset_heads();
        let l = port_layer_list();
        assert_eq!(l, port_layer_list_for(32, 8));
        assert_eq!((l.len() as u32, l.iter().map(|x| x.1).sum::<u32>()), (PORT_UNITS_PER_LAYER, PORT_SCALARS_PER_LAYER));
        assert_eq!((port_units_per_layer(), port_scalars_per_layer()), (256, 417));
        assert_eq!(formb_b_per_layer(), FORMB_B_PER_LAYER);
        assert_eq!(l.iter().map(|x| x.0).collect::<Vec<_>>(), mp::port_units());
        assert_eq!(schedule_ks_dims(&SchedDims::one_b(16), false).unwrap(), schedule_ks(16));
    }

    #[test]
    fn the_nano_port_list_is_39_units_with_60_scalars() {
        let l = port_layer_list_for(4, 1);
        assert_eq!((l.len(), l.iter().map(|x| x.1).sum::<u32>()), (39, 60));
        assert_eq!(l.iter().map(|x| x.0).collect::<Vec<_>>(), mp::port_units_for(4, 1));
        assert_eq!(l.iter().filter(|x| x.0 == "av_mm").count(), 4);
        assert_eq!(l.iter().filter(|x| x.0 == "scores_mm").count(), 16);
        assert_eq!(l.iter().filter(|x| x.0 == "k_batch").count(), 1);
        let _g = mp::HeadsGuard::new(4, 1).unwrap();
        assert_eq!(port_layer_list(), l);
        assert_eq!((port_units_per_layer(), port_scalars_per_layer(), formb_b_per_layer()), (39, 60, 4 * 9 + 3));
        // the edge list of the verifier (masked_port) and the kinds of FORMB_EDGES agree
        let names: Vec<&str> = l.iter().map(|x| x.0).collect();
        let e = mp::formb_edge_list_full();
        assert_eq!(e.len(), formb_b_per_layer());
        assert!(e.iter().all(|&(s, a, d, _)| FORMB_EDGES.contains(&(names[s], a, names[d]))));
        assert_eq!(e[2], (37, 0, 38, 1));
    }

    /// `BWD_PORT_LIST` (spec 2.5): the draft kinds expand by head shape. 116 units and 218 finals
    /// per layer at Nano, 823 units at 1B [D on the draft list].
    #[test]
    fn the_backward_port_list_expands_by_head_shape() {
        assert_eq!(BWD_PORT_LIST.len(), 11 + 24);
        let nano = bwd_port_layer_list_for(4, 1).unwrap();
        assert_eq!((nano.len(), nano.iter().map(|x| x.1).sum::<u32>()), (116, 218));
        let n = |s: &str| nano.iter().filter(|x| x.0 == s).count();
        assert_eq!((n("dsoftmax_port"), n("bwd_mm_port"), n("outer_reduce_ds"), n("rope_vjp_port")), (16, 56, 13, 5));
        assert!(nano.iter().all(|x| !x.2), "no optional unit in the backward");
        assert_eq!(bwd_port_layer_list_for(32, 8).unwrap().len(), 4 + 7 * 32 + 9 * 8 + 4 * 128 + 11);
        assert_eq!(bwd_port_layer_list_for(32, 8).unwrap().len(), 823);
        // the split units carry the leg count: Q/K/V legs 4 + 2 = 6, and the group size 4
        let legs = nano.iter().filter(|x| x.0 == "split_port").map(|x| x.1).collect::<Vec<_>>();
        assert_eq!(legs, vec![2, 6, 4, 4]);
        for bad in [(0, 0), (4, 0), (6, 4)] {
            assert!(bwd_port_layer_list_for(bad.0, bad.1).unwrap_err().starts_with(mp::NAME_HEADS), "{bad:?}");
        }
        let _g = mp::HeadsGuard::new(4, 1).unwrap();
        assert_eq!(bwd_port_layer_list(), nano);
    }

    #[test]
    fn the_nano_layer_schedule_registers_39_units_and_60_home_scalars_inside_the_slot() {
        drop_all();
        let _g = mp::HeadsGuard::new(4, 1).unwrap();
        let sh = layer_shapes(NANO).unwrap();
        assert_eq!(sh.len(), 39);
        let rounds: u64 = sh.iter().map(|u| u.degs.len() as u64).sum();
        // 74 head-free + 4 x 60 head + 1 x 42 group + 40 tail rounds [D]
        assert_eq!(rounds, 74 + 4 * 60 + 42 + 40);
        assert!(rounds * ROUND_FRAME <= R_B_CELLS, "{rounds} rounds overflow R-B");
        assert_eq!(register_layer_schedule(70, NANO).unwrap(), 39);
        assert_eq!(layer_home_scalars(70), Some(60));
        assert_eq!(layer_units(70), 39);
        drop_all();
        // control: under the 1B shape the same dims still give 256 units (the shape is the knob)
        drop(_g);
        assert_eq!(layer_shapes(NANO).unwrap().len(), 256);
    }

    /// B19: `layer_mask_slot` is a function of `log_n` only: Nano needs a layer oracle of at least
    /// 2^21 cells, with the data ending at or below `2^log_n - 2^20`.
    #[test]
    fn b19_the_layer_slot_needs_log_n_21_and_room() {
        assert_eq!(layer_mask_slot(21, 6, 1 << 20), Ok((1 << 20, (1 << 21) - (1 << 19))));
        assert!(layer_mask_slot(21, 6, (1 << 20) + 1).unwrap_err().contains("reaches the mask slot"));
        assert!(layer_mask_slot(20, 6, 0).unwrap_err().contains("no room for the slot"));
        assert!(layer_mask_slot(24, 9, 0).unwrap_err().contains("pad sub-cube"));
    }

    #[test]
    fn the_nano_o_end_cells_fit_the_msc_slot() {
        let n: u64 = schedule_ks_dims(&SchedDims::nano(), true).unwrap().iter().map(|&k| k as u64).sum();
        assert_eq!(n, 1_584);
        assert_eq!(n * BLOCK_CELLS + 39 * 16 + OEND_SCAL_CELLS, 28_124);
        assert!(28_124 <= MSC_SLOT_CELLS);
        let cells = mask_slot_cells_ks(&schedule_ks_dims(&SchedDims::nano(), true).unwrap(), None, |_, k| Ok(vec![7u64; 9 * k])).unwrap();
        assert_eq!(cells.len() as u64, n * BLOCK_CELLS);
        assert_eq!(cells.iter().filter(|&&w| w != 0).count() as u64, 9 * n, "9 mask words of each round block");
        let e = mask_slot_cells_ks(&schedule_ks_dims(&SchedDims::nano(), false).unwrap(), Some(10), |_, k| Ok(vec![7u64; 9 * k])).err().unwrap();
        assert!(e.contains("below the"), "{e}");
    }

    #[test]
    fn begin_dims_installs_the_nano_schedule_and_the_head_shape() {
        mp::reset_heads();
        let nano = SchedDims::nano();
        begin_dims(&nano, true, 786_432).unwrap();
        assert!(on());
        assert_eq!(mp::heads(), (4, 1));
        let e = take().err().unwrap();
        assert!(e.contains("0 of 211 instances"), "{e}");
        begin_dims(&nano, false, 786_432).unwrap();
        assert_eq!(head_geo().unwrap().round0, 804, "the head frame follows the weight rounds");
        assert!(take().err().unwrap().contains("0 of 106 instances"));
        // a shape that is not one is refused before anything starts
        let bad = SchedDims { n_kv_heads: 3, ..nano };
        assert!(begin_dims(&bad, false, 0).unwrap_err().contains("msc schedule dims"));
        assert!(!on());
        mp::reset_heads();
        // control: the 1B entry point keeps the 1B list
        begin(16, 786_432).unwrap();
        assert!(take().err().unwrap().contains("0 of 1330 instances"));
    }

    /// M2-a: loops that stay at 0..32 and 0..8 give a schedule mismatch at instance 12, the first
    /// kv-group instance of layer 0 (the Nano list has 4 heads). M2-c: the wq^T and wo^T blocks
    /// swapped give a mismatch at instance 106, the first backward instance.
    #[test]
    fn m2a_and_m2c_are_schedule_mismatches_at_their_instance() {
        let nano = SchedDims::nano();
        let honest = schedule_ks_dims(&nano, true).unwrap();
        for (i, &k) in honest.iter().enumerate() {
            assert!(check_instance_k(&honest, i, k).is_ok(), "control: instance {i}");
        }
        assert!(check_instance_k(&honest, 211, 6).unwrap_err().contains("mismatch at instance 211"));
        let m2a = schedule_ks_dims(&SchedDims { n_q_heads: 32, n_kv_heads: 8, ..nano }, false).unwrap();
        assert_eq!(first_mismatch(&m2a, &honest), Some(12));
        let e = check_instance_k(&honest, 12, m2a[12]).unwrap_err();
        assert!(e.starts_with("MSC schedule mismatch at instance 12"), "{e}");
        let mut m2c = honest.clone();
        for j in 0..4 {
            m2c.swap(106 + j, 112 + j);
        }
        assert_eq!(first_mismatch(&m2c, &honest), Some(106));
        let e = check_instance_k(&honest, 106, m2c[106]).unwrap_err();
        assert!(e.starts_with("MSC schedule mismatch at instance 106"), "{e}");
    }
}

/// Z2-B head form A, prover side (CPU): the head port space, its places, its rounds and the
/// scalar term against the verifier's twin. The GPU masks and the whole-proof row are owed.
#[cfg(all(test, feature = "field_k3", feature = "stmt_dev"))]
mod head_form_a_tests {
    use super::*;
    use ark_ff::One;
    use zkml_reduction::fasr_next::field::ChallengeField;
    use zkml_reduction::goldilocks::Ext as E;
    use zkml_reduction::resident::reduce::masked_port as mp;
    use zkml_verifier::fasr_next::{STMT_DEV, STMT_DEV_C1B};

    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            mp::set_statement_byte(0);
            port_phi_clear(HEAD_PORT_LAYER);
            PORT.with(|m| m.borrow_mut().remove(&HEAD_PORT_LAYER));
            HEAD_FRAME.with(|f| *f.borrow_mut() = None);
            HEAD_GEO.with(|g| *g.borrow_mut() = None);
            ST.with(|s| *s.borrow_mut() = None);
            SKIP_HOST_SCRUB.with(|c| c.set(false));
            HOST_SCRUB_LOG.with(|l| l.borrow_mut().clear());
        }
    }

    #[test]
    fn head_sites_are_masked_at_0xf5_only() {
        let _r = Reset;
        for b in [0x00u8, 0x04, STMT_DEV, 0xF3, 0xF6] {
            mp::set_statement_byte(b);
            assert!(head_masked_sites().is_empty(), "byte {b:#x}");
            assert!(port_list_of(HEAD_PORT_LAYER).is_empty());
        }
        mp::set_statement_byte(STMT_DEV_C1B);
        assert_eq!(head_masked_sites(), vec![HEAD_SITE_LOGIT, HEAD_SITE_ROWSCALE]);
        let l = port_list_of(HEAD_PORT_LAYER);
        assert_eq!(l.iter().map(|x| (x.0, x.2)).collect::<Vec<_>>(), vec![(HEAD_SITE_LOGIT, false), (HEAD_SITE_ROWSCALE, true)], "logit required, row scales optional");
        assert_eq!(port_space(HEAD_PORT_LAYER), 0, "the head key is the O_end space");
        assert_ne!(port_space(0), 0, "layer 0 is not the O_end space");
    }

    #[test]
    fn head_unit_rounds_at_4096x16_are_21_and_18_and_the_degrees_are_d10() {
        let _r = Reset;
        mp::set_statement_byte(STMT_DEV);
        assert!(head_unit_ks(4096, 16).unwrap().is_empty(), "0xF4: no head unit");
        mp::set_statement_byte(STMT_DEV_C1B);
        assert_eq!(head_unit_ks(4096, 16).unwrap(), vec![(HEAD_SITE_LOGIT, 21), (HEAD_SITE_ROWSCALE, 18)]);
        assert_eq!(head_degs(21), [vec![2; 20], vec![3]].concat());
        assert_eq!(head_degs(18).len(), 18);
        assert_eq!(*head_degs(18).last().unwrap(), 3);
        let rec = HeadGeo::record_4096x16();
        assert_eq!(rec.round0, schedule_ks(16).iter().map(|&k| k as u64).sum::<u64>(), "round0 is the weight schedule");
    }

    /// The 1st real 0xF5 row (1x128x1): the head logit unit opens the head port space before layer 0 runs. A layer
    /// unit must still read its own layer. Control: a different open real layer is refused as before.
    #[test]
    fn an_open_head_space_is_not_an_open_layer_for_a_layer_unit() {
        let _r = Reset;
        mp::set_statement_byte(STMT_DEV_C1B);
        PORT.with(|m| m.borrow_mut().remove(&HEAD_PORT_LAYER));
        let _ = port_layer_end(5);
        port_place(HEAD_SITE_LOGIT, HEAD_PORT_LAYER, 21).unwrap();
        assert!(port_layer(HEAD_PORT_LAYER));
        set_cur_layer(Some(0));
        assert_eq!(cur_layer().unwrap(), 0, "the open head space is not an open layer");
        port_place("swiglu", 5, 2).unwrap();
        let e = cur_layer().unwrap_err();
        assert!(e.contains("layer 5 has the open port units"), "control: another open real layer is refused: {e}");
        set_cur_layer(Some(5));
        assert_eq!(cur_layer().unwrap(), 5, "the layer that is open is the current layer");
        set_cur_layer(Some(HEAD_PORT_LAYER));
        assert_eq!(cur_layer().unwrap(), HEAD_PORT_LAYER, "a head unit reads its own space");
        set_cur_layer(None);
        let _ = port_layer_end(5);
        PORT.with(|m| m.borrow_mut().remove(&HEAD_PORT_LAYER));
    }

    #[test]
    fn head_places_follow_the_text() {
        let _r = Reset;
        mp::set_statement_byte(STMT_DEV_C1B);
        PORT.with(|m| m.borrow_mut().remove(&HEAD_PORT_LAYER));
        let a = port_place(HEAD_SITE_LOGIT, HEAD_PORT_LAYER, 21).unwrap();
        assert_eq!((a.inst, a.first_round, a.first_q), (HEAD_INST0, 0, HEAD_Q0));
        let b = port_place(HEAD_SITE_ROWSCALE, HEAD_PORT_LAYER, 18).unwrap();
        assert_eq!((b.inst, b.first_round, b.first_q), (HEAD_INST0 + 1, 21, HEAD_Q0 + 1));
        // the row-scale unit twice, or a wrong order, is refused
        assert!(port_place(HEAD_SITE_ROWSCALE, HEAD_PORT_LAYER, 18).is_err());
        PORT.with(|m| m.borrow_mut().remove(&HEAD_PORT_LAYER));
        assert!(port_place(HEAD_SITE_ROWSCALE, HEAD_PORT_LAYER, 18).is_err(), "the logit unit is required first");
    }

    /// L-093 twin: the scalar term of the prover (`port_scalar_terms`, oracle 6) equals the
    /// verifier's `head_a::scalar_term` at the record frame, for both head units.
    #[test]
    fn prover_scalar_term_equals_the_verifier_twin() {
        use zkml_reduction::resident::reduce::masked_port::Closing;
        use zkml_reduction::skel::v4v::head_a;
        let geo = HeadGeo::record_4096x16();
        let mut first = 0u64;
        for (u, k) in [21usize, 18].into_iter().enumerate() {
            let g: Vec<E> = (0..k).map(|i| E::from_base((7 + 3 * i as u64 + 11 * u as u64).into()) + E::basis(1) * E::from_base((i as u64 + 2).into())).collect();
            let q = HEAD_Q0 + u as u32;
            let pc = PortClosing {
                layer: HEAD_PORT_LAYER,
                place: PortPlace { inst: HEAD_INST0 + u as u32, first_round: first, first_q: q },
                k,
                eps: E::one(),
                point: g.clone(),
                finals: vec![E::one()],
                v: E::one(),
                degs: head_degs(k),
            };
            let kappa = g[k - 1] * (E::one() - g[k - 1]);
            let vc = Closing {
                site: "batch",
                eps: E::one(),
                point: g.clone(),
                v: E::one(),
                sigma: E::one(),
                kappas: vec![kappa],
                finals: vec![E::one()],
                layer: Some(HEAD_PORT_LAYER),
                edges: vec![],
                bound: vec![false],
                edge_err: None,
                call: HEAD_SITE_NAMES_TEST[u],
                clear: vec![None],
                fold: E::from_base(0u64.into()),
                degs: head_degs(k),
            };
            let end = first + k as u64 + if u == 0 { 18 } else { 0 };
            let pt = port_scalar_terms(&pc, 1, 0, E::one(), 6).unwrap().pop().unwrap();
            let vt = head_a::scalar_term(&geo, end, &vc, q as u64).unwrap();
            assert_eq!((pt.oracle, pt.offset, pt.log_size), (vt.oracle, vt.offset, vt.log_size), "unit {u}: cell");
            assert_eq!(pt.point, vt.point, "unit {u}: point");
            assert_eq!(pt.coef, vt.coef, "unit {u}: coefficient");
            first += k as u64;
        }
    }

    const HEAD_SITE_NAMES_TEST: [&str; 2] = [HEAD_SITE_LOGIT, HEAD_SITE_ROWSCALE];

    // ---- Z2-B fix pass (Opus review of 0f2608934): B-1 key, S-1 scrub, R-1 replacing guard ----

    const KS2: [(&str, usize); 2] = [(HEAD_SITE_LOGIT, 21), (HEAD_SITE_ROWSCALE, 18)];

    fn fake_masks(u: u32, nw: usize) -> Result<Vec<u64>, String> {
        Ok((0..nw as u64).map(|i| 0x1000_0000 * (u as u64 + 1) + i + 1).collect())
    }

    fn fake_scal(u: u32) -> Result<Vec<u64>, String> {
        Ok((0..4u64).map(|i| 0x7000_0000 + 16 * u as u64 + i + 1).collect())
    }

    fn take_log() -> Vec<bool> {
        HOST_SCRUB_LOG.with(|l| std::mem::take(&mut *l.borrow_mut()))
    }

    /// The route of a 16-layer proof is started (head frame = the record frame of 4096x16).
    fn start16() -> HeadGeo {
        begin(16, 4096).unwrap();
        head_geo().unwrap()
    }

    fn nwords(k: usize) -> usize {
        port_mask_words(&head_degs(k)).unwrap()
    }

    /// B-1: the home scalar the prover puts into A(r) and the scalar cell the commitment holds are
    /// read from the same key (space 0, group `HEAD_Q0 + u`). Control: the layer key of the head
    /// layer, which was the bug, differs.
    #[test]
    fn head_home_scalar_key_equals_the_committed_scalar_key() {
        let _r = Reset;
        use zkml_reduction::skel::mask_slot::layer_space;
        let plan = head_frame_plan(&KS2);
        assert_eq!(plan.len(), 2);
        for (u, f) in plan.iter().enumerate() {
            let k = home_scalar_key(HEAD_PORT_LAYER, &f.place, 0).unwrap();
            assert_eq!(k, head_scalar_key(u as u32), "unit {u}: prover key equals the committed key");
            assert_eq!(k, (0, HEAD_Q0 + u as u32));
            let bug = (layer_space(HEAD_PORT_LAYER), f.place.first_q);
            assert_ne!(bug, k, "control: the old layer_space key of the head layer is another key");
            assert_ne!(bug.0, 0, "control: the old space is not the O_end space");
        }
        // every other layer keeps its layer space (0xF4 and the layers are unchanged)
        let p = PortPlace { inst: 3, first_round: 5, first_q: 9 };
        assert_eq!(home_scalar_key(3, &p, 1).unwrap(), (layer_space(3), 10));
        assert!(home_scalar_key(3, &PortPlace { first_q: u32::MAX, ..p }, 1).is_err(), "q overflow refused");
    }

    /// S-1 (a): the slot buffer is allocated once at its final size, so nothing reallocates; 0xF4
    /// (`None`) keeps the weight rounds only. Refused: a size below the weight rounds.
    #[test]
    fn slot_buffer_is_allocated_once_at_the_final_size() {
        let _r = Reset;
        let g = start16();
        let rounds: usize = schedule_ks(16).iter().sum();
        let calls = std::cell::Cell::new(0u32);
        let masks = |_i: u32, k: usize| {
            calls.set(calls.get() + 1);
            Ok(vec![5u64; 9 * k])
        };
        let c = mask_slot_cells_with(16, Some(g.cells as usize), masks).unwrap();
        assert_eq!(calls.get() as usize, schedule_ks(16).len());
        assert_eq!((c.len(), c.capacity()), (g.cells as usize, g.cells as usize), "final size at the first allocation");
        let a = take_log();
        assert_eq!(a.len(), schedule_ks(16).len(), "1 scrubbed buffer per instance");
        assert!(a.iter().all(|&z| z));
        drop(c);
        assert!(take_log().iter().all(|&z| z), "the slot buffer scrubs at its drop");
        let c = mask_slot_cells_with(16, None, |_, k| Ok(vec![5u64; 9 * k])).unwrap();
        assert_eq!(c.len(), rounds * 16, "0xF4: the weight rounds only");
        assert!(mask_slot_cells_with(16, Some(rounds * 16 - 1), |_, k| Ok(vec![5u64; 9 * k])).is_err());
        // an instance with the wrong word count is refused and its buffer scrubs
        take_log();
        assert!(mask_slot_cells_with(16, None, |_, k| Ok(vec![5u64; 9 * k - 1])).is_err());
        assert_eq!(take_log(), vec![true, true], "the short instance buffer, then the slot buffer");
    }

    /// The head cells land in the frame: every mask word and every scalar word is written once.
    #[test]
    fn head_fill_writes_the_head_frame_and_scrubs_every_word_buffer() {
        let _r = Reset;
        let g = start16();
        let mut cells = vec![0u64; g.cells as usize];
        head_fill_cells(&KS2, 16, &mut cells, fake_masks, fake_scal).unwrap();
        let (n0, n1) = (nwords(21), nwords(18));
        assert_eq!(cells.iter().filter(|&&c| c != 0).count(), n0 + n1 + 8, "mask words and 2 scalar groups");
        let total = 39u64;
        for u in 0..2u32 {
            let at = (g.scal_cell(total, (HEAD_Q0 + u) as u64, 0).unwrap() - g.base) as usize;
            assert_eq!(cells[at..at + 4], fake_scal(u).unwrap()[..], "scalar group of unit {u}");
        }
        let log = take_log();
        assert_eq!(log.len(), 4, "words and scalar words of 2 units");
        assert!(log.iter().all(|&z| z), "every word buffer read back as 0");
        assert!(check_head_unit(HEAD_SITE_LOGIT, 21, &head_frame_plan(&KS2)[0].place, &head_degs(21)).is_ok(), "the frame is set");
    }

    /// S-1 (b): every error path and an unwind scrub the raw word buffers; control: the mutant that
    /// skips the zero leaves nonzero buffers, so the same assertion fails on it.
    #[test]
    fn head_fill_error_paths_and_unwind_scrub_with_a_skip_control() {
        let _r = Reset;
        let g = start16();
        let fresh = || vec![0u64; g.cells as usize];
        // error of the scalar draw of unit 1: words0, sw0, words1 were live
        let mut c = fresh();
        let e = head_fill_cells(&KS2, 16, &mut c, fake_masks, |u| if u == 1 { Err("device".into()) } else { fake_scal(u) });
        assert!(e.is_err());
        assert_eq!(take_log(), vec![true, true, true], "words0, sw0, words1 scrubbed on the Err path");
        // error of the mask draw of unit 0: no buffer exists yet
        let e = head_fill_cells(&KS2, 16, &mut fresh(), |_, _| Err("device".into()), fake_scal);
        assert!(e.is_err());
        assert!(take_log().is_empty());
        // a short word buffer is refused and scrubbed
        let e = head_fill_cells(&KS2, 16, &mut fresh(), |u, nw| fake_masks(u, nw - 1), fake_scal);
        assert!(e.unwrap_err().contains("words"));
        assert_eq!(take_log(), vec![true]);
        // a short scalar group is refused and both buffers are scrubbed
        let e = head_fill_cells(&KS2, 16, &mut fresh(), fake_masks, |_| Ok(vec![9, 9]));
        assert!(e.is_err());
        assert_eq!(take_log(), vec![true, true]);
        // a wrong slot buffer is refused before any word exists
        let e = head_fill_cells(&KS2, 16, &mut vec![0u64; g.cells as usize + 1], fake_masks, fake_scal);
        assert!(e.unwrap_err().contains("slot buffer"));
        assert!(take_log().is_empty());
        // unwind: the scalar draw of unit 0 panics with words0 live
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = head_fill_cells(&KS2, 16, &mut fresh(), fake_masks, |_| panic!("planted unwind"));
        }));
        assert!(r.is_err());
        assert_eq!(take_log(), vec![true], "words0 scrubbed by the unwind");
        // control: the skip mutant leaves the same path unscrubbed
        SKIP_HOST_SCRUB.with(|c| c.set(true));
        let e = head_fill_cells(&KS2, 16, &mut fresh(), fake_masks, |u| if u == 1 { Err("device".into()) } else { fake_scal(u) });
        SKIP_HOST_SCRUB.with(|c| c.set(false));
        assert!(e.is_err());
        let log = take_log();
        assert_eq!(log.len(), 3);
        assert!(log.iter().all(|&z| !z), "control: with the scrub skipped the buffers read back nonzero");
    }

    /// R-1: the replacing guard of `register_port_unit` for a head arm. Control: the honest arm
    /// passes; each departure from the committed frame is refused by name.
    #[test]
    fn head_arm_is_checked_against_the_committed_frame_by_name() {
        let _r = Reset;
        let plan = head_frame_plan(&KS2);
        let ok = |i: usize, k: usize, p: &PortPlace, d: &[usize]| check_head_unit(plan[i].site, k, p, d);
        // no head frame committed: fails closed
        let e = ok(0, 21, &plan[0].place, &head_degs(21)).unwrap_err();
        assert!(e.contains(NAME_HEAD_ARM_MISMATCH) && e.contains("no head frame"), "{e}");
        HEAD_FRAME.with(|f| *f.borrow_mut() = Some(plan.clone()));
        for (i, k) in [(0usize, 21usize), (1, 18)] {
            ok(i, k, &plan[i].place, &head_degs(k)).unwrap();
        }
        let p0 = plan[0].place;
        let mut refused = 0;
        for e in [
            ok(0, 20, &p0, &head_degs(20)),
            ok(0, 22, &p0, &head_degs(22)),
            ok(0, 21, &PortPlace { first_round: 1, ..p0 }, &head_degs(21)),
            ok(0, 21, &PortPlace { inst: p0.inst + 1, ..p0 }, &head_degs(21)),
            ok(0, 21, &PortPlace { first_q: p0.first_q + 1, ..p0 }, &head_degs(21)),
            ok(0, 21, &p0, &vec![2; 21]),
            ok(0, 21, &p0, &head_degs(20)),
            ok(1, 18, &p0, &head_degs(18)),
            check_head_unit("rowscale_out", 18, &plan[1].place, &head_degs(18)),
        ] {
            let e = e.unwrap_err();
            assert!(e.contains(NAME_HEAD_ARM_MISMATCH), "{e}");
            refused += 1;
        }
        assert_eq!(refused, 9);
        // begin clears the frame of an earlier attempt
        begin(16, 4096).unwrap();
        assert!(ok(0, 21, &p0, &head_degs(21)).is_err());
    }
}

#[cfg(test)]
mod m1_chain_wds_tests {
    use super::*;
    use zkml_reduction::fasr_next::field::ChallengeField;
    use zkml_reduction::goldilocks::Goldilocks as B;
    use zkml_reduction::skel::mask_slot::{
        bwd_space, layer_space, BwdSpaceKind, MaskAudit, MaskDomain, BWD_RB_BASE, BWD_WDS_SPACE,
        NAME_MASK_REUSE,
    };
    use zkml_reduction::skel::msc_prove::eff_from_block_d;

    fn nano_dims() -> SchedDims {
        SchedDims { layers: 8, n_q_heads: 4, n_kv_heads: 1, nm: 8, nd: 6, nf: 10, nvocab: 12 }
    }

    #[test]
    fn m1_chain_exec_schedule_and_space_disjointness() {
        let dims = nano_dims();
        let exec = schedule_ks_m1_exec_dims(&dims).unwrap();
        let n_fwd = exec.iter().filter(|e| !e.is_bwd).count();
        let n_bwd = exec.iter().filter(|e| e.is_bwd).count();
        let total_rounds: usize = exec.iter().map(|e| e.k).sum();
        assert_eq!(exec.len(), 211);
        assert_eq!((n_fwd, n_bwd), (106, 105));
        assert_eq!(total_rounds, 1_584);
        assert_eq!(total_rounds * BLOCK_CELLS as usize, 25_344);

        let wds_sp = bwd_space(BwdSpaceKind::WdsBwd).unwrap();
        assert_eq!(wds_sp, BWD_WDS_SPACE);
        assert_ne!(wds_sp, 0, "WdsBwd space must not collide with forward O6 space 0");
        for l in 0..dims.layers {
            assert_ne!(wds_sp, layer_space(l), "WdsBwd must not collide with fwd layer space");
            let lb = bwd_space(BwdSpaceKind::LayerBlocks(l)).unwrap();
            let ls = bwd_space(BwdSpaceKind::LayerScalars(l)).unwrap();
            assert_ne!(lb, layer_space(l));
            assert_ne!(ls, layer_space(l));
            assert_ne!(lb, wds_sp);
            assert_ne!(ls, wds_sp);
        }

        // Audit every single (space, inst) draw across all 211 instances.
        let mut audit = MaskAudit::default();
        for e in &exec {
            audit.draw(MaskDomain::Sc, e.prf_space, e.prf_inst).unwrap();
        }
        assert_eq!(audit.draws(), 211);
        // Positive control: reusing any (WdsBwd, prf_inst) draw fails with NAME_MASK_REUSE.
        let err = audit.draw(MaskDomain::Sc, wds_sp, 0).unwrap_err();
        assert!(err.contains(NAME_MASK_REUSE), "positive control must fail with NAME_MASK_REUSE: {err}");
    }

    #[test]
    fn m1_chain_mask_slot_cells_packs_deg2_and_raised_deg3() {
        let dims = nano_dims();
        let exec = schedule_ks_m1_exec_dims(&dims).unwrap();
        let cells = mask_slot_cells_exec(&exec, Some(25_344), |space, inst, nw| {
            Ok((0..nw as u64)
                .map(|c| ((space as u64) << 32) ^ ((inst as u64) << 16) ^ (c + 1))
                .collect())
        })
        .unwrap();
        assert_eq!(cells.len(), 25_344);

        // Verify every forward (deg 2) and backward raised (deg 3 on last round) round block.
        let mut checked_deg2 = 0usize;
        let mut checked_deg3 = 0usize;
        for e in &exec {
            let degs = e.degs();
            let nw: usize = degs.iter().map(|&d| 3 * (d + 1)).sum();
            let words: Vec<u64> = (0..nw as u64)
                .map(|c| ((e.prf_space as u64) << 32) ^ ((e.prf_inst as u64) << 16) ^ (c + 1))
                .collect();
            for (j, &d) in degs.iter().enumerate() {
                let blk = (e.first_round as usize + j) * BLOCK_CELLS as usize;
                let slice: Vec<B> = cells[blk..blk + BLOCK_CELLS as usize]
                    .iter()
                    .map(|&w| B::from(w))
                    .collect();
                let eff = eff_from_block_d::<E>(d, &slice).unwrap();
                assert_eq!(eff.len(), d + 1);
                for coeff_idx in 0..=d {
                    let want_coords: Vec<B> = (0..3)
                        .map(|t| {
                            let w_idx = mask_counter(&degs, j, coeff_idx, t).unwrap() as usize;
                            B::from(words[w_idx])
                        })
                        .collect();
                    let want = E::from_coords(&want_coords).unwrap();
                    assert_eq!(eff[coeff_idx], want, "inst {} round {j} coeff {coeff_idx}", e.inst_id);
                }
                if d == 2 {
                    checked_deg2 += 1;
                } else {
                    assert_eq!(d, 3);
                    assert!(e.is_bwd && j + 1 == e.k);
                    checked_deg3 += 1;
                }
            }
        }
        assert_eq!(checked_deg2, 1_584 - 105);
        assert_eq!(checked_deg3, 105);

        // Positive control: slot length below 25,344 is refused.
        assert!(mask_slot_cells_exec(&exec, Some(25_343), |_, _, nw| Ok(vec![0; nw])).is_err());
    }

    #[test]
    fn begin_dims_m1_chain_and_bwd_layer_slot_unit_disjoint() {
        let dims = nano_dims();
        begin_dims_m1_chain(&dims, 1024).unwrap();
        assert!(chained());
        assert_eq!(head_geo().unwrap().round0, 1_584);
        let first = next_exec().unwrap();
        assert_eq!(first.site, "unembed");
        assert!(!first.is_bwd);

        // bwd_layer_slot_unit starts at BWD_RB_BASE (12,672) in space 1024 + l.
        let fwd_u = port_slot_unit(0, 0, &[2, 2, 3]).unwrap();
        let bwd_u = bwd_layer_slot_unit(0, 0, &[2, 2, 3]).unwrap();
        match (fwd_u, bwd_u) {
            (
                SlotUnit::Rounds { space: fs, base: fb, .. },
                SlotUnit::Rounds { space: bs, base: bb, .. },
            ) => {
                assert_eq!(fs, 1);
                assert_eq!(bs, 1024);
                assert_eq!(fb[0], 0);
                assert_eq!(bb[0], BWD_RB_BASE as u32);
                assert_eq!(bb[1], (BWD_RB_BASE + 32) as u32);
                assert_eq!(bb[2], (BWD_RB_BASE + 64) as u32);
            }
            _ => panic!("expected Rounds units"),
        }

        // Positive control: build_raised_closing refuses a dropped degree-3 last round with NAME_DROP_RAISE.
        let exec = schedule_ks_m1_exec_dims(&dims).unwrap();
        let bwd_e = exec.iter().find(|e| e.is_bwd).unwrap();
        let dropped_rounds: Vec<Vec<E>> = (0..bwd_e.k).map(|_| vec![E::one(), E::one()]).collect();
        let pt = vec![E::from(3u64); bwd_e.k];
        let err = build_raised_closing(
            bwd_e,
            1024,
            E::from(5u64),
            E::one(),
            &dropped_rounds,
            &pt,
            E::from(7u64),
            E::from(11u64),
            0,
            bwd_e.k as u32,
            pt.clone(),
            &[],
        )
        .unwrap_err();
        assert!(err.contains(NAME_DROP_RAISE), "dropped raise must fail with NAME_DROP_RAISE: {err}");

        // Clean up thread-local route state.
        ST.with(|s| *s.borrow_mut() = None);
    }
}
