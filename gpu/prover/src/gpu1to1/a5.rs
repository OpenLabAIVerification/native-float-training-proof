//! A5: claim batches (hooks H28, H29, H29b).
//!
//! Each twin checks the pin asserts and allocates before the commit (the first
//! transcript write); after it, every device step has a host body from
//! `model::a5`. The absorbs are the zr helpers, called in the pin order.
//! Every K3 and K1 error is a fallback; no host bridge is left.

use crate::goldilocks::challenge_goldilocks2;
use crate::gpu1to1::a5_ffi as ffi;
use crate::gpu1to1::core::{DevErr, DevResult, TwinProbe, B, E};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::mirror::{self, DevView};
use crate::gpu1to1::model::a5 as model;
use crate::gpu1to1::{k1, k3};
use crate::gpu_pipeline::{DeviceResident, GpuPipeline};
use crate::matmul::EvalClaim;
use crate::resident::reduce::BatchClaimsProof;
use crate::stark::attn::ext::BatchTwoProofExt;
use crate::sumcheck_ext::SumcheckExtProof;
use crate::transcript::Transcript;
use rayon::prelude::*;
use zkml_reduction::stark::attn::ext::{absorb_eval_claims, slot_collapse, slot_collapsed_point, slot_layout};

pub const KEYS: &[&str] = &["sub.1to1.a5.batch", "sub.1to1.a5.slots", "sub.1to1.a5.dispatch"];

/// A twin operand: on the device, or rebuilt on the host after a failed step.
enum V {
    D(DevBuf<E>),
    H(Vec<E>),
}

type Sc = (E, SumcheckExtProof, Vec<E>, E, E);

/// The device-test fault points live in a test-only file.
#[cfg(test)]
pub(crate) mod fault;
#[cfg(test)]
use fault::{forced, note_resume};

/// Non-test builds have no fault point.
#[cfg(not(test))]
#[inline(always)]
fn forced(_at: &'static str) -> DevResult<()> {
    Ok(())
}

#[cfg(not(test))]
#[inline(always)]
fn note_resume() {}

fn eq_dev(z: &[E]) -> DevResult<DevView<E>> {
    forced("a5::eq")?;
    let b = k3::eq(z, Stream::main())?;
    if b.len() != 1usize << z.len() {
        return Err(DevErr::Shape("a5: eq length"));
    }
    Ok(b.view())
}

fn lift_dev(x: &DevView<B>, len: usize) -> DevResult<DevBuf<E>> {
    forced("a5::lift")?;
    let mut out = DevBuf::<E>::alloc(len, Class::Work)?;
    k1::lift(x, &mut out, Stream::main())?;
    Ok(out)
}

fn rlc_dev(eqs: &[DevView<E>], alpha: E, len: usize) -> DevResult<DevBuf<E>> {
    forced("a5::rlc")?;
    let pw = model::powers(alpha, eqs.len());
    let terms: Vec<(E, &DevView<E>)> = pw.iter().copied().zip(eqs.iter()).collect();
    let w = k3::rlc(&terms, Stream::main())?;
    if w.len() != len {
        return Err(DevErr::Shape("a5: rlc length"));
    }
    Ok(w)
}

fn host_of(pr: &mut TwinProbe, v: V, rebuild: impl FnOnce() -> Vec<E>) -> Vec<E> {
    match v {
        V::H(h) => h,
        V::D(d) => {
            let view = d.view();
            pr.step(|| ffi::download_view(&view), rebuild)
        }
    }
}

/// `prove_ext(w, f)` on K3 when both are on the device, else on the host.
/// `None` only when the engine failed after its first transcript call.
fn sumcheck2(
    pr: &mut TwinProbe,
    w: V,
    f: V,
    rebuild_w: impl FnOnce() -> Vec<E>,
    rebuild_f: impl FnOnce() -> Vec<E>,
    t: &mut Transcript,
) -> Option<Sc> {
    let (w, f) = match (w, f) {
        (V::D(w), V::D(f)) => {
            let (wv, fv) = (w.view(), f.view());
            let mut rec: Vec<([E; 3], E)> = Vec::new();
            let r = {
                let mut inner = k3::fs2(t);
                let mut fs = |m: &[E; 3]| {
                    let c = inner(m);
                    rec.push((*m, c));
                    c
                };
                let src = |v: &DevView<E>| k3::Src::Dev { dev: v.clone(), host: None };
                // n = 0: no rounds; K3 refuses a device-only operand there.
                (wv.len() >= 2).then(|| forced("a5::prove2").and_then(|_| k3::prove2(src(&wv), src(&fv), &mut fs)))
            };
            match r {
                Some(Ok(sc)) => return Some((sc.claimed_sum, sc.proof, sc.point, sc.f_final, sc.g_final)),
                Some(Err(e)) => pr.step(|| Err::<(), _>(e), || ()),
                None => {}
            }
            let (hw, hf) = (pr.step(|| ffi::download_view(&wv), rebuild_w), pr.step(|| ffi::download_view(&fv), rebuild_f));
            if !rec.is_empty() {
                return Some(resume_host(hw, hf, rec, t));
            }
            (hw, hf)
        }
        (w, f) => (host_of(pr, w, rebuild_w), host_of(pr, f, rebuild_f)),
    };
    Some(crate::sumcheck_ext::prove_ext(&w, &f, t))
}

/// A K3 failure after its first `fs`: replay the recorded rounds, then the
/// rest on the host, as `prove_ext` (no abort).
fn resume_host(mut a: Vec<E>, mut b: Vec<E>, rec: Vec<([E; 3], E)>, t: &mut Transcript) -> Sc {
    use crate::sumcheck_ext::{fold_ext, round_poly_ext};
    note_resume();
    let n = a.len().trailing_zeros() as usize;
    let (mut rps, mut point) = (Vec::with_capacity(n), Vec::with_capacity(n));
    for (m, r) in rec {
        (a, b) = (fold_ext(&a, r), fold_ext(&b, r));
        rps.push(m);
        point.push(r);
    }
    while rps.len() < n {
        let m = round_poly_ext(&a, &b);
        zkml_reduction::sumcheck_form_b::absorb_round3(t, &m);
        let r = challenge_goldilocks2(t);
        (a, b) = (fold_ext(&a, r), fold_ext(&b, r));
        rps.push(m);
        point.push(r);
    }
    (rps[0][0] + rps[0][1], SumcheckExtProof { round_polys: rps }, point, a[0], b[0])
}

fn give_up<T>() -> Option<T> {
    let _ = ffi::clear_error();
    None
}

/// H28 (`resident/reduce.rs`, first statement of `batch_claims`).
pub fn hook_batch_claims(
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Option<(EvalClaim<E>, BatchClaimsProof)> {
    let mut pr = TwinProbe::new("sub.1to1.a5.batch");
    crate::profile::timed("sub.1to1.a5.batch", || claims_twin(&mut pr, p, buf, n_vars, claims, t))
}

fn claims_twin(
    pr: &mut TwinProbe,
    p: &mut GpuPipeline,
    buf: &DeviceResident<B>,
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Option<(EvalClaim<E>, BatchClaimsProof)> {
    model::claims_plan(buf.len(), n_vars, claims).ok()?;
    let len = 1usize << n_vars;
    let pre = pr.try_dev(|| {
        forced("a5::batch.pre")?;
        let bv = match mirror::from_resident(buf) {
            Some(v) => v,
            None if buf.is_absent() => return Err(DevErr::Shape("a5: lazy buffer with no handle")),
            None => mirror::view_or_upload(buf.host_view())?,
        };
        if bv.len() != len {
            return Err(DevErr::Shape("a5: buffer length"));
        }
        Ok((bv, DevBuf::<E>::zeroed(len, Class::Work)?))
    });
    let Some((bv, w0)) = pre else { return give_up() };
    absorb_eval_claims(t, claims);
    let alpha = challenge_goldilocks2(t);
    let w = pr.step(
        || {
            let mut w = w0;
            let pw = model::powers(alpha, claims.len());
            forced("a5::batch.scatter")?;
            ffi::add_at(&mut w, &model::bool_scatter(claims, &pw))?;
            for (c, &pj) in claims.iter().zip(&pw) {
                if !model::is_boolean(&c.point) {
                    ffi::axpy(&mut w, 0, pj, &eq_dev(&c.point)?)?;
                }
            }
            Ok(V::D(w))
        },
        || V::H(model::rlc_w(n_vars, claims, alpha)),
    );
    let fe = match w {
        V::D(_) => pr.step(|| lift_dev(&bv, len).map(V::D), || V::H(host_lift(&p.materialize(buf)))),
        V::H(_) => V::H(host_lift(&p.materialize(buf))),
    };
    let host_f = || host_lift(&p.materialize(buf));
    let (_s, sumcheck, point, _wf, g_final) =
        sumcheck2(pr, w, fe, || model::rlc_w(n_vars, claims, alpha), host_f, t)?;
    Some((EvalClaim { point, value: g_final }, BatchClaimsProof { sumcheck, f_final: g_final, masked: None }))
}

fn host_lift(x: &[B]) -> Vec<E> {
    x.par_iter().map(|&v| model::lift_b(v)).collect()
}

/// H29 (`stark/attn/ext.rs`, first statement of `prove_batch_slots_ext`).
pub fn hook_batch_slots(
    f: &[B],
    n_vars: usize,
    n_slot_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Option<(EvalClaim<E>, BatchTwoProofExt)> {
    let mut pr = TwinProbe::new("sub.1to1.a5.slots");
    crate::profile::timed("sub.1to1.a5.slots", || slots_twin(&mut pr, f, n_vars, n_slot_vars, claims, t))
}

fn slots_twin(
    pr: &mut TwinProbe,
    f: &[B],
    n_vars: usize,
    nsv: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Option<(EvalClaim<E>, BatchTwoProofExt)> {
    let slots = model::slot_plan(f.len(), n_vars, nsv, claims).ok()?;
    let len = 1usize << n_vars;
    let pre = pr.try_dev(|| {
        forced("a5::slots.pre")?;
        Ok((mirror::view_or_upload(f)?, DevBuf::<E>::zeroed(len, Class::Work)?))
    });
    let Some((fv, w0)) = pre else { return give_up() };
    crate::profile::claim_batch_walk(claims.len() as u64);
    let _bkt = crate::profile::scope_cpu("bkt.claimbatch");
    crate::profile::hist("bkt.claimbatch.elems", n_vars as u64, 1u128 << n_vars);
    absorb_eval_claims(t, claims);
    let alpha = challenge_goldilocks2(t);
    let lo = n_vars - nsv;
    let w = pr.step(
        || {
            let mut w = w0;
            let mut last: Option<(&[E], DevView<E>)> = None;
            for ((c, &s), pj) in claims.iter().zip(&slots).zip(model::powers(alpha, claims.len())) {
                let pre = &c.point[..lo];
                let eq = match last.take() {
                    Some((q, e)) if q == pre => e,
                    _ => eq_dev(pre)?,
                };
                forced("a5::slots.axpy")?;
                ffi::axpy(&mut w, s << lo, pj, &eq)?;
                last = Some((pre, eq));
            }
            Ok(V::D(w))
        },
        || V::H(model::slot_w(n_vars, nsv, claims, &slots, alpha)),
    );
    let fe = match w {
        V::D(_) => pr.step(|| lift_dev(&fv, len).map(V::D), || V::H(host_lift(f))),
        V::H(_) => V::H(host_lift(f)),
    };
    drop(fv);
    let (_s, sumcheck, point, _wf, f_final) =
        sumcheck2(pr, w, fe, || model::slot_w(n_vars, nsv, claims, &slots, alpha), || host_lift(f), t)?;
    Some((EvalClaim { point, value: f_final }, BatchTwoProofExt { sumcheck, f_final }))
}

/// H29b (`stark/attn/ext.rs`, `prove_batch_slots_collapsed_ext`, after its
/// assert): the collapsed claim batch.
#[allow(clippy::type_complexity)]
pub fn hook_batch_slots_collapsed(
    cols: &[&[B]],
    n: usize,
    n_slot_vars: usize,
    nv: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Option<(EvalClaim<E>, BatchTwoProofExt, Vec<E>)> {
    let mut pr = TwinProbe::new("sub.1to1.a5.dispatch");
    crate::profile::timed("sub.1to1.a5.dispatch", || coll_twin(&mut pr, cols, n, n_slot_vars, nv, claims, t))
}

#[allow(clippy::type_complexity)]
fn coll_twin(
    pr: &mut TwinProbe,
    cols: &[&[B]],
    n: usize,
    nsv: usize,
    nv: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Option<(EvalClaim<E>, BatchTwoProofExt, Vec<E>)> {
    let layout = slot_layout(n, nsv, cols.len(), nv, claims)?;
    let len = 1usize << n;
    let list = model::hole_list(&layout, nsv);
    let pre = pr.try_dev(|| {
        forced("a5::dispatch.pre")?;
        let cv = cols.iter().map(|c| mirror::view_or_upload(*c)).collect::<DevResult<Vec<_>>>()?;
        let eqs = layout.points.iter().map(|z| eq_dev(z)).collect::<DevResult<Vec<_>>>()?;
        let live: Vec<(usize, (&DevView<E>, &DevView<B>))> = list
            .iter()
            .enumerate()
            .filter(|(_, (_, s))| *s < cv.len())
            .map(|(j, &(k, s))| (j, (&eqs[k], &cv[s])))
            .collect();
        let vals = ffi::dots(&live.iter().map(|x| x.1).collect::<Vec<_>>(), len)?;
        let mut extra = vec![E::from(0u64); list.len()];
        for ((j, _), v) in live.iter().zip(vals) {
            extra[*j] = v;
        }
        Ok((cv, eqs, extra))
    });
    let Some((cv, eqs, extra)) = pre else { return give_up() };
    crate::profile::claim_batch_walk(claims.len() as u64);
    let _bkt = crate::profile::scope_cpu("bkt.claimbatch");
    crate::profile::hist("bkt.claimbatch.elems", n as u64, 1u128 << n);
    let Some((rho, collapsed)) = slot_collapse(t, claims, &layout, nsv, &extra) else { return give_up() };
    let er = model::eq_table(&rho);
    let g = pr.step(
        || {
            forced("a5::dispatch.g")?;
            ffi::collapse_g(&cv, &er, len).map(V::D)
        },
        || V::H(model::collapse_g(cols, &er, len)),
    );
    drop(cv);
    absorb_eval_claims(t, &collapsed);
    let alpha = challenge_goldilocks2(t);
    let host_eqs = || layout.points.iter().map(|z| model::eq_table(z)).collect::<Vec<_>>();
    let w = match g {
        V::D(_) => pr.step(|| rlc_dev(&eqs, alpha, len).map(V::D), || V::H(model::collapsed_w(&host_eqs(), alpha, len))),
        V::H(_) => V::H(model::collapsed_w(&host_eqs(), alpha, len)),
    };
    drop(eqs);
    let (_s, sumcheck, p, _wf, f_final) = sumcheck2(
        pr,
        w,
        g,
        || model::collapsed_w(&host_eqs(), alpha, len),
        || model::collapse_g(cols, &er, len),
        t,
    )?;
    Some((
        EvalClaim { point: slot_collapsed_point(&p, &rho, nv), value: f_final },
        BatchTwoProofExt { sumcheck, f_final },
        extra,
    ))
}
