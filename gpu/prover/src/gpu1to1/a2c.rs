//! A2c: cast lookup values, multiplicities and the MLP logup (hooks H7, H24,
//! H24b, H37 `hook_a2c_logup`, H37b). Multiplicities count with the K1
//! histogram; the quantize oracle is `model::a8`.
//!
//! H7, H24 and H24b take no transcript: any device error returns `None` after
//! the CUDA error clear, and the host body runs. H37b (the MLP
//! gate anchor commit) returns `None` only before its pad draw.

use crate::committed_cast::LogupInstVirtual;
use crate::committed_cast_lean::Slot;
use crate::gpu1to1::a2c_ffi as ffi;
use crate::gpu1to1::core::{e_limbs, DevErr, DevResult, TwinProbe, B, E, EXT_D};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::mirror;
use crate::hash_pcs::LigeroPcs;
use crate::transcript::Transcript;

pub const KEYS: &[&str] = &["sub.1to1.a2c.wvals", "sub.1to1.a2c.mult", "sub.1to1.a2c.logup", "sub.1to1.a2c.anchor"];

/// A mirror hit, else a plain upload that is not published: an input whose
/// host vector the twin does not own leaves no registry entry behind.
pub(crate) fn lookup_or_upload<T: crate::gpu1to1::core::DevElem>(host: &[T]) -> DevResult<mirror::DevView<T>> {
    match mirror::lookup(host) {
        Some(v) => Ok(v),
        None => Ok(DevBuf::upload(host, Class::Work)?.view()),
    }
}

/// A mirror scope while A2c is on: the copies a hook site publishes leave the
/// registry with the site's host vectors.
pub fn scope_on(label: &'static str) -> Option<mirror::MirrorScope> {
    crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::A2c).then(|| mirror::scope(label))
}

/// Test-only fault injection: the step at which the next twin call fails.
#[cfg(test)]
pub(crate) mod fault {
    use std::cell::Cell;
    thread_local! { static AT: Cell<Option<&'static str>> = const { Cell::new(None) }; }
    pub(crate) fn set(at: Option<&'static str>) {
        AT.with(|c| c.set(at));
    }
    pub(crate) fn hit(at: &'static str) -> bool {
        AT.with(|c| c.get() == Some(at))
    }
}

#[inline]
fn inject(at: &'static str) -> DevResult<()> {
    #[cfg(test)]
    if fault::hit(at) {
        return Err(DevErr::Cuda { rc: -99, at });
    }
    let _ = at;
    Ok(())
}

fn rc_ok(rc: i32, at: &'static str) -> DevResult<()> {
    if rc == 0 { Ok(()) } else { Err(DevErr::Cuda { rc, at }) }
}

fn none_after_clear<T>(r: Option<T>) -> Option<T> {
    if r.is_none() {
        let _ = ffi::clear_error();
    }
    r
}

// ---------------------------------------------------------------------------
// H24: witness values
// ---------------------------------------------------------------------------

const KIND_FOLD: u64 = 0;
const KIND_RANGE: u64 = 1;
const KIND_PAD: u64 = 2;
const COL_A: usize = crate::committed_cast_lean::L_A;
const COL_Q: usize = crate::committed_cast_lean::L_Q;

/// The device slot plan: 5 canonical `u64` per slot (kind, col_a, col_b,
/// coef, add), with the columns renumbered into `used` order.
pub(crate) fn slot_plan(
    sl: &[Slot],
    widths: &[u32],
    lambda: B,
    mu: B,
    n_cols: usize,
) -> DevResult<(Vec<u64>, Vec<usize>)> {
    let mut used: Vec<usize> = Vec::new();
    let mut at = |c: usize| -> DevResult<u64> {
        if c >= n_cols {
            return Err(DevErr::Shape("a2c: slot column out of range"));
        }
        let k = match used.iter().position(|&u| u == c) {
            Some(k) => k,
            None => {
                used.push(c);
                used.len() - 1
            }
        };
        Ok(k as u64)
    };
    let mut plan = Vec::with_capacity(5 * sl.len());
    for &s in sl {
        let t = match s {
            Slot::Fold => 0u64,
            Slot::Range(_, w) | Slot::Pad(w) => match widths.iter().position(|&x| x == w) {
                Some(i) => 1 + i as u64,
                None => return Err(DevErr::Shape("a2c: slot width not registered")),
            },
        };
        let add = crate::spec_gl::to_u64(mu * B::from(t));
        let row = match s {
            Slot::Fold => [KIND_FOLD, at(COL_A)?, at(COL_Q)?, crate::spec_gl::to_u64(lambda), add],
            Slot::Range(c, _) => [KIND_RANGE, at(c)?, 0, 0, add],
            Slot::Pad(_) => [KIND_PAD, 0, 0, 0, add],
        };
        plan.extend_from_slice(&row);
    }
    Ok((plan, used))
}

/// Device twin of `lookup_wvals`; publishes the output's device copy.
pub(crate) fn wvals_dev(
    cols: &[Vec<B>],
    lambda: B,
    mu: B,
    sl: &[Slot],
    widths: &[u32],
    n: usize,
) -> DevResult<Vec<B>> {
    wvals_with(cols, lambda, mu, sl, widths, n, |out| {
        inject("wvals.download")?;
        let host = out.download()?;
        mirror::publish(&host, out);
        Ok(host)
    })
}

/// `lookup_wvals` into a device buffer (`sl.len() * n`, slot-major), then
/// `finish` on it while the inputs are still held.
fn wvals_with<R>(
    cols: &[Vec<B>],
    lambda: B,
    mu: B,
    sl: &[Slot],
    widths: &[u32],
    n: usize,
    finish: impl FnOnce(DevBuf<B>) -> DevResult<R>,
) -> DevResult<R> {
    let (plan, used) = slot_plan(sl, widths, lambda, mu, cols.len())?;
    let total = sl.len().checked_mul(n).ok_or(DevErr::Shape("a2c: wvals length overflows"))?;
    let mut views = Vec::with_capacity(used.len().max(1));
    for &c in &used {
        if cols[c].len() < n {
            return Err(DevErr::Shape("a2c: short column"));
        }
        views.push(mirror::view_or_upload(&cols[c])?);
    }
    let ptrs: Vec<u64> = views.iter().map(|v| v.ptr() as u64).collect();
    let d_ptrs = DevBuf::<u64>::upload(if ptrs.is_empty() { &[0u64] } else { &ptrs }, Class::Work)?;
    let d_plan = DevBuf::<u64>::upload(&plan, Class::Work)?;
    let mut out = DevBuf::<B>::alloc(total, Class::Persist)?;
    inject("wvals.launch")?;
    // SAFETY: every pointer is a live device buffer of the length the plan reads.
    let rc = unsafe {
        ffi::zkml_1to1_a2c_wvals(d_ptrs.ptr() as *const *const u64, d_plan.ptr(), sl.len() as u64, n as u64, out.ptr_mut(), Stream::main().raw())
    };
    rc_ok(rc, "a2c::wvals")?;
    let r = finish(out);
    drop(views);
    r
}

/// H24 (`committed_cast_lean.rs`, the `let wvals` expression). Base types, as
/// `lookup_wvals`; `lambda`, `mu` are the `.c0` squeezes.
pub fn hook_wvals(cols: &[Vec<B>], lambda: B, mu: B, sl: &[Slot], widths: &[u32], n: usize) -> Option<Vec<B>> {
    let mut p = TwinProbe::new("sub.1to1.a2c.wvals");
    let r = crate::profile::timed("sub.1to1.a2c.wvals", || p.try_dev(|| wvals_dev(cols, lambda, mu, sl, widths, n)));
    none_after_clear(r)
}

// ---------------------------------------------------------------------------
// H7: multiplicities
// ---------------------------------------------------------------------------

const OFF_TABLE: &str = "a2c: w value off table";

/// Device twin of `multiplicities_ext`. An off-table `w` is `DevErr::Shape`:
/// the host body then makes the refusal (the device never decides one).
pub(crate) fn mult_dev(w: &[E], table: &[E]) -> DevResult<Vec<u64>> {
    if table.is_empty() || table.len() >= (1usize << 31) || w.len() >= (1usize << 32) {
        return Err(DevErr::Shape("a2c: multiplicity sizes"));
    }
    let cap = (2 * table.len()).next_power_of_two();
    let d_w = lookup_or_upload(w)?;
    let d_t = lookup_or_upload(table)?;
    let mut slots = DevBuf::<u32>::alloc(cap, Class::Work)?;
    let mut keys = DevBuf::<u32>::alloc(w.len().max(1), Class::Work)?;
    let mut counts = DevBuf::<u64>::zeroed(table.len(), Class::Work)?;
    let mut d_err = DevBuf::<u32>::zeroed(1, Class::Work)?;
    inject("mult.launch")?;
    // SAFETY: the buffers have the lengths the entry reads and writes.
    let rc = unsafe {
        ffi::zkml_1to1_a2c_mult(
            d_w.ptr(),
            w.len() as u64,
            d_t.ptr(),
            table.len() as u32,
            slots.ptr_mut() as *mut u32,
            cap as u64,
            keys.ptr_mut() as *mut u32,
            counts.ptr_mut(),
            d_err.ptr_mut() as *mut i32,
            Stream::main().raw(),
        )
    };
    if rc == ffi::RC_OFF_TABLE {
        return Err(DevErr::Shape(OFF_TABLE));
    }
    rc_ok(rc, "a2c::mult")?;
    inject("mult.download")?;
    counts.download()
}

/// H7 (`logup_ftree.rs`, the `arg.ftree.mult` closure of
/// `prove_ftree_virtual_with`). Inner type = `multiplicities_ext`'s.
pub fn hook_multiplicities_ext(w: &[E], table: &[E]) -> Option<Option<Vec<u64>>> {
    let mut p = TwinProbe::new("sub.1to1.a2c.mult");
    let r = crate::profile::timed("sub.1to1.a2c.mult", || p.try_dev(|| mult_dev(w, table)));
    none_after_clear(r).map(Some)
}

// ---------------------------------------------------------------------------
// H37: MLP gate logup
// ---------------------------------------------------------------------------

/// `g = alpha - w` and `h = 1 / g` into `g`, `h` (`w.len()` each). A zero in
/// `g` is `DevErr::Shape`: the host body then reaches the pin's own panic.
pub(crate) fn logup_gh_into(w: &mirror::DevView<E>, alpha: E, g: &mut DevBuf<E>, h: &mut DevBuf<E>) -> DevResult<()> {
    let n = w.len();
    if g.len() < n || h.len() < n {
        return Err(DevErr::Shape("a2c: logup g/h lengths"));
    }
    let mut d_err = DevBuf::<u32>::zeroed(1, Class::Work)?;
    let a = e_limbs(&alpha);
    inject("logup.gh")?;
    // SAFETY: `w`, `g`, `h` hold `n` elements; `a` EXT_D limbs; `d_err` one int.
    let rc = unsafe {
        ffi::zkml_1to1_a2c_logup_gh(w.ptr(), n as u64, a.as_ptr(), g.ptr_mut(), h.ptr_mut(), d_err.ptr_mut() as *mut i32, Stream::main().raw())
    };
    if rc == ffi::RC_ZERO_G {
        return Err(DevErr::Shape("a2c: a zero in alpha - w"));
    }
    rc_ok(rc, "a2c::logup_gh")
}

/// Limb `limb` of the first `n` elements of `h`, zero-extended to `out.len()`.
pub(crate) fn logup_limb_into(h: &mirror::DevView<E>, n: usize, limb: usize, out: &mut DevBuf<B>) -> DevResult<()> {
    if n > h.len() || out.len() < n || limb >= EXT_D {
        return Err(DevErr::Shape("a2c: logup limb lengths"));
    }
    inject("logup.limb")?;
    // SAFETY: `h` holds at least `n` elements and `out` holds `out.len()`.
    let rc = unsafe {
        ffi::zkml_1to1_a2c_logup_limb(h.ptr(), n as u64, out.len() as u64, limb as i32, out.ptr_mut(), Stream::main().raw())
    };
    rc_ok(rc, "a2c::logup_limb")
}

/// The all-ones column of sum-check A.
pub(crate) fn logup_ones_dev(n: usize) -> DevResult<DevBuf<E>> {
    let mut o = DevBuf::<E>::alloc(n.max(1), Class::Work)?;
    inject("logup.ones")?;
    // SAFETY: `o` holds `n` elements.
    let rc = unsafe { ffi::zkml_1to1_a2c_logup_ones(o.ptr_mut(), n as u64, Stream::main().raw()) };
    rc_ok(rc, "a2c::logup_ones")?;
    Ok(o)
}

/// Every device buffer of the logup, allocated before the first write.
struct LogupBufs {
    w: mirror::DevView<E>,
    g: Option<DevBuf<E>>,
    h: Option<DevBuf<E>>,
    limbs: Vec<Option<DevBuf<B>>>,
    ones: mirror::DevView<E>,
}

impl LogupBufs {
    fn new(w: &[E], nv: usize) -> DevResult<Self> {
        let n = w.len();
        let w = lookup_or_upload(w)?;
        let g = Some(DevBuf::<E>::alloc(n, Class::Work)?);
        let h = Some(DevBuf::<E>::alloc(n, Class::Work)?);
        let mut limbs = Vec::with_capacity(EXT_D);
        for _ in 0..EXT_D {
            limbs.push(Some(DevBuf::<B>::alloc(1 << nv, Class::Work)?));
        }
        Ok(LogupBufs { w, g, h, limbs, ones: logup_ones_dev(n)?.view() })
    }
}

/// A stub (`Unimplemented`) of K3 or K5 runs that step on the host and
/// is not a fallback; any other device error is.
fn settle<T>(p: &mut TwinProbe, r: DevResult<T>, host: impl FnOnce() -> T) -> T {
    match r {
        Err(DevErr::Unimplemented(_)) => host(),
        r => p.step(|| r, host),
    }
}

/// H37 (`committed_cast.rs`, first statement of
/// `prove_logup_virtual_ext_hiding`). Outer `None`: the pin body. `Some(None)`:
/// the pin's own `None`.
#[allow(clippy::type_complexity)]
pub fn hook_logup_ext(
    w: &[E],
    table: &[E],
    pcs: &LigeroPcs,
    t: &mut Transcript,
    hide: bool,
) -> Option<Option<(LogupInstVirtual, Vec<E>)>> {
    let mut p = TwinProbe::new("sub.1to1.a2c.logup");
    let _ms = mirror::scope("a2c.logup");
    let r = crate::profile::timed("sub.1to1.a2c.logup", || logup_twin(&mut p, w, table, pcs, t, hide));
    none_after_clear(r)
}

#[allow(clippy::type_complexity)]
fn logup_twin(
    p: &mut TwinProbe,
    w: &[E],
    table: &[E],
    pcs: &LigeroPcs,
    t: &mut Transcript,
    hide: bool,
) -> Option<Option<(LogupInstVirtual, Vec<E>)>> {
    use crate::committed_cast::{absorb_logup_public_ext, batch_inverse, eq_weights_ext, rhs_sum_ext};
    use crate::goldilocks::challenge_goldilocks2;
    use crate::hash_pcs::{MultilinearPcs, MultilinearPcsProve};
    use crate::profile::scope;
    use ark_ff::{One, Zero};
    use zkml_reduction::committed_cast_logup::{helper_pad_vars, multiplicities_ext, zero_extended};

    // a. Before the commit: no transcript write, so a refusal or a device error
    // leaves the transcript as it was.
    let n = w.len().trailing_zeros() as usize;
    if 1usize << n != w.len() {
        return Some(None);
    }
    let m = {
        let _g = scope("ccl.logup.mult");
        match mult_dev(w, table) {
            Err(DevErr::Shape(OFF_TABLE)) if multiplicities_ext(w, table).is_none() => return Some(None),
            r => p.try_dev(|| r)?,
        }
    };
    let e = helper_pad_vars(n, pcs.queries, hide);
    let nv = n + e;
    let mut bufs = p.try_dev(|| LogupBufs::new(w, nv))?;
    let (mut g_buf, mut h_buf) = (bufs.g.take()?, bufs.h.take()?);
    let ones_h = vec![E::one(); w.len()];

    // b. The commit: absorbs in the pin's order.
    {
        let _g = scope("ccl.logup.absorb");
        absorb_logup_public_ext(t, table, &m);
    }
    let alpha = challenge_goldilocks2(t);

    // c. g, h on the device with host copies; the host body is the pin's.
    let mut live = true;
    let (g, h) = {
        let _g = scope("ccl.logup.inv");
        let dev = logup_gh_into(&bufs.w, alpha, &mut g_buf, &mut h_buf).and_then(|_| {
            inject("logup.gh.download")?;
            Ok((g_buf.download()?, h_buf.download()?))
        });
        p.step(
            || dev,
            || {
                live = false;
                let g: Vec<E> = w.iter().map(|&wi| alpha - wi).collect();
                let h = batch_inverse(&g).expect("alpha != w_i whp"); // 1TO1-PANIC-OK: pin src/committed_cast.rs:375-378
                (g, h)
            },
        )
    };
    let Some(_s) = rhs_sum_ext(alpha, table, &m) else {
        return Some(None);
    };
    let (g_dev, h_dev) = (g_buf.view(), h_buf.view());

    // d. Helper commits: h0, h1 (and h2 at k = 3), each its own pad, drawn once.
    let (h0_prover, h0_comm, h1_prover, h1_comm, h2_pc) = {
        let _g = scope("ccl.logup.helper_commit");
        let pad = zkml_reduction::hash_pcs::pad_len(nv, pcs.queries, hide);
        let lc = zkml_reduction::hash_pcs::lc_split(nv, pcs.queries);
        let (m_cols, m_rows) = (1usize << lc, 1usize << (nv - lc));
        let n_enc = 2 * m_cols;
        let mut commit_limb = |limb: usize| {
            let host_col = || -> Vec<B> {
                let mut c: Vec<B> = h.iter().map(|x| crate::goldilocks::ext_coords(x)[limb]).collect();
                c.resize(1usize << nv, B::zero());
                c
            };
            let col: Vec<B> = match (live, bufs.limbs[limb].take()) {
                (true, Some(mut buf)) => {
                    let dev = logup_limb_into(&h_dev, w.len(), limb, &mut buf).and_then(|_| {
                        inject("logup.limb.download")?;
                        buf.download()
                    });
                    match dev {
                        Ok(c) => {
                            p.step(|| Ok(()), || ());
                            mirror::publish(&c, buf);
                            c
                        }
                        Err(err) => p.step(|| Err(err), host_col),
                    }
                }
                _ => host_col(),
            };
            let (pv, registered) = crate::hash_pcs::draw_pad::<B>(m_rows, pad, &col);
            let parts = inject("logup.commit")
                .and_then(|_| crate::gpu1to1::k5::commit(&col, &pv, pad, m_rows, m_cols, n_enc, false));
            match parts {
                Ok(parts) => {
                    p.step(|| Ok(()), || ());
                    crate::hash_pcs::state_from_parts(col, pv, pad, registered, parts, m_rows, m_cols, n_enc)
                }
                Err(err) => {
                    settle(p, Err::<(), _>(err), || ());
                    crate::hash_pcs::commit_owned_given_pad(pcs, col, nv, pv, pad, registered)
                }
            }
        };
        let (h0p, h0c) = commit_limb(0);
        let (h1p, h1c) = commit_limb(1);
        #[cfg(feature = "field_k3")]
        let h2 = commit_limb(2);
        #[cfg(not(feature = "field_k3"))]
        let h2 = ();
        (h0p, h0c, h1p, h1c, h2)
    };
    #[cfg(feature = "field_k3")]
    let (h2_prover, h2_comm) = h2_pc;
    #[cfg(not(feature = "field_k3"))]
    let () = h2_pc;
    // e. The commitment absorbs, h0 first.
    MultilinearPcs::<B>::absorb_commitment(pcs, &h0_comm, t);
    MultilinearPcs::<B>::absorb_commitment(pcs, &h1_comm, t);
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(pcs, &h2_comm, t);

    // f. sc_a over (h, ones), tau, sc_b over (eq, h, g).
    let (_sum_a, sc_a, pt_a) = {
        let _g = scope("ccl.logup.sc_a");
        let r = if live {
            let r = inject("logup.sc_a").and_then(|_| {
                crate::gpu1to1::k3::prove2(
                    crate::gpu1to1::k3::Src::Dev { dev: h_dev.clone(), host: Some(&h) },
                    crate::gpu1to1::k3::Src::Dev { dev: bufs.ones.clone(), host: Some(&ones_h) },
                    &mut crate::gpu1to1::k3::fs2(t),
                )
            });
            r
        } else {
            Err(DevErr::Unimplemented("a2c: h is host-only"))
        };
        let r = r.map(|sc| (sc.claimed_sum, sc.proof, sc.point));
        settle(p, r, || {
            let (s_a, pr, pt, _, _) = crate::sumcheck_ext::prove_ext(&h, &ones_h, t);
            (s_a, pr, pt)
        })
    };
    let tau: Vec<E> = (0..n).map(|_| challenge_goldilocks2(t)).collect();
    let (_sum_b, sc_b, pt_b) = {
        let _g = scope("ccl.logup.sc_b");
        let eq_dev = crate::gpu1to1::k3::eq(&tau, Stream::main()).and_then(|b| Ok((b.download()?, b.view())));
        let (eq_h, eq_v) = match eq_dev {
            Ok((hh, v)) => {
                p.step(|| Ok(()), || ());
                (hh, Some(v))
            }
            Err(err) => (settle(p, Err(err), || eq_weights_ext(&tau)), None),
        };
        let r = if live {
            let src_eq = match &eq_v {
                Some(v) => crate::gpu1to1::k3::Src::Dev { dev: v.clone(), host: Some(&eq_h) },
                None => crate::gpu1to1::k3::Src::Host(&eq_h),
            };
            let r = inject("logup.sc_b").and_then(|_| {
                crate::gpu1to1::k3::prove3(
                    src_eq,
                    crate::gpu1to1::k3::Src::Dev { dev: h_dev.clone(), host: Some(&h) },
                    crate::gpu1to1::k3::Src::Dev { dev: g_dev.clone(), host: Some(&g) },
                    &mut crate::gpu1to1::k3::fs3(t),
                )
            });
            r
        } else {
            Err(DevErr::Unimplemented("a2c: h is host-only"))
        };
        let r = r.map(|sc| (sc.claimed_sum, sc.proof, sc.point));
        settle(p, r, || {
            let (s_b, pr, pt, _, _, _) = crate::sumcheck_ext::prove3_ext(&eq_h, &h, &g, t);
            (s_b, pr, pt)
        })
    };
    drop(bufs);

    // g. The 4 opens stay in the pin (their row-combine is H11b).
    let _go = scope("ccl.logup.open");
    let (xa, xb) = (zero_extended(&pt_a, e), zero_extended(&pt_b, e));
    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &xa, t);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &xa, t);
    #[cfg(feature = "field_k3")]
    let (h2_a, h2_a_proof) = pcs.open_ext(&h2_prover, &xa, t);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &xb, t);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &xb, t);
    #[cfg(feature = "field_k3")]
    let (h2_b, h2_b_proof) = pcs.open_ext(&h2_prover, &xb, t);
    drop(_go);
    Some(Some((
        LogupInstVirtual {
            multiplicities: m,
            h0_comm,
            h1_comm,
            sc_a,
            sc_b,
            h0_a,
            h1_a,
            h0_a_proof,
            h1_a_proof,
            h0_b,
            h1_b,
            h0_b_proof,
            h1_b_proof,
            #[cfg(feature = "field_k3")]
            h2: zkml_reduction::committed_cast_logup::HelperCol2 {
                comm: h2_comm,
                a: h2_a,
                a_proof: h2_a_proof,
                b: h2_b,
                b_proof: h2_b_proof,
            },
        },
        pt_b,
    )))
}

// ---------------------------------------------------------------------------
// H24b: the tree arm's lifted witness values and table
// ---------------------------------------------------------------------------

/// Device twin of `lookup_wvals` then the tree arm's lift (`(x, 0)`, as the
/// pin's `lift`). Publishes the lifted copy, which H7 reads with no upload.
pub(crate) fn wvals_ext_dev(
    cols: &[Vec<B>],
    lambda: B,
    mu: B,
    sl: &[Slot],
    widths: &[u32],
    n: usize,
    table: &[B],
) -> DevResult<(Vec<E>, Vec<E>)> {
    let host = wvals_with(cols, lambda, mu, sl, widths, n, |out| {
        let total = out.len();
        let mut ext = DevBuf::<E>::alloc(total, Class::Persist)?;
        inject("wvalsx.lift")?;
        // SAFETY: `out` holds `total` B and `ext` as many E.
        let rc = unsafe { crate::gpu1to1::a6_ffi::zkml_1to1_a6_lift(out.ptr(), total as u64, ext.ptr_mut(), Stream::main().raw()) };
        rc_ok(rc, "a2c::wvals_lift")?;
        inject("wvalsx.download")?;
        let host = ext.download()?;
        drop(out);
        mirror::publish(&host, ext);
        Ok(host)
    })?;
    let table_e: Vec<E> = table.iter().map(|&x| zkml_reduction::committed_cast_lean::lift(x)).collect();
    Ok((host, table_e))
}

/// H24b (`committed_cast_lean.rs`, before H24, tree arm only): `(wvals_e,
/// table_e)` as the pin's `ccl.ftree_lift` builds them.
pub fn hook_wvals_ext(
    cols: &[Vec<B>],
    lambda: B,
    mu: B,
    sl: &[Slot],
    widths: &[u32],
    n: usize,
    table: &[B],
) -> Option<(Vec<E>, Vec<E>)> {
    let mut p = TwinProbe::new("sub.1to1.a2c.wvals");
    let r = crate::profile::timed("sub.1to1.a2c.wvals", || {
        p.try_dev(|| wvals_ext_dev(cols, lambda, mu, sl, widths, n, table))
    });
    none_after_clear(r)
}

/// k = 3 slot plan: kind, col_a, col_b, then `coef` and `add` as EXT_D limbs.
#[cfg(feature = "field_k3")]
fn slot_plan_ext(sl: &[Slot], widths: &[u32], lambda: E, mu: E, n_cols: usize) -> DevResult<(Vec<u64>, Vec<usize>)> {
    let (base, used) = slot_plan(sl, widths, B::from(0u64), B::from(0u64), n_cols)?;
    let mut plan = Vec::with_capacity((3 + 2 * EXT_D) * sl.len());
    for (j, &s) in sl.iter().enumerate() {
        let t = match s {
            Slot::Fold => 0u64,
            Slot::Range(_, w) | Slot::Pad(w) => match widths.iter().position(|&x| x == w) {
                Some(i) => 1 + i as u64,
                None => return Err(DevErr::Shape("a2c: slot width not registered")),
            },
        };
        let coef = if matches!(s, Slot::Fold) { lambda } else { crate::goldilocks::lift(B::from(0u64)) };
        plan.extend_from_slice(&base[5 * j..5 * j + 3]);
        plan.extend_from_slice(&e_limbs(&coef));
        plan.extend_from_slice(&e_limbs(&(mu * crate::goldilocks::lift(B::from(t)))));
    }
    Ok((plan, used))
}

/// H24b at k = 3: the tree arm's witness with `lambda`, `mu` in GF(p^3), built
/// in E on the device (no lift); the table is already E.
#[cfg(feature = "field_k3")]
pub(crate) fn wvals_ext3_dev(
    cols: &[Vec<B>],
    lambda: E,
    mu: E,
    sl: &[Slot],
    widths: &[u32],
    n: usize,
    table: &[E],
) -> DevResult<(Vec<E>, Vec<E>)> {
    let (plan, used) = slot_plan_ext(sl, widths, lambda, mu, cols.len())?;
    let total = sl.len().checked_mul(n).ok_or(DevErr::Shape("a2c: wvals length overflows"))?;
    let mut views = Vec::with_capacity(used.len().max(1));
    for &c in &used {
        if cols[c].len() < n {
            return Err(DevErr::Shape("a2c: short column"));
        }
        views.push(mirror::view_or_upload(&cols[c])?);
    }
    let ptrs: Vec<u64> = views.iter().map(|v| v.ptr() as u64).collect();
    let s = Stream::main();
    let d_ptrs = DevBuf::<u64>::upload_on(if ptrs.is_empty() { &[0u64] } else { &ptrs }, Class::Work, s)?;
    let d_plan = DevBuf::<u64>::upload_on(&plan, Class::Work, s)?;
    let mut ext = DevBuf::<E>::alloc(total, Class::Persist)?;
    inject("wvals.launch")?;
    // SAFETY: every pointer is a live device buffer of the length the plan reads.
    let rc = unsafe {
        ffi::zkml_1to1_a2c_wvals_ext(d_ptrs.ptr() as *const *const u64, d_plan.ptr(), sl.len() as u64, n as u64, ext.ptr_mut() as *mut u64, s.raw())
    };
    rc_ok(rc, "a2c::wvals_ext")?;
    inject("wvalsx.download")?;
    let host = ext.download_on(s)?;
    mirror::publish(&host, ext);
    drop(views);
    Ok((host, table.to_vec()))
}

/// H24b at k = 3 (`committed_cast_lean.rs`, tree arm): `(wvals_e, table_e)`.
#[cfg(feature = "field_k3")]
pub fn hook_wvals_ext3(
    cols: &[Vec<B>],
    lambda: E,
    mu: E,
    sl: &[Slot],
    widths: &[u32],
    n: usize,
    table: &[E],
) -> Option<(Vec<E>, Vec<E>)> {
    let mut p = TwinProbe::new("sub.1to1.a2c.wvals");
    let r = crate::profile::timed("sub.1to1.a2c.wvals", || {
        p.try_dev(|| wvals_ext3_dev(cols, lambda, mu, sl, widths, n, table))
    });
    none_after_clear(r)
}

// ---------------------------------------------------------------------------
// H37b: the MLP gate anchor commit
// ---------------------------------------------------------------------------

/// The pin's `commit_owned_given_pad` by K5 on a pad drawn once by the caller.
/// A K5 error commits on the host with the same pad: no second draw.
#[allow(clippy::too_many_arguments)]
pub(crate) fn commit_given_pad_dev(
    p: &mut TwinProbe,
    pcs: &LigeroPcs,
    col: Vec<B>,
    nv: usize,
    pv: Vec<B>,
    pad: usize,
    registered: bool,
) -> (crate::hash_pcs::LigeroProverState<B>, crate::hash_pcs::LigeroCommitment) {
    let lc = zkml_reduction::hash_pcs::lc_split(nv, pcs.queries);
    let (m_cols, m_rows) = (1usize << lc, 1usize << (nv - lc));
    let n_enc = 2 * m_cols;
    let parts = inject("anchor.commit").and_then(|_| crate::gpu1to1::k5::commit(&col, &pv, pad, m_rows, m_cols, n_enc, false));
    match parts {
        Ok(parts) => {
            p.step(|| Ok(()), || ());
            crate::hash_pcs::state_from_parts(col, pv, pad, registered, parts, m_rows, m_cols, n_enc)
        }
        Err(err) => {
            p.step(|| Err::<(), _>(err), || ());
            let _ = ffi::clear_error();
            crate::hash_pcs::commit_owned_given_pad(pcs, col, nv, pv, pad, registered)
        }
    }
}

/// H37b (`resident/mlp/sound.rs`, `prove_gate_logup`, the `mlplk.anchor_commit`
/// body): `commit_owned_with_pad(pcs, m, nv, Some(pad))`. `None` (and `m` left
/// as it was) only on a shape the pin asserts on; else the pad is drawn once.
pub fn hook_anchor_commit(
    pcs: &LigeroPcs,
    m: &mut Vec<B>,
    nv: usize,
    pad: usize,
) -> Option<(crate::hash_pcs::LigeroProverState<B>, crate::hash_pcs::LigeroCommitment)> {
    let mut p = TwinProbe::new("sub.1to1.a2c.anchor");
    if nv >= usize::BITS as usize || m.len() != 1usize << nv {
        return None;
    }
    let lc = zkml_reduction::hash_pcs::lc_split(nv, pcs.queries);
    if lc > nv {
        return None;
    }
    let col = std::mem::take(m);
    let r = crate::profile::timed("sub.1to1.a2c.anchor", || {
        let (pv, registered) = crate::hash_pcs::draw_pad::<B>(1usize << (nv - lc), pad, &col);
        commit_given_pad_dev(&mut p, pcs, col, nv, pv, pad, registered)
    });
    Some(r)
}
