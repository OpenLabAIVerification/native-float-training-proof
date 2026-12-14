//! A1b: wide-exp messages, multiplicities and the fused resolve (hooks
//! H17-H19). The deltas leaf is in `a1b_deltas.rs`.
//!
//! - H18 `hook_mult_agg`: the screen proves the merged table has no duplicate
//!   value, then every leaf must equal `table[direct pos]`; the count is the
//!   one device histogram (K1). Any failed check: `None`, the pin block runs.
//! - H19 `hook_resolve`: per column, the lo/hi split fold of
//!   `eval_base_at_ext_points` on the device.
//! - H17 `hook_col_message`, `hook_sm_message` and `fused_sm_message_dev`: the
//!   host message at committed width, its device copy published to the mirror.

use crate::committed_wide_exp::{StagedWexpBlock, C_HI, C_LO, C_T0, N_SM_SLOT_VARS, SM_HI, SM_LO, SM_T0};
use crate::gpu1to1::a1b_ffi as ffi;
use crate::gpu1to1::core::{e_limbs, DevErr, DevResult, TwinProbe, B, E};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::mirror::{self, DevView};
use crate::spec_gl::to_u64;
use ark_ff::{Field, Zero};

pub const KEYS: &[&str] = &["sub.1to1.a1b.columns", "sub.1to1.a1b.mult", "sub.1to1.a1b.resolve"];

/// Forced faults for the fallback device test: step id to fail on this thread.
#[cfg(test)]
pub(crate) mod fault {
    use std::cell::Cell;
    thread_local! {
        pub(super) static AT: Cell<u32> = const { Cell::new(0) };
    }
    pub(crate) fn set(step: u32) {
        AT.with(|a| a.set(step));
    }
}

fn fault(step: u32, at: &'static str) -> DevResult<()> {
    #[cfg(test)]
    if fault::AT.with(|a| a.get()) == step {
        return Err(DevErr::Cuda { rc: -90, at });
    }
    let _ = (step, at);
    Ok(())
}

fn ck(rc: i32, at: &'static str) -> DevResult<()> {
    if rc == 0 {
        Ok(())
    } else {
        Err(DevErr::Cuda { rc, at })
    }
}

/// A mirror hit, else a private upload (no registry entry for a column).
fn col_view(host: &[B]) -> DevResult<DevView<B>> {
    if let Some(v) = mirror::lookup(host) {
        return Ok(v);
    }
    Ok(DevBuf::upload(host, Class::Work)?.view())
}

// ---------------------------------------------------------------------------
// H17: the fused messages
// ---------------------------------------------------------------------------

/// The pin body of `fused_col_message` plus the call site's resize.
fn col_host(cols: &[Vec<B>], cnv: usize) -> Vec<B> {
    let mut msg = Vec::with_capacity(1usize << cnv);
    for c in cols {
        msg.extend_from_slice(c);
    }
    msg.resize(1usize << cnv, B::from(0u64));
    msg
}

/// The pin body of `fused_sm_message`; `None` where it would index out of range.
fn sm_host(sm: &[Vec<B>], sm_nv: usize) -> Option<Vec<B>> {
    let rows = 1usize << sm_nv;
    if sm.len() > 1usize << N_SM_SLOT_VARS || sm.iter().any(|c| c.len() > rows) {
        return None;
    }
    let mut msg = vec![B::from(0u64); rows << N_SM_SLOT_VARS];
    for (slot, c) in sm.iter().enumerate() {
        msg[slot * rows..slot * rows + c.len()].copy_from_slice(c);
    }
    Some(msg)
}

/// The device copy of the element-arity message: copies of the columns'
/// mirror views and a zero tail, else one upload of `msg`.
pub(crate) fn col_msg_dev(cols: &[Vec<B>], msg: &[B]) -> DevResult<DevBuf<B>> {
    fault(21, "a1b.columns")?;
    let total: usize = cols.iter().map(|c| c.len()).sum();
    let views: Option<Vec<DevView<B>>> =
        if total <= msg.len() { cols.iter().map(|c| mirror::lookup(c)).collect() } else { None };
    let Some(views) = views else {
        return DevBuf::upload(msg, Class::Persist);
    };
    let mut d = DevBuf::<B>::alloc(msg.len(), Class::Persist)?;
    let s = Stream::main();
    let base = d.ptr_mut();
    let mut at = 0usize;
    for v in &views {
        // SAFETY: `at + v.len() <= total <= msg.len()`, the length of `d`.
        ck(unsafe { ffi::zkml_1to1_a1b_d2d(base.add(at), v.ptr(), v.len(), s.raw()) }, "a1b.columns.d2d")?;
        at += v.len();
    }
    // SAFETY: `at <= msg.len()`.
    ck(unsafe { ffi::zkml_1to1_a1b_zero(base.add(at), msg.len() - at, s.raw()) }, "a1b.columns.zero")?;
    s.sync()?;
    Ok(d)
}

/// The device copy of a row-arity message.
pub(crate) fn sm_msg_dev(msg: &[B]) -> DevResult<DevBuf<B>> {
    fault(31, "a1b.sm_message")?;
    DevBuf::upload(msg, Class::Persist)
}

/// A4: equal to `fused_sm_message(sm, sm_nv)`, length `4 * 2^sm_nv`; its device
/// copy goes to the mirror. No probe of its own: A1c's `sub.1to1.a1c.commit`
/// covers it. A1c calls it with A1c on.
pub fn fused_sm_message_dev(sm: &[Vec<B>], sm_nv: usize) -> DevResult<Vec<B>> {
    let msg = sm_host(sm, sm_nv).ok_or(DevErr::Shape("a1b sm message shape"))?;
    match sm_msg_dev(&msg) {
        Ok(d) => {
            mirror::publish(&msg, d);
            Ok(msg)
        }
        Err(e) => {
            ffi::clear_error();
            Err(e)
        }
    }
}

/// H17 (`committed_wide_exp.rs`, first statement of `fused_col_message`).
/// Returns the message at its committed length `2^cnv` in all cases.
pub fn hook_col_message(cols: &[Vec<B>], cnv: usize) -> Option<Vec<B>> {
    let mut pr = TwinProbe::new("sub.1to1.a1b.columns");
    let msg = col_host(cols, cnv);
    crate::profile::timed("sub.1to1.a1b.columns", || {
        pr.step(
            || col_msg_dev(cols, &msg).map(|d| mirror::publish(&msg, d)),
            || {
                ffi::clear_error();
            },
        )
    });
    Some(msg)
}

/// H17 (`committed_wide_exp.rs`, the `fused_sm_message` argument of the commit
/// in `stage_wexp_block`).
pub fn hook_sm_message(sm: &[Vec<B>], sm_nv: usize) -> Option<Vec<B>> {
    let mut pr = TwinProbe::new("sub.1to1.a1b.columns");
    let msg = sm_host(sm, sm_nv)?;
    crate::profile::timed("sub.1to1.a1b.columns", || {
        pr.step(
            || sm_msg_dev(&msg).map(|d| mirror::publish(&msg, d)),
            || {
                ffi::clear_error();
            },
        )
    });
    Some(msg)
}

// ---------------------------------------------------------------------------
// H18: the multiplicity histogram
// ---------------------------------------------------------------------------

/// One side's `(lo, t0, hi)` columns.
pub(crate) type Side<'a> = (&'a [B], &'a [B], &'a [B]);

/// `M = sum over sides` by direct positions behind the table screen.
/// `Err(Shape)` on any failed check: the pin block decides.
pub(crate) fn mult_dev(table: &[E], live_bits: u32, sides: &[Side<'_>], lambda: E, mu: E) -> DevResult<Vec<u64>> {
    if live_bits >= 32 {
        return Err(DevErr::Shape("a1b live_bits"));
    }
    let (nl, len) = (1usize << live_bits, table.len());
    if len < nl || len > 1usize << 32 || !(len - nl).is_power_of_two() {
        return Err(DevErr::Shape("a1b table length"));
    }
    let nh = len - nl;
    let w = lambda.c1.inverse().ok_or(DevErr::Shape("a1b lambda.c1 == 0"))?;
    let (lm, mm) = (e_limbs(&lambda), e_limbs(&mu));
    if sides.iter().any(|(lo, t0, hi)| t0.len() != lo.len() || hi.len() != lo.len()) {
        return Err(DevErr::Shape("a1b side shape"));
    }
    let max2n = sides.iter().map(|(lo, _, _)| 2 * lo.len()).max().unwrap_or(0);
    let s = Stream::main();
    fault(1, "a1b.mult.upload")?;
    let tb = DevBuf::<E>::upload(table, Class::Work)?;
    let mut err = DevBuf::<u32>::zeroed(1, Class::Work)?;
    let mut counts = DevBuf::<u64>::zeroed(len, Class::Work)?;
    let errp = err.ptr_mut() as *mut i32;
    fault(2, "a1b.mult.screen")?;
    // SAFETY: `tb` holds `len` rows of EXT_D limbs; `lm`, `mm` EXT_D; `err` 1 word.
    ck(
        unsafe { ffi::zkml_1to1_a1b_screen(tb.ptr(), nl, len, lm.as_ptr(), to_u64(w), mm.as_ptr(), errp, s.raw()) },
        "a1b.screen",
    )?;
    if max2n > 0 {
        let mut keys = DevBuf::<u32>::alloc(max2n, Class::Work)?;
        let kp = keys.ptr_mut() as *mut u32;
        for (lo, t0, hi) in sides {
            let n = lo.len();
            if n == 0 {
                continue;
            }
            let (vl, vt, vh) = (col_view(lo)?, col_view(t0)?, col_view(hi)?);
            fault(3, "a1b.mult.keys")?;
            // SAFETY: each view holds `n` limbs, `keys` holds `max2n >= 2n`.
            ck(
                unsafe {
                    ffi::zkml_1to1_a1b_keys(
                        vl.ptr(),
                        vt.ptr(),
                        vh.ptr(),
                        n,
                        tb.ptr(),
                        nl as u64,
                        nh as u64,
                        lm.as_ptr(),
                        mm.as_ptr(),
                        kp,
                        errp,
                        s.raw(),
                    )
                },
                "a1b.keys",
            )?;
            fault(4, "a1b.mult.count")?;
            // SAFETY: `2n` keys, `counts` holds `len` bins.
            ck(unsafe { ffi::zkml_1to1_a1b_count(kp, 2 * n, counts.ptr_mut(), len, errp, s.raw()) }, "a1b.count")?;
        }
    }
    fault(5, "a1b.mult.download")?;
    s.sync()?;
    let e = err.download()?;
    match e.first().copied() {
        Some(0) => {}
        Some(b) if b & 3 != 0 => return Err(DevErr::Shape("a1b table screen")),
        _ => return Err(DevErr::Shape("a1b leaf off its direct position")),
    }
    counts.download()
}

/// The layer: `live_bits` from the shared config, two sides per block.
fn mult_layer(table: &[E], staged: &[StagedWexpBlock<'_>], lambda: E, mu: E) -> DevResult<Vec<u64>> {
    let cfg = staged.first().ok_or(DevErr::Shape("a1b no blocks"))?.p.cfg;
    if staged.iter().any(|st| st.p.cfg != cfg) {
        return Err(DevErr::Shape("a1b mixed configs"));
    }
    let lb = zkml_reduction::committed_wide_exp::live_delta_bits(&cfg).ok_or(DevErr::Shape("a1b live_bits"))?;
    let mut sides: Vec<Side<'_>> = Vec::with_capacity(2 * staged.len());
    for st in staged {
        let (c, m) = (&st.wit.cols, &st.wit.sm);
        if c.len() <= C_T0.max(C_HI).max(C_LO) || m.len() <= SM_LO.max(SM_T0).max(SM_HI) {
            return Err(DevErr::Shape("a1b block columns"));
        }
        sides.push((&c[C_LO], &c[C_T0], &c[C_HI]));
        sides.push((&m[SM_LO], &m[SM_T0], &m[SM_HI]));
    }
    mult_dev(table, lb, &sides, lambda, mu)
}

/// H18 (`committed_wide_exp.rs`, the `cwexp.mult_agg` block of
/// `prove_wexp_shared_lookup`): `M = sum_b m_b` over `table`, every block's
/// element and row leaves at (`lambda`, `mu`). Outer `None`: the pin body.
/// `Some(None)`: the pin's refusal (never given here: a refused leaf is `None`
/// and the pin block decides). `Some(Some(m))`: `m.len() == table.len()`.
pub fn hook_mult_agg(table: &[E], staged: &[StagedWexpBlock<'_>], lambda: E, mu: E) -> Option<Option<Vec<u64>>> {
    let mut pr = TwinProbe::new("sub.1to1.a1b.mult");
    let r = crate::profile::timed("sub.1to1.a1b.mult", || pr.try_dev(|| mult_layer(table, staged, lambda, mu)));
    match r {
        Some(m) => Some(Some(m)),
        None => {
            ffi::clear_error();
            None
        }
    }
}

// ---------------------------------------------------------------------------
// H19: the claim fold
// ---------------------------------------------------------------------------

/// The MLE of `evals` at each point, as `eval_base_at_ext_points`.
pub(crate) fn fold_dev(evals: &[B], pts: &[&[E]]) -> DevResult<Vec<E>> {
    if !evals.len().is_power_of_two() {
        return Err(DevErr::Shape("a1b fold length"));
    }
    let n = evals.len().trailing_zeros() as usize;
    if pts.iter().any(|z| z.len() != n) {
        return Err(DevErr::Shape("a1b fold point length"));
    }
    let k = pts.len();
    if k == 0 {
        return Ok(Vec::new());
    }
    let lo = n.min(10);
    let n_chunks = 1usize << (n - lo);
    let mut eqlo: Vec<E> = Vec::with_capacity(k << lo);
    let mut eqhi: Vec<E> = Vec::with_capacity(k * n_chunks);
    for z in pts {
        eqlo.extend(zkml_reduction::goldilocks::eq_weights_serial(&z[..lo]));
        eqhi.extend(zkml_reduction::goldilocks::eq_weights_serial(&z[lo..]));
    }
    let off: Vec<u64> = (0..=k).map(|j| (j * n_chunks) as u64).collect();
    fault(11, "a1b.resolve.upload")?;
    let f = col_view(evals)?;
    let dlo = DevBuf::upload(&eqlo, Class::Work)?;
    let dhi = DevBuf::upload(&eqhi, Class::Work)?;
    let doff = DevBuf::upload(&off, Class::Work)?;
    let mut part = DevBuf::<E>::alloc(k * n_chunks, Class::Work)?;
    let mut out = DevBuf::<E>::alloc(k, Class::Work)?;
    let s = Stream::main();
    fault(12, "a1b.resolve.fold")?;
    // SAFETY: `f` has `2^n` limbs, `dlo` `k 2^lo` and `dhi`, `part` `k n_chunks`
    // elements, `doff` `k + 1` offsets, `out` `k` elements.
    ck(
        unsafe {
            ffi::zkml_1to1_a1b_fold(
                f.ptr(),
                lo as u32,
                n_chunks,
                dlo.ptr(),
                dhi.ptr(),
                k as u32,
                part.ptr_mut(),
                doff.ptr(),
                out.ptr_mut(),
                s.raw(),
            )
        },
        "a1b.fold",
    )?;
    fault(13, "a1b.resolve.download")?;
    s.sync()?;
    out.download()
}

/// The pin's resolve loop over `cols`, with each column's fold on the device.
/// An entry whose column index is past `cols` stays zero, as in the pin.
pub(crate) fn resolve_dev(cols: &[Vec<B>], col: &[(usize, Vec<E>)]) -> DevResult<Vec<E>> {
    if cols.iter().any(|c| !c.len().is_power_of_two()) {
        return Err(DevErr::Shape("a1b resolve column length"));
    }
    let mut vals = vec![E::zero(); col.len()];
    for (c, evals) in cols.iter().enumerate() {
        let idx: Vec<usize> = (0..col.len()).filter(|&i| col[i].0 == c).collect();
        if idx.is_empty() {
            continue;
        }
        let pts: Vec<&[E]> = idx.iter().map(|&i| col[i].1.as_slice()).collect();
        let v = fold_dev(evals, &pts)?;
        if v.len() != idx.len() {
            return Err(DevErr::Shape("a1b fold output"));
        }
        for (i, x) in idx.into_iter().zip(v) {
            vals[i] = x;
        }
    }
    Ok(vals)
}

/// H19 (`committed_wide_exp.rs`, `ProverSink::resolve`, fused arm). `col` is the
/// `ProverSink::Fused` record of `(column, point)`.
pub fn hook_resolve(st: &StagedWexpBlock<'_>, col: &[(usize, Vec<E>)]) -> Option<Vec<E>> {
    let mut pr = TwinProbe::new("sub.1to1.a1b.resolve");
    let r = crate::profile::timed("sub.1to1.a1b.resolve", || pr.try_dev(|| resolve_dev(&st.wit.cols, col)));
    if r.is_none() {
        ffi::clear_error();
    }
    r
}
