//! Constant-flow GPU form-B1 mlp.h staging (`ZKML_B1_DEV=1`) and P2C device Y
//! commitment + Montgomery-to-canonical cells (`ZKML_P2C_DEV=1`).
//!
//! All kernels live in `cuda/1to1/p2c_b1.cu` under strict DEC-62 constant flow
//! (branch 0, index 0, guard 0, varlat 0), with `Class::Secret` scrubbing and
//! fail-closed error returns (no panics in production code; no host fallback).

#[cfg(feature = "cuda_kernels")]
use crate::gpu1to1::ak3::{Class, DevBuf, DevErr, DevResult, Eng, ScrubBuf, Stream, Tab};
#[cfg(feature = "cuda_kernels")]
use crate::gpu1to1::ak3_b1::B1Err;
#[cfg(feature = "cuda_kernels")]
use crate::gpu1to1::mirror::DevView;
#[cfg(feature = "cuda_kernels")]
use crate::gpu1to1::witdev::DevB1;
use std::collections::HashMap;
#[cfg(feature = "cuda_kernels")]
use std::ffi::c_void;
use zkml_reduction::fasr_next::cast_exact::CommitId;
use zkml_reduction::goldilocks::Goldilocks as B;

/// `ZKML_B1_DEV=1`: constant-flow GPU form-B1 staging on P2GPU device layers.
/// Open profile only until lifted in `v4_route::LIFTED`.
pub fn b1_dev_on() -> bool {
    crate::v4_route::flag_open_only("ZKML_B1_DEV")
}

/// `ZKML_P2C_DEV=1`: device C2' Y commits and device Montgomery->canonical cells.
/// Open profile only until lifted in `v4_route::LIFTED`.
pub fn p2c_dev_on() -> bool {
    crate::v4_route::flag_open_only("ZKML_P2C_DEV")
}

/// Verifies Arkworks Goldilocks in-memory layout (`u64` Montgomery word with
/// `0 -> 0` and `1 -> R mod p = 2^32 - 1`). Fail-closed precondition for raw H2D.
pub fn check_mont_repr() -> bool {
    if std::mem::size_of::<B>() != 8 || std::mem::align_of::<B>() != 8 {
        return false;
    }
    let z = B::from(0u64);
    let o = B::from(1u64);
    // SAFETY: size and alignment of `B` equal `u64`, checked immediately above.
    let zw = unsafe { *(&z as *const B as *const u64) };
    let ow = unsafe { *(&o as *const B as *const u64) };
    zw == 0u64 && ow == 0xffff_ffffu64
}

/// Computes the exact C2' subcube offsets `(off0, off1, off2)` for each E3
/// table `(id, log_size)` using `cast_exact::c2p_pack`, matching `c2p_cells_forged`.
pub fn y_pack_slots(tabs: &[(CommitId, u32)]) -> Result<(u64, Vec<(u64, u64, u64)>), &'static str> {
    use zkml_reduction::fasr_next::cast_exact::c2p_pack;
    let mut next_slot: HashMap<CommitId, usize> = HashMap::new();
    let mut tab_base: Vec<(CommitId, usize, u32)> = Vec::with_capacity(tabs.len());
    let mut cols: Vec<(CommitId, usize, u32)> = Vec::with_capacity(tabs.len() * 3);
    for &(id, log_size) in tabs {
        if log_size >= 63 {
            return Err("p2c_b1: y_pack_slots log_size out of range");
        }
        let e = next_slot.entry(id).or_insert(0);
        let base = *e;
        *e += 3;
        tab_base.push((id, base, log_size));
        cols.push((id, base, log_size));
        cols.push((id, base + 1, log_size));
        cols.push((id, base + 2, log_size));
    }
    let lay = c2p_pack(&cols);
    let mut map: HashMap<(CommitId, usize), (u64, u32)> = HashMap::with_capacity(lay.len());
    let mut used = 0u64;
    for s in &lay {
        let end = s.offset.checked_add(1u64 << s.log_size).ok_or("p2c_b1: y_pack_slots offset overflow")?;
        if end > used {
            used = end;
        }
        map.insert((s.id, s.slot), (s.offset, s.log_size));
    }
    let mut offs = Vec::with_capacity(tabs.len());
    for (id, base, log_size) in tab_base {
        let &(o0, l0) = map.get(&(id, base)).ok_or("p2c_b1: missing Y slot c0")?;
        let &(o1, l1) = map.get(&(id, base + 1)).ok_or("p2c_b1: missing Y slot c1")?;
        let &(o2, l2) = map.get(&(id, base + 2)).ok_or("p2c_b1: missing Y slot c2")?;
        if l0 != log_size || l1 != log_size || l2 != log_size {
            return Err("p2c_b1: Y slot log_size mismatch");
        }
        offs.push((o0, o1, o2));
    }
    Ok((used, offs))
}

/// Coalesces adjacent `(dst_off, src_addr_bytes, n_words)` host runs that are
/// contiguous in both destination device offsets and source host memory.
pub fn coalesce_runs(runs: &[(usize, usize, usize)]) -> Vec<(usize, usize, usize)> {
    let mut out: Vec<(usize, usize, usize)> = Vec::with_capacity(runs.len());
    for &(off, src, n) in runs {
        if n == 0 {
            continue;
        }
        let merged = if let Some(last) = out.last_mut() {
            let dst_ok = last.0.checked_add(last.2) == Some(off);
            let src_ok = last.2.checked_mul(8).and_then(|b| last.1.checked_add(b)) == Some(src);
            if dst_ok && src_ok {
                last.2 += n;
                true
            } else {
                false
            }
        } else {
            false
        };
        if !merged {
            out.push((off, src, n));
        }
    }
    out
}

/// Checks the public P1 ledger scalars `(f, f_lo)` against the port's
/// `mlp.h_op_frac` and `mlp.h_s`, using the host build's refusal strings.
pub fn b1_ledger_scalars_check(f: u32, f_lo: u32, h_op_frac: u32, h_s: u32) -> Result<(), &'static str> {
    if f_lo < 10 {
        return Err("mlp.h block frac below 10");
    }
    if !(10..=53).contains(&f) {
        return Err("mlp.h frac F outside [10, 53]");
    }
    if f_lo > f {
        return Err("mlp.h frac range inverted");
    }
    if f != h_op_frac {
        return Err("skel full: B1 F and mlp.h_op disagree");
    }
    if f.wrapping_sub(f_lo).wrapping_add(9) != h_s {
        return Err("skel full: B1 F - F_lo + 9 and mlp.h_op_s disagree");
    }
    Ok(())
}

#[cfg(feature = "cuda_kernels")]
unsafe extern "C" {
    fn zkml_1to1_p2cb1_cells_from_h(
        x: *const u64,
        n: u64,
        scale: u64,
        out: *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    fn zkml_1to1_p2cb1_op_fracs_chk(
        cells: *const u64,
        fb: *const u32,
        n_c: u32,
        nb: u64,
        f_lo: u32,
        f_hi: u32,
        hop: *const u64,
        inv_f: u64,
        res: *mut u32,
        st: *mut c_void,
    ) -> i32;
    fn zkml_1to1_p2cb1_e3_deinterleave(
        src: *const u64,
        n: u64,
        dst: *mut u64,
        off0: u64,
        off1: u64,
        off2: u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    fn zkml_1to1_p2cb1_mont_to_canon(
        buf: *mut u64,
        off: u64,
        n: u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
}

#[cfg(feature = "cuda_kernels")]
#[derive(Debug)]
pub enum P2cB1Err {
    Refused(&'static str),
    Range(u32),
    Operand { mismatches: u32, saw_hi: u32, saw_lo: u32 },
    B1(B1Err),
    Dev(DevErr),
}

#[cfg(feature = "cuda_kernels")]
impl From<DevErr> for P2cB1Err {
    fn from(e: DevErr) -> Self {
        Self::Dev(e)
    }
}

#[cfg(feature = "cuda_kernels")]
impl From<B1Err> for P2cB1Err {
    fn from(e: B1Err) -> Self {
        Self::B1(e)
    }
}

/// Refusal text of a `P2cB1Err` at profile `p`: detailed under `Profile::Open`;
/// fixed text with no error bits or mismatch counts under any private profile.
#[cfg(feature = "cuda_kernels")]
pub fn refusal_text_at(p: zkml_verifier::profile::Profile, site: &str, e: &P2cB1Err) -> String {
    if p == zkml_verifier::profile::Profile::Open {
        format!("skel full: P2CB1 {site}: {e:?}")
    } else {
        format!("p2cb1: {site} refused (profile `{}`)", p.name())
    }
}

/// Refusal text for a non-zero Montgomery-to-canonical error word at profile `p`:
/// carries error bits under `Profile::Open`; fixed text under any private profile.
#[cfg(feature = "cuda_kernels")]
pub fn mont_err_text_at(p: zkml_verifier::profile::Profile, code: u32) -> String {
    if p == zkml_verifier::profile::Profile::Open {
        format!("skel full c2p: non-canonical Montgomery word in host slot (bits {code:#x})")
    } else {
        format!("p2cb1: mont_to_canon refused (profile `{}`)", p.name())
    }
}

/// Builds the device B1 witness directly from resident canonical `mlp.h` (`x`),
/// with zero host copies of Secret data.
#[cfg(feature = "cuda_kernels")]
pub fn b1_site_dev(eng: &Eng, x: &DevView<B>, wide_frac: u32, n_c: u32, n_b: u32) -> Result<DevB1, P2cB1Err> {
    if zkml_reduction::fp8::grid() != zkml_reduction::fp8::Fp8Grid::Ocp448 {
        return Err(P2cB1Err::Refused("p2cb1: requires OCP E4M3 grid"));
    }
    let n = x.len();
    if n == 0 || wide_frac >= 63 || n_c > 20 || n_b > 31 || n_c + n_b > 40 || n != 1usize << (n_c + n_b) {
        return Err(P2cB1Err::Refused("p2cb1: invalid B1 shape or wide_frac"));
    }
    // B1 guard: `x` (mlp.h) is a resident stream-0 tensor; order the compute stream after it.
    eng.stream().wait_main()?;
    let mut cells = eng.zeroed(n)?;
    let mut err = DevBuf::<u32>::zeroed_on(1, Class::Secret, eng.stream())?;
    // SAFETY: `x` and `cells` hold `n` u64 words; `err` holds 1 u32 on `eng.stream()`.
    let rc = unsafe {
        zkml_1to1_p2cb1_cells_from_h(
            x.ptr(),
            n as u64,
            1u64 << wide_frac,
            cells.ptr_mut(),
            err.ptr_mut() as *mut u32,
            eng.stream().raw(),
        )
    };
    if rc != 0 {
        return Err(P2cB1Err::Dev(DevErr::Cuda { rc, at: "p2cb1::cells_from_h" }));
    }
    let e = err.download_on(eng.stream())?; // D2H-SITE p2cb1_cells_err
    if e.first().copied().unwrap_or(1) != 0 {
        return Err(P2cB1Err::Range(e.first().copied().unwrap_or(1)));
    }
    let cols = crate::gpu1to1::ak3_b1::b1_witness(eng, &cells, n_c, n_b)?;
    Ok(DevB1 { cells, cols, epoch: 0 })
}

/// Fused device check: verifies every cell's rounded OCP E4M3 operand against
/// resident `hop`, independently recomputes every block's `opf(max |w|)` against
/// `d.cols.fb`, and verifies that both `f_hi` and `f_lo` are attained.
#[cfg(feature = "cuda_kernels")]
pub fn b1_op_fracs_check(eng: &Eng, d: &DevB1, hop: &DevView<B>, inv_f: u64) -> Result<(), P2cB1Err> {
    if zkml_reduction::fp8::grid() != zkml_reduction::fp8::Fp8Grid::Ocp448 {
        return Err(P2cB1Err::Refused("p2cb1: requires OCP E4M3 grid"));
    }
    let n_c = d.cols.n_c;
    let n_b = d.cols.n_b;
    let n = 1usize << (n_c + n_b);
    let nb = 1u64 << n_b;
    if hop.len() != n || d.cells.len() != n || d.cols.fb.len() != (nb as usize).div_ceil(2).max(1) {
        return Err(P2cB1Err::Refused("p2cb1: h_op, cells, or fb length mismatch"));
    }
    // B1 guard: `hop` (mlp.h_op) is a resident stream-0 tensor; order the compute stream after it.
    eng.stream().wait_main()?;
    let mut res = DevBuf::<u32>::zeroed_on(3, Class::Secret, eng.stream())?;
    // SAFETY: `cells` and `hop` hold `n` words, `fb` holds `nb` u32s, `res` holds 3 u32s.
    let rc = unsafe {
        zkml_1to1_p2cb1_op_fracs_chk(
            d.cells.ptr(),
            d.cols.fb.ptr() as *const u32,
            n_c,
            nb,
            d.cols.f_lo,
            d.cols.f,
            hop.ptr(),
            inv_f,
            res.ptr_mut() as *mut u32,
            eng.stream().raw(),
        )
    };
    if rc != 0 {
        return Err(P2cB1Err::Dev(DevErr::Cuda { rc, at: "p2cb1::op_fracs_chk" }));
    }
    let out = res.download_on(eng.stream())?; // D2H-SITE p2cb1_op_fracs_res
    let (mismatches, saw_hi, saw_lo) = (
        out.first().copied().unwrap_or(1),
        out.get(1).copied().unwrap_or(0),
        out.get(2).copied().unwrap_or(0),
    );
    if mismatches != 0 || saw_hi != 1 || saw_lo != 1 {
        return Err(P2cB1Err::Operand { mismatches, saw_hi, saw_lo });
    }
    Ok(())
}

/// Deinterleaves one device E3 table (`src`, `3 * n` canonical u64 words) into
/// three disjoint C2' slots `[off0..+n]`, `[off1..+n]`, `[off2..+n]` in `dst`.
#[cfg(feature = "cuda_kernels")]
pub fn e3_deinterleave(
    eng: &Eng,
    src: &Tab,
    dst: &mut ScrubBuf,
    off0: u64,
    off1: u64,
    off2: u64,
    err_dev: &mut DevBuf<u32>,
) -> Result<(), P2cB1Err> {
    let n = src.n;
    if n == 0 || err_dev.is_empty() {
        return Err(P2cB1Err::Refused("p2cb1::e3_deinterleave: empty input or err buf"));
    }
    for off in [off0, off1, off2] {
        let end = (off as usize).checked_add(n).ok_or(P2cB1Err::Refused("p2cb1::e3_deinterleave: offset overflow"))?;
        if end > dst.len() {
            return Err(P2cB1Err::Refused("p2cb1::e3_deinterleave: slot beyond dst"));
        }
    }
    // SAFETY: `src` has `3 * n` device u64 words; all three slots lie inside `dst`; `err_dev` has >= 1 u32.
    let rc = unsafe {
        zkml_1to1_p2cb1_e3_deinterleave(
            src.ptr(),
            n as u64,
            dst.ptr_mut(),
            off0,
            off1,
            off2,
            err_dev.ptr_mut() as *mut u32,
            eng.stream().raw(),
        )
    };
    if rc != 0 {
        return Err(P2cB1Err::Dev(DevErr::Cuda { rc, at: "p2cb1::e3_deinterleave" }));
    }
    Ok(())
}

/// In-place constant-flow conversion of Arkworks Montgomery Goldilocks words
/// `[off..off+n]` in `buf` to canonical u64 words `< p`, setting `err_dev` on
/// any input word `>= p`.
#[cfg(feature = "cuda_kernels")]
pub fn mont_to_canon_inplace(
    eng: &Eng,
    buf: &mut ScrubBuf,
    off: usize,
    n: usize,
    err_dev: &mut DevBuf<u32>,
) -> Result<(), P2cB1Err> {
    if n == 0 || err_dev.is_empty() {
        return Err(P2cB1Err::Refused("p2cb1::mont_to_canon: empty input or err buf"));
    }
    let end = off.checked_add(n).ok_or(P2cB1Err::Refused("p2cb1::mont_to_canon: offset overflow"))?;
    if end > buf.len() {
        return Err(P2cB1Err::Refused("p2cb1::mont_to_canon: slice beyond buf"));
    }
    // SAFETY: `[off..off+n]` lies inside `buf`; `err_dev` holds >= 1 u32 on the same stream.
    let rc = unsafe {
        zkml_1to1_p2cb1_mont_to_canon(
            buf.ptr_mut(),
            off as u64,
            n as u64,
            err_dev.ptr_mut() as *mut u32,
            eng.stream().raw(),
        )
    };
    if rc != 0 {
        return Err(P2cB1Err::Dev(DevErr::Cuda { rc, at: "p2cb1::mont_to_canon" }));
    }
    Ok(())
}

#[cfg(all(feature = "cuda_kernels", feature = "field_k3"))]
pub(crate) fn stream_sync(s: Stream, at: &'static str) -> DevResult<()> {
    s.sync(at)
}

#[cfg(all(feature = "cuda_kernels", not(feature = "field_k3")))]
pub(crate) fn stream_sync(s: Stream, _at: &'static str) -> DevResult<()> {
    s.sync()
}

/// Builds the full `2^log_n` `Class::Secret` device cells buffer for a C2' Y
/// oracle directly from device `Tab`s (zero host downloads of Secret data).
/// Syncs the compute stream and refuses any non-canonical coordinate (`>= p`).
#[cfg(feature = "cuda_kernels")]
pub fn build_y_cells_dev(
    eng: &Eng,
    tabs: &[(CommitId, &Tab, u32)],
    log_n: u32,
) -> Result<(ScrubBuf, u64), P2cB1Err> {
    let _r = crate::nvtx::range("p2cb1.y_cells_dev");
    if log_n >= 40 {
        return Err(P2cB1Err::Refused("p2cb1::build_y_cells_dev: log_n out of range"));
    }
    let cap = 1usize << log_n;
    let mut meta: Vec<(CommitId, u32)> = Vec::with_capacity(tabs.len());
    for &(id, tab, log_size) in tabs {
        if log_size >= 40 || tab.n != (1usize << log_size) {
            return Err(P2cB1Err::Refused("p2cb1::build_y_cells_dev: tab length mismatch"));
        }
        meta.push((id, log_size));
    }
    let (used, offs) = y_pack_slots(&meta).map_err(P2cB1Err::Refused)?;
    if used > cap as u64 {
        return Err(P2cB1Err::Refused("p2cb1::build_y_cells_dev: used cells exceed 2^log_n"));
    }
    let mut cells = eng.zeroed(cap)?;
    let mut err_dev = DevBuf::<u32>::zeroed_on(1, Class::Secret, eng.stream())?;
    for (&(_, tab, _), &(o0, o1, o2)) in tabs.iter().zip(offs.iter()) {
        e3_deinterleave(eng, tab, &mut cells, o0, o1, o2, &mut err_dev)?;
    }
    stream_sync(eng.stream(), "p2cb1::build_y_cells_dev")?;
    let e = err_dev.download_on(eng.stream())?; // D2H-SITE p2cb1_y_err
    let code = e.first().copied().unwrap_or(1);
    if code != 0 {
        return Err(P2cB1Err::Range(code));
    }
    Ok((cells, used))
}

/// Thread-local device Y commit hook installed around `lp.finish` when
/// `ZKML_P2C_DEV=1` and the GPU C2' backend is active.
#[cfg(feature = "cuda_kernels")]
pub type YDevHook = std::rc::Rc<dyn Fn(u8, &Eng, &[(CommitId, &Tab, u32)]) -> Result<[u8; 32], String>>;

#[cfg(feature = "cuda_kernels")]
thread_local! {
    static Y_DEV_HOOK: std::cell::RefCell<Option<YDevHook>> = const { std::cell::RefCell::new(None) };
}

/// RAII guard for [`Y_DEV_HOOK`]: always restores the previous hook on drop
/// (including panic/unwind).
#[cfg(feature = "cuda_kernels")]
pub struct YDevGuard(Option<YDevHook>);

#[cfg(feature = "cuda_kernels")]
impl YDevGuard {
    pub fn install(hook: YDevHook) -> Self {
        let prev = Y_DEV_HOOK.with(|c| c.borrow_mut().replace(hook));
        YDevGuard(prev)
    }
}

#[cfg(feature = "cuda_kernels")]
impl Drop for YDevGuard {
    fn drop(&mut self) {
        let prev = self.0.take();
        Y_DEV_HOOK.with(|c| *c.borrow_mut() = prev);
    }
}

#[cfg(feature = "cuda_kernels")]
pub fn y_dev_hook_active() -> bool {
    Y_DEV_HOOK.with(|c| c.borrow().is_some())
}

#[cfg(feature = "cuda_kernels")]
pub fn call_y_dev_hook(oracle: u8, eng: &Eng, tabs: &[(CommitId, &Tab, u32)]) -> Result<[u8; 32], String> {
    let h = Y_DEV_HOOK
        .with(|c| c.borrow().clone())
        .ok_or_else(|| "p2c_b1: y_dev_hook not installed".to_string())?;
    h(oracle, eng, tabs)
}
