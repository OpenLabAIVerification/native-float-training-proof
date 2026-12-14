//! REQDEV: the form-H requant witness of a layer, built on the device from the
//! i128 numerators and kept there for its consumers (phase 1's `M_R` counts,
//! the AK3 requant load and begin, the C2' main cells and the column values).
//! Same values as `harness::req_witness_honest`; that stays the reference and
//! the named fallback (`[REQDEV-FALLBACK]`, open profile only). Open profile only today;
//! a lift must keep the abort-by-name of `fallback` (no host rebuild of a head, R-SC1).

use crate::gpu1to1::ak3::{Class, DevBuf, DevResult, Eng, ScrubBuf};
use std::cell::RefCell;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use zkml_reduction::fasr_next::requant::ReqInst;
use zkml_verifier::profile::Profile;

pub const FLAG: &str = "ZKML_REQDEV";
/// Error bits of the device build (one word per head).
pub const E_ZWIDE: u32 = 1;
pub const E_DENOM: u32 = 2;
pub const E_QWIDE: u32 = 4;

unsafe extern "C" {
    #[allow(clippy::too_many_arguments)]
    fn zkml_1to1_s2rd_witness(
        dmb: u32,
        qb: u32,
        split: u32,
        n_vars: u32,
        row_vars: u32,
        up: u32,
        d_rows: *const u64,
        num: *const u64,
        rw: *mut u64,
        cols: *const *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    #[allow(clippy::too_many_arguments)]
    fn zkml_1to1_s2rd_witness_av(
        dmb: u32,
        qb: u32,
        split: u32,
        n_vars: u32,
        row_vars: u32,
        scale: u64,
        up: u32,
        d_rows: *const u64,
        av: *const u64,
        rw: *mut u64,
        cols: *const *mut u64,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
    fn zkml_1to1_s2rd_dcols(d_rows: *const u64, n_vars: u32, row_vars: u32, od: *mut u64, odh: *mut u64, st: *mut c_void) -> i32;
    fn zkml_1to1_s2rd_copy(s: *const u64, n: u64, d: *mut u64, st: *mut c_void) -> i32;
}

fn rc(rc: i32, at: &str) -> Result<(), String> {
    if rc == 0 { Ok(()) } else { Err(format!("req_dev {at}: rc {rc}")) }
}

fn dv<T>(r: DevResult<T>, at: &str) -> Result<T, String> {
    r.map_err(|e| format!("req_dev {at}: {e:?}"))
}

/// `ZKML_REQDEV`: the requant witness on the device (default off).
pub fn on() -> bool {
    zkml_reduction::runtime::flag(FLAG)
}

static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static GEN: AtomicU64 = AtomicU64::new(1);

/// Heads built on the host although the flag is on (named lines, a count).
pub fn fallbacks() -> u64 {
    FALLBACKS.load(Ordering::Relaxed)
}

pub fn note_fallback(layer: u16, h: usize, why: &str) {
    FALLBACKS.fetch_add(1, Ordering::Relaxed);
    eprintln!("[REQDEV-FALLBACK] layer {layer} head {h}: {why}");
}

/// 1 head: the 6 atoms (sigma, m_lo, m_hi, A'_lo, B'_lo, z), the 2 high legs
/// (A'_hi, B'_hi) and the public row words `D`: views into the secret slab of
/// the owning [`ReqSet`] (scrubbed when the set is freed; do not outlive it).
pub struct DevHead {
    pub n_vars: u32,
    pub row_vars: u32,
    atoms: [*mut u64; 6],
    hi: [*mut u64; 2],
    drows: *const u64,
}

/// Bump arena over a few large blocks: columns of a whole layer in one.
struct Arena {
    bufs: Vec<(ScrubBuf, usize)>,
    hint: usize,
}

impl Arena {
    fn new() -> Arena {
        Arena { bufs: Vec::new(), hint: 0 }
    }

    /// `words` zeroed words (a new block when the last one is full).
    fn take(&mut self, eng: &Eng, words: usize) -> Result<*mut u64, String> {
        let w = words.max(1);
        if let Some((b, used)) = self.bufs.last_mut() {
            if *used + w <= b.len() {
                // SAFETY: the range lies inside the block.
                let p = unsafe { b.ptr_mut().add(*used) };
                *used += w;
                return Ok(p);
            }
        }
        let mut b = dv(eng.zeroed(w.max(self.hint)), "alloc")?;
        let p = b.ptr_mut();
        self.bufs.push((b, w));
        Ok(p)
    }
}

/// The device requant witnesses of 1 layer, on an engine of their own.
pub struct ReqSet {
    /// Instance id: a stale hold of a rebuilt layer must not release the new set.
    inst_id: u64,
    eng: Eng,
    heads: Vec<Option<DevHead>>,
    cols: Arena,
    rows: Arena,
    // Scratch reused by every head: numerators, row words, error word.
    numd: Option<ScrubBuf>,
    rw: Option<ScrubBuf>,
    err: Option<DevBuf<u32>>,
}

impl ReqSet {
    pub fn new() -> Result<ReqSet, String> {
        Ok(ReqSet {
            inst_id: GEN.fetch_add(1, Ordering::Relaxed),
            eng: dv(Eng::new(), "engine")?,
            heads: Vec::new(),
            cols: Arena::new(),
            rows: Arena::new(),
            numd: None,
            rw: None,
            err: None,
        })
    }

    /// One block for the columns and one for the row words of all `reqs` of the layer,
    /// and the scratch at its largest size: about 5 allocations per layer.
    pub fn reserve(&mut self, reqs: &[ReqInst]) -> Result<(), String> {
        let (mut c, mut r, mut rmax) = (0usize, 0usize, 0usize);
        for ri in reqs {
            let n = 1usize << ri.p.n_vars;
            c += 8 * n;
            r += ri.d.len();
            rmax = rmax.max(ri.d.len());
        }
        self.cols.hint = c;
        self.rows.hint = r;
        self.scratch_rows(rmax)
    }

    fn scratch_rows(&mut self, rows: usize) -> Result<(), String> {
        if self.rw.as_ref().is_none_or(|b| b.len() < 4 * rows) {
            self.rw = Some(dv(self.eng.zeroed(4 * rows), "rows")?);
        }
        if self.err.is_none() {
            self.err = Some(dv(DevBuf::<u32>::zeroed_on(1, Class::Work, self.eng.stream()), "err")?);
        }
        Ok(())
    }

    fn scratch(&mut self, n: usize, rows: usize) -> Result<(), String> {
        if self.numd.as_ref().is_none_or(|b| b.len() < 2 * n) {
            self.numd = Some(dv(self.eng.zeroed(2 * n), "numerators")?);
        }
        self.scratch_rows(rows)
    }

    pub fn eng(&self) -> &Eng {
        &self.eng
    }

    pub fn push(&mut self, h: Option<DevHead>) {
        self.heads.push(h);
    }

    /// Frees every block, then refuses on any failed scrub (R-SC3).
    pub fn finish(mut self) -> Result<(), String> {
        self.heads.clear();
        self.cols.bufs.clear();
        self.rows.bufs.clear();
        self.numd = None;
        self.rw = None;
        self.err = None;
        dv(self.eng.check_scrubs(), "scrub")
    }

    pub fn head(&self, h: usize) -> Option<&DevHead> {
        self.heads.get(h).and_then(|x| x.as_ref())
    }

    /// `err` bits as a reason.
    pub fn why(e: u32) -> String {
        let mut v = Vec::new();
        for (b, n) in [(E_ZWIDE, "numerator too wide"), (E_DENOM, "D outside [1, 2^dmb]"), (E_QWIDE, "m >= 2^qb")] {
            if e & b != 0 {
                v.push(n);
            }
        }
        v.join(", ")
    }

    /// Builds head `ri` from its numerators `num` (before the `2^up` scaling):
    /// `Ok(Err(bits))` is a device refusal, the host builds the head then.
    pub fn build_head(&mut self, ri: &ReqInst, split: u32, num: &[i128], up: u32) -> Result<Result<DevHead, u32>, String> {
        #[cfg(all(test, feature = "cuda_kernels"))]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        let (nv, rv) = (ri.p.n_vars, ri.row_vars);
        let n = 1usize << nv;
        if num.len() != n || ri.d.len() != 1usize << rv {
            return Err("req_dev: input length".into());
        }
        self.scratch(n, ri.d.len())?;
        let eng = &self.eng;
        let s = eng.stream();
        let mut atoms = [std::ptr::null_mut::<u64>(); 6];
        let mut hi = [std::ptr::null_mut::<u64>(); 2];
        for a in atoms.iter_mut() {
            *a = self.cols.take(eng, n)?;
        }
        for a in hi.iter_mut() {
            *a = self.cols.take(eng, n)?;
        }
        let drows = self.rows.take(eng, ri.d.len())?;
        // SAFETY: `drows` holds `d.len()` words; i128 is 16 bytes, 16-aligned, 2 words
        // per element; the scratch holds 2 n and 4 rows words. Same stream, ordered; the
        // copies run on the engine stream (pinned = 0) and are synchronous.
        let words = unsafe { std::slice::from_raw_parts(num.as_ptr() as *const u64, 2 * n) };
        let numd = self.numd.as_mut().ok_or("req_dev: no scratch")?;
        let rw = self.rw.as_mut().ok_or("req_dev: no scratch")?;
        let err = self.err.as_mut().ok_or("req_dev: no scratch")?;
        rc(
            unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(drows as *mut c_void, ri.d.as_ptr() as *const c_void, 8 * ri.d.len(), s.raw(), 0) },
            "D upload",
        )?;
        let num_bytes = 8 * words.len();
        let num_pinned = (num_bytes >= (1 << 20) && crate::gpu_ntt::xfer_pinned()) as i32;
        rc(
            unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(numd.ptr_mut() as *mut c_void, words.as_ptr() as *const c_void, num_bytes, s.raw(), num_pinned) },
            "numerator upload",
        )?;
        dv(err.write_on(&[0u32], s), "error word")?;
        // SAFETY: every column holds `n` words, `rw` 4 per row, `err` 1 word;
        // the shapes are the statement's (public).
        rc(
            unsafe {
                zkml_1to1_s2rd_witness(
                    ri.p.dmb,
                    ri.p.qb,
                    split,
                    nv,
                    rv,
                    up,
                    drows,
                    numd.ptr(),
                    rw.ptr_mut(),
                    atoms.iter().chain(hi.iter()).copied().collect::<Vec<_>>().as_ptr(),
                    err.ptr_mut() as *mut u32,
                    s.raw(),
                )
            },
            "witness",
        )?;
        let e = dv(err.download_on(s), "error word")?; // D2H-SITE reqdev_err
        let e = e.first().copied().ok_or("req_dev: empty error word")?;
        if e != 0 {
            return Ok(Err(e));
        }
        Ok(Ok(DevHead { n_vars: nv, row_vars: rv, atoms, hi, drows }))
    }

    /// Builds a batch of heads directly from resident Goldilocks `av` device pointers
    /// (`av` at `vf` fractional bits, shifted left by `up`), with 1 H2D for all public `D`
    /// rows and 1 batched D2H error sync for the whole layer.
    pub fn build_heads_av(
        &mut self,
        items: &[(&ReqInst, *const u64, usize, u32, u32)],
        split: u32,
    ) -> Result<Vec<Result<DevHead, u32>>, String> {
        #[cfg(all(test, feature = "cuda_kernels"))]
        let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
        if items.is_empty() {
            return Ok(Vec::new());
        }
        use ark_ff::Field;
        let mut rmax = 0usize;
        let mut total_rows = 0usize;
        for &(ri, _, av_len, _, _) in items {
            let (nv, rv) = (ri.p.n_vars, ri.row_vars);
            if av_len != (1usize << nv) || ri.d.len() != (1usize << rv) {
                return Err("req_dev: input length".into());
            }
            rmax = rmax.max(ri.d.len());
            total_rows += ri.d.len();
        }
        self.scratch_rows(rmax)?;
        // Ensure resident `av` buffers produced on `Stream::main()` are visible to `self.eng.stream()`.
        crate::gpu1to1::k2::Stream::main().sync().map_err(|e| format!("req_dev av sync: {e:?}"))?;
        let eng = &self.eng;
        let s = eng.stream();
        // Upload all public row denominators in 1 contiguous slice into `self.rows`.
        let mut d_all = Vec::with_capacity(total_rows);
        for &(ri, _, _, _, _) in items {
            d_all.extend_from_slice(&ri.d);
        }
        let d_base = self.rows.take(eng, total_rows)?;
        rc(
            unsafe {
                crate::gpu1to1::k2_ffi::zkml_1to1_k2_h2d_by(
                    d_base as *mut c_void,
                    d_all.as_ptr() as *const c_void,
                    8 * d_all.len(),
                    s.raw(),
                    0,
                )
            },
            "D batch upload",
        )?;
        let mut err_batch = dv(DevBuf::<u32>::zeroed_on(items.len(), Class::Work, s), "err batch")?;
        let rw = self.rw.as_mut().ok_or("req_dev: no scratch")?;
        let mut built = Vec::with_capacity(items.len());
        let mut row_off = 0usize;
        for (h_idx, &(ri, av_ptr, _, vf, up)) in items.iter().enumerate() {
            let (nv, rv) = (ri.p.n_vars, ri.row_vars);
            let n = 1usize << nv;
            let mut atoms = [std::ptr::null_mut::<u64>(); 6];
            let mut hi = [std::ptr::null_mut::<u64>(); 2];
            for a in atoms.iter_mut() {
                *a = self.cols.take(eng, n)?;
            }
            for a in hi.iter_mut() {
                *a = self.cols.take(eng, n)?;
            }
            // SAFETY: `d_base` holds `total_rows` words; `row_off..row_off+ri.d.len()` is head `h_idx`.
            let drows = unsafe { d_base.add(row_off) };
            row_off += ri.d.len();
            let scale = crate::spec_gl::to_u64(crate::gpu1to1::core::B::from(2u64).pow([u64::from(vf)]));
            let cols_arr: [*mut u64; 8] = [
                atoms[0], atoms[1], atoms[2], atoms[3], atoms[4], atoms[5], hi[0], hi[1],
            ];
            // SAFETY: every column holds `n` words, `rw` 4 per row, `err_batch[h_idx]` 1 u32.
            rc(
                unsafe {
                    zkml_1to1_s2rd_witness_av(
                        ri.p.dmb,
                        ri.p.qb,
                        split,
                        nv,
                        rv,
                        scale,
                        up,
                        drows,
                        av_ptr,
                        rw.ptr_mut(),
                        cols_arr.as_ptr(),
                        (err_batch.ptr_mut() as *mut u32).add(h_idx),
                        s.raw(),
                    )
                },
                "witness_av",
            )?;
            built.push(DevHead { n_vars: nv, row_vars: rv, atoms, hi, drows });
        }
        let errs = dv(err_batch.download_on(s), "err batch download")?; // D2H-SITE reqdev_err
        if errs.len() != built.len() {
            return Err("req_dev: short error batch".into());
        }
        Ok(built
            .into_iter()
            .zip(errs)
            .map(|(hd, e)| if e == 0 { Ok(hd) } else { Err(e) })
            .collect())
    }
}

/// Leg `t` (m_lo, m_hi, A'_lo, A'_hi, B'_lo, B'_hi) of a head.
fn leg(h: &DevHead, t: usize) -> *const u64 {
    (match t {
        0 => h.atoms[1],
        1 => h.atoms[2],
        2 => h.atoms[3],
        3 => h.hi[0],
        4 => h.atoms[4],
        _ => h.hi[1],
    }) as *const u64
}

thread_local! {
    static REG: RefCell<HashMap<u16, ReqSet>> = RefCell::new(HashMap::new());
}

/// Registers the set of `layer` and returns its instance id (for [`release_gen`]).
pub fn install(layer: u16, s: ReqSet) -> u64 {
    // Keyed by layer: kept layers (GPU-REBUILD) hold their own entries. A stale entry
    // of the same layer (a rebuild) is freed first.
    let inst_id = s.inst_id;
    let old = REG.with(|r| r.borrow_mut().insert(layer, s));
    if let Some(o) = old {
        eprintln!("[REQDEV] layer {layer}: replacing a stale device requant witness");
        if let Err(e) = o.finish() {
            eprintln!("[REQDEV] release of the stale witness of layer {layer}: {e}");
        }
    }
    inst_id
}

/// Frees the layer's device requant witness; a failed scrub is an error.
pub fn release(layer: u16) -> Result<(), String> {
    match REG.with(|r| r.borrow_mut().remove(&layer)) {
        Some(s) => s.finish(),
        None => Ok(()),
    }
}

/// Frees the witness of `layer` only when it is instance `inst_id`: the drop of a stale
/// hold after a rebuild of the layer leaves the new set alone.
pub fn release_gen(layer: u16, inst_id: u64) -> Result<(), String> {
    let hit = REG.with(|r| {
        let mut g = r.borrow_mut();
        if g.get(&layer).is_some_and(|s| s.inst_id == inst_id) { g.remove(&layer) } else { None }
    });
    match hit {
        Some(s) => s.finish(),
        None => Ok(()),
    }
}

/// The hiding guard of the device requant path at profile `p` against lift table `table`.
/// `open` always passes; a private profile passes only when `ZKML_REQDEV` is lifted in `table`.
pub fn allowed_at(p: Profile, table: &[(&str, &str, &str)]) -> Result<(), String> {
    if p == Profile::Open {
        return Ok(());
    }
    crate::v4_route::private_lift_ok_at(FLAG, p, table).map_err(|why| format!("{FLAG} refused: {why}"))
}

/// The hiding guard of the device requant path, by name (R-SC1: the device refusal
/// bits and the fallback choice depend on secret values).
pub fn allowed() -> Result<(), String> {
    if crate::v4_route::open_only().is_ok() {
        return Ok(());
    }
    allowed_at(zkml_reduction::privacy_profile::active(), &crate::v4_route::LIFTED)
}

/// Text of a head refusal that no profile but `open` may turn into host columns.
pub const REFUSED: &str = "req_dev: the requant witness twin refused a head, host fallback refused";

/// `Ok` only under `open`: the host builds a refused head (the host form is the reference;
/// open data is public). Any other profile aborts by name: the branch on a refusal word
/// depends on secret values (R-SC1). The text names the profile and never the word.
pub(crate) fn fallback_ok_at(p: Profile) -> Result<(), String> {
    if p == Profile::Open { Ok(()) } else { Err(format!("{REFUSED} (profile `{}`)", p.name())) }
}

/// A head the device did not take (`why`: the refusal bits or a device error): the caller
/// builds it on the host only if this is `Ok`; the line prints only then.
pub fn fallback_at(p: Profile, layer: u16, h: usize, why: &str) -> Result<(), String> {
    fallback_ok_at(p)?;
    note_fallback(layer, h, why);
    Ok(())
}

/// [`fallback_at`] at the active profile.
pub fn fallback(layer: u16, h: usize, why: &str) -> Result<(), String> {
    fallback_at(zkml_reduction::privacy_profile::active(), layer, h, why)
}

pub fn is_dev(layer: u16, h: usize) -> bool {
    REG.with(|r| r.borrow().get(&layer).is_some_and(|s| s.head(h).is_some()))
}

fn with_head<R>(layer: u16, h: usize, f: impl FnOnce(&Eng, &DevHead) -> Result<R, String>) -> Result<R, String> {
    REG.with(|r| {
        let g = r.borrow();
        let s = g.get(&layer).ok_or_else(|| format!("req_dev: no device requant witness for layer {layer}"))?;
        let hd = s.head(h).ok_or_else(|| format!("req_dev: head {h} of layer {layer} is not device-held"))?;
        f(&s.eng, hd)
    })
}

/// Folds the `M_R` counts of device-held requant heads of `layer` directly into
/// a caller's [`crate::gpu1to1::p2dev::MrAcc`] (eliminating a duplicate 268 MB
/// device buffer and D2H transfer). Returns the heads folded.
pub(crate) fn mr_add_into(
    layer: u16,
    heads: &[usize],
    st: &zkml_reduction::fasr_next::cast_exact::LayerStmt,
    acc: &mut crate::gpu1to1::p2dev::MrAcc,
) -> Result<Vec<usize>, String> {
    use crate::gpu1to1::p2dev::MrCol;
    if heads.is_empty() {
        return Ok(Vec::new());
    }
    REG.with(|r| {
        let g = r.borrow();
        let Some(set) = g.get(&layer) else {
            return Ok(Vec::new());
        };
        let mut done = Vec::with_capacity(heads.len());
        for &h in heads {
            let Some(hd) = set.head(h) else {
                continue;
            };
            let ws = st.req_widths(h);
            for t in 0..6 {
                acc.add(&MrCol { ptr: leg(hd, t), n: 1usize << hd.n_vars, b: ws[t] })?;
            }
            done.push(h);
        }
        Ok(done)
    })
}

/// Adds the `M_R` counts of the requant legs of `heads` into `mr` through
/// P2GPU's `MrAcc` (the one M_R histogram kernel, register row 1.5): leg `t`
/// of head `h` has width `st.req_widths(h)[t]`; `MrAcc` finds the table base.
pub fn mr_add(layer: u16, heads: &[usize], st: &zkml_reduction::fasr_next::cast_exact::LayerStmt, mr: &mut [u64]) -> Result<(), String> {
    use crate::gpu1to1::p2dev::{MrAcc, MrCol};
    REG.with(|r| {
        let g = r.borrow();
        let set = g.get(&layer).ok_or_else(|| format!("req_dev: no device requant witness for layer {layer}"))?;
        let mut acc = MrAcc::new(&set.eng, st.rt, &st.widths())?;
        for &h in heads {
            let hd = set.head(h).ok_or_else(|| format!("req_dev: head {h} of layer {layer} is not device-held"))?;
            let ws = st.req_widths(h);
            for t in 0..6 {
                acc.add(&MrCol { ptr: leg(hd, t), n: 1usize << hd.n_vars, b: ws[t] })?;
            }
        }
        let v = acc.finish()?;
        if v.len() != mr.len() {
            return Err("req_dev: M_R length".into());
        }
        use rayon::prelude::*;
        mr.par_iter_mut().zip(v.par_iter()).for_each(|(m, c)| *m += c);
        Ok(())
    })
}

/// The 6 legs of head `h` as blocks of the caller's engine (device copies).
pub fn legs_to(eng: &Eng, layer: u16, h: usize) -> Result<Vec<ScrubBuf>, String> {
    with_head(layer, h, |se, hd| {
        let n = 1usize << hd.n_vars;
        let mut v = Vec::with_capacity(6);
        for t in 0..6 {
            let mut b = dv(eng.zeroed(n), "leg")?;
            // SAFETY: both hold `n` words; same compute stream, so ordered.
            rc(unsafe { zkml_1to1_s2rd_copy(leg(hd, t), n as u64, b.ptr_mut(), se.stream().raw()) }, "leg copy")?;
            v.push(b);
        }
        Ok(v)
    })
}

/// `f(k, atom)` for the 6 atoms of head `h` (sigma, m_lo, m_hi, A'_lo, B'_lo, z).
pub fn each_atom(layer: u16, h: usize, mut f: impl FnMut(usize, *const u64) -> Result<(), String>) -> Result<(), String> {
    with_head(layer, h, |_, hd| {
        for (k, a) in hd.atoms.iter().enumerate() {
            f(k, *a as *const u64)?;
        }
        Ok(())
    })
}

/// `D` and `floor(D/2)` per element as blocks of the caller's engine.
pub fn dcols(eng: &Eng, layer: u16, h: usize) -> Result<(ScrubBuf, ScrubBuf), String> {
    #[cfg(all(test, feature = "cuda_kernels"))]
    let _iso = crate::gpu1to1::ak3_mem::pool_iso::entry();
    with_head(layer, h, |_, hd| {
        let n = 1usize << hd.n_vars;
        let mut a = dv(eng.zeroed(n), "D col")?;
        let mut b = dv(eng.zeroed(n), "D/2 col")?;
        // SAFETY: the row words hold 2^row_vars words, the outputs 2^n_vars.
        rc(
            unsafe { zkml_1to1_s2rd_dcols(hd.drows, hd.n_vars, hd.row_vars, a.ptr_mut(), b.ptr_mut(), eng.stream().raw()) },
            "dcols",
        )?;
        Ok((a, b))
    })
}

/// Committed slot `k` (0..5) of head `h` to `dst` on the device.
///
/// # Safety
/// `dst` must hold `2^n_vars` words and be ordered on the compute stream.
pub unsafe fn copy_slot(layer: u16, h: usize, k: usize, dst: *mut u64) -> Result<usize, String> {
    with_head(layer, h, |eng, hd| {
        if k >= 5 {
            return Err(format!("req_dev: slot {k} is not committed"));
        }
        let n = 1usize << hd.n_vars;
        // SAFETY: the caller's contract; the atom holds `n` words.
        rc(unsafe { zkml_1to1_s2rd_copy(hd.atoms[k] as *const u64, n as u64, dst, eng.stream().raw()) }, "slot copy")?;
        Ok(n)
    })
}

/// The MLE of committed slots `ks` of head `h` at `pt` (`eq` built once).
pub fn mle_cols<C: zkml_reduction::fasr_next::field::ChallengeField>(
    layer: u16,
    h: usize,
    ks: &[usize],
    pt: &[C],
) -> Result<Vec<C>, String> {
    with_head(layer, h, |eng, hd| {
        if pt.len() != hd.n_vars as usize {
            return Err("req_dev: point length".into());
        }
        let e = dv(eng.eq(&crate::gpu1to1::ak3_layer::e3s(pt)), "eq")?;
        let mut ptrs = Vec::with_capacity(ks.len());
        for &k in ks {
            if k >= 5 {
                return Err(format!("req_dev: slot {k} is not committed"));
            }
            ptrs.push(hd.atoms[k] as *const u64);
        }
        let vals = dv(eng.dot_batch(&e, &ptrs, 1), "dot")?;
        vals.into_iter().map(crate::gpu1to1::ak3_layer::to_c).collect()
    })
}

/// Host copy of a head's 8 columns (tests): canonical words per column.
#[cfg(test)]
pub(crate) fn download(layer: u16, h: usize) -> Result<Vec<Vec<u64>>, String> {
    with_head(layer, h, |eng, hd| {
        let s = eng.stream();
        let mut v = Vec::new();
        let n = 1usize << hd.n_vars;
        for &b in hd.atoms.iter().chain(hd.hi.iter()) {
            let mut c = dv(eng.zeroed(n), "download")?;
            // SAFETY: both hold `n` words; same compute stream, so ordered.
            rc(unsafe { zkml_1to1_s2rd_copy(b as *const u64, n as u64, c.ptr_mut(), s.raw()) }, "download copy")?;
            v.push(dv(c.download_on(s), "download")?);
        }
        Ok(v)
    })
}
