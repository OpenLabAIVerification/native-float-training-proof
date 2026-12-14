//! GPU twins of the exact cast (spec v1.2.2 1.6, 5, 9.1, 9.3; the fp8 grid
//! per statement version, v1.3.2 10.15: PIERRE480 AWAY at 2, OCP448 EVEN at 3).
//!
//! 1. The code table of `(type, f, saturable)` on the device: `VAL, LO, HI,
//!    SP, SN`, the lookup keys, the 9.3 canonical bytes and `CT_DIGEST`.
//! 2. The honest witness columns of one cast instance: codes, LS values
//!    `L, H, SP, SN`, legs `g1, g2, g3` and the range-tree limbs (9.1).
//!
//! Not wired into the proof. Flag `ZKML_S2_A1`, off by default. The host
//! reference `zkml_reduction::cast_exact_ref` is the oracle and the fallback
//! (R-9). Each twin entry runs on K2's non-blocking compute stream (R-1),
//! sizes its buffers from public parameters at setup (R-3, R-4), has a
//! census key (R-7) and leaves canonical outputs (R-6). Copies use the K2
//! stream forms through the pinned ring (R-12 (c), (d)); a witness call
//! makes no allocation and no host read, and its error bits stay on the
//! device until the caller reads them at a batch boundary (R-2).

use crate::gpu1to1::core::{DevElem, DevErr, DevResult, TwinProbe};
use crate::gpu1to1::k2::{Class, DevBuf, Stream};
use crate::gpu1to1::s2a1_ffi as ffi;
use std::ffi::c_void;
use std::sync::OnceLock;

pub const KEY_TABLE: &str = "sub.s2.a1.code_table";
pub const KEY_WITNESS: &str = "sub.s2.a1.witness";
pub const KEYS: &[&str] = &[KEY_TABLE, KEY_WITNESS];

pub const FLAG: &str = "ZKML_S2_A1";
pub const F_MIN: u32 = 10;
pub const F_MAX: u32 = 53;
pub const RT: u32 = 24;
pub const WB: u32 = 62;
pub const HEADER_BYTES: usize = 20;
pub const ROW_BYTES: usize = 26;

/// Device error bits of a table build or a witness call.
pub const E_WIDE: u32 = 1;
pub const E_VALFRAC: u32 = 2;
pub const E_TILE: u32 = 4;
pub const E_NONCANON: u32 = 8;
pub const E_OUTSIDE: u32 = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CastType {
    Fp8,
    Bf16,
}

impl CastType {
    fn id(self) -> i32 {
        match self {
            CastType::Fp8 => 1,
            CastType::Bf16 => 2,
        }
    }
}

/// The fp8 grid of a table (9.3 header byte 8); bf16 is always `Pierre`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Grid {
    /// PIERRE480 with AWAY ties (statement version 2).
    Pierre,
    /// OCP E4M3, top code 0x7E = 448, EVEN ties, 0x7F/0xFF empty (version 3).
    Ocp448,
}

impl Grid {
    fn id(self) -> i32 {
        match self {
            Grid::Pierre => 1,
            Grid::Ocp448 => 2,
        }
    }
}

/// Why a parameter set is refused (1.6.1, 1.6.5, 10.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refuse {
    Frac(u32),
    SaturableBf16,
    Version(u8),
    /// An R2' cap on a table that cannot take one (not a non-saturable fp8
    /// table, or above the grid top).
    Cap(u32),
}

/// One range tree of an instance: limb `limb` of leg `leg` (1, 2, 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TreeSpec {
    pub leg: u8,
    pub limb: u32,
    pub tag: u32,
    pub committed: bool,
}

/// A registered cast table key: (PIERRE480 AWAY | OCP448 EVEN | PIERRE_BF16
/// AWAY, Z1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Params {
    pub ty: CastType,
    pub f: u32,
    pub saturable: bool,
    pub grid: Grid,
    /// R2' top live magnitude code of a non-saturable fp8 table; 0: the grid top.
    pub kcap: u32,
}

impl Params {
    /// The statement-version-2 key (PIERRE480 for fp8).
    pub fn new(ty: CastType, f: u32, saturable: bool) -> Result<Params, Refuse> {
        Params::at_version(ty, f, saturable, 2)
    }

    /// The key at statement version 2 or 3: only the fp8 grid moves.
    pub fn at_version(ty: CastType, f: u32, saturable: bool, version: u8) -> Result<Params, Refuse> {
        if !(F_MIN..=F_MAX).contains(&f) {
            return Err(Refuse::Frac(f));
        }
        if ty == CastType::Bf16 && saturable {
            return Err(Refuse::SaturableBf16);
        }
        let grid = match (version, ty) {
            (2, _) | (3 | 4, CastType::Bf16) => Grid::Pierre,
            (3 | 4, CastType::Fp8) => Grid::Ocp448,
            _ => return Err(Refuse::Version(version)),
        };
        Ok(Params { ty, f, saturable, grid, kcap: 0 })
    }

    /// The key with the R2' cap (`None`: the grid top).
    pub fn with_kcap(self, kcap: Option<u32>) -> Result<Params, Refuse> {
        let Some(k) = kcap else { return Ok(self) };
        let top = if self.grid == Grid::Ocp448 { 126 } else { 127 };
        if self.ty != CastType::Fp8 || self.saturable || !(1..=top).contains(&k) {
            return Err(Refuse::Cap(k));
        }
        Ok(Params { kcap: k, ..self })
    }

    pub fn rows(self) -> usize {
        match self.ty {
            CastType::Fp8 => 1 << 8,
            CastType::Bf16 => 1 << 16,
        }
    }

    /// Tight leg width R (9.1): f + 6 for fp8, 55 for bf16.
    pub fn leg_r(self) -> u32 {
        match self.ty {
            CastType::Fp8 => self.f + 6,
            CastType::Bf16 => 55,
        }
    }

    /// The range trees in 9.1 limb order: g1, g2, then g3 when saturable.
    pub fn trees(self) -> Vec<TreeSpec> {
        let mut legs = vec![(1u8, self.leg_r()), (2u8, self.leg_r())];
        if self.saturable {
            legs.push((3u8, WB));
        }
        let mut out = Vec::new();
        for (leg, b) in legs {
            let k = b.div_ceil(RT);
            for i in 0..k {
                let top = i + 1 == k;
                let tag = if top { b - RT * (k - 1) } else { RT };
                out.push(TreeSpec { leg, limb: i, tag, committed: !top });
            }
        }
        out
    }

    pub fn n_trees(self) -> usize {
        self.trees().len()
    }

    pub fn table_bytes_len(self) -> usize {
        HEADER_BYTES + ROW_BYTES * self.rows()
    }

    fn sat_i(self) -> i32 {
        self.saturable as i32
    }
}

/// R-3: device bytes of one code table (SoA columns, keys, bytes, digest,
/// error word), a pure function of the public parameters.
pub fn table_workspace_bytes(p: Params) -> usize {
    p.rows() * (8 * 4 + 2) + p.table_bytes_len() + 32 + 4
}

/// R-3 / R-10: device bytes of one witness call of `n` inputs, input
/// included: w, codes, 4 LS columns, 3 legs, the limbs, mult, error word.
pub fn witness_workspace_bytes(p: Params, n: usize) -> usize {
    n * (8 + 4 + 8 * (4 + 3 + p.n_trees())) + 8 * p.rows() + 4
}

// ---------------------------------------------------------------------------
// Flag and test knobs.
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod test_flag {
    use std::cell::Cell;
    thread_local! { static ON: Cell<Option<bool>> = const { Cell::new(None) }; }
    pub(crate) fn set(v: Option<bool>) {
        ON.with(|c| c.set(v));
    }
    pub(crate) fn get() -> Option<bool> {
        ON.with(|c| c.get())
    }
}

/// Is the A1 twin on? `ZKML_S2_A1`, read once; off by default.
pub fn on() -> bool {
    #[cfg(test)]
    if let Some(v) = test_flag::get() {
        return v;
    }
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| zkml_reduction::runtime::flag(FLAG))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(not(all(test, feature = "gk_test")), allow(dead_code))]
pub(crate) enum Stage {
    Alloc,
    Launch,
    Check,
    Download,
}

#[cfg(all(test, feature = "gk_test"))]
pub(crate) mod fault {
    use super::Stage;
    use std::cell::Cell;
    thread_local! { static AT: Cell<Option<Stage>> = const { Cell::new(None) }; }
    pub(crate) fn set(s: Option<Stage>) {
        AT.with(|c| c.set(s));
    }
    pub(crate) fn hit(s: Stage) -> bool {
        AT.with(|c| c.get() == Some(s))
    }
}

fn forced(_s: Stage) -> DevResult<()> {
    #[cfg(all(test, feature = "gk_test"))]
    if fault::hit(_s) {
        return Err(DevErr::Cuda { rc: -99, at: "s2a1: forced fault" });
    }
    Ok(())
}

fn rc_ok(rc: i32, at: &'static str) -> DevResult<()> {
    if rc != 0 {
        let _ = ffi::clear_error();
        return Err(DevErr::Cuda { rc, at });
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The twin stream (R-1).
// ---------------------------------------------------------------------------

/// The twin compute stream: K2's non-blocking compute stream, never the
/// legacy stream 0.
#[derive(Clone, Copy, Debug)]
pub struct TwinStream(Stream);

impl TwinStream {
    /// K2's compute stream; an error if K2 fell back to stream 0.
    pub fn compute() -> DevResult<TwinStream> {
        let s = Stream::compute();
        if s.is_main() { Err(DevErr::Cuda { rc: -10, at: "s2a1::TwinStream::compute" }) } else { Ok(TwinStream(s)) }
    }

    /// Borrow an existing non-blocking CUDA stream handle (refuses stream 0 / null).
    pub(crate) fn from_raw(raw: *mut c_void) -> DevResult<TwinStream> {
        if raw.is_null() {
            Err(DevErr::Cuda { rc: -10, at: "s2a1::TwinStream::from_raw" })
        } else {
            Ok(TwinStream(Stream::from_raw_usize(raw as usize)))
        }
    }

    pub fn k2(self) -> Stream {
        self.0
    }

    pub fn raw(self) -> *mut c_void {
        self.0.raw()
    }

    /// A boundary sync (setup and checks only, never inside a capture).
    pub fn sync(self) -> DevResult<()> {
        // SAFETY: a non-blocking stream handle.
        rc_ok(unsafe { ffi::zkml_1to1_s2a1_sync(self.raw()) }, "s2a1::TwinStream::sync")
    }
}

/// Async fill of every byte of `b` with `byte` on `st` (no host sync).
fn memset_on<T: DevElem>(b: &mut DevBuf<T>, byte: u8, st: TwinStream) -> DevResult<()> {
    let n = b.len() * T::BYTES;
    // SAFETY: the buffer holds `n` bytes.
    rc_ok(unsafe { ffi::zkml_1to1_s2a1_fill(b.ptr_mut() as *mut c_void, byte as i32, n, st.raw()) }, "s2a1::fill")
}

/// The first word of a one-word device buffer, read through the ring on `st`.
fn word_on(b: &DevBuf<u32>, st: TwinStream) -> DevResult<u32> {
    Ok(b.download_on(st.k2())?.first().copied().unwrap_or(u32::MAX))
}

// ---------------------------------------------------------------------------
// The code table twin.
// ---------------------------------------------------------------------------

/// A code table resident on the device (`Class::Persist`).
pub struct DevCodeTable {
    pub params: Params,
    val: DevBuf<i64>,
    lo: DevBuf<i64>,
    hi: DevBuf<i64>,
    sp: DevBuf<u8>,
    sn: DevBuf<u8>,
    keys: DevBuf<i64>,
    bytes: DevBuf<u8>,
    digest: DevBuf<u8>,
    err: DevBuf<u32>,
}

/// One row as the host sees it: `VAL, LO, HI, SP, SN`.
pub type HostRow = (i64, i64, i64, u8, u8);

impl DevCodeTable {
    /// Setup allocation, sized by `table_workspace_bytes` (R-3).
    pub fn alloc(p: Params) -> DevResult<DevCodeTable> {
        forced(Stage::Alloc)?;
        let r = p.rows();
        let c = Class::Persist;
        Ok(DevCodeTable {
            params: p,
            val: DevBuf::alloc(r, c)?,
            lo: DevBuf::alloc(r, c)?,
            hi: DevBuf::alloc(r, c)?,
            sp: DevBuf::alloc(r, c)?,
            sn: DevBuf::alloc(r, c)?,
            keys: DevBuf::alloc(r, c)?,
            bytes: DevBuf::alloc(p.table_bytes_len(), c)?,
            digest: DevBuf::alloc(32, c)?,
            err: DevBuf::alloc(1, c)?,
        })
    }

    /// Enqueues the build on `st`; no host sync.
    pub fn build(&mut self, st: TwinStream) -> DevResult<()> {
        forced(Stage::Launch)?;
        let p = self.params;
        // SAFETY: every buffer has the length the entry expects (`alloc`).
        let rc = unsafe {
            ffi::zkml_1to1_s2a1_ct_build(
                p.ty.id(),
                p.grid.id(),
                p.f,
                p.sat_i(),
                p.kcap,
                self.val.ptr_mut() as *mut i64,
                self.lo.ptr_mut() as *mut i64,
                self.hi.ptr_mut() as *mut i64,
                self.sp.ptr_mut() as *mut u8,
                self.sn.ptr_mut() as *mut u8,
                self.keys.ptr_mut() as *mut i64,
                self.bytes.ptr_mut() as *mut u8,
                self.digest.ptr_mut() as *mut u8,
                self.err.ptr_mut() as *mut u32,
                st.raw(),
            )
        };
        rc_ok(rc, "s2a1::ct_build")
    }

    /// Re-runs the tiling check and the keys over the current columns; the
    /// error word then holds this check's bits only.
    pub fn recheck(&mut self, st: TwinStream) -> DevResult<u32> {
        let p = self.params;
        memset_on(&mut self.err, 0, st)?;
        // SAFETY: as `build`.
        let rc = unsafe {
            ffi::zkml_1to1_s2a1_ct_check(
                p.ty.id(),
                p.grid.id(),
                p.f,
                p.sat_i(),
                p.kcap,
                self.lo.ptr() as *const i64,
                self.hi.ptr() as *const i64,
                self.sp.ptr() as *const u8,
                self.sn.ptr() as *const u8,
                self.keys.ptr_mut() as *mut i64,
                self.err.ptr_mut() as *mut u32,
                st.raw(),
            )
        };
        rc_ok(rc, "s2a1::ct_check")?;
        word_on(&self.err, st)
    }

    /// The error word of the last build (a setup read at a boundary).
    pub fn err_word(&self, st: TwinStream) -> DevResult<u32> {
        forced(Stage::Check)?;
        word_on(&self.err, st)
    }

    /// Fails unless the last build raised no error bit.
    pub fn check(&self, st: TwinStream) -> DevResult<()> {
        if self.err_word(st)? != 0 {
            return Err(DevErr::Shape("s2a1: the device table check failed"));
        }
        Ok(())
    }

    pub fn canonical_bytes(&self, st: TwinStream) -> DevResult<Vec<u8>> {
        forced(Stage::Download)?;
        self.bytes.download_on(st.k2())
    }

    pub fn digest(&self, st: TwinStream) -> DevResult<[u8; 32]> {
        forced(Stage::Download)?;
        // SAFETY: `bytes` holds table_bytes_len() bytes and `digest` 32 (`alloc`); the kernel writes only `digest`.
        let (b, n, d) = (self.bytes.ptr() as *const u8, self.params.table_bytes_len(), self.digest.ptr() as *mut u8);
        let rc = unsafe { ffi::zkml_1to1_s2a1_ct_digest(b, n, d, st.raw()) };
        rc_ok(rc, "s2a1::ct_digest")?;
        let v = self.digest.download_on(st.k2())?;
        let mut d = [0u8; 32];
        if v.len() != 32 {
            return Err(DevErr::Shape("s2a1: digest length"));
        }
        d.copy_from_slice(&v);
        Ok(d)
    }

    pub fn rows_host(&self, st: TwinStream) -> DevResult<Vec<HostRow>> {
        let s = st.k2();
        let (v, l, h, p, n) =
            (self.val.download_on(s)?, self.lo.download_on(s)?, self.hi.download_on(s)?, self.sp.download_on(s)?, self.sn.download_on(s)?);
        Ok((0..v.len()).map(|i| (v[i], l[i], h[i], p[i], n[i])).collect())
    }

    pub fn keys_host(&self, st: TwinStream) -> DevResult<Vec<i64>> {
        self.keys.download_on(st.k2())
    }

    /// Overwrites the `LO`, `HI` columns in place (tests of the device check).
    pub fn set_bounds(&mut self, lo: &[i64], hi: &[i64], st: TwinStream) -> DevResult<()> {
        self.lo.write_on(lo, st.k2())?;
        self.hi.write_on(hi, st.k2())
    }
}

// ---------------------------------------------------------------------------
// The witness twin.
// ---------------------------------------------------------------------------

/// The witness workspace of one cast site (`Class::Work`): the input `w`
/// and every output column, made once at setup for `n` inputs (R-3).
pub struct DevWitness {
    pub params: Params,
    pub n: usize,
    w: DevBuf<u64>,
    codes: DevBuf<u32>,
    ls: DevBuf<u64>,
    legs: DevBuf<u64>,
    limbs: DevBuf<u64>,
    mult: DevBuf<u64>,
    err: DevBuf<u32>,
}

/// The witness columns on the host, in the reference's shapes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HostWitness {
    pub codes: Vec<u32>,
    pub ls: [Vec<u64>; 4],
    pub legs: Vec<[u64; 3]>,
    /// One vector per tree, in `Params::trees` order.
    pub trees: Vec<Vec<u64>>,
    pub mult: Vec<u64>,
}

impl DevWitness {
    /// Setup allocation of `witness_workspace_bytes(p, n)` bytes.
    pub fn alloc(p: Params, n: usize) -> DevResult<DevWitness> {
        forced(Stage::Alloc)?;
        if !n.is_power_of_two() {
            return Err(DevErr::Shape("s2a1: witness length is not a power of two"));
        }
        // The columns are witness-derived: Class::Secret, zeroed at free (R-SC3).
        let c = Class::Secret;
        Ok(DevWitness {
            params: p,
            n,
            w: DevBuf::alloc(n, c)?,
            codes: DevBuf::alloc(n, c)?,
            ls: DevBuf::alloc(4 * n, c)?,
            legs: DevBuf::alloc(3 * n, c)?,
            limbs: DevBuf::alloc(p.n_trees() * n, c)?,
            mult: DevBuf::alloc(p.rows(), c)?,
            err: DevBuf::alloc(1, c)?,
        })
    }

    /// The canonical inputs `w` (`n` words).
    pub fn w_ptr(&self) -> *const u64 {
        self.w.ptr()
    }

    /// The codes (`n` u32 words).
    pub fn codes_ptr(&self) -> *const u32 {
        self.codes.ptr() as *const u32
    }

    /// Column `j` (0 = L, 1 = H, 2 = SP, 3 = SN) of the LS values (`n` words).
    pub fn ls_ptr(&self, j: usize) -> *const u64 {
        if j >= 4 {
            return std::ptr::null(); // the caller's copy refuses a null source
        }
        // SAFETY: `ls` holds `4 n` words.
        unsafe { self.ls.ptr().add(j * self.n) }
    }

    /// Limb tree `t` in `Params::trees` order (`n` words).
    pub fn tree_ptr(&self, t: usize) -> *const u64 {
        if t >= self.params.n_trees() {
            return std::ptr::null(); // the caller's copy refuses a null source
        }
        // SAFETY: `limbs` holds `n_trees n` words.
        unsafe { self.limbs.ptr().add(t * self.n) }
    }

    /// Device bytes held, equal to `witness_workspace_bytes(params, n)`.
    pub fn held_bytes(&self) -> usize {
        let b = |len: usize, sz: usize| len * sz;
        b(self.w.len(), 8)
            + b(self.codes.len(), 4)
            + b(self.ls.len() + self.legs.len() + self.limbs.len() + self.mult.len(), 8)
            + b(self.err.len(), 4)
    }

    /// Zeroes the error word on `st`: the start of a batch of calls.
    pub fn begin_batch(&mut self, st: TwinStream) -> DevResult<()> {
        memset_on(&mut self.err, 0, st)
    }

    /// Copies the `n` canonical inputs into `w` through the ring on `st`.
    pub fn load(&mut self, w: &[u64], st: TwinStream) -> DevResult<()> {
        if w.len() != self.n {
            return Err(DevErr::Shape("s2a1: witness input length differs from the workspace"));
        }
        self.w.write_on(w, st.k2())
    }

    /// Copies `n` canonical inputs already on the device into `w` on `st`. The caller has synced
    /// the stream that wrote `src` (a different stream than `st`).
    pub fn load_device(&mut self, src: *const u64, st: TwinStream) -> DevResult<()> {
        // SAFETY: `w` holds `n` words, the caller's `src` holds `n` words.
        rc_ok(unsafe { crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(self.w.ptr_mut(), src, self.n, st.raw()) }, "s2a1::load_device")
    }

    /// Enqueues the witness of the loaded input on `st`: no allocation, no
    /// host sync, no host read; error bits are ORed into the batch word.
    pub fn build(&mut self, t: &DevCodeTable, st: TwinStream) -> DevResult<()> {
        forced(Stage::Launch)?;
        let p = self.params;
        if t.params != p {
            return Err(DevErr::Shape("s2a1: witness buffers do not match"));
        }
        let n = i64::try_from(self.n).map_err(|_| DevErr::Shape("s2a1: n"))?;
        // SAFETY: lengths match `alloc` and the table's columns.
        let rc = unsafe {
            ffi::zkml_1to1_s2a1_witness(
                p.ty.id(),
                p.f,
                p.sat_i(),
                t.lo.ptr() as *const i64,
                t.hi.ptr() as *const i64,
                t.sp.ptr() as *const u8,
                t.sn.ptr() as *const u8,
                t.keys.ptr() as *const i64,
                self.w.ptr(),
                n,
                self.codes.ptr_mut() as *mut u32,
                self.ls.ptr_mut(),
                self.legs.ptr_mut(),
                self.limbs.ptr_mut(),
                self.mult.ptr_mut(),
                self.err.ptr_mut() as *mut u32,
                st.raw(),
            )
        };
        rc_ok(rc, "s2a1::witness")
    }

    /// The OR of the error bits since `begin_batch` (a batch boundary read).
    pub fn err_word(&self, st: TwinStream) -> DevResult<u32> {
        forced(Stage::Check)?;
        word_on(&self.err, st)
    }

    /// Device pointer to the 1-word batch error bitmask (for async stream-ordered copy).
    pub(crate) fn err_ptr(&self) -> *const u32 {
        self.err.ptr() as *const u32
    }

    pub fn download(&self, st: TwinStream) -> DevResult<HostWitness> {
        forced(Stage::Download)?;
        let (n, s) = (self.n, st.k2());
        let ls = self.ls.download_on(s)?;
        let legs = self.legs.download_on(s)?;
        let limbs = self.limbs.download_on(s)?;
        let col = |v: &[u64], j: usize| v[j * n..(j + 1) * n].to_vec();
        Ok(HostWitness {
            codes: self.codes.download_on(s)?,
            ls: [col(&ls, 0), col(&ls, 1), col(&ls, 2), col(&ls, 3)],
            legs: (0..n).map(|x| [legs[x], legs[n + x], legs[2 * n + x]]).collect(),
            trees: (0..self.params.n_trees()).map(|t| col(&limbs, t)).collect(),
            mult: self.mult.download_on(s)?,
        })
    }
}

// ---------------------------------------------------------------------------
// Hooks: flag, census probe, host fallback (R-7, R-9).
// ---------------------------------------------------------------------------

fn table_dev(p: Params) -> DevResult<DevCodeTable> {
    let st = TwinStream::compute()?;
    let mut t = DevCodeTable::alloc(p)?;
    t.build(st)?;
    t.check(st)?;
    Ok(t)
}

/// The device code table of `p`, or `None` (flag off or a device error).
pub fn hook_code_table(p: Params) -> Option<DevCodeTable> {
    if !on() {
        return None;
    }
    let mut pr = TwinProbe::new("sub.s2.a1.code_table");
    crate::profile::timed("sub.s2.a1.code_table", || pr.try_dev(|| table_dev(p)))
}

fn witness_dev(ws: &mut DevWitness, t: &DevCodeTable, w: &[u64]) -> DevResult<Result<HostWitness, u32>> {
    let st = TwinStream::compute()?;
    ws.begin_batch(st)?;
    ws.load(w, st)?;
    ws.build(t, st)?;
    let e = ws.err_word(st)?;
    if e != 0 {
        return Ok(Err(e));
    }
    Ok(Ok(ws.download(st)?))
}

/// The witness columns of `w` in the setup workspace `ws`, on the device.
/// `None`: flag off or a device error (the caller runs the host builder).
/// `Some(Err(bits))`: the device refused the input (non-canonical or
/// outside every fiber). The batch is this one call, so the error word is
/// read once, next to the download.
pub fn hook_witness(ws: &mut DevWitness, t: &DevCodeTable, w: &[u64]) -> Option<Result<HostWitness, u32>> {
    if !on() {
        return None;
    }
    let mut pr = TwinProbe::new("sub.s2.a1.witness");
    crate::profile::timed("sub.s2.a1.witness", || pr.try_dev(|| witness_dev(ws, t, w)))
}

/// The host reference table of `p` (the fallback of R-9).
pub fn host_table(p: Params) -> Option<Box<dyn zkml_reduction::cast_exact_ref::CodeTable>> {
    use zkml_reduction::cast_exact_ref::{CastSpec, FracTable, bf16::Bf16Table};
    let spec = match p.grid {
        Grid::Pierre => CastSpec::PIERRE,
        Grid::Ocp448 => CastSpec::OCP448,
    };
    match p.ty {
        CastType::Fp8 => FracTable::build(spec, p.f, p.saturable)
            .ok()
            .map(|t| Box::new(t) as Box<dyn zkml_reduction::cast_exact_ref::CodeTable>),
        CastType::Bf16 => Bf16Table::build(p.f, p.saturable)
            .ok()
            .map(|t| Box::new(t) as Box<dyn zkml_reduction::cast_exact_ref::CodeTable>),
    }
}

fn table_dev_with<T>(p: Params, get: impl FnOnce(&DevCodeTable, TwinStream) -> DevResult<T>) -> Option<T> {
    if !on() {
        return None;
    }
    let mut pr = TwinProbe::new("sub.s2.a1.code_table");
    crate::profile::timed("sub.s2.a1.code_table", || {
        pr.try_dev(|| {
            let t = table_dev(p)?;
            get(&t, TwinStream::compute()?)
        })
    })
}

/// The 9.3 bytes of `p`: the device when the flag is on, else the host.
pub fn table_bytes(p: Params) -> Option<Vec<u8>> {
    crate::profile::timed("cast.exact", || {
        table_dev_with(p, |t, st| t.canonical_bytes(st)).or_else(|| host_table(p).map(|t| t.canonical_bytes()))
    })
}

/// `CT_DIGEST` of `p`: the device when the flag is on, else the host.
pub fn table_digest(p: Params) -> Option<[u8; 32]> {
    use zkml_reduction::cast_exact_ref::fs::code_table_digest;
    crate::profile::timed("cast.exact", || {
        table_dev_with(p, |t, st| t.digest(st)).or_else(|| host_table(p).map(|t| code_table_digest(t.as_ref())))
    })
}

// ---------------------------------------------------------------------------
// Graph capture of the twin entries (R-11, tests only).
// ---------------------------------------------------------------------------

#[cfg(test)]
pub(crate) mod capture {
    use super::{DevCodeTable, DevWitness, TwinStream, ffi, memset_on as fill, rc_ok};
    use crate::gpu1to1::core::{DevElem, DevResult};
    use crate::gpu1to1::k2::{DevBuf, Stream};
    use std::ffi::c_void;

    /// A non-blocking stream of the test's own, so a voided capture cannot
    /// leave the shared compute stream in capture mode.
    pub(crate) struct OwnStream(TwinStream);

    impl OwnStream {
        pub(crate) fn new() -> DevResult<OwnStream> {
            let mut s: *mut c_void = std::ptr::null_mut();
            // SAFETY: `s` is a valid out pointer.
            rc_ok(unsafe { ffi::zkml_1to1_s2a1_stream_create(&mut s) }, "s2a1::capture::OwnStream")?;
            Ok(OwnStream(TwinStream(Stream::from_raw_usize(s as usize))))
        }

        pub(crate) fn st(&self) -> TwinStream {
            self.0
        }
    }

    impl Drop for OwnStream {
        fn drop(&mut self) {
            let _ = self.0.sync();
            // SAFETY: a stream from `new`, used by nothing after this.
            let _ = unsafe { ffi::zkml_1to1_s2a1_stream_destroy(self.0.raw()) };
            let _ = ffi::clear_error();
        }
    }

    /// An instantiated graph of one capture.
    pub(crate) struct Graph {
        exec: usize,
        pub(crate) nodes: usize,
    }

    impl Graph {
        /// Enqueues one replay on `st`; no host sync.
        pub(crate) fn launch(&self, st: TwinStream) -> DevResult<()> {
            // SAFETY: `exec` is a live graph from `end`.
            rc_ok(unsafe { ffi::zkml_1to1_s2a1_graph_launch(self.exec as *mut c_void, st.raw()) }, "s2a1::Graph::launch")
        }
    }

    impl Drop for Graph {
        fn drop(&mut self) {
            // SAFETY: `exec` is a live graph from `end`; its replays are done
            // or still queued, which the driver allows.
            let _ = unsafe { ffi::zkml_1to1_s2a1_graph_destroy(self.exec as *mut c_void) };
        }
    }

    pub(crate) fn begin(st: TwinStream) -> DevResult<()> {
        // SAFETY: a stream from `OwnStream` or `TwinStream::compute`.
        rc_ok(unsafe { ffi::zkml_1to1_s2a1_capture_begin(st.raw()) }, "s2a1::capture::begin")
    }

    /// 1 capturing, 0 not, -1 voided.
    pub(crate) fn status(st: TwinStream) -> DevResult<i32> {
        let mut a = 0i32;
        // SAFETY: `a` is a valid out pointer.
        rc_ok(unsafe { ffi::zkml_1to1_s2a1_capture_status(st.raw(), &mut a) }, "s2a1::capture::status")?;
        Ok(a)
    }

    pub(crate) fn end(st: TwinStream) -> DevResult<Graph> {
        let mut x: *mut c_void = std::ptr::null_mut();
        let mut nodes = 0usize;
        // SAFETY: valid out pointers.
        rc_ok(unsafe { ffi::zkml_1to1_s2a1_capture_end(st.raw(), &mut x, &mut nodes) }, "s2a1::capture::end")?;
        Ok(Graph { exec: x as usize, nodes })
    }

    /// The input buffer of a workspace (device copies of a second input).
    pub(crate) fn input_mut(w: &mut DevWitness) -> &mut DevBuf<u64> {
        &mut w.w
    }

    /// Device copy of `src` into `dst` on `st` (same length).
    pub(crate) fn copy<T: DevElem>(dst: &mut DevBuf<T>, src: &DevBuf<T>, st: TwinStream) -> DevResult<()> {
        if dst.len() != src.len() {
            return Err(crate::gpu1to1::core::DevErr::Shape("s2a1::copy: length differs"));
        }
        let n = src.len() * T::BYTES;
        // SAFETY: both buffers hold `n` bytes.
        let rc = unsafe {
            ffi::zkml_1to1_s2a1_copy(dst.ptr_mut() as *mut c_void, src.ptr() as *const c_void, n, st.raw())
        };
        rc_ok(rc, "s2a1::copy")
    }

    /// Overwrites every output of the table with `byte`.
    pub(crate) fn poison_table(t: &mut DevCodeTable, byte: u8, st: TwinStream) -> DevResult<()> {
        fill(&mut t.val, byte, st)?;
        fill(&mut t.lo, byte, st)?;
        fill(&mut t.hi, byte, st)?;
        fill(&mut t.sp, byte, st)?;
        fill(&mut t.sn, byte, st)?;
        fill(&mut t.keys, byte, st)?;
        fill(&mut t.bytes, byte, st)?;
        fill(&mut t.digest, byte, st)?;
        fill(&mut t.err, byte, st)
    }

    /// Overwrites every output of the witness with `byte` (not the input).
    pub(crate) fn poison_witness(w: &mut DevWitness, byte: u8, st: TwinStream) -> DevResult<()> {
        fill(&mut w.codes, byte, st)?;
        fill(&mut w.ls, byte, st)?;
        fill(&mut w.legs, byte, st)?;
        fill(&mut w.limbs, byte, st)?;
        fill(&mut w.mult, byte, st)?;
        fill(&mut w.err, byte, st)
    }
}
