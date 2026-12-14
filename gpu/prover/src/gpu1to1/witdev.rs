//! Cast witness {w, code} of a site on the device (lane WITDEV, flag
//! `ZKML_WITDEV`). `w = x 2^wide_frac` and the exact cast code at frac `f`,
//! made once on the device; the host form (`v4sites::site_witness`,
//! `skel::site_codes`) is the reference and the fallback. The buffers are
//! Secret class engine buffers, scrubbed at drop (R-SC3).

use crate::gpu1to1::ak3::{Class, DevBuf, DevErr, Eng, ScrubBuf};
use crate::gpu1to1::core::B;
use crate::gpu1to1::mirror::DevView;
use std::ffi::c_void;
use zkml_reduction::wipe::SecretVec;
use zkml_verifier::profile::Profile;

thread_local! {
    static HOST_COPIES: std::cell::RefCell<Vec<(&'static str, u64)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Counts one host copy of secret-class data at `site` (R-284) on this thread: D2H of w or codes,
/// the port pack, the mlp.h download. A held path adds none.
pub fn secret_host_copy(site: &'static str) {
    HOST_COPIES.with(|g| {
        let mut g = g.borrow_mut();
        match g.iter_mut().find(|(s, _)| *s == site) {
            Some(e) => e.1 += 1,
            None => g.push((site, 1)),
        }
    });
}

/// Host copies counted at `site` so far.
pub fn secret_host_copies(site: &str) -> u64 {
    HOST_COPIES.with(|g| g.borrow().iter().find(|(s, _)| *s == site).map_or(0, |e| e.1))
}

/// The entries run under the open profile only; a private profile is refused by name.
const REFUSED: &str = "ZKML_WITDEV refused: the device cast witness runs only under the open privacy profile";

/// `site_held` under a private profile without the LIFTED rows of both flags (one text for every profile).
pub const REFUSED_HELD: &str = "ZKML_WITDEV refused: a private profile runs the device cast witness only held on the device, with ZKML_WITDEV and ZKML_WITDEV_HOLD lifted";

/// The held entry point at profile `p`: the open profile runs; a private profile needs a LIFTED row
/// for ZKML_WITDEV and one for ZKML_WITDEV_HOLD in `table` (the form of A1's `tsc1_gate_at`).
pub(crate) fn site_gate_at(p: Profile, table: &[(&str, &str, &str)]) -> Result<(), String> {
    for n in ["ZKML_WITDEV", "ZKML_WITDEV_HOLD"] {
        crate::v4_route::private_lift_ok_at(n, p, table).map_err(|why| format!("{n} refused: {why}"))?;
    }
    Ok(())
}

pub const TY_FP8: i32 = 1;
pub const TY_BF16: i32 = 2;

const E_NONCANON: u32 = 1;
const E_RANGE: u32 = 2;
const E_NONSAT: u32 = 4;
const E_FIBER: u32 = 8;

unsafe extern "C" {
    fn zkml_1to1_s2witdev_site(
        ty: i32,
        x: *const u64,
        n: u64,
        scale: u64,
        f: u32,
        nonsat: i32,
        tmax: u64,
        port: *const u16,
        w: *mut u64,
        code: *mut u32,
        err: *mut u32,
        st: *mut c_void,
    ) -> i32;
}

unsafe extern "C" {
    fn zkml_1to1_s2witdev_b1_operand(
        cells: *const u64,
        fb: *const u32,
        ncl: u32,
        n: u64,
        f_lo: u32,
        hop: *const u64,
        inv_f: u64,
        count: *mut u32,
        st: *mut c_void,
    ) -> i32;
    fn zkml_1to1_s2witdev_cells(x: *const u64, n: u64, scale: u64, out: *mut u64, err: *mut u32, st: *mut c_void) -> i32;
}

#[derive(Debug)]
pub enum WitErr {
    /// `|w| > 448 2^f` at a non-saturable kind (11.3 (b)).
    NonSat,
    /// A word not canonical, `|w| >= 2^62`, or `w` outside the fiber of its code.
    Fiber(u32),
    /// The port's output differs from the device codes at this many cells.
    Port(u32),
    Shape(&'static str),
    Dev(DevErr),
    /// The B1 operand check found this many cells whose VAL 2^-F differs from the port's h_op.
    Operand(u32),
    /// A refusal of the AK3B1 scan, by its name.
    B1(crate::gpu1to1::ak3_b1::B1Err),
}

impl From<DevErr> for WitErr {
    fn from(e: DevErr) -> WitErr {
        WitErr::Dev(e)
    }
}

/// The route of each site of a private build, counted on this thread: the source of x (T6) and the sites
/// that keep the host form under a private profile. Public data only: counts of sites.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Census {
    /// x is the tensor's own device view.
    Resident,
    /// x has no device view; its host mirror is uploaded as a Secret block (H2D only).
    HostMirror,
    /// The site keeps the host form (not held).
    HostForm,
}

thread_local! {
    static CENSUS: std::cell::Cell<(u64, u64, u64)> = const { std::cell::Cell::new((0, 0, 0)) };
}

pub fn census_note(c: Census) {
    CENSUS.with(|g| {
        let (a, b, h) = g.get();
        g.set(match c {
            Census::Resident => (a + 1, b, h),
            Census::HostMirror => (a, b + 1, h),
            Census::HostForm => (a, b, h + 1),
        });
    });
}

/// (resident, host mirror, host form) counted since the last call; resets.
pub fn census_take() -> (u64, u64, u64) {
    CENSUS.with(|g| g.replace((0, 0, 0)))
}

/// The text of a refusal of the cast witness. Open: the texts of the host form (`bits`, the count and the
/// cast kind named). A private profile: 1 fixed text per class and profile, with no bit, no count, no
/// kind and no instance; the site name of the non-saturable refusal and `NAME_V_CAP` for a capped V site
/// are public (declared refusal outcomes).
pub fn refusal_text_at(p: Profile, e: &WitErr, site: Option<&str>, kind: u8, instance: u16, capped: bool) -> String {
    let open = p == Profile::Open;
    match e {
        WitErr::NonSat if capped => zkml_reduction::fasr_next::requant::NAME_V_CAP.to_string(),
        WitErr::NonSat => format!("cast value above the non-saturable bound at {}", site.unwrap_or("none")),
        WitErr::Fiber(b) if open => format!("cast value in no fiber at {kind:#x}/{instance} (bits {b:#x})"),
        WitErr::Port(c) if open => format!("skel full: D1 codes and the port's output disagree at {c} elements of {kind:#x}"),
        _ if open => format!("ZKML_WITDEV: {e:?}"),
        _ => format!("ZKML_WITDEV: the device cast witness is refused (profile `{}`)", p.name()),
    }
}

/// One site's witness columns on the device: `w` as `n` canonical words,
/// `code` as `n` u32 (2 per word).
pub struct DevCastWitness {
    pub n: usize,
    pub w: ScrubBuf,
    pub code: ScrubBuf,
}

impl DevCastWitness {
    /// The host form, for a consumer that has no device path yet.
    /// Secret-class data: every host buffer is a `SecretVec`, zeroed at drop, and each call counts.
    pub fn download_host(&self, eng: &Eng) -> Result<(SecretVec<u64>, SecretVec<u32>), DevErr> {
        // Open profile only: under a private profile the witness is never copied to the host here.
        if crate::v4_route::open_only().is_err() {
            return Err(DevErr::Shape("witdev: download_host runs under the open privacy profile only"));
        }
        secret_host_copy("download_host");
        let w = SecretVec::new(self.w.download_on(eng.stream())?);
        let c = SecretVec::new(self.code.download_on(eng.stream())?);
        Ok((SecretVec::new(w[..self.n].to_vec()), SecretVec::new(crate::gpu1to1::ak3_b1::u32s(&c, self.n))))
    }
}

/// Packs the port's output codes (fp8 in the low byte) 4 per word.
pub fn pack_port(codes: impl ExactSizeIterator<Item = u16>) -> Vec<u64> {
    let n = codes.len();
    let mut v = vec![0u64; n.div_ceil(4).max(1)];
    for (i, c) in codes.enumerate() {
        v[i / 4] |= (c as u64) << (16 * (i % 4));
    }
    v
}

/// The witness of one site from the wide field words `x` (canonical).
/// `nonsat`: the version-4 scan of the 5 non-saturable kinds, with its bound
/// `T` (`448 << f`, or `T_cap` of a capped V table). `port`: the
/// port's output packed by `pack_port`, compared on the device.
pub fn site(
    eng: &Eng,
    x: &DevView<B>,
    ty: i32,
    wide_frac: u32,
    f: u32,
    nonsat: Option<u64>,
    port: Option<&[u64]>,
) -> Result<DevCastWitness, WitErr> {
    if crate::v4_route::open_only().is_err() {
        return Err(WitErr::Shape(REFUSED));
    }
    site_body(eng, x, ty, wide_frac, f, nonsat, port)
}

/// [`site`] for the held path: the caller keeps the result on the device (`stash_cast`) and never
/// downloads it. Runs under the open profile, and under a private profile only with the LIFTED rows
/// of ZKML_WITDEV and ZKML_WITDEV_HOLD ([`site_gate_at`]).
pub fn site_held(
    eng: &Eng,
    x: &DevView<B>,
    ty: i32,
    wide_frac: u32,
    f: u32,
    nonsat: Option<u64>,
    port: Option<&[u64]>,
) -> Result<DevCastWitness, WitErr> {
    site_held_at(zkml_reduction::privacy_profile::active(), &crate::v4_route::LIFTED, eng, x, ty, wide_frac, f, nonsat, port)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn site_held_at(
    p: Profile,
    table: &[(&str, &str, &str)],
    eng: &Eng,
    x: &DevView<B>,
    ty: i32,
    wide_frac: u32,
    f: u32,
    nonsat: Option<u64>,
    port: Option<&[u64]>,
) -> Result<DevCastWitness, WitErr> {
    site_gate_at(p, table).map_err(|_| WitErr::Shape(REFUSED_HELD))?;
    site_body(eng, x, ty, wide_frac, f, nonsat, port)
}

pub fn check_err_word(ew: u64) -> Result<(), WitErr> {
    let e = [(ew & 0xFFFF_FFFF) as u32, (ew >> 32) as u32];
    if e[0] & E_NONSAT != 0 {
        return Err(WitErr::NonSat);
    }
    if e[0] & (E_NONCANON | E_RANGE | E_FIBER) != 0 {
        return Err(WitErr::Fiber(e[0]));
    }
    if e[1] != 0 {
        return Err(WitErr::Port(e[1]));
    }
    Ok(())
}

/// Async held launch into a caller-zeroed 2 x u32 `err_slot` (batched per layer).
#[allow(clippy::too_many_arguments)]
pub fn site_held_queued(
    eng: &Eng,
    x: &DevView<B>,
    ty: i32,
    wide_frac: u32,
    f: u32,
    nonsat: Option<u64>,
    port: Option<&[u64]>,
    err_slot: *mut u32,
) -> Result<DevCastWitness, WitErr> {
    site_gate_at(zkml_reduction::privacy_profile::active(), &crate::v4_route::LIFTED)
        .map_err(|_| WitErr::Shape(REFUSED_HELD))?;
    site_launch(eng, x, ty, wide_frac, f, nonsat, port, err_slot)
}

/// Async held launch with a pre-uploaded `port` buffer and optional `wait_main` (hoisted once per layer).
#[allow(clippy::too_many_arguments)]
pub fn site_held_queued_buf(
    eng: &Eng,
    x: &DevView<B>,
    ty: i32,
    wide_frac: u32,
    f: u32,
    nonsat: Option<u64>,
    port: Option<&ScrubBuf>,
    err_slot: *mut u32,
    wait_main: bool,
) -> Result<DevCastWitness, WitErr> {
    site_gate_at(zkml_reduction::privacy_profile::active(), &crate::v4_route::LIFTED)
        .map_err(|_| WitErr::Shape(REFUSED_HELD))?;
    let pp = port.map_or(std::ptr::null(), |b| b.ptr() as *const u16);
    site_launch_raw_ptr(eng, x, ty, wide_frac, f, nonsat, pp, err_slot, wait_main)
}

/// Async held launch with a caller-owned synced device `u16` port pointer (e.g. `Bf16DevCodes`).
///
/// # Safety
/// When non-null, `port_ptr` must point to `x.len()` synced `u16` codes valid until `eng.stream()` drains.
#[allow(clippy::too_many_arguments)]
pub unsafe fn site_held_queued_raw_port(
    eng: &Eng,
    x: &DevView<B>,
    ty: i32,
    wide_frac: u32,
    f: u32,
    nonsat: Option<u64>,
    port_ptr: *const u16,
    err_slot: *mut u32,
    wait_main: bool,
) -> Result<DevCastWitness, WitErr> {
    site_gate_at(zkml_reduction::privacy_profile::active(), &crate::v4_route::LIFTED)
        .map_err(|_| WitErr::Shape(REFUSED_HELD))?;
    site_launch_raw_ptr(eng, x, ty, wide_frac, f, nonsat, port_ptr, err_slot, wait_main)
}

#[allow(clippy::too_many_arguments)]
fn site_launch(
    eng: &Eng,
    x: &DevView<B>,
    ty: i32,
    wide_frac: u32,
    f: u32,
    nonsat: Option<u64>,
    port: Option<&[u64]>,
    ep: *mut u32,
) -> Result<DevCastWitness, WitErr> {
    let pb = match port {
        Some(p) => Some(eng.upload_staged(p)?),
        None => None,
    };
    let pp = pb.as_ref().map_or(std::ptr::null(), |b| b.ptr() as *const u16);
    site_launch_raw_ptr(eng, x, ty, wide_frac, f, nonsat, pp, ep, true)
}

#[allow(clippy::too_many_arguments)]
fn site_launch_raw_ptr(
    eng: &Eng,
    x: &DevView<B>,
    ty: i32,
    wide_frac: u32,
    f: u32,
    nonsat: Option<u64>,
    pp: *const u16,
    ep: *mut u32,
    wait_main: bool,
) -> Result<DevCastWitness, WitErr> {
    let n = x.len();
    if n == 0 || wide_frac >= 63 || !(10..=53).contains(&f) {
        return Err(WitErr::Shape("witdev: shape or frac"));
    }
    // B1 guard: `x` is a resident stream-0 tensor and `eng` runs on the non-blocking compute stream.
    // Device-side order only (event record + stream wait), no host sync.
    if wait_main {
        eng.stream().wait_main()?;
    }
    let st = eng.stream().raw();
    // k_site writes all n words of w and all n u32s of code (even n fills all n/2 words).
    let mut w = eng.uninit(n)?;
    let mut code = if n.is_multiple_of(2) { eng.uninit(n / 2)? } else { eng.zeroed(n.div_ceil(2))? };
    // SAFETY: w holds n words, code n u32, ep 2 u32 (caller-zeroed), port n u16 (packed).
    let rc = unsafe {
        zkml_1to1_s2witdev_site(
            ty,
            x.ptr(),
            n as u64,
            1u64 << wide_frac,
            f,
            nonsat.is_some() as i32,
            nonsat.unwrap_or(448u64 << f),
            pp,
            w.ptr_mut(),
            code.ptr_mut() as *mut u32,
            ep,
            st,
        )
    };
    if rc != 0 {
        return Err(WitErr::Dev(DevErr::Cuda { rc, at: "s2witdev::site" }));
    }
    Ok(DevCastWitness { n, w, code })
}

fn site_body(
    eng: &Eng,
    x: &DevView<B>,
    ty: i32,
    wide_frac: u32,
    f: u32,
    nonsat: Option<u64>,
    port: Option<&[u64]>,
) -> Result<DevCastWitness, WitErr> {
    // The refusal word (2 x u32 in 1 word): a Secret engine block, scrubbed at free (R-SC3).
    let mut err = eng.zeroed(1)?;
    let dw = site_launch(eng, x, ty, wide_frac, f, nonsat, port, err.ptr_mut() as *mut u32)?;
    // The refusal word is the 1 device-to-host copy of this site (R-SC1: it drives only an abort).
    let ew = err.download_on(eng.stream())?[0]; // D2H-SITE witdev_err
    check_err_word(ew)?;
    Ok(dw)
}

/// The B1 input: the signed cells of `w = x 2^wide_frac` (|w| < 2^62), then
/// the B1 witness columns made once by the AK3B1 scan (block fracs, OH,
/// block columns). The caller takes `idx`, the code and the legs from
/// `ak3_b1::cast_legs_ext` on `cells`: nothing is built twice.
pub struct DevB1 {
    pub cells: ScrubBuf,
    pub cols: crate::gpu1to1::ak3_b1::B1Cols,
    /// The build that made it (`next_epoch`): its layer state forgets exactly its own entry.
    pub epoch: u64,
}

pub fn b1_site(eng: &Eng, x: &DevView<B>, wide_frac: u32, n_c: u32, n_b: u32) -> Result<DevB1, WitErr> {
    if crate::v4_route::open_only().is_err() {
        return Err(WitErr::Shape(REFUSED));
    }
    let n = x.len();
    if n == 0 || wide_frac >= 63 || n != 1usize << (n_c + n_b) {
        return Err(WitErr::Shape("witdev: b1 shape"));
    }
    // B1 guard: `x` (mlp.h) is a resident stream-0 tensor; order the compute stream after it.
    eng.stream().wait_main()?;
    let mut cells = eng.zeroed(n)?;
    let mut err = DevBuf::<u32>::zeroed_on(1, Class::Work, eng.stream())?;
    // SAFETY: cells holds n words, err 1 u32.
    let rc = unsafe {
        zkml_1to1_s2witdev_cells(x.ptr(), n as u64, 1u64 << wide_frac, cells.ptr_mut(), err.ptr_mut() as *mut u32, eng.stream().raw())
    };
    if rc != 0 {
        return Err(WitErr::Dev(DevErr::Cuda { rc, at: "s2witdev::cells" }));
    }
    let e = err.download_on(eng.stream())?;
    if e[0] != 0 {
        return Err(WitErr::Fiber(e[0]));
    }
    let cols = crate::gpu1to1::ak3_b1::b1_witness(eng, &cells, n_c, n_b)
        .map_err(WitErr::B1)?;
    Ok(DevB1 { cells, cols, epoch: 0 })
}

/// Named check of the B1 witness against the port: every cell's cast value
/// at its block frac, times 2^-F, equals the port's `h_op` word. `hop` holds
/// canonical words; `inv_f` is 2^-F in the field. 1 word is read back.
pub fn b1_operand_check(eng: &Eng, d: &DevB1, hop: &DevView<B>, inv_f: u64) -> Result<(), WitErr> {
    if crate::v4_route::open_only().is_err() {
        return Err(WitErr::Shape(REFUSED));
    }
    let n = 1usize << (d.cols.n_c + d.cols.n_b);
    if hop.len() != n {
        return Err(WitErr::Shape("witdev: h_op shape"));
    }
    // B1 guard: `hop` (mlp.h_op) is a resident stream-0 tensor; order the compute stream after it.
    eng.stream().wait_main()?;
    let mut cnt = DevBuf::<u32>::zeroed_on(1, Class::Work, eng.stream())?;
    // SAFETY: cells hold n words, fb one u32 per block, hop n words, cnt 1 u32.
    let rc = unsafe {
        zkml_1to1_s2witdev_b1_operand(
            d.cells.ptr(),
            d.cols.fb.ptr() as *const u32,
            d.cols.n_c,
            n as u64,
            d.cols.f_lo,
            hop.ptr(),
            inv_f,
            cnt.ptr_mut() as *mut u32,
            eng.stream().raw(),
        )
    };
    if rc != 0 {
        return Err(WitErr::Dev(DevErr::Cuda { rc, at: "s2witdev::b1_operand" }));
    }
    let c = cnt.download_on(eng.stream())?;
    if c[0] != 0 {
        return Err(WitErr::Operand(c[0]));
    }
    Ok(())
}

/// The ledger checks of the B1 site (C1 block fracs, C2 F, F_lo and h_s), by the host build's own
/// refusal texts. `fr` are the port's block fracs; the rest are the device scan's and the port's scalars.
pub fn b1_ledger_check(fb: &[u32], fr: &[u32], f: u32, f_lo: u32, h_op_frac: u32, h_s: u32) -> Result<(), &'static str> {
    if fb != fr {
        return Err("skel full: B1 block fracs and the port's disagree");
    }
    if f != h_op_frac {
        return Err("skel full: B1 F and mlp.h_op disagree");
    }
    if f.wrapping_sub(f_lo).wrapping_add(9) != h_s {
        return Err("skel full: B1 F - F_lo + 9 and mlp.h_op_s disagree");
    }
    Ok(())
}

/// A B1 instance of a layer: (layer, cast kind, instance); the layer is `fi.layer` at the
/// build and `st.layer` at the readers. The key never
/// depends on a host buffer, so an empty host placeholder cannot collide.
pub type B1Id = (u16, u8, u16);

/// One layer's B1 columns kept for its `begin` and `cast_b1`; `seq` orders
/// entries so a stale one never wins over a newer one.
struct Held {
    id: B1Id,
    seq: u64,
    d: DevB1,
}

// SAFETY: device pointers released through the engine pool; the stash is used
// by the one prover thread of a layer (take and put back, never shared live).
unsafe impl Send for Held {}

static STASH: std::sync::Mutex<Vec<Held>> = std::sync::Mutex::new(Vec::new());
static GEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Keeps the device B1 columns for `begin` and `cast_b1` of the same layer.
/// An older entry with the same id is a stale one (a layer rebuilt): it is
/// dropped (scrubbed) here, never read.
pub fn stash_b1(id: B1Id, d: DevB1) {
    let seq = GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let mut g = STASH.lock().unwrap_or_else(|e| e.into_inner());
    let (stale, keep): (Vec<Held>, Vec<Held>) = g.drain(..).partition(|h| h.id == id);
    *g = keep;
    if !stale.is_empty() {
        eprintln!("[WITDEV] dropped {} stale B1 stash entr{} for {:?}", stale.len(), if stale.len() == 1 { "y" } else { "ies" }, id);
    }
    g.push(Held { id, seq, d });
    drop(g);
    drop(stale);
}

/// Takes the newest entry of the id (the caller puts back what a later reader needs).
pub fn take_b1(id: B1Id) -> Option<DevB1> {
    let mut g = STASH.lock().unwrap_or_else(|e| e.into_inner());
    let i = g.iter().enumerate().filter(|(_, h)| h.id == id).max_by_key(|(_, h)| h.seq).map(|(i, _)| i)?;
    Some(g.swap_remove(i).d)
}

/// Borrows the newest entry of `id` without taking it: a consumer copies what
/// it needs (device to device) and `cast_b1` still finds the entry.
pub fn with_b1<R>(id: B1Id, f: impl FnOnce(&DevB1) -> R) -> Option<R> {
    let g = STASH.lock().unwrap_or_else(|e| e.into_inner());
    let h = g.iter().filter(|h| h.id == id).max_by_key(|h| h.seq)?;
    Some(f(&h.d))
}

/// The layer's end: the entry of `id` goes now, also when no reader took it.
pub fn forget_b1(id: B1Id) {
    let gone: Vec<Held> = {
        let mut g = STASH.lock().unwrap_or_else(|e| e.into_inner());
        let (old, keep): (Vec<Held>, Vec<Held>) = g.drain(..).partition(|h| h.id == id);
        *g = keep;
        old
    };
    drop(gone);
}

static EPOCH: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A new witness build of a layer (P2 or a P4 rebuild): its own number.
pub fn next_epoch() -> u64 {
    EPOCH.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1
}

/// A layer state of build `epoch` is dropped: only the entry of that build goes (scrubbed), taken or
/// not. A newer build of the same layer keeps its entry, whatever the order of the drops.
pub fn forget_epoch(layer: u16, epoch: u64) {
    let gone: Vec<Held> = {
        let mut g = STASH.lock().unwrap_or_else(|e| e.into_inner());
        let (old, keep): (Vec<Held>, Vec<Held>) = g.drain(..).partition(|h| h.id.0 == layer && h.d.epoch == epoch);
        *g = keep;
        old
    };
    drop(gone);
    forget_cast_epoch(layer, epoch);
}

/// Entries held now: for tests and the proof-end check.
pub fn stash_len() -> usize {
    STASH.lock().unwrap_or_else(|e| e.into_inner()).len()
}

/// Drops every stashed layer (scrub at drop): proof end.
pub fn clear_b1() {
    let gone: Vec<Held> = std::mem::take(&mut *STASH.lock().unwrap_or_else(|e| e.into_inner()));
    drop(gone);
    let gone: Vec<HeldCast> = std::mem::take(&mut *CSTASH.lock().unwrap_or_else(|e| e.into_inner()));
    drop(gone);
}

/// A non-B1 cast witness `{w, code}` kept on the device for the P2GPU twin of its layer.
struct HeldCast {
    id: B1Id,
    seq: u64,
    epoch: u64,
    d: DevCastWitness,
}

// SAFETY: as `Held`: device buffers released through the engine pool, one prover thread per layer.
unsafe impl Send for HeldCast {}

static CSTASH: std::sync::Mutex<Vec<HeldCast>> = std::sync::Mutex::new(Vec::new());

/// Keeps the device witness of cast `id` (layer, kind, instance) of build `epoch` for the twin of
/// the same layer. An older entry of the id is a stale one: dropped (scrubbed), never read.
pub fn stash_cast(id: B1Id, epoch: u64, d: DevCastWitness) {
    let seq = GEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
    let stale: Vec<HeldCast> = {
        let mut g = CSTASH.lock().unwrap_or_else(|e| e.into_inner());
        let (stale, keep): (Vec<HeldCast>, Vec<HeldCast>) = g.drain(..).partition(|h| h.id == id);
        *g = keep;
        g.push(HeldCast { id, seq, epoch, d });
        stale
    };
    if !stale.is_empty() {
        eprintln!("[WITDEV] dropped {} stale cast stash entr{} for {:?}", stale.len(), if stale.len() == 1 { "y" } else { "ies" }, id);
    }
    drop(stale);
}

/// Takes the newest entry of the id: the consumer owns the buffers and frees them.
pub fn take_cast(id: B1Id) -> Option<DevCastWitness> {
    let mut g = CSTASH.lock().unwrap_or_else(|e| e.into_inner());
    let i = g.iter().enumerate().filter(|(_, h)| h.id == id).max_by_key(|(_, h)| h.seq).map(|(i, _)| i)?;
    Some(g.swap_remove(i).d)
}

/// A layer state of build `epoch` is dropped: only that build's unread cast entries go.
pub fn forget_cast_epoch(layer: u16, epoch: u64) {
    let gone: Vec<HeldCast> = {
        let mut g = CSTASH.lock().unwrap_or_else(|e| e.into_inner());
        let (old, keep): (Vec<HeldCast>, Vec<HeldCast>) = g.drain(..).partition(|h| h.id.0 == layer && h.epoch == epoch);
        *g = keep;
        old
    };
    drop(gone);
}

/// Cast entries held now: for tests and the proof-end check.
pub fn cast_stash_len() -> usize {
    CSTASH.lock().unwrap_or_else(|e| e.into_inner()).len()
}
