//! P2GPU: the limb and atom columns of a cast instance built on the device by
//! the exact-cast witness twin (`s2a1`, byte-equal to the host phase 1, test
//! `p2dev_twin_equals_phase1_columns`) and copied device to device into the
//! layer prover. Flag `ZKML_P2GPU`, off by default; a twin refusal falls back
//! to the host columns under the open profile only, a device error panics (fail closed).
//! Under any private profile a twin refusal aborts by name (R-SC1: the one host branch
//! on a refusal word): no host columns, no bit of the word in a text.

use crate::gpu1to1::ak3::{Eng, ScrubBuf};
use crate::gpu1to1::s2a1::{CastType, DevCodeTable, DevWitness, Params, TwinStream};
use std::cell::RefCell;
use std::collections::HashMap;
use zkml_reduction::fasr_next::cast_exact::CastInst;
use zkml_reduction::fasr_next::field::canon;
use zkml_reduction::fasr_next::harness::CastWitness;
use zkml_verifier::fasr_next::TYPE_FP8;
use zkml_verifier::profile::Profile;
use crate::gpu1to1::p2dev_test_hooks as hooks;

pub(crate) fn on() -> bool {
    crate::v4_route::flag_open_only("ZKML_P2GPU")
}

/// The text of a twin refusal that no profile but `open` may turn into host columns.
pub(crate) const P2_REFUSED: &str = "p2dev: the cast witness twin refused a witness, host fallback refused";

/// Fixed fail-closed text for a failed device scrub (zero witness bytes).
pub(crate) const P2_SCRUB_REFUSED: &str = "[P2GPU-SCRUB-REFUSED] p2dev: scrub of the device columns failed";

/// Classify a device scrub result: `Ok(())` on clean scrub, named error else.
pub(crate) fn finish_scrub_at<E: std::fmt::Debug>(p: Profile, res: Result<(), E>) -> Result<(), String> {
    match res {
        Ok(()) => Ok(()),
        Err(e) => {
            if p == Profile::Open {
                eprintln!("[P2GPU] scrub of the device columns failed: {e:?}");
                Err(format!("{P2_SCRUB_REFUSED} ({e:?})"))
            } else {
                Err(format!("{P2_SCRUB_REFUSED} (profile `{}`)", p.name()))
            }
        }
    }
}

/// Fail closed on a failed device scrub; preserves clean drop on `Ok(())`.
pub(crate) fn on_scrub_result<E: std::fmt::Debug>(p: Profile, res: Result<(), E>) {
    if finish_scrub_at(p, res).is_err() {
        if hooks::on(hooks::SILENT_SCRUB_FAIL) {
            return;
        }
        // Already unwinding: log fixed text without double-panic abort.
        if std::thread::panicking() {
            eprintln!("{P2_SCRUB_REFUSED}");
            return;
        }
        panic!("[P2GPU-SCRUB-REFUSED] p2dev: scrub of the device columns failed"); // 1TO1-PANIC-OK: fail-closed
    }
}

/// `Ok` only under `open`: the host builds the columns of a refused cast (the host form is the reference;
/// open data is public). Any other profile aborts by name. The text names the profile and never the word.
pub(crate) fn fallback_ok_at(p: Profile) -> Result<(), String> {
    if p == Profile::Open { Ok(()) } else { Err(format!("{P2_REFUSED} (profile `{}`)", p.name())) }
}

/// [`fallback_ok_at`] at the active profile.
fn fallback_gate() -> Result<(), String> {
    if hooks::on(hooks::PRIVATE_FALLBACK) {
        return Ok(());
    }
    fallback_ok_at(zkml_reduction::privacy_profile::active())
}

/// What the open profile logs for a twin that falls back (open data: the bits may show).
pub(crate) fn open_note(e: u32) -> String {
    format!("[P2GPU] twin refused the input (bits {e:#x}): host columns")
}

/// A twin refusal of a cast that has a host fallback: `Ok` under the open profile (the caller builds the
/// host columns), `Err` by name under every other profile.
pub(crate) fn on_refusal(e: u32) -> Result<(), String> {
    let r = fallback_gate();
    if r.is_ok() {
        eprintln!("{}", open_note(e));
    }
    r
}

/// The error of a twin that has no host fallback (the host witness was skipped): fail closed under every profile.
pub(crate) fn stashed_refusal_at(p: Profile, layer: u16, i: usize, e: u32) -> String {
    match fallback_ok_at(p) {
        Ok(()) => format!("p2dev: the twin refused the device witness of layer {layer} cast {i} (bits {e:#x})"),
        Err(t) => t,
    }
}

/// The table key of `inst`: its quantizer at `key_version(version)`, with the R2' cap of its table.
fn params_of(inst: &CastInst, ty: CastType, version: u8) -> Result<Params, crate::gpu1to1::s2a1::Refuse> {
    Params::at_version(ty, inst.p.q.f, inst.sat(), key_version(version))?.with_kcap(inst.table.kcap)
}

thread_local! {
    static TABLES: RefCell<HashMap<Params, DevCodeTable>> = RefCell::new(HashMap::new());
}

/// Device columns of one cast instance.
pub(crate) struct DevCast {
    /// `w, L, H` and, at a saturable site, `SP, SN`.
    pub atoms: Vec<ScrubBuf>,
    /// Per leg, per limb (the high limb last), as the host `limbs[leg][limb]`.
    pub limbs: Vec<Vec<ScrubBuf>>,
    /// The codes as u64 words (the `Y` pushforward input), when the holder kept them.
    pub codes: Option<ScrubBuf>,
}

/// The cast key knows versions 2 to 4 only: the DEV statement byte 0xF4 takes the version-4 key.
pub(crate) fn key_version(version: u8) -> u8 {
    zkml_verifier::fasr_next::base_version(version)
}

/// `None`: the twin cannot take this instance (the caller uses the host
/// columns); `Some(Err)`: a device error that must stop the proof.
pub(crate) fn build_cast(eng: &Eng, inst: &CastInst, wt: &CastWitness, version: u8) -> Option<Result<DevCast, String>> {
    // The table decides (A1's form): an empty row of ZKML_P2GPU keeps this entry open-profile only.
    if let Err(e) = crate::v4_route::private_lift_ok_at("ZKML_P2GPU", zkml_reduction::privacy_profile::active(), hooks::lift_table(&crate::v4_route::LIFTED)) {
        return Some(Err(format!("ZKML_P2GPU refused: {e}")));
    }
    let ty = if inst.p.q.ty == TYPE_FP8 { CastType::Fp8 } else { CastType::Bf16 };
    let p = params_of(inst, ty, version).ok()?;
    let n = 1usize << inst.n();
    // The option (c) `mlp.h` instance has its own per-block table (not the key's).
    if inst.mlph.is_some() || wt.leg_codes.is_some() || wt.w.len() != n {
        return None;
    }
    let r = (|| -> Result<Option<DevCast>, String> {
        let s = TwinStream::compute().map_err(|e| format!("p2dev stream {e:?}"))?;
        let have = TABLES.with(|t| t.borrow().contains_key(&p));
        if !have {
            let mut t = DevCodeTable::alloc(p).map_err(|e| format!("p2dev table alloc {e:?}"))?;
            t.build(s).map_err(|e| format!("p2dev table {e:?}"))?;
            t.check(s).map_err(|e| format!("p2dev table check {e:?}"))?;
            TABLES.with(|c| c.borrow_mut().insert(p, t));
        }
        let wf = zkml_reduction::wipe::SecretVec::new({
            use rayon::prelude::*;
            wt.w.par_iter().map(|&b| canon(b)).collect::<Vec<u64>>()
        });
        let mut dw = DevWitness::alloc(p, n).map_err(|e| format!("p2dev alloc {e:?}"))?;
        dw.begin_batch(s).map_err(|e| format!("p2dev begin {e:?}"))?;
        dw.load(&wf, s).map_err(|e| format!("p2dev load {e:?}"))?;
        TABLES.with(|c| dw.build(&c.borrow()[&p], s)).map_err(|e| format!("p2dev build {e:?}"))?;
        // The error word read syncs the twin stream: its writes are done.
        let e = dw.err_word(s).map_err(|e| format!("p2dev err {e:?}"))?;
        drop(wf);
        if e != 0 {
            on_refusal(e)?;
            return Ok(None);
        }
        let n_atoms = if inst.sat() { 5 } else { 3 };
        let mut atoms = Vec::with_capacity(n_atoms);
        atoms.push(eng.copy_dev(dw.w_ptr(), n).map_err(|e| format!("p2dev copy {e:?}"))?);
        for j in 0..n_atoms - 1 {
            atoms.push(eng.copy_dev(dw.ls_ptr(j), n).map_err(|e| format!("p2dev copy {e:?}"))?);
        }
        let mut limbs: Vec<Vec<ScrubBuf>> = Vec::new();
        for (t, ts) in p.trees().iter().enumerate() {
            let leg = ts.leg as usize - 1;
            if limbs.len() <= leg {
                limbs.resize_with(leg + 1, Vec::new);
            }
            if ts.limb as usize != limbs[leg].len() {
                return Err("p2dev: the twin's trees are not in limb order".to_string());
            }
            limbs[leg].push(eng.copy_dev(dw.tree_ptr(t), n).map_err(|e| format!("p2dev copy {e:?}"))?);
        }
        // The copies read `dw`: they finish before its Secret columns are zeroed at free.
        // SAFETY: the raw handle of the engine stream.
        let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(eng.stream().raw()) };
        if rc != 0 {
            return Err(format!("p2dev sync rc {rc}"));
        }
        Ok(Some(DevCast { atoms, limbs, codes: None }))
    })();
    match r {
        Ok(Some(d)) => Some(Ok(d)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

unsafe extern "C" {
    fn zkml_1to1_s2p2_mr_hist(col: *const u64, n: u64, b: u32, mr_base: *mut u64, sink: *mut u64, s: *mut std::ffi::c_void) -> i32;
    fn zkml_1to1_s2p2_widen_u32(src: *const u32, dst: *mut u64, n: u64, s: *mut std::ffi::c_void) -> i32;
}

/// One limb column on the device: `n` canonical words of width `b`.
pub(crate) struct MrCol {
    pub ptr: *const u64,
    pub n: usize,
    pub b: u32,
}

/// The `M_R` multiplicities (`2^(rt+1)` words) of device limb columns, counted
/// as the host `phase1_c` counts them: the table of width `b` starts at word 0
/// when `b == rt`, else at `2^rt` plus its region-1 block offset; a width with
/// no table counts nothing. The caller has synced the stream that wrote each
/// column before `add`. Integer atomics: the result does not depend on order.
enum MrTarget {
    Owned(ScrubBuf),
    /// Slice inside the caller's zeroed arena (`offset`, `len`, device pointer).
    Arena { ptr: *mut u64, off: usize, len: usize },
}

pub(crate) struct MrAcc<'e> {
    eng: &'e Eng,
    mr: MrTarget,
    /// 4096 blocks x 256 threads words: the private targets of the lanes that add nothing.
    sink: ScrubBuf,
    rt: u32,
    blocks: Vec<(u32, u64)>,
}

impl<'e> MrAcc<'e> {
    pub(crate) fn new(eng: &'e Eng, rt: u32, widths: &[u32]) -> Result<Self, String> {
        let blocks = zkml_reduction::fasr_next::range::region1_blocks(rt, widths);
        let mr = eng.zeroed(1usize << (rt + 1)).map_err(|e| format!("p2dev mr alloc {e:?}"))?;
        let sink = eng.zeroed(4096 * 256).map_err(|e| format!("p2dev mr sink {e:?}"))?;
        Ok(MrAcc { eng, mr: MrTarget::Owned(mr), sink, rt, blocks })
    }

    /// Accumulate directly into the zeroed `CommitId::Mr` slot inside `arena`.
    ///
    /// # Safety
    /// `arena_ptr.add(off)` must hold `1 << (rt + 1)` zeroed words in `arena` for the lifetime of `Self`,
    /// disjoint from every other slot written while `Self` is live.
    pub(crate) unsafe fn in_arena(
        eng: &'e Eng,
        arena_ptr: *mut u64,
        off: usize,
        rt: u32,
        widths: &[u32],
    ) -> Result<Self, String> {
        let blocks = zkml_reduction::fasr_next::range::region1_blocks(rt, widths);
        let len = 1usize << (rt + 1);
        let sink = eng.zeroed(4096 * 256).map_err(|e| format!("p2dev mr sink {e:?}"))?;
        // SAFETY: caller guarantees `off..off+len` lies inside `arena`.
        let ptr = unsafe { arena_ptr.add(off) };
        Ok(MrAcc { eng, mr: MrTarget::Arena { ptr, off, len }, sink, rt, blocks })
    }

    fn mr_ptr_mut(&mut self) -> *mut u64 {
        match &mut self.mr {
            MrTarget::Owned(b) => b.ptr_mut(),
            MrTarget::Arena { ptr, .. } => *ptr,
        }
    }

    pub(crate) fn add(&mut self, c: &MrCol) -> Result<(), String> {
        let (rt, len) = (self.rt, 1usize << (self.rt + 1));
        let base = if c.b > 63 {
            None
        } else if c.b == rt {
            Some(0usize)
        } else {
            self.blocks.iter().find(|&&(bb, _)| bb == c.b).map(|&(_, off)| (1usize << rt) + off as usize)
        };
        let Some(base) = base else { return Ok(()) };
        if base + (1usize << c.b) > len {
            return Err("p2dev mr: a table runs past M_R".to_string());
        }
        let mr_ptr = self.mr_ptr_mut();
        // SAFETY: `base + 2^b <= len` words of `mr`; `c.ptr` holds `c.n` words (caller).
        let rc = unsafe {
            zkml_1to1_s2p2_mr_hist(c.ptr, c.n as u64, c.b, mr_ptr.add(base), self.sink.ptr_mut(), self.eng.stream().raw())
        };
        if rc != 0 {
            return Err(format!("p2dev mr hist rc {rc}"));
        }
        Ok(())
    }

    /// The M_R counts to the host: 1 counted copy per layer of secret-derived words, in a `SecretVec` from the first word (the
    /// class the host form already holds: it builds the same M_R from its host columns). Variant (ii), M_R kept on the device,
    /// uses [`Self::finish_on_dev`] when every cast and requant head is on the device.
    pub(crate) fn finish(self) -> Result<zkml_reduction::wipe::SecretVec<u64>, String> {
        self.finish_download(None)
    }

    pub(crate) fn finish_download(self, arena: Option<&ScrubBuf>) -> Result<zkml_reduction::wipe::SecretVec<u64>, String> {
        crate::gpu1to1::witdev::secret_host_copy("mr_finish");
        match self.mr {
            MrTarget::Owned(b) => b
                .download_on(self.eng.stream())
                .map(zkml_reduction::wipe::SecretVec::new)
                .map_err(|e| format!("p2dev mr download {e:?}")),
            MrTarget::Arena { off, len, .. } => {
                let a = arena.ok_or_else(|| "p2dev mr download: missing arena".to_string())?;
                a.download_slice_on(off, len, self.eng.stream())
                    .map(zkml_reduction::wipe::SecretVec::new)
                    .map_err(|e| format!("p2dev mr download {e:?}"))
            }
        }
    }

    /// Variant (ii): keep the complete `M_R` in `arena[off..off+len]` with 0 D2H.
    pub(crate) fn finish_on_dev(self) -> Option<(usize, usize)> {
        match self.mr {
            MrTarget::Arena { off, len, .. } => Some((off, len)),
            MrTarget::Owned(_) => None,
        }
    }
}

pub(crate) fn mr_hist(eng: &Eng, cols: &[MrCol], rt: u32, widths: &[u32]) -> Result<Vec<u64>, String> {
    let mut acc = MrAcc::new(eng, rt, widths)?;
    for c in cols {
        acc.add(c)?;
    }
    acc.finish().map(|v| v.to_vec())
}

/// A value used on the thread that made it (device handles of one proof).
struct Local<T>(T);
// SAFETY: the holder is created, read and dropped on the proving thread; `Send` is
// required only because `Phase1` owns a `Box<dyn Phase1Cols>`.
unsafe impl<T> Send for Local<T> {}

/// The device holder of a version-4 layer's cast columns: the cells arena with
/// the committed cast and code columns written at their slots, the `M_R`
/// counts of those columns, and (P4 builds) the AK3-ready columns.
pub(crate) struct DevCasts {
    inner: Local<Inner>,
    /// Per cast instance: built on the device.
    pub held: Vec<bool>,
    /// `M_R` counts of the held limb columns (plus any folded device requant heads); empty when `mr_arena.is_some()`.
    pub mr_part: zkml_reduction::wipe::SecretVec<u64>,
    /// Requant heads whose `M_R` counts are already folded into `mr_part` (or device `M_R`).
    pub req_mr_heads: std::collections::HashSet<usize>,
    /// The stack ids whose columns are in the arena: the held casts' stacks, every code stack, and `Mr` when device-held.
    pub dev_ids: std::collections::HashSet<zkml_reduction::fasr_next::cast_exact::CommitId>,
    /// `(offset, len)` of the complete device-resident `M_R` inside `arena` (variant (ii)).
    mr_arena: Option<(usize, usize)>,
}

// Fields drop in order: the Secret buffers go before the engine that scrubs them.
struct Inner {
    arena: Option<ScrubBuf>,
    ak3: Vec<Option<DevCast>>,
    eng: Eng,
}

impl DevCasts {
    /// The cells arena (taken once, by the main commitment).
    pub(crate) fn take_arena(&mut self) -> Option<ScrubBuf> {
        self.inner.0.arena.take()
    }

    pub(crate) fn arena_ptr(&self) -> Option<*const u64> {
        self.inner.0.arena.as_ref().map(|a| a.ptr())
    }

    /// Device pointer and length of the complete `M_R` column in `arena`, when device-held.
    pub(crate) fn mr_ptr(&self) -> Option<(*const u64, usize)> {
        let (off, len) = self.mr_arena?;
        let base = self.arena_ptr()?;
        // SAFETY: `off + len <= arena.len()` was verified when `mr_arena` was set.
        Some((unsafe { base.add(off) }, len))
    }

    pub(crate) fn eng(&self) -> &Eng {
        &self.inner.0.eng
    }

    /// The values at `z` of the slot columns of stack `id` that live in the arena: one eq table, one
    /// dot per slot. `None`: the id is not device-held (or the arena was consumed).
    pub(crate) fn col_evals<C: zkml_reduction::fasr_next::field::ChallengeField>(
        &self,
        map: &zkml_reduction::skel::c2p_map::LayerMap,
        id: zkml_reduction::fasr_next::cast_exact::CommitId,
        slots: &[usize],
        z: &[C],
    ) -> Option<Result<Vec<C>, String>> {
        if !self.dev_ids.contains(&id) {
            return None;
        }
        let base = self.arena_ptr()?;
        Some((|| {
            let eng = self.eng();
            let e = eng.eq(&crate::gpu1to1::ak3_layer::e3s(z)).map_err(|e| format!("p2dev eq {e:?}"))?;
            let mut ptrs = Vec::with_capacity(slots.len());
            for &sl in slots {
                let off = map.main.find(id, sl).ok_or("p2dev: no arena slot for a value")?.offset as usize;
                // SAFETY: the slot lies inside the arena (the map packs 2^log_size cells per slot).
                ptrs.push(unsafe { base.add(off) } as *const u64);
            }
            let vals = eng.dot_batch(&e, &ptrs, 1).map_err(|e| format!("p2dev dot {e:?}"))?;
            vals.into_iter().map(crate::gpu1to1::ak3_layer::to_c::<C>).collect()
        })())
    }

    /// The AK3-ready columns of cast `i` (taken once, by AK3 begin).
    pub(crate) fn take_ak3(&mut self, i: usize) -> Option<DevCast> {
        self.inner.0.ak3.get_mut(i).and_then(Option::take)
    }
}

impl zkml_reduction::fasr_next::harness::Phase1Cols for DevCasts {
    fn limbs(&self) -> Vec<Vec<Vec<Vec<zkml_reduction::fasr_next::field::B>>>> {
        Vec::new()
    }
    fn range_limbs(&self) -> Vec<Vec<Vec<Vec<zkml_reduction::fasr_next::field::B>>>> {
        Vec::new()
    }
    fn atoms(&self) -> Vec<[Vec<zkml_reduction::fasr_next::field::B>; 5]> {
        Vec::new()
    }
    fn req_legs(&self) -> Vec<[Vec<zkml_reduction::fasr_next::field::B>; zkml_reduction::fasr_next::requant::N_LEGS]> {
        Vec::new()
    }
    fn scrub(&mut self) {
        // The Secret buffers are zeroed at free; a failed scrub fails closed.
        let i = &mut self.inner.0;
        i.arena = None;
        i.ak3.clear();
        on_scrub_result(zkml_reduction::privacy_profile::active(), i.eng.check_scrubs());
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
    fn mr_on_dev(&self) -> bool {
        self.mr_arena.is_some()
    }
}

fn d2d(eng: &Eng, dst: *mut u64, src: *const u64, n: usize) -> Result<(), String> {
    // SAFETY: the caller sized `dst` and `src` for `n` words.
    let rc = unsafe { crate::gpu1to1::a1b_ffi::zkml_1to1_a1b_d2d(dst, src, n, eng.stream().raw()) };
    if rc != 0 { Err(format!("p2dev d2d rc {rc}")) } else { Ok(()) }
}

/// The twin's witness of one cast instance, synced: `None` when the twin cannot take it.
fn twin(inst: &CastInst, wt: &CastWitness, version: u8) -> Option<Result<(DevWitness, Params), String>> {
    let ty = if inst.p.q.ty == TYPE_FP8 { CastType::Fp8 } else { CastType::Bf16 };
    let p = params_of(inst, ty, version).ok()?;
    let n = 1usize << inst.n();
    if inst.b1.is_some() || inst.mlph.is_some() || wt.leg_codes.is_some() || wt.w.len() != n {
        return None;
    }
    let r = (|| -> Result<Option<(DevWitness, Params)>, String> {
        let s = TwinStream::compute().map_err(|e| format!("p2dev stream {e:?}"))?;
        if !TABLES.with(|t| t.borrow().contains_key(&p)) {
            let mut t = DevCodeTable::alloc(p).map_err(|e| format!("p2dev table alloc {e:?}"))?;
            t.build(s).map_err(|e| format!("p2dev table {e:?}"))?;
            t.check(s).map_err(|e| format!("p2dev table check {e:?}"))?;
            TABLES.with(|c| c.borrow_mut().insert(p, t));
        }
        let wf = zkml_reduction::wipe::SecretVec::new({
            use rayon::prelude::*;
            wt.w.par_iter().map(|&b| canon(b)).collect::<Vec<u64>>()
        });
        let mut dw = DevWitness::alloc(p, n).map_err(|e| format!("p2dev alloc {e:?}"))?;
        dw.begin_batch(s).map_err(|e| format!("p2dev begin {e:?}"))?;
        dw.load(&wf, s).map_err(|e| format!("p2dev load {e:?}"))?;
        TABLES.with(|c| dw.build(&c.borrow()[&p], s)).map_err(|e| format!("p2dev build {e:?}"))?;
        let e = dw.err_word(s).map_err(|e| format!("p2dev err {e:?}"))?;
        drop(wf);
        if e != 0 {
            on_refusal(e)?;
            return Ok(None);
        }
        Ok(Some((dw, p)))
    })();
    match r {
        Ok(Some(x)) => Some(Ok(x)),
        Ok(None) => None,
        Err(e) => Some(Err(e)),
    }
}

/// The twin can take a device-made witness of `inst` (the static part of `twin`'s refusals): the
/// witness stage decides on it, so its skip and this consume cannot disagree.
pub(crate) fn can_hold(inst: &CastInst, version: u8) -> bool {
    let ty = if inst.p.q.ty == TYPE_FP8 { CastType::Fp8 } else { CastType::Bf16 };
    !(inst.b1.is_some() || inst.mlph.is_some()) && params_of(inst, ty, version).is_ok()
}

/// The twin's witness of a cast whose host witness was skipped: the stashed device `w` is copied
/// device to device. Fail closed: a missing entry or a refusal is an `Err` by name, never a host build.
/// Reuses `cached` when `(p, n)` matches to avoid per-cast malloc/scrub churn.
fn twin_stashed_async<'a>(
    eng: &Eng,
    eng_twin: TwinStream,
    inst: &CastInst,
    layer: u16,
    i: usize,
    version: u8,
    cached: &'a mut Option<(Params, usize, DevWitness)>,
    stashed_hold: &mut Vec<crate::gpu1to1::witdev::DevCastWitness>,
    err_slot_ptr: *mut u64,
) -> Result<(&'a DevWitness, Params), String> {
    let ty = if inst.p.q.ty == TYPE_FP8 { CastType::Fp8 } else { CastType::Bf16 };
    let p = params_of(inst, ty, version).map_err(|e| format!("p2dev: cast {i} has no twin params {e:?}"))?;
    if !can_hold(inst, version) {
        return Err(format!("p2dev: cast {i} cannot be held but its host witness is empty"));
    }
    let n = 1usize << inst.n();
    let key = (layer, inst.p.kind, inst.p.instance);
    let d = crate::gpu1to1::witdev::take_cast(key)
        .ok_or_else(|| format!("p2dev: no stashed cast witness for layer {layer} cast {i} (kind {:#x})", inst.p.kind))?;
    if d.n != n {
        return Err(format!("p2dev: the stashed cast witness of layer {layer} cast {i} has {} cells, the statement {n}", d.n));
    }
    if !TABLES.with(|t| t.borrow().contains_key(&p)) {
        let mut t = DevCodeTable::alloc(p).map_err(|e| format!("p2dev table alloc {e:?}"))?;
        t.build(eng_twin).map_err(|e| format!("p2dev table {e:?}"))?;
        t.check(eng_twin).map_err(|e| format!("p2dev table check {e:?}"))?;
        TABLES.with(|c| c.borrow_mut().insert(p, t));
    }
    if cached.as_ref().is_none_or(|(cp, cn, _)| *cp != p || *cn != n) {
        if cached.is_some() || !stashed_hold.is_empty() {
            engine_sync(eng)?;
            stashed_hold.clear();
        }
        *cached = None;
        let dw = DevWitness::alloc(p, n).map_err(|e| format!("p2dev alloc {e:?}"))?;
        *cached = Some((p, n, dw));
    }
    let Some((_, _, dw)) = cached.as_mut() else { return Err("p2dev: cached cast witness missing".to_string()) };
    dw.begin_batch(eng_twin).map_err(|e| format!("p2dev begin {e:?}"))?;
    dw.load_device(d.w.ptr(), eng_twin).map_err(|e| format!("p2dev load {e:?}"))?;
    TABLES.with(|c| dw.build(&c.borrow()[&p], eng_twin)).map_err(|e| format!("p2dev build {e:?}"))?;
    // Record the 1-word error bitmask on the same stream for end-of-loop batch check.
    // SAFETY: `dw.err_ptr()` holds 1 u32; `err_slot_ptr` points to slot `i` of `err_slots`.
    let rc = unsafe { zkml_1to1_s2p2_widen_u32(dw.err_ptr(), err_slot_ptr, 1, eng.stream().raw()) };
    if rc != 0 {
        return Err(format!("p2dev err copy rc {rc}"));
    }
    // Keep `d` alive until `eng.stream()` syncs before its own stream scrubs/frees it.
    stashed_hold.push(d);
    Ok((dw, p))
}

fn engine_sync(eng: &Eng) -> Result<(), String> {
    // SAFETY: the raw handle of the engine stream.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(eng.stream().raw()) };
    if rc != 0 { Err(format!("p2dev sync rc {rc}")) } else { Ok(()) }
}

/// The form B1 instance of a layer whose host witness was skipped (an empty placeholder): its arena
/// slots, its `M_R` counts and its AK3 columns from the device columns the witness stage stashed
/// (`witdev::with_b1`). Fail closed: any failure is an `Err`, never a host fallback.
fn consume_b1(
    eng: &Eng,
    arena: &mut ScrubBuf,
    slot: &dyn Fn(zkml_reduction::fasr_next::cast_exact::CommitId, usize) -> Result<u64, String>,
    acc: &mut MrAcc,
    st: &zkml_reduction::fasr_next::cast_exact::LayerStmt,
    i: usize,
    want_ak3: bool,
) -> Result<Option<DevCast>, String> {
    use zkml_reduction::fasr_next::cast_exact::CommitId;
    if zkml_reduction::runtime::flag("ZKML_P2GPU_REFUSE_B1") {
        return Err("p2dev: B1 consume refused (test hook)".to_string());
    }
    let inst = &st.casts[i];
    let rt = st.rt;
    let bf = inst.b1.ok_or("p2dev: B1 consume of a non-B1 instance")?;
    if inst.committed_w() {
        return Err("p2dev: B1 consume needs a virtual w".to_string());
    }
    let n = 1usize << inst.n();
    let n_b = inst.n_b().ok_or("p2dev: B1 block variables")?;
    let nb = 1usize << n_b;
    let key = (st.layer, inst.p.kind, inst.p.instance);
    let legs = inst.legs(rt);
    let r = crate::gpu1to1::witdev::with_b1(key, |d| -> Result<Option<DevCast>, String> {
        if (d.cols.f, d.cols.f_lo) != (bf.f, bf.f_lo) || d.cols.n_h() as usize != inst.n() || d.cols.n_b as usize != n_b {
            return Err("p2dev: the stashed B1 columns differ from the statement (F, F_lo, shape)".to_string());
        }
        // Every copy below reads `n` or `nb` words: refuse a shorter stashed buffer by name.
        let short = [("sig", &d.cols.sig), ("v", &d.cols.v), ("t", &d.cols.t), ("phi", &d.cols.phi), ("plo", &d.cols.plo), ("l0", &d.cols.l0), ("l1", &d.cols.l1), ("l2", &d.cols.l2)]
            .into_iter()
            .find(|(_, c)| c.len() < nb)
            .map(|(name, _)| name)
            .or((d.cols.oh.len() < n).then_some("oh"))
            .or((d.cells.len() < n).then_some("cells"));
        if let Some(name) = short {
            return Err(format!("p2dev: the stashed B1 column {name} is shorter than the statement needs (n {n}, nb {nb})"));
        }
        let k = (d.cols.f as usize + 6).div_ceil(24);
        if legs.len() != 2 || legs.iter().any(|l| l.len() != k) {
            return Err(format!("p2dev: B1 cast {i}: {k} limbs per leg expected"));
        }
        let cl = crate::gpu1to1::ak3_b1::cast_legs(eng, &d.cells, &d.cols).map_err(|e| format!("p2dev: B1 cast legs {e:?}"))?;
        let put = |arena: &mut ScrubBuf, id: CommitId, j: usize, src: *const u64, len: usize| -> Result<(), String> {
            let off = slot(id, j)? as usize;
            // SAFETY: the slot lies inside the arena; `src` holds `len` words.
            d2d(eng, unsafe { arena.ptr_mut().add(off) }, src, len)
        };
        // CastStack(i): the committed cast limbs of both legs, then OH.
        let mut s = 0usize;
        for leg in 0..2 {
            for lm in 0..k - 1 {
                put(arena, CommitId::CastStack(i), s, cl.ell_col(leg * k + lm, n), n)?;
                s += 1;
            }
        }
        put(arena, CommitId::CastStack(i), s, d.cols.oh.ptr(), n)?;
        s += 1;
        if s != inst.stack_slots(rt) {
            return Err(format!("p2dev: B1 cast {i} stack has {s} slots, the statement {}", inst.stack_slots(rt)));
        }
        for (j, c) in [&d.cols.sig, &d.cols.v, &d.cols.t, &d.cols.phi, &d.cols.plo].into_iter().enumerate() {
            put(arena, CommitId::B1Blk(i), j, c.ptr(), nb)?;
        }
        for (j, c) in [&d.cols.l0, &d.cols.l1, &d.cols.l2].into_iter().enumerate() {
            put(arena, CommitId::B1Lmb(i), j, c.ptr(), nb)?;
        }
        // The table index is the host witness's `codes`: its slot of C_n.
        let dd = inst.n();
        let jc = st.code_stack(dd).iter().position(|&x| x == i).ok_or("p2dev: B1 cast not in its code stack")?;
        let off = slot(CommitId::Code(dd), jc)? as usize;
        // SAFETY: the slot lies inside the arena; `idx` holds `n` u32 words.
        let rc = unsafe { zkml_1to1_s2p2_widen_u32(cl.idx.ptr() as *const u32, arena.ptr_mut().add(off), n as u64, eng.stream().raw()) };
        if rc != 0 {
            return Err(format!("p2dev widen rc {rc}"));
        }
        // M_R: every cast limb at its leg width, and the three block limbs.
        for (leg, ws) in legs.iter().enumerate() {
            for (lm, &b) in ws.iter().enumerate() {
                acc.add(&MrCol { ptr: cl.ell_col(leg * k + lm, n), n, b })?;
            }
        }
        for (c, &b) in [&d.cols.l0, &d.cols.l1, &d.cols.l2].into_iter().zip(zkml_reduction::fasr_next::b1::LIMB_W.iter()) {
            acc.add(&MrCol { ptr: c.ptr(), n: nb, b })?;
        }
        let out = if want_ak3 {
            let atoms = vec![
                eng.copy_dev(cl.wf.ptr(), n).map_err(|e| format!("p2dev copy {e:?}"))?,
                eng.copy_dev(cl.lf.ptr(), n).map_err(|e| format!("p2dev copy {e:?}"))?,
                eng.copy_dev(cl.hf.ptr(), n).map_err(|e| format!("p2dev copy {e:?}"))?,
            ];
            let mut limbs: Vec<Vec<ScrubBuf>> = Vec::with_capacity(2);
            for leg in 0..2 {
                let mut v = Vec::with_capacity(k);
                for lm in 0..k {
                    v.push(eng.copy_dev(cl.ell_col(leg * k + lm, n), n).map_err(|e| format!("p2dev copy {e:?}"))?);
                }
                limbs.push(v);
            }
            let mut codes = eng.uninit(n).map_err(|e| format!("p2dev codes alloc {e:?}"))?;
            // SAFETY: `codes` holds `n` words, all written by the grid-stride widen below; `idx` holds `n` u32 words.
            let rc = unsafe { zkml_1to1_s2p2_widen_u32(cl.idx.ptr() as *const u32, codes.ptr_mut(), n as u64, eng.stream().raw()) };
            if rc != 0 {
                return Err(format!("p2dev widen rc {rc}"));
            }
            Some(DevCast { atoms, limbs, codes: Some(codes) })
        } else {
            None
        };
        engine_sync(eng)?;
        Ok(out)
    });
    match r {
        Some(x) => {
            let x = x?;
            eprintln!("[P2GPU] B1 consumed (layer {}) n=1", st.layer);
            Ok(x)
        }
        None => Err(format!("p2dev: no stashed B1 columns for layer {} cast {i}", st.layer)),
    }
}

/// Build the device holder of layer statement `st` (version `version`, C2' on): `None` when no cast
/// instance can be held. `want_ak3`: also keep the AK3-ready columns (a P4 build).
pub(crate) fn build_casts(
    st: &zkml_reduction::fasr_next::cast_exact::LayerStmt,
    wits: &[CastWitness],
    map: &zkml_reduction::skel::c2p_map::LayerMap,
    log_n: u32,
    version: u8,
    want_ak3: bool,
) -> Result<Option<DevCasts>, String> {
    build_casts_with_req(st, wits, map, log_n, version, want_ak3, &[])
}

pub(crate) fn build_casts_with_req(
    st: &zkml_reduction::fasr_next::cast_exact::LayerStmt,
    wits: &[CastWitness],
    map: &zkml_reduction::skel::c2p_map::LayerMap,
    log_n: u32,
    version: u8,
    want_ak3: bool,
    req_heads: &[usize],
) -> Result<Option<DevCasts>, String> {
    build_casts_with_req_mr(st, wits, map, log_n, version, want_ak3, req_heads, false)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn build_casts_with_req_mr(
    st: &zkml_reduction::fasr_next::cast_exact::LayerStmt,
    wits: &[CastWitness],
    map: &zkml_reduction::skel::c2p_map::LayerMap,
    log_n: u32,
    version: u8,
    want_ak3: bool,
    req_heads: &[usize],
    keep_mr_on_dev: bool,
) -> Result<Option<DevCasts>, String> {
    use zkml_reduction::fasr_next::cast_exact::CommitId;
    let rt = st.rt;
    let eng = Eng::new().map_err(|e| format!("p2dev engine {e:?}"))?;
    let arena_len = 1usize << log_n;
    let mut arena = eng.zeroed(arena_len).map_err(|e| format!("p2dev arena {e:?}"))?;
    let mr_len = 1usize << (rt + 1);
    let mr_slot_off = if keep_mr_on_dev {
        map.main
            .find(CommitId::Mr, 0)
            .map(|s| s.offset as usize)
            .filter(|&off| off.checked_add(mr_len).is_some_and(|end| end <= arena_len))
    } else {
        None
    };
    let mut acc = match mr_slot_off {
        // SAFETY: `arena` is zeroed, never reallocated, and `mr_slot_off..mr_slot_off+mr_len` is disjoint from every other slot.
        Some(off) => unsafe { MrAcc::in_arena(&eng, arena.ptr_mut(), off, rt, &st.widths())? },
        None => MrAcc::new(&eng, rt, &st.widths())?,
    };
    let mut held = vec![false; st.casts.len()];
    let mut ak3: Vec<Option<DevCast>> = (0..st.casts.len()).map(|_| None).collect();
    let slot = |id: CommitId, k: usize| -> Result<u64, String> {
        map.main.find(id, k).map(|s| s.offset).ok_or_else(|| format!("p2dev: no arena slot {id:?} {k}"))
    };
    let mut synced = false;
    if st.casts.iter().zip(wits).any(|(_, wt)| wt.w.is_empty()) {
        // The witness stage made the stashed cast/B1 columns on its own engine stream; sync once per layer.
        // SAFETY: plain C entry, no arguments.
        let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() };
        if rc != 0 {
            return Err(format!("p2dev: device sync rc {rc}"));
        }
        synced = true;
    }
    let mut any = false;
    let eng_twin = TwinStream::from_raw(eng.stream().raw()).map_err(|e| format!("p2dev twin stream {e:?}"))?;
    let mut err_slots = eng.zeroed(st.casts.len().max(1)).map_err(|e| format!("p2dev err_slots {e:?}"))?;
    let mut cached_dw: Option<(Params, usize, DevWitness)> = None;
    let mut stashed_hold: Vec<crate::gpu1to1::witdev::DevCastWitness> = Vec::with_capacity(st.casts.len());
    let mut stashed_idxs: Vec<usize> = Vec::with_capacity(st.casts.len());
    // Sync `eng.stream()` before dropping `stashed_hold` / `cached_dw` on any exit path.
    struct StreamSyncOnDrop<'a>(&'a Eng);
    impl Drop for StreamSyncOnDrop<'_> {
        fn drop(&mut self) {
            // SAFETY: `eng.stream()` outlives this guard.
            let _ = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_sync(self.0.stream().raw()) };
        }
    }
    let _sync_guard = StreamSyncOnDrop(&eng);
    for (i, (inst, wt)) in st.casts.iter().zip(wits).enumerate() {
        let n = 1usize << inst.n();
        if inst.b1.is_some() && wt.w.is_empty() {
            // The host B1 witness was skipped: the device columns are the only source (no fallback).
            let dc = consume_b1(&eng, &mut arena, &slot, &mut acc, st, i, want_ak3)?;
            if want_ak3 {
                ak3[i] = dc;
            }
            held[i] = true;
            any = true;
            continue;
        }
        let mut owned_dw: Option<DevWitness> = None;
        let (dw, p): (&DevWitness, Params) = if wt.w.is_empty() {
            // The host witness was skipped: the device witness of the site is the only source.
            // SAFETY: `i < st.casts.len() <= err_slots.len()`.
            let ep = unsafe { err_slots.ptr_mut().add(i) };
            let r = twin_stashed_async(&eng, eng_twin, inst, st.layer, i, version, &mut cached_dw, &mut stashed_hold, ep)?;
            stashed_idxs.push(i);
            r
        } else {
            let Some(r) = twin(inst, wt, version) else { continue };
            let (d, p) = r?;
            (&*owned_dw.insert(d), p)
        };
        let trees = p.trees();
        let legs = inst.legs(rt);
        // committed columns: `w` if committed, then the committed limbs in leg order
        let mut k = 0usize;
        if inst.committed_w() {
            d2d(&eng, unsafe { arena.ptr_mut().add(slot(CommitId::CastStack(i), 0)? as usize) }, dw.w_ptr(), n)?;
            k = 1;
        }
        for (t, ts) in trees.iter().enumerate() {
            if ts.committed {
                let off = slot(CommitId::CastStack(i), k)? as usize;
                // SAFETY: the slot lies inside the arena (the map packs 2^log_size cells per slot).
                d2d(&eng, unsafe { arena.ptr_mut().add(off) }, dw.tree_ptr(t), n)?;
                k += 1;
            }
            let b = legs[ts.leg as usize - 1][ts.limb as usize];
            acc.add(&MrCol { ptr: dw.tree_ptr(t), n, b })?;
        }
        if k != inst.stack_slots(rt) {
            return Err(format!("p2dev: cast {i} stack has {k} slots, the statement {}", inst.stack_slots(rt)));
        }
        // the codes: slot j of C_n for this instance
        let d = inst.n();
        let j = st.code_stack(d).iter().position(|&x| x == i).ok_or("p2dev: cast not in its code stack")?;
        let off = slot(CommitId::Code(d), j)? as usize;
        // SAFETY: as above; `codes` holds `n` u32 words.
        let rc = unsafe {
            zkml_1to1_s2p2_widen_u32(dw.codes_ptr(), arena.ptr_mut().add(off), n as u64, eng.stream().raw())
        };
        if rc != 0 {
            return Err(format!("p2dev widen rc {rc}"));
        }
        if want_ak3 {
            let n_atoms = if inst.sat() { 5 } else { 3 };
            let mut atoms = Vec::with_capacity(n_atoms);
            atoms.push(eng.copy_dev(dw.w_ptr(), n).map_err(|e| format!("p2dev copy {e:?}"))?);
            for jj in 0..n_atoms - 1 {
                atoms.push(eng.copy_dev(dw.ls_ptr(jj), n).map_err(|e| format!("p2dev copy {e:?}"))?);
            }
            let mut limbs: Vec<Vec<ScrubBuf>> = Vec::new();
            for (t, ts) in trees.iter().enumerate() {
                let leg = ts.leg as usize - 1;
                if limbs.len() <= leg {
                    limbs.resize_with(leg + 1, Vec::new);
                }
                if ts.limb as usize != limbs[leg].len() {
                    return Err("p2dev: the twin's trees are not in limb order".to_string());
                }
                limbs[leg].push(eng.copy_dev(dw.tree_ptr(t), n).map_err(|e| format!("p2dev copy {e:?}"))?);
            }
            // The codes as u64 words for the `Y` pushforwards at the end of the layer proof.
            let mut codes = eng.uninit(n).map_err(|e| format!("p2dev codes alloc {e:?}"))?;
            // SAFETY: `codes` holds `n` words; `dw` holds `n` u32 codes.
            let rc = unsafe {
                zkml_1to1_s2p2_widen_u32(dw.codes_ptr(), codes.ptr_mut(), n as u64, eng.stream().raw())
            };
            if rc != 0 {
                return Err(format!("p2dev widen rc {rc}"));
            }
            ak3[i] = Some(DevCast { atoms, limbs, codes: Some(codes) });
        }
        // Non-stashed casts ran on TwinStream::compute(); sync before dropping `owned_dw`.
        // Stashed casts run on `eng.stream()` and stay ordered without per-cast sync.
        if owned_dw.is_some() {
            engine_sync(&eng)?;
            drop(owned_dw);
        }
        held[i] = true;
        any = true;
    }
    if !stashed_idxs.is_empty() {
        let errs = err_slots
            .download_on(eng.stream())
            .map_err(|e| format!("p2dev err batch {e:?}"))?;
        stashed_hold.clear();
        cached_dw = None;
        for &i in &stashed_idxs {
            let e = errs[i] as u32;
            if e != 0 {
                return Err(stashed_refusal_at(zkml_reduction::privacy_profile::active(), st.layer, i, e));
            }
            eprintln!("[P2GPU] cast consumed (layer {}) n=1", st.layer);
        }
    } else {
        cached_dw = None;
    }
    drop(_sync_guard);
    drop(stashed_hold);
    drop(cached_dw);
    drop(err_slots);
    if !any {
        return Ok(None);
    }
    // Codes of the casts the host keeps (B1, option (c)): uploaded into their code slots.
    for d in st.cast_depths() {
        for (j, &i) in st.code_stack(d).iter().enumerate() {
            if held[i] {
                continue;
            }
            let n = 1usize << d;
            let v = zkml_reduction::wipe::SecretVec::new(wits[i].codes.iter().map(|&c| c as u64).collect::<Vec<u64>>());
            if v.len() != n {
                return Err("p2dev: a host code column has the wrong length".to_string());
            }
            let up = eng.upload(&v).map_err(|e| format!("p2dev upload {e:?}"))?;
            drop(v);
            let off = slot(CommitId::Code(d), j)? as usize;
            // SAFETY: the slot lies inside the arena.
            d2d(&eng, unsafe { arena.ptr_mut().add(off) }, up.ptr(), n)?;
            engine_sync(&eng)?;
        }
    }
    let req_mr_heads: std::collections::HashSet<usize> = if !req_heads.is_empty() {
        if !synced {
            // SAFETY: plain C entry, no arguments.
            let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() };
            if rc != 0 {
                return Err(format!("p2dev: device sync rc {rc}"));
            }
        }
        crate::gpu1to1::req_dev::mr_add_into(st.layer, req_heads, st, &mut acc)?.into_iter().collect()
    } else {
        std::collections::HashSet::new()
    };
    let all_mr_on_dev = keep_mr_on_dev
        && mr_slot_off.is_some()
        && held.iter().all(|&h| h)
        && req_mr_heads.len() == st.reqs.len();
    let (mr_part, mr_arena) = if all_mr_on_dev {
        (zkml_reduction::wipe::SecretVec::new(Vec::new()), acc.finish_on_dev())
    } else {
        (acc.finish_download(Some(&arena))?, None)
    };
    // Drain s2pool deferred arena frees (cast witnesses, cached_dw) before P4 allocates
    // long-lived commitments, so no extra arena segment spans the C2' opening peak.
    // SAFETY: plain C entry, no arguments.
    let rc = unsafe { crate::gpu1to1::k2_ffi::zkml_1to1_k2_device_sync() };
    if rc != 0 {
        return Err(format!("p2dev: final device sync rc {rc}"));
    }
    let mut dev_ids = std::collections::HashSet::new();
    for (i, &h) in held.iter().enumerate() {
        if h && st.casts[i].stack_slots(rt) > 0 {
            dev_ids.insert(CommitId::CastStack(i));
        }
        if h && st.casts[i].b1.is_some() {
            dev_ids.insert(CommitId::B1Blk(i));
            dev_ids.insert(CommitId::B1Lmb(i));
        }
    }
    for d in st.cast_depths() {
        dev_ids.insert(CommitId::Code(d));
    }
    if mr_arena.is_some() {
        dev_ids.insert(CommitId::Mr);
    }
    eprintln!(
        "[P2GPU] build layer {} held {} of {} casts (mr_dev={})",
        st.layer,
        held.iter().filter(|&&h| h).count(),
        held.len(),
        mr_arena.is_some()
    );
    Ok(Some(DevCasts {
        inner: Local(Inner { eng, arena: Some(arena), ak3 }),
        held,
        mr_part,
        req_mr_heads,
        dev_ids,
        mr_arena,
    }))
}
