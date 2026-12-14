//! The step API: `ForwardRun` is a handle over one layer call.
//!
//! `ForwardRun::new` sizes and carves the arena (the handle owns it and its
//! caches), refuses when free device memory is below the arena plus `GUARD_BYTES`,
//! and builds the op list of both halves. `step()` enqueues one op on the given
//! (non-blocking) stream and returns `More` or `Done`. `finish()` scrubs nothing
//! itself: it makes the one host read (refusal words and scalar words, one D2H
//! and one stream sync), and returns an OWNED `LayerOut` with the capture. The
//! capture's secret regions live in the handle's arena, which `LayerOut` owns:
//! dropping it zeroes them (R-SC3).

use super::arena::{Alloc, Arena, ArenaErr, Elem, Region, Sizer};
use super::capture::{DevCapture, Field, Fracs};
use super::refusal::{self, Fired, RefusalWords};
use super::scalars::{ScalarWords, N_WORDS};
use super::{ffi, Phase, GUARD_BYTES, MAX_SITES};
use crate::gpu1to1::ak3_mem::Stream;
use crate::resident::model::faithful_inference::{InferenceDims, LayerWeights};
use std::collections::HashMap;

#[derive(Debug)]
pub enum RunErr {
    /// Memory guard or arena: the caller falls back to the serial order.
    Refused(String),
    Plan(ArenaErr),
    Op { op: &'static str, rc: i32 },
    /// Compare gate: the first op whose output differs from the host.
    Diff(Diff),
}

impl From<ArenaErr> for RunErr {
    fn from(e: ArenaErr) -> Self {
        RunErr::Plan(e)
    }
}

/// Device handles of the layer's weights and public tables, by name and index
/// (per q-head or kv-group slices use the head or group as the index; the
/// rest use 0). The regions point at pinned weight buffers, not at the arena;
/// `keep` holds their owners for the life of the set.
#[derive(Default)]
pub struct WeightSet {
    named: HashMap<(&'static str, usize), Region>,
    keep: Vec<Box<dyn std::any::Any>>,
    nums: HashMap<(&'static str, usize), u64>,
    shared: HashMap<&'static str, std::sync::Arc<dyn std::any::Any + Send + Sync>>,
}

impl WeightSet {
    pub fn put(&mut self, name: &'static str, r: Region) {
        self.put_i(name, 0, r);
    }
    pub fn put_i(&mut self, name: &'static str, idx: usize, r: Region) {
        self.named.insert((name, idx), r);
    }
    pub fn get(&self, name: &'static str) -> Result<Region, RunErr> {
        self.get_i(name, 0)
    }
    pub fn get_i(&self, name: &'static str, idx: usize) -> Result<Region, RunErr> {
        self.named
            .get(&(name, idx))
            .copied()
            .ok_or(RunErr::Refused(format!("fwdmod: weight `{name}[{idx}]` not uploaded")))
    }
    /// A public number by name and index (declared fracs per slice, and so on).
    pub fn put_num(&mut self, name: &'static str, idx: usize, v: u64) {
        self.nums.insert((name, idx), v);
    }
    pub fn get_num(&self, name: &'static str, idx: usize) -> Result<u64, RunErr> {
        self.nums
            .get(&(name, idx))
            .copied()
            .ok_or(RunErr::Refused(format!("fwdmod: public number `{name}[{idx}]` not declared")))
    }
    /// A shared public host object (the wide-exp tables).
    pub fn put_shared<T: std::any::Any + Send + Sync>(&mut self, name: &'static str, v: std::sync::Arc<T>) {
        self.shared.insert(name, v);
    }
    pub fn get_shared<T: std::any::Any + Send + Sync>(&self, name: &'static str) -> Result<std::sync::Arc<T>, RunErr> {
        self.shared
            .get(name)
            .cloned()
            .and_then(|a| a.downcast::<T>().ok())
            .ok_or(RunErr::Refused(format!("fwdmod: shared object `{name}` not provided")))
    }
    /// Keep an owner (an `Arc` of a pinned buffer) alive as long as the set.
    pub fn keep<T: 'static>(&mut self, t: T) {
        self.keep.push(Box::new(t));
    }
    pub fn len(&self) -> usize {
        self.named.len()
    }
    pub fn is_empty(&self) -> bool {
        self.named.is_empty()
    }
}

/// Inputs of one layer call. `declared` holds the public exponents (analytic
/// constants) that both halves use instead of device values.
pub struct LayerIn<'a> {
    pub layer: usize,
    pub phase: Phase,
    pub dims: &'a InferenceDims,
    pub weights: &'a LayerWeights<'a>,
    pub declared: Fracs,
    /// The layer input `x`, device codes at `declared.x`.
    pub x: Region,
    /// Public per-row scales (`s` words each, host) of the attention norm `n1`
    /// and the MLP norm `n2`: the F0 row-scale rule (D-c). Empty in F0 until the
    /// previous layer's finish has run; A2 reads `row_scale_n1`, M reads `n2`.
    pub row_scale_n1: &'a [crate::goldilocks::Goldilocks],
    pub row_scale_n2: &'a [crate::goldilocks::Goldilocks],
}

/// What `Half::plan` gets besides the allocator.
pub struct PlanIo<'a> {
    pub input: &'a LayerIn<'a>,
    pub wset: &'a WeightSet,
    pub refusal: RefusalWords,
    pub scalars: Region,
    pub cap: &'a mut DevCapture,
}

pub struct StepCx {
    pub stream: Stream,
}

/// One enqueue-only op group (a launch or a short fixed list of launches).
pub trait Op {
    fn name(&self) -> &'static str;
    /// Enqueue on `cx.stream`. No D2H, no sync.
    fn run(&self, cx: &StepCx) -> Result<(), RunErr>;
    /// Capture fields this op writes (compare gate reads them after the op).
    fn outputs(&self) -> Vec<(Field, usize)> {
        Vec::new()
    }
}

pub struct HalfOut {
    pub ops: Vec<Box<dyn Op>>,
    /// A: `x2` (feeds M). M: `x_(l+1)`.
    pub x_out: Region,
}

/// A and M implement this. `plan` runs twice (sizer, arena) with the same code:
/// it allocates regions, registers sites, fills `io.cap`, and returns ops bound
/// to those regions. `x_in` is `io.input.x` for A and A's `x_out` for M.
pub trait Half {
    fn name(&self) -> &'static str;
    fn plan(&mut self, a: &mut dyn Alloc, io: &mut PlanIo, x_in: Region) -> Result<HalfOut, RunErr>;
}

/// Gate mode (`ZKML_FWDMOD_COMPARE`): the host reference by field.
pub trait HostRef {
    fn host_bytes(&self, field: Field, idx: usize) -> Option<Vec<u8>>;
}

#[derive(Debug, PartialEq, Eq)]
pub struct Diff {
    pub op: &'static str,
    pub field: &'static str,
    pub idx: usize,
    /// First differing element and the 2 values (low 64 bits).
    pub elem: usize,
    pub dev: u64,
    pub host: u64,
}

/// First differing element of 2 byte strings at element width `w`.
pub fn first_diff(dev: &[u8], host: &[u8], w: usize) -> Option<(usize, u64, u64)> {
    let word = |b: &[u8], i: usize| -> u64 {
        let mut v = [0u8; 8];
        let n = w.min(8);
        v[..n].copy_from_slice(&b[i * w..i * w + n]);
        u64::from_le_bytes(v)
    };
    let n = dev.len().min(host.len()) / w;
    (0..n)
        .find(|&i| dev[i * w..(i + 1) * w] != host[i * w..(i + 1) * w])
        .map(|i| (i, word(dev, i), word(host, i)))
        .or_else(|| (dev.len() != host.len()).then(|| (n, 0, 0)))
}

pub struct LayerOut {
    pub cap: DevCapture,
    pub x_next: Region,
    pub scalars: ScalarWords,
    pub fired: Vec<Fired>,
    // Drops last: zeroes the secret regions the capture points into.
    arena: Arena,
}

impl LayerOut {
    /// A `GpuMatrix` view of a `Gl64` region of this output's arena. It keeps
    /// the allocation alive and frees nothing; adopt it with
    /// `GpuPipeline::adopt_device(view, Vec::new(), true)`.
    pub fn view(&self, r: &Region) -> crate::gpu_ntt::GpuMatrix {
        self.arena.view(r)
    }
    /// Host copy of a region (a counted download: the caller notes it with
    /// `DevCapture::note_download`).
    pub fn read(&self, r: &Region) -> Result<Vec<u8>, RunErr> {
        let b = self.arena.read(r, Stream::compute())?;
        DevCapture::note_download(b.len());
        Ok(b)
    }
    pub fn arena_high_water(&self) -> usize {
        self.arena.high_water_bytes()
    }
}

// No explicit scrub at drop: the arena allocation is `Class::Secret` and is
// scrubbed and freed when its last holder (this output or a borrowed view that a
// consumer kept) drops. A scrub here would zero data a view still reads.

pub struct ForwardRun {
    stream: Stream,
    arena: Arena,
    ops: Vec<Box<dyn Op>>,
    next: usize,
    cap: DevCapture,
    refusal: Region,
    scalars: Region,
    site_names: Vec<&'static str>,
    x_next: Region,
    host_ref: Option<Box<dyn HostRef>>,
}

fn plan_both(
    a: &mut dyn Alloc,
    input: &LayerIn,
    wset: &WeightSet,
    cap: &mut DevCapture,
    attn: &mut dyn Half,
    mlp: &mut dyn Half,
) -> Result<(Vec<Box<dyn Op>>, Region, Region, Region), RunErr> {
    let refusal = a.alloc_public("fwdmod.refusal", MAX_SITES, Elem::U32)?;
    let scalars = a.alloc_public("fwdmod.scalars", N_WORDS, Elem::Gl64)?;
    let mut io = PlanIo {
        input,
        wset,
        refusal: RefusalWords { base: refusal, n_sites: MAX_SITES },
        scalars,
        cap,
    };
    let ao = attn.plan(a, &mut io, input.x)?;
    let mo = mlp.plan(a, &mut io, ao.x_out)?;
    let mut ops = ao.ops;
    ops.extend(mo.ops);
    Ok((ops, mo.x_out, refusal, scalars))
}

impl ForwardRun {
    /// Sizing pass, memory guard, device pass. `Err(Refused)` means fall back.
    pub fn new(
        stream: Stream,
        input: &LayerIn,
        wset: &WeightSet,
        attn: &mut dyn Half,
        mlp: &mut dyn Half,
        host_ref: Option<Box<dyn HostRef>>,
    ) -> Result<ForwardRun, RunErr> {
        // Refusal words carry `failing index + 1` (a secret-derived position under
        // a hiding profile) and the kernels branch on values: open profile only.
        super::fwdmod_allowed(zkml_reduction::skel::open_profile_ok().and_then(|()| crate::v4_route::open_only()).is_ok()).map_err(|e| RunErr::Refused(e.to_string()))?;
        let mut sizer = Sizer::new();
        let mut scratch = DevCapture::new(input.phase, input.layer);
        plan_both(&mut sizer, input, wset, &mut scratch, attn, mlp)?;
        let need = sizer.total_bytes();
        let (mut fr, mut tot) = (0usize, 0usize);
        // SAFETY: valid out pointers.
        let rc = unsafe { ffi::zkml_1to1_fwdm_mem_free(&mut fr, &mut tot) };
        if rc != 0 {
            return Err(RunErr::Refused(format!("fwdmod: cudaMemGetInfo rc={rc}")));
        }
        if fr < need + GUARD_BYTES {
            return Err(RunErr::Refused(format!(
                "fwdmod: free {fr} B < arena {need} B + guard {GUARD_BYTES} B"
            )));
        }
        let mut arena = Arena::new(&sizer, stream)?;
        let mut cap = DevCapture::new(input.phase, input.layer);
        cap.fracs = input.declared;
        let (ops, x_next, refusal, scalars) = plan_both(&mut arena, input, wset, &mut cap, attn, mlp)?;
        Ok(ForwardRun {
            stream,
            arena,
            ops,
            next: 0,
            cap,
            refusal,
            scalars,
            site_names: sizer.site_names().to_vec(),
            x_next,
            host_ref,
        })
    }

    pub fn op_count(&self) -> usize {
        self.ops.len()
    }

    /// Enqueue one op. `Ok(true)` while ops remain.
    pub fn step(&mut self) -> Result<bool, RunErr> {
        let Some(op) = self.ops.get(self.next) else { return Ok(false) };
        op.run(&StepCx { stream: self.stream })?;
        if let Some(h) = self.host_ref.as_ref() {
            self.compare_op(op.as_ref(), h.as_ref())?;
        }
        self.next += 1;
        Ok(self.next < self.ops.len())
    }

    fn compare_op(&self, op: &dyn Op, h: &dyn HostRef) -> Result<(), RunErr> {
        for (f, i) in op.outputs() {
            let (Ok(r), Some(host)) = (self.cap.get(f, i), h.host_bytes(f, i)) else { continue };
            let mut dev = vec![0u8; r.bytes()];
            // SAFETY: `r` lies in the live arena; `dev` holds `r.bytes()`.
            let rc = unsafe { ffi::zkml_1to1_fwdm_read(dev.as_mut_ptr(), r.dev_ptr(), r.bytes(), self.stream.raw()) };
            if rc != 0 {
                return Err(RunErr::Op { op: op.name(), rc });
            }
            if let Some((elem, d, hv)) = first_diff(&dev, &host, r.elem.bytes()) {
                return Err(RunErr::Diff(Diff { op: op.name(), field: f.name(), idx: i, elem, dev: d, host: hv }));
            }
        }
        Ok(())
    }

    /// Run every remaining op, then `finish`.
    pub fn run_all(mut self) -> Result<LayerOut, RunErr> {
        while self.step()? {}
        self.finish()
    }

    /// Serial form: enqueue the end-of-layer copy, wait, return the output.
    pub fn finish(self) -> Result<LayerOut, RunErr> {
        self.finish_enqueue()?.finish_read()
    }

    /// Enqueue the copy of the refusal words and the scalar words into a pinned
    /// slot, then record an event after it. No host block. Another stream can
    /// `wait_event` on it before the first consumer of the capture.
    pub fn finish_enqueue(self) -> Result<Finishing, RunErr> {
        let n = self.site_names.len().max(1);
        let bytes = 4 * n + 8 * N_WORDS;
        let mut pin = std::ptr::null_mut::<u8>();
        // SAFETY: valid out pointer.
        let rc = unsafe { ffi::zkml_1to1_fwdm_pin_alloc(&mut pin, bytes) };
        if rc != 0 {
            return Err(RunErr::Op { op: "fwdmod.pin_alloc", rc });
        }
        let pinned = Pinned { p: pin, bytes };
        // SAFETY: the pinned slot holds `bytes`; both regions lie in the live arena.
        let rc = unsafe { ffi::zkml_1to1_fwdm_d2h_async(pin, self.refusal.dev_ptr(), 4 * n, self.stream.raw()) };
        if rc != 0 {
            return Err(RunErr::Op { op: "fwdmod.read_refusal", rc });
        }
        // SAFETY: as above, at offset 4n.
        let rc = unsafe {
            ffi::zkml_1to1_fwdm_d2h_async(pin.add(4 * n), self.scalars.dev_ptr(), 8 * N_WORDS, self.stream.raw())
        };
        if rc != 0 {
            return Err(RunErr::Op { op: "fwdmod.read_scalars", rc });
        }
        let mut ev = std::ptr::null_mut::<std::ffi::c_void>();
        // SAFETY: valid out pointer and stream handle.
        let rc = unsafe { ffi::zkml_1to1_fwdm_event_create(&mut ev) };
        if rc != 0 {
            return Err(RunErr::Op { op: "fwdmod.event_create", rc });
        }
        // SAFETY: `ev` was just created.
        let rc = unsafe { ffi::zkml_1to1_fwdm_event_record(ev, self.stream.raw()) };
        if rc != 0 {
            return Err(RunErr::Op { op: "fwdmod.event_record", rc });
        }
        Ok(Finishing {
            ev: Event(ev),
            pin: pinned,
            n_sites: n,
            site_names: self.site_names,
            cap: self.cap,
            x_next: self.x_next,
            arena: self.arena,
        })
    }
}

struct Event(*mut std::ffi::c_void);

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: created by `event_create`, destroyed once.
        let _ = unsafe { ffi::zkml_1to1_fwdm_event_destroy(self.0) };
    }
}

struct Pinned {
    p: *mut u8,
    bytes: usize,
}

impl Drop for Pinned {
    fn drop(&mut self) {
        // SAFETY: from `pin_alloc`, freed once; the copy into it was waited on
        // by `finish_read`, or the stream drains before the arena drops.
        let _ = unsafe { ffi::zkml_1to1_fwdm_pin_free(self.p) };
    }
}

/// A layer call whose end-of-layer copy is queued. Not yet readable.
pub struct Finishing {
    ev: Event,
    pin: Pinned,
    n_sites: usize,
    site_names: Vec<&'static str>,
    cap: DevCapture,
    x_next: Region,
    arena: Arena,
}

impl Finishing {
    /// Make `other` wait for the copy (cudaStreamWaitEvent), no host block.
    pub fn wait_event(&self, other: Stream) -> Result<(), RunErr> {
        // SAFETY: valid stream and event.
        let rc = unsafe { ffi::zkml_1to1_fwdm_event_wait(other.raw(), self.ev.0) };
        if rc != 0 {
            return Err(RunErr::Op { op: "fwdmod.event_wait", rc });
        }
        Ok(())
    }

    /// Wait for the event (host), then decode refusal and scalar words.
    pub fn finish_read(self) -> Result<LayerOut, RunErr> {
        // SAFETY: valid event.
        let rc = unsafe { ffi::zkml_1to1_fwdm_event_sync(self.ev.0) };
        if rc != 0 {
            return Err(RunErr::Op { op: "fwdmod.event_sync", rc });
        }
        let n = self.n_sites;
        let mut words = vec![0u32; n];
        let mut sc = ScalarWords::default();
        // SAFETY: the pinned slot holds `4n + 8*N_WORDS` bytes, written before the event.
        unsafe {
            std::ptr::copy_nonoverlapping(self.pin.p, words.as_mut_ptr() as *mut u8, 4 * n);
            std::ptr::copy_nonoverlapping(self.pin.p.add(4 * n), sc.0.as_mut_ptr() as *mut u8, 8 * N_WORDS);
        }
        let fired = refusal::decode(&self.site_names, &words);
        Ok(LayerOut { cap: self.cap, x_next: self.x_next, scalars: sc, fired, arena: self.arena })
    }
}

#[cfg(test)]
#[cfg(feature = "cuda_kernels")]
mod tests {
    use super::*;

    struct NoHalf;
    impl Half for NoHalf {
        fn name(&self) -> &'static str {
            "none"
        }
        fn plan(&mut self, _a: &mut dyn Alloc, _io: &mut PlanIo, x_in: Region) -> Result<HalfOut, RunErr> {
            Ok(HalfOut { ops: Vec::new(), x_out: x_in })
        }
    }

    /// ForwardRun::new refuses a hiding profile by name before any device call,
    /// and the open profile gets past the refusal (positive control: its error,
    /// if any, is not the refusal text).
    #[test]
    fn forward_run_new_refuses_private_weights_by_name() {
        use zkml_reduction::privacy_profile::ProfileOverride;
        use zkml_verifier::profile::Profile;
        let dims = InferenceDims { n_layers: 1, n_s_vars: 1, n_model_vars: 1, n_ff_vars: 1, n_dim_vars: 1, n_q_heads: 1, n_kv_heads: 1, n_vocab_vars: 1 };
        let lw = LayerWeights {
            heads: Vec::new(),
            kv: Vec::new(),
            wgate: &[],
            wup: &[],
            wdown: &[],
            silu_table: &[],
            attn_r: &[],
            mlp_rf: &[],
            scales: crate::scale::WeightScales::NONE,
        };
        let x = Region { ptr: 0, off: 0, len: 0, elem: Elem::Gl64, secret: false };
        let input = LayerIn { layer: 0, phase: Phase::F1, dims: &dims, weights: &lw, declared: Fracs::default(), x, row_scale_n1: &[], row_scale_n2: &[] };
        let ws = WeightSet::default();
        let (mut a, mut m) = (NoHalf, NoHalf);
        let _g = ProfileOverride::on(Profile::PrivateWeights);
        let e = match ForwardRun::new(Stream::compute(), &input, &ws, &mut a, &mut m, None) {
            Err(RunErr::Refused(e)) => e,
            _ => panic!("private weights must refuse ForwardRun::new"),
        };
        assert!(e.contains("private weights"), "refusal names the profile: {e}");
        drop(_g);
        let _o = ProfileOverride::on(Profile::Open);
        if let Err(RunErr::Refused(e)) = ForwardRun::new(Stream::compute(), &input, &ws, &mut a, &mut m, None) {
            assert!(!e.contains("private weights"), "the open profile is not refused for its profile: {e}");
        }
    }

    /// A borrowed view survives the arena handle and frees nothing: the data
    /// reads back after the view drops, and again through a second view after
    /// the `Arena` is gone.
    #[test]
    fn borrowed_view_keeps_the_allocation_and_frees_nothing() {
        let mut z = Sizer::new();
        z.alloc_secret("v", 16, Elem::Gl64).unwrap();
        let s = Stream::compute();
        let mut a = Arena::new(&z, s).unwrap();
        let r = a.alloc_secret("v", 16, Elem::Gl64).unwrap();
        let words: Vec<u64> = (0..16u64).map(|i| 7 * i + 1).collect();
        let bytes: Vec<u8> = words.iter().flat_map(|x| x.to_le_bytes()).collect();
        a.write(&r, &bytes, s).unwrap();
        let v1 = a.view(&r);
        assert_eq!(v1.download_u64().unwrap(), words);
        drop(v1);
        let v2 = a.view(&r);
        drop(a);
        assert_eq!(v2.download_u64().unwrap(), words, "the owner kept the allocation after the arena dropped");
    }

    #[test]
    fn first_diff_finds_element_and_length() {
        let a = [1u8, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0];
        let mut b = a;
        assert_eq!(first_diff(&a, &b, 8), None);
        b[8] = 9;
        assert_eq!(first_diff(&a, &b, 8), Some((1, 2, 9)));
        assert_eq!(first_diff(&a, &b[..8], 8), Some((1, 0, 0)));
    }
}
