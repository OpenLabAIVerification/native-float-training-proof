//! Device-residency abstraction for the prove pipeline — the "orchestration is
//! the wall" lever (see `GPU_PIPELINE_DESIGN.md`).
//!
//! The existing GPU offloads (`gpu_ntt.rs`: `restrict_gl2`, `prove_ext_gpu`,
//! `eval_base_at_ext_multi_gpu`, `ligero_commit`, `ozaki_int8_gemm`) each move ONE
//! op to the device but round-trip the O(2ⁿ) working set over PCIe per FFI call.
//! In the many-small-op prove pipeline that transfer + launch overhead dominates.
//! The win is to keep the working set (weight limbs, restricted MLE operands,
//! fold state) RESIDENT on the GPU across a *sequence* of ops so that only the
//! small transcript exchange — the GF(p²) round-poly evals out and challenge in —
//! crosses the bus.
//!
//! This module is the CPU-side reference model of that data flow: a
//! [`DeviceResident`] buffer handle and a [`GpuPipeline`] scope that holds buffers
//! across ops, plus a [`TransferLedger`] that counts exactly the H↔D bytes each
//! path would move. It is pure Rust — no FFI — so it is bit-exact and unit-testable
//! WITHOUT a GPU, and it compiles in every build (default local + `cuda_kernels`).
//!
//! Residency backing store, and the cfg plan for the GPU wiring (FOLLOW-UP): today
//! [`DeviceResident`] owns a host `Vec<T>` (the CPU mirror). Under `cuda_kernels`
//! the concurrent GPU-kernel agents will swap that `Vec` for a device pointer +
//! len (exactly the shape of `gpu_ntt::GpuMatrix` — `ptr: usize, len: usize`,
//! already `Send`/`Sync`), and route the pipeline ops through the resident FFI
//! (`zkml_gl2_register` / `zkml_gl2_restrict_dev` / `zkml_gl2_sc_*`). The public
//! API here is designed so that swap is internal: callers and the bit-exact gate
//! tests below are unchanged. See `GPU_PIPELINE_DESIGN.md` §5 for the mapping.
//!
//! CRYPTO-SIDE EXT OPS. [`GpuPipeline::eq_ext_resident`],
//! [`GpuPipeline::rlc_ext_resident`], [`GpuPipeline::lift_ext_resident`] and
//! [`GpuPipeline::product_sum`] are now device-wired too
//! (`gpu_ntt::{eq_weights_ext_gpu, rlc_ext_gpu, lift_base_to_ext_gpu,
//! product_sum_ext_gpu}`): the kernel runs and its output stays RESIDENT while the
//! host mirror keeps computing as the bit-exact oracle. Beyond the kernels' own
//! speed (a box profile prices `res.eq` at 1.30 s and `res.rlc` at 0.67 s of the
//! 5.5 s reduction chain), the residency itself is the win: with these outputs
//! device-backed, `resident::reduce::batch_claims`' operands both carry handles, so
//! [`GpuPipeline::sumcheck_resident`] takes its GPU fold path — previously that
//! sum-check silently folded on the CPU because a `Backing::Host` operand made the
//! device branch unreachable. Dropping those mirrors is the (one-line) follow-up:
//! see [`GpuPipeline::skip_crypto_oracle`] for the preconditions.
//!
//! The numeric ops reuse the production functions
//! (`sumcheck_ext::restrict_base_by_ext` and the same Σ f·g product), so the
//! model's results are bit-identical to the real prove path — the gate test
//! anchors the resident and per-op chains to that reference.

use crate::goldilocks::Goldilocks;
use crate::matmul::{matmul_field, Matrix};
use crate::sumcheck_ext::{prove_ext, restrict_base_by_ext, SumcheckExtProof};
use crate::transcript::Transcript;
use ark_ff::{PrimeField, Zero};

type B = Goldilocks; // base-field weight/operand limbs
type E = crate::goldilocks::Ext; // GF(p²) extension operands + challenges

/// Bytes a base-field element occupies on the device (one canonical u64 limb).
pub const BASE_ELEM_BYTES: usize = 8;
/// Bytes a GF(p²) element occupies on the device (interleaved c0,c1 = 2 u64).
pub const EXT_ELEM_BYTES: usize = 8 * crate::goldilocks::EXT_DEGREE;

/// Where a buffer currently physically lives. On the CPU reference everything is
/// host memory, but we track this so the ledger accounting matches what the real
/// device path would do (an op on a `Device`-resident buffer moves nothing).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Residency {
    Host,
    Device,
}

/// Running tally of host↔device traffic. This is the measurement instrument: two
/// chains that compute the same value can be compared byte-for-byte to quantify
/// exactly what a resident pipeline eliminates. On real hardware these counts map
/// 1:1 to `cudaMemcpy` volume (validate with the nsys recipe in the design doc).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TransferLedger {
    pub h2d_bytes: usize,
    pub d2h_bytes: usize,
    pub h2d_calls: usize,
    pub d2h_calls: usize,
}

impl TransferLedger {
    #[inline]
    fn record_h2d(&mut self, bytes: usize) {
        self.h2d_bytes += bytes;
        self.h2d_calls += 1;
    }
    #[inline]
    fn record_d2h(&mut self, bytes: usize) {
        self.d2h_bytes += bytes;
        self.d2h_calls += 1;
    }
    /// Total bytes crossing the PCIe bus either direction — the headline number.
    pub fn total_bytes(&self) -> usize {
        self.h2d_bytes + self.d2h_bytes
    }
}

/// Backing store for a resident buffer — the Stage-0 seam that makes a
/// [`DeviceResident`] genuinely device-backable while the CPU mirror stays the
/// bit-exact oracle.
///
/// - `Host`: the CPU mirror. Always present; it is the source of truth for the
///   math (every op computes on it) and the only variant the GPU-free laptop
///   build ever constructs — so the default test suite exercises the oracle path
///   unchanged.
/// - `Device` (only under `cuda_kernels`): the buffer physically lives on the GPU
///   — a real device allocation, reusing [`crate::gpu_ntt::GpuMatrix`] so its
///   `Drop` frees the device memory and cloning (via `Arc`) shares it. The `mirror`
///   is retained so the CPU oracle path and the per-stage bit-exact gate keep
///   working while ops migrate to the device one stage at a time (Stage 3 flips
///   the math to consume the device pointer; later the mirror is dropped).
///
/// This is why Stage 0 is glue-only: `upload_base` places the weight resident on
/// the device (the "pinned once" base registry), but the reductions still run on
/// the mirror, so results are bit-identical to the pre-Stage-0 model and the box
/// only has to compile-check the device allocation + free, not new math.
enum Backing<T> {
    Host(Vec<T>),
    #[cfg(feature = "cuda_kernels")]
    Device {
        /// Device-resident buffer; `Arc` so clones share and `Drop` frees once.
        #[allow(dead_code)]
        handle: std::sync::Arc<crate::gpu_ntt::GpuMatrix>,
        /// Host mirror retained for the CPU oracle + bit-exact gate (Stage 0-2).
        mirror: Vec<T>,
    },
}

impl<T: Clone> Clone for Backing<T> {
    fn clone(&self) -> Self {
        match self {
            Backing::Host(v) => Backing::Host(v.clone()),
            #[cfg(feature = "cuda_kernels")]
            Backing::Device { handle, mirror } => {
                Backing::Device { handle: handle.clone(), mirror: mirror.clone() }
            }
        }
    }
}

impl<T> std::fmt::Debug for Backing<T> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Backing::Host(v) => f.debug_struct("Host").field("len", &v.len()).finish(),
            #[cfg(feature = "cuda_kernels")]
            Backing::Device { mirror, .. } => {
                f.debug_struct("Device").field("len", &mirror.len()).finish_non_exhaustive()
            }
        }
    }
}

impl<T> Backing<T> {
    /// The CPU-mirror slice — the oracle view, valid for both variants.
    ///
    /// **UNCHECKED, AND THE NAME IS THE GATE** (issue #21). On a GPU-free build a
    /// LAZY-absent buffer's mirror still holds the TRUE values, because the op had
    /// no device to compute on; on the box that same buffer's mirror is EMPTY. So a
    /// read of this that does not first consult [`DeviceResident::absent`] is
    /// correct on the laptop and silently reads nothing on hardware — the exact
    /// failure the lazy-mirror invariant is about, and one no test at laptop dims
    /// can see. Every caller must be one of:
    ///
    ///   * an absent-CHECKED accessor that panics ([`DeviceResident::host_view`],
    ///     [`GpuPipeline::req`]), or
    ///   * a materialize path that routes an absent buffer to the device first
    ///     ([`GpuPipeline::materialize_at`], [`GpuPipeline::materialize_ext_at`],
    ///     [`GpuPipeline::host_values`], [`GpuPipeline::host_values_ext`],
    ///     [`GpuPipeline::host_or_absent`], [`GpuPipeline::host_or_absent_ext`],
    ///     [`GpuPipeline::download_base`]).
    ///
    /// The census of those callers is pinned by
    /// `every_mirror_read_is_absent_checked`; adding a call site fails that gate.
    #[inline]
    fn mirror_unchecked(&self) -> &[T] {
        match self {
            Backing::Host(v) => v,
            #[cfg(feature = "cuda_kernels")]
            Backing::Device { mirror, .. } => mirror,
        }
    }
    /// Logical element count of the buffer. For a host-backed buffer (and any
    /// device buffer that still carries its mirror) this is the mirror length; in
    /// the no-mirror TIMING path a device op emits an EMPTY mirror, so the length
    /// is recovered from the resident handle's u64 count divided by the element's
    /// u64 packing (`size_of::<T>()/8`: 1 for base `Goldilocks`, 2 for the
    /// interleaved GF(p²) `Goldilocks2`). This lets every downstream shape assert /
    /// `trailing_zeros` keep working on an empty-mirror resident buffer.
    #[inline]
    fn len(&self) -> usize {
        match self {
            Backing::Host(v) => v.len(),
            #[cfg(feature = "cuda_kernels")]
            Backing::Device { handle, mirror } => {
                if !mirror.is_empty() {
                    mirror.len()
                } else {
                    let per = (std::mem::size_of::<T>() / std::mem::size_of::<u64>()).max(1);
                    handle.len_u64() / per
                }
            }
        }
    }
    /// Whether the buffer physically lives on the device.
    #[inline]
    fn on_device(&self) -> bool {
        match self {
            Backing::Host(_) => false,
            #[cfg(feature = "cuda_kernels")]
            Backing::Device { .. } => true,
        }
    }
    /// The resident device handle, if this buffer physically lives on the GPU
    /// (Stage-3: lets an op restrict/reduce the operand IN PLACE instead of the
    /// mirror). `None` for a host-backed buffer, so the caller uses the mirror.
    #[cfg(feature = "cuda_kernels")]
    #[inline]
    fn device_handle(&self) -> Option<std::sync::Arc<crate::gpu_ntt::GpuMatrix>> {
        match self {
            Backing::Host(_) => None,
            Backing::Device { handle, .. } => Some(handle.clone()),
        }
    }
}

/// Place a base-field buffer resident. Default (GPU-free) build: the host mirror.
/// Under `cuda_kernels`: register a real device allocation (falling back to the
/// mirror if the device register fails), keeping the mirror for the oracle.
///
/// The copy is [`crate::backend::par_to_vec`], not `to_vec`. This is the whole
/// body of the `res.upload` leaf on the GPU-free build, and it measured **7.8% of
/// `setup.commit` at a 0.83× parallel factor** — the same lone-serial-`to_vec`
/// defect as `sub.commit.msgcopy`, and for the same reason: `commit_w_batch`
/// runs the uploads SEQUENTIALLY (they are the only step that touches
/// `GpuPipeline` state), so nothing else was ever going to parallelise them.
/// Identical bytes: a copy has no accumulation order to preserve.
#[cfg(not(feature = "cuda_kernels"))]
#[inline]
fn back_base(host: &[B], scrub: bool) -> Backing<B> {
    back_base_owned(crate::backend::par_to_vec(host), scrub)
}

#[cfg(feature = "cuda_kernels")]
fn back_base(host: &[B], scrub: bool) -> Backing<B> {
    back_base_owned(crate::backend::par_to_vec(host), scrub)
}

/// Convert a base-field slice to canonical u64 words in-place into `dst`.
#[cfg(feature = "cuda_kernels")]
fn conv_to_u64_into(src: &[B], dst: &mut [u64]) {
    use rayon::prelude::*;
    assert_eq!(src.len(), dst.len(), "conv_to_u64_into: length mismatch");
    if src.len() >= crate::backend::conv_par_from() {
        dst.par_iter_mut()
            .zip(src.par_iter())
            .for_each(|(d, &e)| *d = crate::gpu_ref_models::to_u64(e));
    } else {
        for (d, &e) in dst.iter_mut().zip(src.iter()) {
            *d = crate::gpu_ref_models::to_u64(e);
        }
    }
}

/// Convert a base-field slice to canonical u64 words into uninitialized `dst`.
#[cfg(feature = "cuda_kernels")]
fn conv_to_u64_into_uninit(src: &[B], dst: &mut [std::mem::MaybeUninit<u64>]) {
    use rayon::prelude::*;
    assert_eq!(src.len(), dst.len(), "conv_to_u64_into_uninit: length mismatch");
    if src.len() >= crate::backend::conv_par_from() {
        dst.par_iter_mut()
            .zip(src.par_iter())
            .for_each(|(d, &e)| {
                d.write(crate::gpu_ref_models::to_u64(e));
            });
    } else {
        for (d, &e) in dst.iter_mut().zip(src.iter()) {
            d.write(crate::gpu_ref_models::to_u64(e));
        }
    }
}

/// [`back_base`] over a buffer the caller HANDS OVER.
///
/// Both `back_base` bodies ended in `host.to_vec()` — the mirror IS a full copy,
/// on the GPU-free build and on the device build alike (there the mirror is the
/// oracle and is kept deliberately). So `upload_base(&v)` where `v` dies right
/// afterwards holds the buffer twice for no reason. MEASURED at real
/// Llama-3.2-1B: three such sites in `prove_train_step_forged`'s head
/// (`unemb_field`, `unemb_master`, `hb.grad_w_unemb`) are 2 GiB EACH, and they
/// are L-INDEPENDENT, so they sit in the intercept of the RSS model at every
/// rung.
///
/// Byte-identical to `back_base` on the same values: the vector is moved, not
/// transformed. `scrub` (a hiding profile) zeroes the u64 bus copy before its free.
#[cfg(not(feature = "cuda_kernels"))]
#[inline]
fn back_base_owned(host: Vec<B>, _scrub: bool) -> Backing<B> {
    Backing::Host(host)
}

#[cfg(feature = "cuda_kernels")]
fn back_base_owned(host: Vec<B>, scrub: bool) -> Backing<B> {
    // Fast path for large uploads (>= 512 KiB): stream directly through persistent
    // double-buffered pinned ring on `Stream::copy()`, skipping UPLOAD_BUS + pageable H2D.
    if host.len() >= (1 << 16) {
        if let Ok(m) = crate::gpu1to1::k2::xfer::adopt(&host) {
            return Backing::Device { handle: std::sync::Arc::new(m), mirror: host };
        }
    }
    // Reuse a thread-local u64 bus buffer (capped at 128 MiB, covering 2048x8192
    // MLP weights) to avoid per-upload mmap/munmap page faults; scrub on drop & unwind.
    const TL_CAP_WORDS: usize = 1 << 24;
    thread_local! {
        static UPLOAD_BUS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    struct BusGuard<'a> {
        buf: std::cell::RefMut<'a, Vec<u64>>,
        scrub: bool,
        cap: usize,
    }
    impl Drop for BusGuard<'_> {
        fn drop(&mut self) {
            if self.scrub {
                scrub_plain(&mut self.buf);
            }
            if self.buf.capacity() > self.cap {
                self.buf.clear();
                self.buf.shrink_to_fit();
            } else {
                self.buf.clear();
            }
        }
    }
    let m = UPLOAD_BUS.with(|cell| {
        if let Ok(mut buf) = cell.try_borrow_mut() {
            buf.clear();
            let n = host.len();
            if buf.capacity() < n {
                buf.reserve_exact(n);
            }
            conv_to_u64_into_uninit(&host, &mut buf.spare_capacity_mut()[..n]);
            // SAFETY: every element in `0..n` was just initialized by `conv_to_u64_into_uninit`.
            unsafe { buf.set_len(n); }
            let g = BusGuard { buf, scrub, cap: TL_CAP_WORDS };
            crate::gpu_ntt::GpuMatrix::register(&g.buf)
        } else {
            let mut u = crate::backend::conv_to_u64(&host);
            let m = crate::gpu_ntt::GpuMatrix::register(&u);
            if scrub {
                scrub_plain(&mut u);
            }
            m
        }
    });
    match m {
        Some(m) => Backing::Device { handle: std::sync::Arc::new(m), mirror: host },
        None => Backing::Host(host),
    }
}

/// The u64 bus download as field elements; open: [`crate::backend::conv_from_u64`]
/// at `par_from`. Under a hiding profile no plain u64 copy reaches the allocator.
#[cfg_attr(not(any(test, feature = "cuda_kernels")), allow(dead_code))]
fn d2h_convert(u: Vec<u64>, hiding: bool, par_from: usize) -> Vec<B> {
    if hiding {
        crate::backend::conv_from_u64_no_copy(u)
    } else {
        crate::backend::conv_from_u64_at(u, par_from)
    }
}

/// Host values of a resident buffer for 1 reader: the mirror, or a download
/// that is zeroed when the view drops (on every path, unwinding too).
pub enum HostView<'a> {
    Borrowed(&'a [B]),
    Owned(Vec<B>),
}

impl std::ops::Deref for HostView<'_> {
    type Target = [B];
    fn deref(&self) -> &[B] {
        match self {
            HostView::Borrowed(s) => s,
            HostView::Owned(v) => v,
        }
    }
}

impl Drop for HostView<'_> {
    fn drop(&mut self) {
        if let HostView::Owned(v) = self {
            zkml_reduction::wipe::scrub_vec(v);
            #[cfg(test)]
            HOST_VIEW_DROP_READBACK.with(|c| *c.borrow_mut() = Some(zkml_reduction::wipe::is_zero(v)));
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Test hook: whether an owned [`HostView`] read zero after its drop scrub.
    pub(crate) static HOST_VIEW_DROP_READBACK: std::cell::RefCell<Option<bool>> =
        const { std::cell::RefCell::new(None) };
}

/// Place an EXTENSION operand resident. Default build: the host mirror (oracle).
/// Under `cuda_kernels` (Stage 3): a real device allocation of the `2·n`
/// interleaved-u64 buffer (falling back to the mirror if the register fails),
/// keeping the mirror as the oracle. This makes an uploaded ext operand
/// device-resident so a resident sum-check consumes it in place.
#[cfg(not(feature = "cuda_kernels"))]
#[inline]
fn back_ext(host: &[E]) -> Backing<E> {
    Backing::Host(host.to_vec())
}

#[cfg(feature = "cuda_kernels")]
fn back_ext(host: &[E]) -> Backing<E> {
    // ZKML-DISPATCH-UNREGISTERED: `register_ext` is a cudaMalloc + H2D, not a kernel
    // launch — it SUCCEEDS under the very arch mismatch that makes every launch fail,
    // so counting it would blunt the one distinction the census exists to draw. It is
    // billed to the TRANSFER LEDGER and to the `res.upload_ext` BUS leaf instead.
    match crate::gpu_ntt::register_ext(host) {
        Some(m) => Backing::Device { handle: std::sync::Arc::new(m), mirror: crate::backend::conv_to_vec(host) },
        None => Backing::Host(host.to_vec()),
    }
}


/// A handle to a buffer that lives on the device across ops. Backed by
/// [`Backing`]: a CPU mirror (default / oracle) or a real device allocation
/// (`cuda_kernels`). A handle is created by an upload or produced by an op; it is
/// consumed by reference so a resident operand can feed several downstream ops
/// without ever leaving the device (the whole point).
#[derive(Clone, Debug)]
pub struct DeviceResident<T> {
    backing: Backing<T>,
    residency: Residency,
    /// Monotonic id within a pipeline (debug aid; mirrors a device-ptr identity).
    id: u64,
    /// LAZY-MIRROR bookkeeping: this buffer's host mirror is *nominally absent* —
    /// it was produced by an op that, under [`GpuPipeline::set_lazy_mirror`] on
    /// real hardware, keeps its O(2ⁿ) result on the device and emits NO mirror.
    ///
    /// This flag is what makes the lazy policy testable WITHOUT a GPU. On the
    /// laptop there is no device, so the op still computes the true values into
    /// the mirror — but it marks the buffer `absent`, and every host read
    /// ([`DeviceResident::host_view`], [`GpuPipeline::req`]) then PANICS exactly
    /// where it would silently read an EMPTY mirror on the box. So the ordinary
    /// GPU-free test suite is a faithful gate for the conversion: a host read the
    /// prover forgot to route through [`GpuPipeline::materialize`] /
    /// [`GpuPipeline::hydrate`] fails loudly at small dims instead of producing a
    /// wrong proof at real dims.
    ///
    /// Always `false` outside lazy mode, so the default path is unchanged.
    absent: bool,
}

/// Wall time and bytes spent in [`scrub_plain`] (the C4-MEM lines print them).
static SCRUB_NS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SCRUB_BYTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(test)]
thread_local! {
    /// Test hook: bytes scrubbed by `scrub_plain` calls made on this thread.
    pub(crate) static SCRUB_BYTES_TL: std::cell::Cell<u64> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
pub(crate) fn add_scrub_bytes_tl(n: u64) {
    SCRUB_BYTES_TL.with(|c| c.set(c.get() + n));
}

#[cfg(test)]
#[derive(Copy, Clone)]
pub(crate) struct ScrubAcc<'a>(Option<&'a std::sync::atomic::AtomicU64>);

#[cfg(not(test))]
#[derive(Copy, Clone)]
pub(crate) struct ScrubAcc<'a>(std::marker::PhantomData<&'a ()>);

impl<'a> ScrubAcc<'a> {
    #[inline]
    pub(crate) fn none() -> Self {
        #[cfg(test)]
        {
            Self(None)
        }
        #[cfg(not(test))]
        {
            Self(std::marker::PhantomData)
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn some(a: &'a std::sync::atomic::AtomicU64) -> Self {
        Self(Some(a))
    }
}

pub fn scrub_stats() -> (f64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (SCRUB_NS.load(Relaxed) as f64 * 1e-9, SCRUB_BYTES.load(Relaxed))
}

/// Zero a byte slice with a compiler-barrier wipe that cannot be elided.
#[inline]
fn zero_bytes_barrier(buf: &mut [u8]) {
    if buf.is_empty() {
        return;
    }
    #[cfg(target_os = "linux")]
    {
        unsafe extern "C" {
            fn explicit_bzero(s: *mut core::ffi::c_void, n: usize);
        }
        // SAFETY: `buf` is a valid exclusive mutable byte slice of length `buf.len()`.
        unsafe { explicit_bzero(buf.as_mut_ptr() as *mut core::ffi::c_void, buf.len()) };
    }
    #[cfg(not(target_os = "linux"))]
    {
        let n = buf.len();
        let p = buf.as_mut_ptr();
        let head = p.align_offset(8).min(n);
        let words = (n - head) / 8;
        unsafe {
            for i in 0..head {
                std::ptr::write_volatile(p.add(i), 0);
            }
            let w = p.add(head) as *mut u64;
            for i in 0..words {
                std::ptr::write_volatile(w.add(i), 0);
            }
            for i in head + 8 * words..n {
                std::ptr::write_volatile(p.add(i), 0);
            }
        }
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

/// Zero a host buffer of plain words, attributing test byte counts to `acc`.
pub(crate) fn scrub_plain_on<T: Copy>(v: &mut [T], acc: ScrubAcc<'_>) {
    use rayon::prelude::*;
    use std::sync::atomic::Ordering::Relaxed;
    const CH: usize = 512 << 10;
    const PAR_MIN: usize = 2 << 20;
    let t0 = std::time::Instant::now();
    // SAFETY: `T` is plain data here (field words, ints, bool structs): the
    // all-zero pattern is valid and the buffer is not read again as a `T`.
    let b = unsafe { std::slice::from_raw_parts_mut(v.as_mut_ptr() as *mut u8, std::mem::size_of_val(v)) };
    SCRUB_BYTES.fetch_add(b.len() as u64, Relaxed);
    #[cfg(test)]
    match acc.0 {
        Some(a) => {
            a.fetch_add(b.len() as u64, Relaxed);
        }
        None => SCRUB_BYTES_TL.with(|c| c.set(c.get() + b.len() as u64)),
    }
    #[cfg(not(test))]
    let _ = acc;
    if !std::thread::panicking() && b.len() >= PAR_MIN {
        b.par_chunks_mut(CH).for_each(zero_bytes_barrier);
    } else {
        zero_bytes_barrier(b);
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
    SCRUB_NS.fetch_add(t0.elapsed().as_nanos() as u64, Relaxed);
}

/// Zero a host buffer of plain words with stores the compiler keeps.
pub(crate) fn scrub_plain<T: Copy>(v: &mut [T]) {
    scrub_plain_on(v, ScrubAcc::none());
}

impl<T: Copy> DeviceResident<T> {
    /// Zero the host mirror (R-SC3) with explicit test byte-count sink.
    pub(crate) fn scrub_host_on(&mut self, acc: ScrubAcc<'_>) {
        match &mut self.backing {
            Backing::Host(v) => scrub_plain_on(v, acc),
            #[cfg(feature = "cuda_kernels")]
            Backing::Device { mirror, .. } => scrub_plain_on(mirror, acc),
        }
    }

    /// Zero the host mirror (R-SC3); the device block is not touched here.
    pub(crate) fn scrub_host(&mut self) {
        self.scrub_host_on(ScrubAcc::none());
    }
}

impl<T> DeviceResident<T> {
    /// Free the device copy and keep the host mirror (a memory release; ops
    /// then take their host arm until [`GpuPipeline::restore_device`]).
    #[cfg(feature = "cuda_kernels")]
    pub fn release_device(&mut self) {
        let b = std::mem::replace(&mut self.backing, Backing::Host(Vec::new()));
        self.backing = match b {
            Backing::Device { mirror, .. } => Backing::Host(mirror),
            h => h,
        };
    }

    /// Element count of the buffer (works on an empty-mirror resident buffer in
    /// the no-mirror timing path — see [`Backing::len`]).
    pub fn len(&self) -> usize {
        self.backing.len()
    }
    pub fn is_empty(&self) -> bool {
        self.backing.len() == 0
    }
    pub fn residency(&self) -> Residency {
        self.residency
    }
    pub fn id(&self) -> u64 {
        self.id
    }
    /// Whether this buffer is backed by a real device allocation (true only under
    /// `cuda_kernels` once uploaded to the GPU; always false on the laptop build).
    pub fn on_device(&self) -> bool {
        self.backing.on_device()
    }
    /// Reference view of the CPU-mirror contents (the oracle view; test/debug and
    /// the pre-device-migration op math read through here).
    ///
    /// PANICS on a lazy-mode buffer whose mirror is nominally absent (see
    /// [`DeviceResident::absent`]): on hardware that read would return an EMPTY
    /// slice and silently prove the wrong statement. Route it through
    /// [`GpuPipeline::materialize`] (or hydrate the buffer first) instead.
    #[track_caller]
    pub fn host_view(&self) -> &[T] {
        // The CALLER's file:line, in the message body and not only in the panic
        // header: a `catch_unwind` gate (there are several — the T14 probe, the
        // tamper harnesses) keeps the string and discards the header, and the
        // string alone said "id 15", which names nothing a reader can go and fix.
        assert!(
            !self.absent,
            "host_view at {} on a LAZY buffer with no host mirror (id {}): on the GPU this \
             read returns nothing. Use GpuPipeline::materialize / hydrate first.",
            std::panic::Location::caller(),
            self.id
        );
        self.backing.mirror_unchecked()
    }

    /// Whether this buffer's host mirror is nominally absent (lazy mode).
    pub fn is_absent(&self) -> bool {
        self.absent
    }

    /// Scrub (Secret) and free the device block now, for every holder of the
    /// handle (MEM-P). Later device reads of it panic. Bytes freed.
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn release_shared(&self) -> usize {
        match &self.backing {
            Backing::Device { handle, .. } => handle.release_now(),
            Backing::Host(_) => 0,
        }
    }

    /// The device handle when this buffer lives on the GPU (1:1 port).
    #[cfg(feature = "cuda_kernels")]
    pub fn device_handle(&self) -> Option<std::sync::Arc<crate::gpu_ntt::GpuMatrix>> {
        self.backing.device_handle()
    }
}

/// The mask a head loop shares: its address and length, and the device copy.
#[cfg(feature = "cuda_kernels")]
struct MaskScope {
    ptr: usize,
    len: usize,
    dev: Option<crate::gpu_ntt::GpuMatrix>,
    depth: usize,
}

impl<T> DeviceResident<T> {
    /// Mark a device buffer secret: its device block and host mirror are zeroed
    /// when the last handle drops, on every path. Call before the first clone.
    /// False when the buffer is host-only or the handle is already shared.
    #[allow(unused_mut)]
    pub fn mark_secret(&mut self) -> bool {
        #[cfg(feature = "cuda_kernels")]
        if let Backing::Device { handle, .. } = &mut self.backing {
            if let Some(g) = std::sync::Arc::get_mut(handle) {
                g.set_secret();
                return true;
            }
        }
        false
    }
}

/// Zero a slice with compiler-barrier stores so the stores survive the free after them.
pub(crate) fn wipe_slice<T>(s: &mut [T]) {
    let n = std::mem::size_of_val(s);
    if n == 0 {
        return;
    }
    // SAFETY: every store is inside the slice's `n` bytes; element types are plain words.
    let b = unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, n) };
    if !std::thread::panicking() && n >= (2 << 20) {
        use rayon::prelude::*;
        b.par_chunks_mut(4 << 20).for_each(zero_bytes_barrier);
    } else {
        zero_bytes_barrier(b);
    }
    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
}

#[cfg(test)]
thread_local! {
    /// Test hook: the host mirror bytes after the scrub, before the free.
    pub(crate) static MIRROR_SCRUB_READBACK: std::cell::RefCell<Option<Vec<u8>>> =
        const { std::cell::RefCell::new(None) };
}

impl<T> Drop for DeviceResident<T> {
    fn drop(&mut self) {
        #[cfg(feature = "cuda_kernels")]
        if let Backing::Device { handle, mirror } = &mut self.backing {
            if handle.is_secret() {
                wipe_slice(mirror.as_mut_slice());
                #[cfg(test)]
                MIRROR_SCRUB_READBACK.with(|c| {
                    let n = std::mem::size_of_val(mirror.as_slice());
                    // SAFETY: the mirror is `n` bytes of live memory.
                    *c.borrow_mut() = Some(unsafe { std::slice::from_raw_parts(mirror.as_ptr() as *const u8, n) }.to_vec());
                });
            }
        }
    }
}

/// A scope that holds device-resident buffers across a sequence of prove ops and
/// accounts every host↔device transfer. Constructed once around a reduction chain
/// (e.g. the per-token weight open, or the head-backward restrict→sum-check), it
/// is the analogue of a CUDA stream + a set of resident allocations.
#[derive(Default)]
pub struct GpuPipeline {
    ledger: TransferLedger,
    next_id: u64,
    /// No-mirror TIMING mode (box-only, `ZKML_TIMING_ONLY`): when set AND an op's
    /// device path is available, SKIP the O(2ⁿ) host-mirror ORACLE so the
    /// wall-clock is the true device-only prover, not inflated by the CPU oracle
    /// computed alongside the kernels. SAFE ONLY when EVERY op in the chain honors
    /// it (a device op emits an empty mirror; any downstream op that still reads a
    /// mirror would then see garbage) — so each resident op guards on it and
    /// consumes the upstream DEVICE HANDLE, never the mirror, in timing mode.
    /// Default OFF: the mirror is always the bit-exact oracle (gates + laptop).
    pub(crate) timing_only: bool,
    /// LAZY-MIRROR mode: like `timing_only` in that resident ops skip the O(2ⁿ)
    /// CPU-mirror ORACLE and keep only device buffers — but SOUND, because the
    /// caller MATERIALIZES ([`GpuPipeline::materialize`]) the specific buffers it
    /// genuinely needs host values for (the inputs of the reveal-based
    /// sub-arguments, the data-dependent fracs). `timing_only` stubs those with
    /// ZEROS and is therefore only a timing instrument; this mode computes the
    /// same values, so a proof produced under it is the same proof.
    ///
    /// The motivation is measured: at real Llama-3.2-1B dims the sound prover's
    /// in-field forward costs 17.0 s — 2.3× its whole reduction chain — because
    /// every `witness_gemm` computes the host oracle GEMM (`matmul_int`, or
    /// `matmul_field` off-grid) even when the device already produced the result.
    ///
    /// Degrades safely: with no device (the laptop / default build) the ops fall
    /// through to the mirror exactly as before, so results are byte-identical and
    /// `materialize` is a no-op read. The win only appears under `cuda_kernels`.
    pub(crate) lazy_mirror: bool,
    /// A hiding profile is on ([`hiding_profile_on`] at [`GpuPipeline::new`]):
    /// host copies of device data are zeroed before their free and not cached.
    hiding: bool,
    /// D→H cache for [`GpuPipeline::materialize`], keyed on buffer id: a
    /// device-only buffer read by several consumers is downloaded ONCE. Only
    /// populated under `cuda_kernels` for buffers that have no mirror at all, so
    /// it is empty (and free) on every non-lazy run, and on every hiding run.
    /// INVARIANT: ids are unique within ONE pipeline. Never materialize a buffer
    /// produced by a different `GpuPipeline` through this one.
    dl_cache: DlCache,
    /// Origin names of lazy buffers by id, for the counted lazy host-read line (names only).
    #[cfg(feature = "cuda_kernels")]
    lazy_origin: std::collections::HashMap<u64, &'static str>,
    /// Device copy of the public causal mask while a head loop holds its scope.
    #[cfg(feature = "cuda_kernels")]
    mask_scope: Option<MaskScope>,
    /// PER-CALL-SITE H→D attribution (see [`UploadSite`]). Always on: it is one
    /// `HashMap` probe against a `cudaMalloc`+memcpy of up to 2 GiB, and the
    /// aggregate [`TransferLedger`] alone could say the step moved 7.71 GiB
    /// without saying *which nine lines* moved it — which is the whole reason
    /// the "registered once and pinned" invariant went five months unimplemented
    /// while the doc asserted it.
    upload_census: std::collections::HashMap<(&'static str, u32), UploadSite>,
    /// The CONTENT-KEYED weight registry — the architecture's "registered ONCE
    /// and pinned" invariant, made real. See [`GpuPipeline::upload_weight`].
    weight_cache: std::collections::HashMap<WeightSite, std::sync::Arc<DeviceResident<B>>>,
    /// Bytes currently pinned by `weight_cache`, and the cap that bounds it.
    weight_cache_bytes: usize,
    /// Monotonic invalidation counter — how many times [`GpuPipeline::
    /// invalidate_weights`] has run. Purely diagnostic; the gate reads it to
    /// prove the training loop actually invalidates between optimizer steps.
    weight_epoch: u64,
    /// DEBUG-ONLY key validation: `WeightSite -> content fingerprint`. On a cache
    /// HIT in a `debug_assertions` build the producer is still run and its
    /// fingerprint compared, so a key that does not in fact identify its bytes
    /// (a mis-threaded layer index, a scale that moved, a weight mutated in
    /// place) is a PANIC in the ordinary test suite rather than a wrong proof at
    /// real dims on the box. Release builds never populate it, which is exactly
    /// where the cache has to be free.
    #[cfg(debug_assertions)]
    weight_fp: std::collections::HashMap<WeightSite, u64>,
    /// Which MODEL layer local index 0 of the currently-running forward is.
    ///
    /// The forward is re-entered PER LAYER by the row-scale derivation
    /// (`derive_row_scales` runs each layer twice — a probe and a definitive
    /// pass), and it re-enters through `run_forward_layers` with a ONE-ELEMENT
    /// slice, so the loop index inside is `0` for EVERY layer. Keying a registry
    /// on that index would serve layer 0's weights to layer 7 — precisely the
    /// silent wrong-model failure a weight registry must not have. The caller
    /// therefore STATES the base (see [`GpuPipeline::set_weight_site_layer`]),
    /// and the debug fingerprint check in [`GpuPipeline::upload_weight`] is the
    /// gate on it having stated it correctly.
    weight_site_layer: usize,
    /// **THE ONE-ROW FORWARD'S CACHE** — `to_small_ints` of a witness-GEMM B
    /// operand, keyed by [`DeviceResident::id`]. See
    /// [`GpuPipeline::b_small_ints`].
    b_small: std::collections::HashMap<u64, std::sync::Arc<(Vec<i64>, u64, u32)>>,
    /// Bytes held by `b_small`, against [`B_SMALL_MAX_BYTES`].
    b_small_bytes: usize,
    /// Ids seen ONCE as a witness-GEMM B operand. An operand that is rebuilt per
    /// call gets a FRESH id every time and is therefore never seen twice; only a
    /// SECOND sight of the same id earns a cache slot. That is the whole
    /// admission policy, and it is what keeps per-forward activations
    /// (`scores`/`av` operands, the K/V cache transposes) out of the map.
    b_small_seen: std::collections::HashSet<u64>,
    /// **THE MLP WEIGHT LEAF, READ ONCE PER RESIDENT BUFFER** —
    /// `scale::leaf_frac_and_mantissa_bits` of a registry-pinned weight, keyed by
    /// [`DeviceResident::id`]. See [`GpuPipeline::weight_leaf`].
    ///
    /// Unbounded on purpose, and that is not a hole: an entry is 8 bytes of
    /// payload against the 128 MiB tensor it describes, the only caller is the
    /// MLP half's three weights per layer, and [`GpuPipeline::
    /// invalidate_weights`] drops it with the buffers it describes. At L=16 that
    /// is 48 live entries, **~1.5 KB** — six orders of magnitude under
    /// [`WEIGHT_CACHE_MAX_BYTES`], so a cap here would be a knob with no regime
    /// that turns it.
    weight_leaf: std::collections::HashMap<u64, crate::scale::LeafReading>,
    /// Hits served by `weight_leaf` — the only thing a test can observe about a
    /// memo whose whole contract is "the same answer, without the scan".
    weight_leaf_hits: usize,
}

/// Cap on [`GpuPipeline`]'s materialize cache (see [`DlCache`]).
const DL_CACHE_MAX_BYTES: usize = 4 << 30;

/// The D→H cache of [`GpuPipeline::materialize`], keyed on buffer id.
///
/// The box is host-RAM capped (L=16 has already OOM'd there on host RAM, not
/// VRAM), so the cache stops growing at [`DL_CACHE_MAX_BYTES`]; past the cap a
/// read downloads again (slower, never wrong). Under a hiding profile it keeps
/// and serves nothing: a download can carry Secret data with no secret mark on
/// its handle. Every entry is zeroed before its free (a replace, the drop).
#[derive(Default)]
pub(crate) struct DlCache {
    map: std::collections::HashMap<u64, Vec<B>>,
    bytes: usize,
    hits: u64,
    inserts: u64,
    hiding_skips: u64,
}

#[cfg_attr(not(any(test, feature = "cuda_kernels")), allow(dead_code))]
impl DlCache {
    /// A copy of the entry of `id`; none under a hiding profile.
    pub(crate) fn get(&mut self, id: u64, hiding: bool) -> Option<Vec<B>> {
        if hiding {
            return None;
        }
        let v = crate::backend::conv_to_vec(self.map.get(&id)?);
        self.hits += 1;
        Some(v)
    }

    /// Keep a copy of `v` for `id`, unless hiding, secret or over the cap.
    pub(crate) fn put(&mut self, id: u64, v: &[B], hiding: bool, secret: bool) {
        if hiding || secret {
            self.hiding_skips += u64::from(hiding);
            return;
        }
        let bytes = v.len() * BASE_ELEM_BYTES;
        if self.bytes + bytes > DL_CACHE_MAX_BYTES {
            return;
        }
        if let Some(mut old) = self.map.insert(id, crate::backend::conv_to_vec(v)) {
            self.bytes -= old.len() * BASE_ELEM_BYTES;
            zkml_reduction::wipe::scrub_vec(&mut old);
        }
        self.bytes += bytes;
        self.inserts += 1;
    }

    pub(crate) fn len(&self) -> usize {
        self.map.len()
    }

    /// (hits, inserts, hiding skips) so far.
    pub(crate) fn counts(&self) -> (u64, u64, u64) {
        (self.hits, self.inserts, self.hiding_skips)
    }
}

impl Drop for DlCache {
    fn drop(&mut self) {
        for v in self.map.values_mut() {
            zkml_reduction::wipe::scrub_vec(v);
        }
        #[cfg(test)]
        DL_CACHE_DROP_READBACK.with(|c| {
            *c.borrow_mut() = Some(self.map.values().map(|v| zkml_reduction::wipe::is_zero(v)).collect());
        });
        if self.hits + self.inserts + self.hiding_skips > 0 {
            eprintln!(
                "[DL-CACHE] hits={} inserts={} bytes={} hiding_skips={}",
                self.hits, self.inserts, self.bytes, self.hiding_skips
            );
        }
    }
}

#[cfg(test)]
thread_local! {
    /// Test hook: per cache entry, whether it read zero after the drop scrub.
    pub(crate) static DL_CACHE_DROP_READBACK: std::cell::RefCell<Option<Vec<bool>>> =
        const { std::cell::RefCell::new(None) };
}

/// A hiding profile is on: `ZKML_HIDE` (or the privacy profile) names a part.
pub fn hiding_profile_on() -> bool {
    zkml_reduction::privacy_profile::var("ZKML_HIDE")
        .map(|v| v.split(',').map(str::trim).any(|t| !t.is_empty() && t != "0"))
        .unwrap_or(false)
}

/// Cap on the resident weight registry (see `weight_cache_bytes`). The registry
/// is a SECOND host copy of every weight it pins on the GPU-free build (and the
/// device allocation plus its mirror under `cuda_kernels`), and this box is
/// host-RAM capped — L=16 has already been OOM-killed here on host RAM, not
/// VRAM. Past the cap an upload simply is not cached: slower, never wrong.
const WEIGHT_CACHE_MAX_BYTES: usize = 8 << 30;

/// Cap on the witness-GEMM small-int cache (see [`GpuPipeline::b_small_ints`]).
///
/// The entries are `i64` per element against `BASE_ELEM_BYTES = 8` for the field
/// form, so a cached operand costs EXACTLY what the weight registry already
/// spends pinning it — the cache can at worst double the registry's 8 GiB, and
/// this bounds the second half. `[D]` at real 1B dims: ~1.34 G B-operand
/// elements across L=16 plus the unembedding = ~10.7 GB wanted, so the cap binds
/// at L=16 and does not at L=1 (~2.7 GB). Past it an operand is simply not
/// retained — it pays the scan, as it always did. Same policy as
/// [`WEIGHT_CACHE_MAX_BYTES`], same reason: this box is host-RAM capped.
const B_SMALL_MAX_BYTES: usize = 8 << 30;

/// One call site's H→D contribution, as counted by [`GpuPipeline::upload_census`].
///
/// `calls`/`bytes` are what CROSSED (or, on the GPU-free build, what a device
/// would have been asked to move). `hits`/`hit_bytes` are what the weight
/// registry served without moving anything — so `bytes + hit_bytes` is the
/// pre-registry regime and `bytes` is the post-registry one, from the same run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct UploadSite {
    pub calls: usize,
    pub bytes: usize,
    pub hits: usize,
    pub hit_bytes: usize,
}

/// The identity of a COMMITTED WEIGHT — the registry key.
///
/// # Why this is not a pointer
///
/// The buffer `upload_base` receives is a freshly-materialised temporary:
/// `scale::scaled_weight_field(w, s)` allocates a new `Vec<B>` on every call, so
/// its address differs each time AND may be recycled for an unrelated tensor
/// within the same step. A `(ptr, len)` cache would therefore never hit, and
/// where it did hit it would be an ABA collision serving the wrong bytes. This
/// project has paid for a pointer key before (`batched-beta-bindings`: group by
/// generator CONTENT, never by pointer).
///
/// # Why this is not a content hash either
///
/// Hashing the operand on every call replaces a transfer with a full scan of the
/// same bytes — at real 1B dims the unembedding alone is 2 GiB per upload — so
/// the hash would cost the thing it saves. Instead the key is the weight's PLACE
/// IN THE MODEL, which the caller already knows for free, plus the per-tensor
/// export scale `s` that selects which field embedding of that place is wanted.
/// A content fingerprint is computed only under `debug_assertions`, purely to
/// VALIDATE that the place really does identify the bytes.
///
/// # Scope, and the training hazard
///
/// A `WeightSite` identifies a tensor WITHIN ONE OPTIMIZER STEP. The
/// architecture document says weights are "registered ONCE at load and stay
/// pinned across all steps/tokens"; for INFERENCE that is true, and for TRAINING
/// it is false — the masters move every step, and a registry that outlived one
/// would serve pre-update weights into the next step's forward. That is a silent
/// wrong-model proof, not a crash. See [`GpuPipeline::invalidate_weights`] and
/// the `a_registry_that_outlives_an_optimizer_step_serves_the_previous_steps_weights` gate.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum WeightSite {
    /// Attention query projection of q-head `head` in layer `layer`, at export
    /// scale `s`.
    Wq { layer: usize, head: usize, s: i32 },
    /// Attention key projection of kv-group `group` in layer `layer`.
    Wk { layer: usize, group: usize, s: i32 },
    /// Attention value projection of kv-group `group` in layer `layer`.
    Wv { layer: usize, group: usize, s: i32 },
    /// Attention output projection of q-head `head` in layer `layer`.
    Wo { layer: usize, head: usize, s: i32 },
    /// MLP gate projection of layer `layer`.
    Gate { layer: usize, s: i32 },
    /// MLP up projection of layer `layer`.
    Up { layer: usize, s: i32 },
    /// MLP down projection of layer `layer`.
    Down { layer: usize, s: i32 },
    /// The unembedding / LM head — the single biggest operand in the model
    /// (`vocab × d_model` = 2 GiB at real 1B dims) and the one the forward
    /// uploads once per `derive_row_scales` pass.
    Unembed { s: i32 },
    /// A PUBLIC lookup table (SiLU bins etc.) — immutable for the whole run, so
    /// it is the one site an optimizer step genuinely cannot stale.
    Table { which: TableKind, idx: usize },
}

/// Which public table a [`WeightSite::Table`] names.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum TableKind {
    Silu,
}

/// A 64-bit content fingerprint of a weight operand — **DEBUG BUILDS ONLY**.
///
/// This is the validator for [`WeightSite`], never the key. It is a full scan of
/// the buffer, i.e. exactly the cost the content-keyed-by-hash design was
/// rejected for, which is why it is compiled out of release: the registry must
/// be free where the prover runs and paranoid where the tests run.
///
/// FNV-1a over the canonical u64 limbs — not cryptographic, and it does not need
/// to be. It is defending against a mis-threaded index or an in-place mutation,
/// not against an adversary who chooses weights to collide.
#[cfg(debug_assertions)]
fn weight_fingerprint(v: &[B]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    h ^= v.len() as u64;
    h = h.wrapping_mul(0x100_0000_01b3);
    for &e in v {
        h ^= crate::gpu_ref_models::to_u64(e);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    h
}

/// **THE LAZY-MIRROR INVARIANT GATE — `ZKML_POISON_ABSENT`** (issue #21).
///
/// Arms the lazy path so the suite runs the policy the box runs: every consumer
/// that reads an absent mirror then fails loudly at laptop dims, which is the only
/// place the invariant can be checked without a GPU (a device buffer's mirror is
/// empty and a laptop one is not).
///
/// **Two values, because they answer two different questions.**
///
/// * `=1` — [`GpuPipeline::set_lazy_mirror`] becomes STICKY-ON: `set_lazy_mirror(false)`
///   no longer turns it off. This is exactly the blast radius of turning
///   `ZKML_LAZY_MIRROR` on, because that flag reaches the prover as the `lazy`
///   argument of `prove_model_sound` / the training `run_cfg_lazy` and nothing else.
///   **This is the value a flip of the default has to be green under.**
/// * `=all` — additionally starts every [`GpuPipeline::new`] lazy. That reaches the
///   ELEVEN pipelines the flag cannot: `resident::attn::block` (3),
///   `resident::mlp::block` (3), `resident::model::faithful` (3) and `resident::spine::backward`
///   (2) each construct their own `GpuPipeline::new()` inside the function, so no
///   caller's `set_lazy_mirror` has ever reached them and they have never run lazy
///   at all. `=all` is the exploratory arm, not the flip's gate; §"blocked" in the
///   PR for what it found.
///
/// The distinction is not cosmetic: measured on this tree the two arms differ by
/// **10 production call sites**, all of them in pipelines `=1` cannot reach.
///
/// **Why the poison is an accessor PANIC and not a sentinel FILL.** Both were on
/// the table. A value sentinel is unimplementable here without a shadow copy of
/// every absent buffer: on a GPU-free build the mirror is not a copy of the truth,
/// it IS the truth — [`GpuPipeline::materialize`] has no device to fall back to and
/// returns the mirror verbatim ([`GpuPipeline::materialize_at`], its
/// `!mirror.is_empty()` arm). So filling it with a sentinel breaks the sanctioned
/// path, and keeping a side store so it doesn't means `materialize` hands the truth
/// back and no consumer ever sees the sentinel. It would find nothing and cost a
/// second host copy of the working set. The panic finds strictly more: it names the
/// reading call site (`#[track_caller]`), fires in BOTH profiles (`assert!`, not
/// `debug_assert!`), and is length-agnostic, so it cannot be mistaken for a shape
/// bug the way a length-changing poison can.
///
/// What makes it complete rather than merely present is
/// [`Backing::mirror_unchecked`]: `DeviceResident`'s fields are private and its only
/// public slice accessor is [`DeviceResident::host_view`], which asserts. Inside
/// this module the raw mirror reads are pinned by
/// `every_mirror_read_is_absent_checked`.
///
/// Off by default and VALUE-parsed, so it is not the presence-only trap
/// `ZKML_LAZY_MIRROR` is: an unrecognised value is OFF, not on.
pub(crate) fn poison_absent_armed() -> bool {
    poison_level() >= 1
}

/// `=all` also — see [`poison_absent_armed`].
fn poison_absent_armed_everywhere() -> bool {
    poison_level() == 2
}

fn poison_level() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("ZKML_POISON_ABSENT").as_deref() {
        Ok("1") => 1,
        Ok("all") => 2,
        _ => 0,
    })
}

/// **`ZKML_LAZY_MIRROR`, READ AT LAST.**
///
/// The flag is declared in `runtime::COST_FLAGS`, documented in `FLAGS.md` with a
/// measured 17.9%-of-prove effect, and PRINTED in every run's header — and until
/// this function existed nothing read it into the `lazy` argument it is documented
/// to be. `zkml_prove_to_file` passed a literal `false` and
/// [`crate::resident::model::sound::generate_greedily`] never called
/// [`GpuPipeline::set_lazy_mirror`] at all, so a log could say
/// `ZKML_LAZY_MIRROR=1` over a run that computed every CPU-mirror oracle.
///
/// That is this flag's OWN recorded defect a second time: `FLAGS.md` incident 1 is
/// `ZKML_LAZY_MIRROR=0` having meant ON. A flag the header prints and the binary
/// ignores is worse than an absent one, because it is quotable.
///
/// Parsed by [`crate::runtime::flag`], so `=0` and `=` are OFF and the resting
/// state is OFF: wiring it changes no existing measurement.
pub fn lazy_mirror_enabled() -> bool {
    crate::runtime::flag("ZKML_LAZY_MIRROR")
}

impl GpuPipeline {
    pub fn new() -> Self {
        Self { lazy_mirror: poison_absent_armed_everywhere(), hiding: hiding_profile_on(), ..Self::default() }
    }

    /// Treat device data as Secret (see the `hiding` field). STICKY under a
    /// hiding profile: an open caller can not opt a private run back out.
    pub fn set_hiding(&mut self, on: bool) {
        self.hiding = on || hiding_profile_on();
    }

    #[inline]
    pub fn is_hiding(&self) -> bool {
        self.hiding
    }

    /// A pipeline that honours [`lazy_mirror_enabled`] — for the pipelines built
    /// INSIDE a function, where no caller's [`GpuPipeline::set_lazy_mirror`] can
    /// reach (the generation loop is the one that matters: it is the whole
    /// forward, and it is the path the product's tokens/sec is measured on).
    pub fn new_lazy_from_env() -> Self {
        let mut p = Self::new();
        p.set_lazy_mirror(lazy_mirror_enabled());
        p
    }

    /// Enable no-mirror timing mode (box-only; see the field docs). Set from a
    /// bench via `ZKML_TIMING_ONLY` for a faithful device-only wall-clock. Only
    /// sound once ALL resident ops in the chain honor it.
    pub fn set_timing_only(&mut self, on: bool) {
        self.timing_only = on;
    }

    /// Whether no-mirror timing mode is active (for the resident ops' guards).
    #[inline]
    pub(crate) fn is_timing_only(&self) -> bool {
        self.timing_only
    }

    /// Enable the SOUND no-oracle mode (see the field docs). Callers must
    /// `materialize` every buffer they read host values from.
    ///
    /// STICKY under [`poison_absent_armed`]: the gate exists to run the whole suite
    /// under lazy, and a `set_lazy_mirror(false)` from an eager caller would opt
    /// exactly the untested paths back out of it.
    pub fn set_lazy_mirror(&mut self, on: bool) {
        self.lazy_mirror = on || poison_absent_armed();
    }

    #[inline]
    pub fn is_lazy_mirror(&self) -> bool {
        self.lazy_mirror
    }

    /// Whether a resident op should SKIP its O(2ⁿ) CPU-mirror oracle.
    ///
    /// TIMING-ONLY, and this is [`GpuPipeline::restrict`]'s predicate specifically.
    /// A restrict deliberately does NOT go lazy: it collapses one whole dimension,
    /// so its output is SMALL (`rows` or `cols` against an O(rows·cols) input) and
    /// the lazy branch simply downloads it — there is nothing to win by dropping
    /// the mirror and a real hazard to create. Witness/forward ops use
    /// [`GpuPipeline::skip_witness_oracle`]; the O(2ⁿ) CRYPTO-side ext ops use
    /// [`GpuPipeline::skip_crypto_oracle`].
    #[inline]
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn skip_oracle(&self) -> bool {
        self.timing_only
    }

    /// Whether a CRYPTO-side EXT op — [`GpuPipeline::eq_ext_resident`],
    /// [`GpuPipeline::rlc_ext_resident`], [`GpuPipeline::lift_ext_resident`],
    /// [`GpuPipeline::product_sum`] — should skip its O(2ⁿ) CPU-mirror oracle.
    ///
    /// FLIPPED: `timing_only || lazy_mirror`. These four have real device kernels
    /// (`gpu_ntt::{eq_weights_ext_gpu, rlc_ext_gpu, lift_base_to_ext_gpu,
    /// product_sum_ext_gpu}`), so under `cuda_kernels` their outputs carry a
    /// DEVICE HANDLE and the O(2ⁿ) host eq-doubling / RLC / lift / fold is pure
    /// waste — a box profile at real 1B dims prices it at 1.30 s (`res.eq`) +
    /// 0.67 s (`res.rlc`) of the 5.5 s reduction chain. In lazy mode they now skip
    /// it, exactly as the witness ops do under [`GpuPipeline::skip_witness_oracle`].
    ///
    /// The four preconditions this flip waited on, and where each is discharged:
    ///
    /// 1. Every consumer reads the DEVICE HANDLE, never the mirror.
    ///    [`GpuPipeline::sumcheck_resident`] always did (device fold path).
    ///    [`GpuPipeline::sumcheck3_resident`] did NOT — it `req`d all three
    ///    mirrors, so `resident::reduce::hadamard_reduce` (eq + 2 lifts + degree-3
    ///    fold) would have panicked on the absent operands. That was the real
    ///    blocker; it now has cuda/gl2_sumcheck3.cu behind it. `product_sum` and
    ///    `rlc_ext_resident` take their device paths on resident operands too.
    /// 2. [`GpuPipeline::download_ext`] read the mirror unconditionally. It now
    ///    goes through [`GpuPipeline::materialize_ext`] — the ext twin of
    ///    [`GpuPipeline::materialize`] — which returns the mirror when there is
    ///    one and otherwise pays the D→H.
    /// 3. The outputs are marked `absent` (via [`GpuPipeline::out_absent`]) in
    ///    lazy mode on EVERY build, including the GPU-free one, so a host read
    ///    that is not routed through `materialize_ext`/`host_values_ext` fails at
    ///    laptop dims instead of proving the wrong statement at real dims.
    /// 4. Every device kernel must actually fire; a `None` fallthrough keeps
    ///    computing the host value — now reading operands through
    ///    [`GpuPipeline::host_values_ext`], so the fallthrough costs a bounded
    ///    D→H rather than panicking on an absent operand.
    ///
    /// Note the asymmetry with [`GpuPipeline::skip_oracle`] (restrict), which
    /// deliberately stays timing-only: a restrict's OUTPUT is small, so there is
    /// nothing to win by dropping its mirror. These four produce O(2ⁿ) operands.
    #[inline]
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn skip_crypto_oracle(&self) -> bool {
        self.timing_only || self.lazy_mirror
    }

    /// Whether a WITNESS/forward op should skip its O(2ⁿ) CPU-mirror oracle —
    /// true in either no-oracle mode. This is the predicate the in-field forward
    /// runs on: the GEMMs, casts, transposes, RoPE, the elementwise/norm/lookup
    /// ops. Under `lazy_mirror` those keep their result on the device and mark it
    /// `absent`; the prover materializes exactly the ones a reveal argument or a
    /// host-side frac genuinely needs.
    #[inline]
    #[cfg_attr(not(feature = "cuda_kernels"), allow(dead_code))]
    pub(crate) fn skip_witness_oracle(&self) -> bool {
        self.timing_only || self.lazy_mirror
    }

    /// The `absent` flag an op's output carries.
    ///
    /// # SEAM 19 (`TRAIN_PORT_PLAN.md` §1C), fixed here
    ///
    /// This used to be `self.lazy_mirror` alone, with the rationale "the timing
    /// path already emits empty mirrors and its callers stub around them". The
    /// second half of that was false, and the asymmetry it created is *why* zeros
    /// reach the provers on the timing path instead of a crash: an op that skips
    /// its oracle under `timing_only` emits an EMPTY mirror that is NOT marked
    /// absent, so [`DeviceResident::host_view`] returns `&[]` silently — and a
    /// downstream prover reads that as a legitimately empty tensor and proves a
    /// statement about nothing.
    ///
    /// The `absent` mark is the mechanism that makes the GPU-FREE suite emulate
    /// the box (`MEMORY: lazy-mirror-absent-gate`), so leaving the timing path
    /// outside it meant the one mode most likely to produce a silently-wrong
    /// proof was the one mode the mechanism did not cover. Both no-oracle modes
    /// now mark their outputs, so an unrouted host read fails LOUDLY at laptop
    /// dims in either.
    ///
    /// This is not a soundness change for the sound path (which refuses
    /// `ZKML_TIMING_ONLY` outright and materializes everything it reads under
    /// lazy). It is a change for the TIMING harnesses: a placeholder-fed device
    /// branch they used to read as `&[]` now panics with the buffer id.
    #[inline]
    fn out_absent(&self) -> bool {
        self.lazy_mirror || self.timing_only
    }

    /// Read an operand's host mirror where the op has NO device substitute — the
    /// values are genuinely needed on the host. Fails loudly on a lazy-absent
    /// operand: on hardware the mirror is empty there, and reading it would prove
    /// the wrong statement.
    ///
    /// Currently unused: the four crypto-side ext ops were its last callers, and
    /// they all have real device paths now (the degree-3 sum-check was the last
    /// one), so they read through [`GpuPipeline::host_values_ext`] instead — for
    /// an op that CAN reach the device, a fallthrough should cost a bounded D→H,
    /// not a panic. Kept as the correct accessor for the next op that genuinely
    /// has no device substitute.
    #[inline]
    #[track_caller]
    #[allow(dead_code)]
    fn req<'a, T>(d: &'a DeviceResident<T>, op: &'static str) -> &'a [T] {
        let v = d.backing.mirror_unchecked();
        assert!(
            !d.absent,
            "{op}: operand (id {}) has no host mirror under lazy-mirror mode and this \
             op needs real host values — materialize/hydrate it first.",
            d.id
        );
        assert!(!v.is_empty() || d.backing.len() == 0, "{op}: empty mirror");
        v
    }

    /// PER-CALL-SITE D→H attribution — the twin of the H→D [`UploadSite`]
    /// census, for the other direction.
    ///
    /// The aggregate `res.materialize` profile leaf says the run spent 132 s
    /// across 5 117 calls; it cannot say which of the ~140 direct call sites and
    /// ~20 `host_values` consumers those were, which is the only form of the
    /// answer that tells you whether the reveal is the cause. Rides the existing
    /// [`crate::profile::hist`] registry — label = the consumer's FILE, bucket =
    /// its LINE — so it is printed by every harness that already calls
    /// `print_hist`, and costs nothing unless `ZKML_PROFILE=1`.
    ///
    /// `work` is the buffer's INTENDED bytes, not the bytes a `cudaMemcpy`
    /// moved. That is deliberate and it is the same choice
    /// [`GpuPipeline::upload_census`] documents: on a GPU-free build the read is
    /// a `to_vec()` of the mirror rather than a transfer, but the DECISION to
    /// take host values of that buffer — the thing the diagnosis is about — is
    /// the same decision on both builds, so the census is readable on a laptop.
    /// It follows that the census counts CALLS the box would serve from
    /// `dl_cache` too; the ledger's `d2h` total is the figure for bytes that
    /// really crossed.
    #[inline]
    fn d2h_census(
        loc: &'static std::panic::Location<'static>,
        elems: usize,
        elem_bytes: usize,
    ) {
        crate::profile::hist(loc.file(), loc.line() as u64, (elems * elem_bytes) as u128);
    }

    /// D→H: obtain the TRUE host values of a resident base buffer. Returns the
    /// mirror when one is present (no transfer); otherwise reads the device
    /// buffer back and records the transfer — which is the reveal's own cost, the
    /// one the reveal-based sub-arguments already have to pay.
    ///
    /// This is what makes [`GpuPipeline::set_lazy_mirror`] sound: the prover skips
    /// the oracle everywhere and pays for exactly the values it actually needs.
    #[track_caller]
    pub fn materialize(&mut self, d: &DeviceResident<B>) -> Vec<B> {
        self.materialize_at(d, std::panic::Location::caller())
    }

    /// Names the origin of a lazy buffer; the lazy host-read line prints it.
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn mark_origin(&mut self, d: &DeviceResident<B>, tag: &'static str) {
        self.lazy_origin.insert(d.id, tag);
    }

    /// The counted line of a host read of an absent buffer under hiding (names and length only).
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn lazy_read_line(
        &self,
        d: &DeviceResident<B>,
        loc: &std::panic::Location<'_>,
        hiding: bool,
    ) -> Option<String> {
        if !(d.absent && hiding) {
            return None;
        }
        let o = self.lazy_origin.get(&d.id).copied().unwrap_or("other");
        Some(format!("[LAZY-HOSTREAD] site={}:{} bytes={} origin={o}", loc.file(), loc.line(), d.backing.len() * BASE_ELEM_BYTES))
    }

    /// [`GpuPipeline::materialize`] with the CONSUMER's location stated
    /// explicitly, so the wrappers that route a host read through it
    /// ([`GpuPipeline::host_values`], [`GpuPipeline::host_or_absent`]) can
    /// forward their own caller instead of charging every one of their ~20 call
    /// sites to the single line inside the wrapper.
    fn materialize_at(
        &mut self,
        d: &DeviceResident<B>,
        loc: &'static std::panic::Location<'static>,
    ) -> Vec<B> {
        let _g = crate::profile::scope("res.materialize");
        Self::d2h_census(loc, d.backing.len(), BASE_ELEM_BYTES);
        // A host read of an absent (lazy) buffer under hiding: 1 counted line, length only.
        #[cfg(feature = "cuda_kernels")]
        if let Some(l) = self.lazy_read_line(d, loc, crate::gpu1to1::fwd5::hiding_on()) {
            eprintln!("{l}");
        }
        let mirror = d.backing.mirror_unchecked();
        if !mirror.is_empty() {
            return crate::backend::conv_to_vec(mirror);
        }
        if d.backing.len() == 0 {
            return Vec::new();
        }
        #[cfg(feature = "cuda_kernels")]
        {
            // Several buffers are read more than once — `x2` by the MLP-half cast,
            // the frac, the residual, the bf16 `cast_reduce` reveal and the claim
            // lift; `gate` by the gather perm, the public lookup table and
            // `lookup_reduce`. Without this cache each of those is a separate D→H
            // of the same tensor. Keyed on the buffer id, which `Clone` preserves,
            // so the capture handed to the prover hits the forward's download.
            // Only ever populated for a genuinely device-only buffer, so the
            // non-lazy path neither pays nor grows.
            if let Some(v) = self.dl_cache.get(d.id, self.hiding) {
                return v;
            }
            if let Some(h) = d.backing.device_handle() {
                let twin = crate::gpu1to1_hook!(
                    K2,
                    "H34:k2.materialize",
                    crate::gpu1to1::k2::hook_materialize(&h, d.backing.len())
                );
                let hiding = self.hiding;
                let got = match twin {
                    Some(v) => Some(v),
                    None => h.download_u64().ok().map(|u| d2h_convert(u, hiding, crate::backend::conv_par_from())),
                };
                if let Some(v) = got {
                    self.ledger.record_d2h(v.len() * BASE_ELEM_BYTES);
                    self.dl_cache.put(d.id, &v, self.hiding, h.is_secret());
                    return v;
                }
            }
        }
        panic!(
            "materialize: buffer (id {}, len {}) has neither a host mirror nor a \
             readable device buffer — returning nothing here would silently prove \
             the wrong statement.",
            d.id,
            d.backing.len()
        );
    }

    /// Host values, or `None` when the buffer is a NO-ORACLE PLACEHOLDER that
    /// cannot be read back.
    ///
    /// SEAM 19's accessor for the TIMING harnesses. They read O(2ⁿ) buffers only
    /// to feed a correctness cross-check that the bench itself skips under
    /// `ZKML_TIMING_ONLY`, and before [`GpuPipeline::out_absent`] covered the
    /// timing path those reads came back as a silent `&[]`. `host_view` now
    /// panics there — correctly — so a harness that legitimately has nothing to
    /// read must say so, in the type, at the call site. `None` means "there is no
    /// value here"; it does not mean "the value is empty".
    ///
    /// Behaviour: mirror when there is one (no transfer); a D→H when the buffer
    /// is device-resident and readable (so LAZY mode gets the real values);
    /// `None` only for a placeholder with neither.
    #[track_caller]
    pub fn host_or_absent(&mut self, d: &DeviceResident<B>) -> Option<Vec<B>> {
        #[cfg(feature = "cuda_kernels")]
        let loc = std::panic::Location::caller();
        let mirror = d.backing.mirror_unchecked();
        if !mirror.is_empty() {
            // Lazy on a GPU-free build marks its outputs absent but the ops fell
            // through to the oracle, so a real mirror is authoritative.
            return Some(mirror.to_vec());
        }
        if !d.absent && d.backing.len() == 0 {
            // GENUINELY empty (a zero-length tensor), not a placeholder. The
            // `absent` test has to come first: a timing placeholder ALSO has
            // `backing.len() == 0`, and answering `Some(vec![])` for it would
            // re-create exactly the silent empty read seam 19 closes.
            return Some(Vec::new());
        }
        #[cfg(feature = "cuda_kernels")]
        if d.backing.device_handle().is_some() {
            return Some(self.materialize_at(d, loc));
        }
        None
    }

    /// The EXT twin of [`GpuPipeline::host_or_absent`].
    #[track_caller]
    pub fn host_or_absent_ext(&mut self, d: &DeviceResident<E>) -> Option<Vec<E>> {
        #[cfg(feature = "cuda_kernels")]
        let loc = std::panic::Location::caller();
        let mirror = d.backing.mirror_unchecked();
        if !mirror.is_empty() {
            return Some(mirror.to_vec());
        }
        if !d.absent && d.backing.len() == 0 {
            return Some(Vec::new());
        }
        #[cfg(feature = "cuda_kernels")]
        if d.backing.device_handle().is_some() {
            return Some(self.materialize_ext_at(d, loc));
        }
        None
    }

    /// The host values of a resident BASE buffer for an op that either has no
    /// device kernel and genuinely needs them (the dyadic cast quantize, the
    /// wide-exp table recombine, the base→ext lift) or whose device path fell
    /// through. Borrows the mirror when there is one — so the non-lazy path is
    /// unchanged, no copy — and pays the D→H only for a buffer that really is
    /// device-only. This is the "pay for exactly what you read" half of the
    /// lazy-mirror policy; the transfer lands in the ledger and in the
    /// `res.materialize` profile scope.
    ///
    /// Using it on every fallthrough is also what keeps the documented "degrades
    /// gracefully, never panics" behaviour true in lazy mode: a transient CUDA
    /// failure costs a transfer, not a 280-second run.
    #[track_caller]
    fn host_values<'a>(&mut self, d: &'a DeviceResident<B>, owned: &'a mut Vec<B>) -> &'a [B] {
        if d.absent {
            *owned = self.materialize_at(d, std::panic::Location::caller());
            return owned;
        }
        let v = d.backing.mirror_unchecked();
        // An unmarked buffer with no mirror is the timing path's empty output.
        // Returning it silently would compute on nothing.
        assert!(
            !v.is_empty() || d.backing.len() == 0,
            "host_values: buffer (id {}) has no host mirror and is not marked absent \
             (the timing path's empty output) — refusing to compute on nothing.",
            d.id
        );
        v
    }

    /// D→H: the TRUE host values of a resident EXTENSION buffer — the ext-side
    /// twin of [`GpuPipeline::materialize`], and precondition (2) of the
    /// [`GpuPipeline::skip_crypto_oracle`] flip: once the crypto-side ext ops
    /// (`eq` / `rlc` / `lift`) stop computing their O(2ⁿ) mirror, every host read
    /// of one of their outputs has to be able to reach the device.
    ///
    /// Returns the mirror when one is present (no transfer), which is the whole
    /// non-lazy path and the entire default GPU-free build. Otherwise reads the
    /// resident `2·n` interleaved-u64 buffer back and reassembles the GF(p²)
    /// elements — the same layout `register_ext` writes.
    #[track_caller]
    pub fn materialize_ext(&mut self, d: &DeviceResident<E>) -> Vec<E> {
        self.materialize_ext_at(d, std::panic::Location::caller())
    }

    /// [`GpuPipeline::materialize_ext`] with the consumer's location stated —
    /// the ext twin of [`GpuPipeline::materialize_at`].
    fn materialize_ext_at(
        &mut self,
        d: &DeviceResident<E>,
        loc: &'static std::panic::Location<'static>,
    ) -> Vec<E> {
        let _g = crate::profile::scope("res.materialize_ext");
        Self::d2h_census(loc, d.backing.len(), EXT_ELEM_BYTES);
        let mirror = d.backing.mirror_unchecked();
        if !mirror.is_empty() {
            return crate::backend::conv_to_vec(mirror);
        }
        if d.backing.len() == 0 {
            return Vec::new();
        }
        #[cfg(feature = "cuda_kernels")]
        {
            if let Some(h) = d.backing.device_handle() {
                if let Some(v) = crate::gpu1to1_hook!(
                    K2,
                    "k2.materialize_ext",
                    crate::gpu1to1::k2::hook_materialize_ext(&h, d.backing.len())
                ) {
                    self.ledger.record_d2h(d.backing.len() * EXT_ELEM_BYTES);
                    return v;
                }
                if let Ok(u) = h.download_u64() {
                    assert_eq!(u.len(), crate::goldilocks::EXT_DEGREE * d.backing.len(), "materialize_ext: ext buffer length");
                    self.ledger.record_d2h(d.backing.len() * EXT_ELEM_BYTES);
                    return crate::backend::conv_ext_from_u64(&u);
                }
            }
        }
        panic!(
            "materialize_ext: ext buffer (id {}, len {}) has neither a host mirror nor a \
             readable device buffer — returning nothing here would silently prove the \
             wrong statement.",
            d.id,
            d.backing.len()
        );
    }

    /// The host values of a resident EXT buffer for a crypto-side op whose device
    /// path fell through (an operand without a handle, a `None` from a kernel).
    /// Borrows the mirror when there is one — so the non-lazy path is unchanged,
    /// no copy — and pays the D→H only for a buffer that really is device-only.
    /// The ext twin of [`GpuPipeline::host_values`], and what keeps "degrades
    /// gracefully, never panics" true for the crypto side under the lazy flip.
    #[track_caller]
    fn host_values_ext<'a>(&mut self, d: &'a DeviceResident<E>, owned: &'a mut Vec<E>) -> &'a [E] {
        if d.absent {
            *owned = self.materialize_ext_at(d, std::panic::Location::caller());
            return owned;
        }
        let v = d.backing.mirror_unchecked();
        assert!(
            !v.is_empty() || d.backing.len() == 0,
            "host_values_ext: ext buffer (id {}) has no host mirror and is not marked \
             absent (the timing path's empty output) — refusing to compute on nothing.",
            d.id
        );
        v
    }

    /// The accumulated transfer ledger for this pipeline scope.
    pub fn ledger(&self) -> TransferLedger {
        self.ledger
    }

    fn fresh_id(&mut self) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    /// Record one H→D against its CALL SITE. `hit == true` means the registry
    /// served it and the bytes did NOT move.
    #[inline]
    fn census_record(&mut self, loc: &'static std::panic::Location<'static>, bytes: usize, hit: bool) {
        let e = self.upload_census.entry((loc.file(), loc.line())).or_default();
        if hit {
            e.hits += 1;
            e.hit_bytes += bytes;
        } else {
            e.calls += 1;
            e.bytes += bytes;
        }
    }

    /// PER-CALL-SITE H→D attribution, sorted by bytes actually moved, descending.
    ///
    /// The aggregate [`TransferLedger`] answers "how much crossed"; this answers
    /// "from which nine lines", which is the question the fix needed. It counts
    /// INTENDED transfers, so it is fully readable on a GPU-free host: the
    /// `back_base` call it accompanies is a `cudaMemcpy` under `cuda_kernels` and
    /// a `to_vec()` otherwise, but the decision to move the bytes — the thing
    /// being optimised — is the same decision either way.
    pub fn upload_census(&self) -> Vec<((&'static str, u32), UploadSite)> {
        let mut v: Vec<_> = self.upload_census.iter().map(|(k, s)| (*k, *s)).collect();
        v.sort_by_key(|(k, s)| (std::cmp::Reverse(s.bytes + s.hit_bytes), *k));
        v
    }

    /// Registry totals for this pipeline: `(distinct sites pinned, bytes pinned,
    /// hits served, bytes NOT moved because of a hit, invalidations)`.
    pub fn weight_cache_stats(&self) -> (usize, usize, usize, usize, u64) {
        let (hits, hit_bytes) = self
            .upload_census
            .values()
            .fold((0, 0), |(h, b), s| (h + s.hits, b + s.hit_bytes));
        (self.weight_cache.len(), self.weight_cache_bytes, hits, hit_bytes, self.weight_epoch)
    }

    /// H→D **ONCE**: upload a committed weight identified by its place in the
    /// model, or hand back the handle from the first time this step asked for it.
    ///
    /// This is the architecture's `Resident weight/master registry` — the thing
    /// `RESIDENT_PROVER_ARCH.md` asserted ("registered ONCE … and stay pinned")
    /// and the code did not do. [`GpuPipeline::upload_base`] has no cache at all,
    /// and it is called per weight per q-head per layer INSIDE the forward, which
    /// `derive_row_scales` runs twice per layer.
    ///
    /// `make` is a PRODUCER, not a buffer, and that is the point: on a hit it is
    /// never called, so the caller does not even materialise
    /// `scale::scaled_weight_field`'s fresh `Vec` — the allocation and the
    /// per-element `2^-s` multiply are saved along with the transfer.
    ///
    /// # The debug key check
    ///
    /// Under `debug_assertions` a hit STILL runs `make` and compares a content
    /// fingerprint, so the ordinary GPU-free test suite is a gate on the key
    /// being an honest identity. That makes the debug profile slower than no
    /// cache at all — deliberately. Correctness of the key is checked where the
    /// tests run; the transfer is saved where the prover runs.
    ///
    /// # Why it returns an `Arc` and not a `DeviceResident`
    ///
    /// `DeviceResident::clone` DEEP-COPIES the host mirror on both arms — the
    /// `Device` arm shares the `handle` through an `Arc` but still does
    /// `mirror: mirror.clone()`. A registry that handed out clones would hold one
    /// host copy per CONSUMER, i.e. it would multiply host memory in exchange for
    /// saving bus traffic, which at real 1B dims is 128 MiB per MLP weight per
    /// reader. The registry therefore hands out a shared handle; `&*h` and
    /// deref-coercion make it a drop-in at every consumer.
    #[track_caller]
    pub fn upload_weight(
        &mut self,
        site: WeightSite,
        make: impl FnOnce() -> Vec<B>,
    ) -> std::sync::Arc<DeviceResident<B>> {
        let loc = std::panic::Location::caller();
        if let Some(d) = self.weight_cache.get(&site).cloned() {
            let bytes = d.len() * BASE_ELEM_BYTES;
            self.census_record(loc, bytes, true);
            #[cfg(debug_assertions)]
            {
                let fresh = make();
                let want = self.weight_fp.get(&site).copied();
                assert_eq!(
                    Some(weight_fingerprint(&fresh)),
                    want,
                    "WEIGHT REGISTRY KEY IS NOT AN IDENTITY: {site:?} (from {}:{}) was pinned \
                     with different CONTENT than the producer now yields. Either the key is \
                     missing a coordinate (two distinct tensors collide on it), or the weight \
                     was mutated in place without GpuPipeline::invalidate_weights() — which is \
                     exactly the SGD-step hazard, and would otherwise prove the PREVIOUS step's \
                     model with this step's transcript.",
                    loc.file(),
                    loc.line(),
                );
                assert_eq!(
                    fresh.len(),
                    d.len(),
                    "WEIGHT REGISTRY KEY IS NOT AN IDENTITY: {site:?} length moved"
                );
            }
            return d;
        }
        let host = make();
        let bytes = host.len() * BASE_ELEM_BYTES;
        let _g = crate::profile::scope("res.upload");
        self.ledger.record_h2d(bytes);
        self.census_record(loc, bytes, false);
        let id = self.fresh_id();
        // The fingerprint is taken BEFORE the move, because the move is the
        // point: `back_base_owned` hands the producer's buffer straight to the
        // mirror instead of copying it (`5d3811f`), and every producer here
        // returns a fresh temporary that would otherwise be held twice.
        #[cfg(debug_assertions)]
        let fp = weight_fingerprint(&host);
        let d = std::sync::Arc::new(DeviceResident {
            backing: back_base_owned(host, self.hiding),
            residency: Residency::Device,
            id,
            absent: false,
        });
        // The cap is a HOST-RAM seatbelt, not a policy: past it the weight is
        // uploaded and used exactly as before, it is simply not retained. The
        // registry is a per-STEP pin, and on the GPU-free build the thing it pins
        // is host RAM — which is the binding constraint on the box, not VRAM.
        if self.weight_cache_bytes + bytes <= WEIGHT_CACHE_MAX_BYTES {
            #[cfg(debug_assertions)]
            self.weight_fp.insert(site, fp);
            self.weight_cache.insert(site, d.clone());
            self.weight_cache_bytes += bytes;
        }
        d
    }

    /// Seed `site` in the weight registry from an already-resident handle (zero copy,
    /// zero H2D, zero extra VRAM). Only active when the witness oracle is skipped and
    /// `r` physically resides on the device; preserves `r.id` for `weight_leaf` memo hits.
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn seed_weight_from_resident(&mut self, site: WeightSite, r: &DeviceResident<B>) {
        if !self.skip_witness_oracle() {
            return;
        }
        if let Backing::Device { handle, mirror } = &r.backing {
            let d = std::sync::Arc::new(DeviceResident {
                backing: Backing::Device { handle: handle.clone(), mirror: Vec::new() },
                residency: Residency::Device,
                id: r.id,
                absent: true,
            });
            #[cfg(debug_assertions)]
            if !mirror.is_empty() {
                self.weight_fp.insert(site, weight_fingerprint(mirror));
            }
            let _ = mirror;
            self.weight_cache.insert(site, d);
        }
    }

    /// Pre-populate the `weight_leaf` memo for a resident buffer id (used after
    /// `invalidate_weights` when reusing a verified committed weight handle).
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn seed_weight_leaf(&mut self, d: &DeviceResident<B>, reading: crate::scale::LeafReading) {
        self.weight_leaf.insert(d.id(), reading);
    }

    /// Which MODEL layer local index 0 of the running forward is. Returns the
    /// PREVIOUS value so the caller can restore it — the forward nests (the
    /// row-scale derivation re-enters `run_forward_layers` from inside its own
    /// per-layer loop), and a base that is set and not restored is the same
    /// cross-layer collision the base exists to prevent.
    pub fn set_weight_site_layer(&mut self, layer: usize) -> usize {
        std::mem::replace(&mut self.weight_site_layer, layer)
    }

    /// The current model-layer base — see [`GpuPipeline::set_weight_site_layer`].
    /// The pinned device copy of a weight site, if it was uploaded (no upload,
    /// no counting): the forward module reads the weights the F0 pass pinned.
    pub fn cached_weight(&self, site: WeightSite) -> Option<std::sync::Arc<DeviceResident<B>>> {
        self.weight_cache.get(&site).cloned()
    }

    #[inline]
    pub fn weight_site_layer(&self) -> usize {
        self.weight_site_layer
    }

    /// DROP every pinned weight. **A training loop MUST call this after every
    /// optimizer step**, and `prove_train_step_sound` does.
    ///
    /// The architecture document's "registered ONCE at load and stay pinned
    /// across all steps/tokens" is true for inference and FALSE for training: the
    /// masters move every step, so a registry that survived one would silently
    /// feed the previous step's weights to this step's forward. Nothing else in
    /// the tree would catch that — the proof would verify, against the wrong
    /// model. The gate that does catch it is
    /// `a_registry_that_outlives_an_optimizer_step_serves_the_previous_steps_weights`.
    pub fn invalidate_weights(&mut self) {
        self.weight_cache.clear();
        self.weight_cache_bytes = 0;
        self.weight_epoch += 1;
        #[cfg(debug_assertions)]
        self.weight_fp.clear();
        // Ids are never reused, so a stale `b_small` entry is unreachable rather
        // than wrong — this is a memory release, not a correctness fix. It is
        // here because the buffers it mirrors are released on the line above.
        self.b_small.clear();
        self.b_small_bytes = 0;
        self.b_small_seen.clear();
        // Same argument, same line of reasoning: `weight_leaf` is keyed by a
        // never-reused id, so a survivor would be unreachable rather than wrong.
        // Cleared here anyway because a training step that replaced its masters
        // must not leave the PREVIOUS step's readings in a map named after the
        // weights — and because "the lifetime hook drops the entry" is a
        // statement a gate can make, while "it would have been unreachable" is
        // not.
        self.weight_leaf.clear();
    }

    // Secret weights subset: zeroed on drop via SecretVec (no heap residue).
    fn leaf_reading_dedup(vals: &[B]) -> Option<crate::scale::LeafReading> {
        use rayon::prelude::*;
        use zkml_reduction::wipe::SecretVec;
        const CAP: usize = 512;
        const SLOTS: usize = 1024;
        const MASK: usize = SLOTS - 1;
        if vals.len() < (1 << 16) {
            return crate::scale::leaf_frac_and_mantissa_bits(vals);
        }
        struct StackWipe([u64; SLOTS]);
        impl Drop for StackWipe {
            fn drop(&mut self) {
                for x in self.0.iter_mut() {
                    // SAFETY: valid aligned slot in stack array.
                    unsafe { std::ptr::write_volatile(x, 0) };
                }
                std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
            }
        }
        let chunks: Option<Vec<SecretVec<B>>> = vals
            .par_chunks(1 << 16)
            .map(|ch| {
                let mut keys = StackWipe([u64::MAX; SLOTS]);
                let mut uniq = SecretVec::with_capacity(CAP);
                for &v in ch {
                    let k = v.0.0[0];
                    if k == u64::MAX {
                        return None;
                    }
                    let mut idx = (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize;
                    loop {
                        let cur = keys.0[idx];
                        if cur == k {
                            break;
                        }
                        if cur == u64::MAX {
                            if uniq.len() >= CAP {
                                return None;
                            }
                            keys.0[idx] = k;
                            uniq.push(v);
                            break;
                        }
                        idx = (idx + 1) & MASK;
                    }
                }
                Some(uniq)
            })
            .collect();
        let Some(parts) = chunks else {
            return crate::scale::leaf_frac_and_mantissa_bits(vals);
        };
        let mut keys = StackWipe([u64::MAX; SLOTS]);
        let mut merged = SecretVec::with_capacity(CAP);
        for part in parts {
            for &v in part.iter() {
                let k = v.0.0[0];
                let mut idx = (k.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 54) as usize;
                loop {
                    let cur = keys.0[idx];
                    if cur == k {
                        break;
                    }
                    if cur == u64::MAX {
                        if merged.len() >= CAP {
                            return crate::scale::leaf_frac_and_mantissa_bits(vals);
                        }
                        keys.0[idx] = k;
                        merged.push(v);
                        break;
                    }
                    idx = (idx + 1) & MASK;
                }
            }
        }
        crate::scale::leaf_frac_and_mantissa_bits(&merged)
    }

    /// **`leaf_frac_and_mantissa_bits` OF A PINNED WEIGHT, COMPUTED ONCE.**
    ///
    /// The MLP half reads the leaf frac (and the wall-#7 guard's mantissa width)
    /// of `Wgate`, `Wup` and `Wdown` on every forward. At real 1B widths that is
    /// `3 · d_model · d_ff = 50.3 M` elements per layer, **805 M per L=16
    /// forward**, flat in sequence length — the single largest host scan in the
    /// forward (`docs/findings/gpu-forward-residency-plan-2026-09-23.md` §3.4).
    /// It is a function of the CHECKPOINT ALONE, and the checkpoint does not
    /// move between the tokens of one generation.
    ///
    /// # What it does and does NOT buy — say it here, not in a headline
    ///
    /// **Nothing inside one forward.** Each of the three tensors is read exactly
    /// once per forward (the two sites are `fwd.mlp.wleaf` in
    /// `resident::model::faithful_inference`), so a process that runs ONE
    /// forward pays the full 805 M with this memo or without it. The
    /// speculative acceptor is exactly that process — `ZKML_ACCEPT_ONLY` returns
    /// after one `forward_logits`, and `scripts/chat_prove.sh` re-EXECS the
    /// binary per round, so not even the process survives a round.
    ///
    /// **`(n-1)/n` of it across a generation.** `resident::model::sound::
    /// generate_greedily` builds ONE pipeline and runs one forward per token on
    /// it; the weights reach the MLP through [`GpuPipeline::upload_weight`]'s
    /// registry, so the SAME `DeviceResident` — the same `id` — is read at every
    /// step. A 21-token response therefore pays 805 M once instead of 16.9 G.
    ///
    /// # Why the key cannot be wrong
    ///
    /// `id` comes from [`GpuPipeline::fresh_id`], a monotonic per-pipeline
    /// counter that is never reset and never reused, and a `DeviceResident`'s
    /// contents are immutable once built — so a hit is literally the same
    /// buffer. That is strictly stronger than [`WeightSite`], which is a
    /// SEMANTIC key and needs its debug fingerprint to defend "layer 0's weights
    /// served to layer 7"; two distinct tensors cannot collide on an id at all.
    /// The map lives on the pipeline and not in a static for the same reason:
    /// ids are unique *per pipeline*, so a process-global map keyed by id would
    /// be exactly the collision this one cannot have.
    ///
    /// Admits on FIRST sight, unlike [`GpuPipeline::b_small_ints`]. That memo
    /// refuses first sight because its entries are the size of the operand and
    /// per-call activation temporaries would fill the cap; these entries are 8
    /// bytes and the only caller hands it registry-pinned weights, so the
    /// second-sight rule would buy nothing and cost the first generation step.
    ///
    /// Under `debug_assertions` a hit STILL rescans and compares, so the
    /// ordinary GPU-free suite is the gate on all of the above — the same trade
    /// [`GpuPipeline::upload_weight`] makes, and for the same reason.
    ///
    /// `None` for exactly the buffers `scale::leaf_frac_and_mantissa_bits`
    /// refuses; a refusal is never cached, so a caller that panics on `None`
    /// (every caller does) is exactly as fail-closed as before.
    pub fn weight_leaf(&mut self, d: &DeviceResident<B>) -> Option<crate::scale::LeafReading> {
        // `.copied()` ends the borrow of `self.weight_leaf` at the scrutinee, the
        // way `b_small_ints` ends its own with `.cloned()`; the hit counter is a
        // sibling field and the block writes it.
        if let Some(hit) = self.weight_leaf.get(&d.id()).copied() {
            self.weight_leaf_hits += 1;
            #[cfg(debug_assertions)]
            if !d.backing.mirror_unchecked().is_empty() {
                assert_eq!(
                    crate::scale::leaf_frac_and_mantissa_bits(d.host_view()),
                    Some(hit),
                    "WEIGHT LEAF MEMO KEY IS NOT AN IDENTITY: resident id {} was read with \
                     different CONTENT than it now holds. Either two distinct weights collided \
                     on a resident id, or a resident buffer was mutated in place — either of \
                     which declares the WRONG EXPONENT for this tensor, and a declared exponent \
                     is in the transcript.",
                    d.id()
                );
            }
            return Some(hit);
        }
        // KEYED, because this is how the saving is read off a `ZKML_PROFILE=1`
        // run and `zkml-reduction/src/scale.rs` carries no profile key at all —
        // the scan it replaces lands in the 38.8 % unkeyed residue today
        // (`gpu-forward-residency-plan-2026-09-23.md` §5.2). A leaf, not a
        // scope: it nests inside no other `hst.*`/`res.*` key.
        let read = crate::profile::timed("hst.weight_leaf", || {
            Self::leaf_reading_dedup(d.host_view())
        })?;
        self.weight_leaf.insert(d.id(), read);
        Some(read)
    }

    /// `(entries live, hits served)` for [`GpuPipeline::weight_leaf`]. The memo
    /// is otherwise invisible — it returns the same value either way, which is
    /// the point — so this is what a gate reads.
    pub fn weight_leaf_stats(&self) -> (usize, usize) {
        (self.weight_leaf.len(), self.weight_leaf_hits)
    }

    /// **LEVER A — `to_small_ints(B)`, COMPUTED ONCE PER OPERAND.**
    ///
    /// `matmul_int` recovers B's dyadic grid with a full O(|B|) pass on EVERY
    /// call, and B is the WEIGHT: 16.78 M elements for one MLP projection, 268 M
    /// for the unembedding. Nothing about it depends on A, so at `n_i = 1` — a
    /// decode STEP — that scan IS the GEMM (`kv-cache-generation-built.md` §6.2).
    /// The whole generation loop runs on ONE pipeline
    /// (`resident::model::sound::generate_greedily`) and the weights reach the
    /// GEMM through [`GpuPipeline::upload_weight`]'s registry (and the
    /// unembedding through one `upload_base` hoisted out of the loop), so the
    /// SAME `DeviceResident` — the same `id` — is the B operand of every forward.
    ///
    /// # Why the key is an identity, and why the memo cannot be mis-keyed
    ///
    /// `id` comes from [`GpuPipeline::fresh_id`], a monotonic per-pipeline
    /// counter that is never reset and never reused; two distinct
    /// `DeviceResident`s cannot collide on it, and a `DeviceResident`'s contents
    /// are immutable once built. So a hit is literally the same buffer — this is
    /// a STRONGER key than [`WeightSite`], which is a semantic key and needs its
    /// debug fingerprint to defend a mis-threaded layer index ("`l_idx` alone
    /// would key every layer as layer 0 and the registry would serve layer 0's
    /// weights to layer 7"). That hazard is not reachable here, and the
    /// `debug_assertions` re-derivation below is what keeps the claim honest
    /// rather than asserted: every hit in a debug build recomputes the scan and
    /// compares it, so the ordinary GPU-free suite is the gate.
    ///
    /// Returns `None` when the operand is not retained — first sight, past the
    /// cap, or off the small-int grid — and the caller then does exactly what it
    /// did before.
    fn b_small_ints(
        &mut self,
        id: u64,
        vals: &[B],
    ) -> Option<std::sync::Arc<(Vec<i64>, u64, u32)>> {
        if let Some(hit) = self.b_small.get(&id).cloned() {
            #[cfg(debug_assertions)]
            assert!(
                crate::matmul::to_small_ints(vals).as_ref() == Some(&*hit),
                "WITNESS-GEMM SMALL-INT CACHE KEY IS NOT AN IDENTITY: resident id {id} was \
                 memoised with different CONTENT than it now holds. Either two distinct \
                 operands collided on a resident id, or a resident buffer was mutated in \
                 place — either of which would compute this GEMM against the WRONG WEIGHT."
            );
            return Some(hit);
        }
        // FIRST SIGHT: do not retain. A per-call temporary (every activation
        // operand in the forward) is never seen again, so retaining on first
        // sight would fill the cap with buffers that can never be hit.
        if self.b_small_seen.insert(id) {
            return None;
        }
        // HISTOGRAM, not a leaf: a `res.*` scope nested inside `res.witness_gemm`
        // would double-count against the leaf partition. `work` carries
        // NANOSECONDS, `bucket` the element count's log2 — so the report says how
        // much scan the hoist removed, and at which operand size.
        let t = std::time::Instant::now();
        let small = crate::matmul::to_small_ints(vals)?;
        crate::profile::hist(
            "gemm.bscan.ns [bucket=log2(elems), work=ns]",
            vals.len().trailing_zeros() as u64,
            t.elapsed().as_nanos(),
        );
        let bytes = small.0.len() * std::mem::size_of::<i64>();
        if self.b_small_bytes + bytes > B_SMALL_MAX_BYTES {
            return None;
        }
        let arc = std::sync::Arc::new(small);
        self.b_small.insert(id, arc.clone());
        self.b_small_bytes += bytes;
        Some(arc)
    }

    /// `(operands memoised, bytes held)` in the witness-GEMM small-int cache.
    pub fn b_small_stats(&self) -> (usize, usize) {
        (self.b_small.len(), self.b_small_bytes)
    }

    /// H→D: upload a base-field buffer (a committed weight / master) and keep it
    /// resident. This is the ONE big upload a resident pipeline pays; every
    /// downstream restrict against it moves only the small eq-vector. Under
    /// `cuda_kernels` this is where the weight actually lands on the GPU and stays
    /// pinned (the base registry); on the laptop it is the mirror.
    ///
    /// **It is NOT "once" unless the caller uses
    /// [`GpuPipeline::upload_weight`].** This entry point has no cache: every
    /// call is a fresh `cudaMalloc` + a full H→D of `host`, and the model
    /// weights reach it through freshly-materialised temporaries
    /// (`scale::scaled_weight_field` returns a new `Vec` per call) from inside
    /// the forward, which `derive_row_scales` runs twice per layer. See
    /// [`GpuPipeline::upload_weight`] for the registry that makes the
    /// architecture's "registered once and pinned" invariant true, and
    /// [`GpuPipeline::upload_census`] for the per-call-site attribution that
    /// showed it was not.
    #[track_caller]
    pub fn upload_base(&mut self, host: &[B]) -> DeviceResident<B> {
        let absent = false;
        let _g = crate::profile::scope("res.upload");
        let bytes = host.len() * BASE_ELEM_BYTES;
        self.ledger.record_h2d(bytes);
        self.census_record(std::panic::Location::caller(), bytes, false);
        let id = self.fresh_id();
        DeviceResident { backing: back_base(host, self.hiding), residency: Residency::Device, id, absent }
    }

    /// Like [`Self::upload_base`], but omits the host mirror copy when `out_absent()`
    /// is active (device-only resident activation input, avoiding 64 MiB host clone+scrub).
    #[track_caller]
    pub fn upload_base_lazy(&mut self, host: &[B]) -> DeviceResident<B> {
        #[cfg(feature = "cuda_kernels")]
        if self.out_absent() {
            let _g = crate::profile::scope("res.upload");
            let bytes = host.len() * BASE_ELEM_BYTES;
            self.ledger.record_h2d(bytes);
            self.census_record(std::panic::Location::caller(), bytes, false);
            let id = self.fresh_id();
            if let Ok(m) = crate::gpu1to1::k2::xfer::adopt(host) {
                return DeviceResident {
                    backing: Backing::Device { handle: std::sync::Arc::new(m), mirror: Vec::new() },
                    residency: Residency::Device,
                    id,
                    absent: true,
                };
            }
            return DeviceResident { backing: back_base(host, self.hiding), residency: Residency::Device, id, absent: false };
        }
        self.upload_base(host)
    }

    /// Put a released buffer back on the device (same id and values; the ledger
    /// counts the upload). A buffer that is on the device already is kept.
    #[cfg(feature = "cuda_kernels")]
    pub fn restore_device(&mut self, r: &mut DeviceResident<B>) {
        if let Backing::Host(_) = &r.backing {
            let Backing::Host(host) = std::mem::replace(&mut r.backing, Backing::Host(Vec::new())) else { unreachable!() };
            if r.absent {
                r.backing = Backing::Host(host);
                return;
            }
            let id = r.id;
            *r = self.upload_base_owned(host);
            r.id = id;
        }
    }

    /// [`Self::restore_device`] using a caller-owned pre-sized `SecretVec<u64>` staging
    /// buffer to avoid per-matrix `Vec<u64>` allocations and page-fault storms across
    /// a layer's 83 committed weight matrices. Under hiding, scrubs the used prefix
    /// immediately after H2D (and `SecretVec` scrubs full capacity on drop/unwind).
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn restore_device_with_scratch(
        &mut self,
        r: &mut DeviceResident<B>,
        scratch: &mut zkml_reduction::wipe::SecretVec<u64>,
    ) {
        if let Backing::Host(_) = &r.backing {
            let Backing::Host(host) = std::mem::replace(&mut r.backing, Backing::Host(Vec::new())) else { unreachable!() };
            if r.absent {
                r.backing = Backing::Host(host);
                return;
            }
            let id = r.id;
            let n = host.len();
            assert!(
                scratch.len() >= n,
                "restore_device_with_scratch: scratch len {} < host len {n}",
                scratch.len()
            );
            let _g = crate::profile::scope("res.upload");
            self.ledger.record_h2d(n * BASE_ELEM_BYTES);
            conv_to_u64_into(&host, &mut scratch[..n]);
            let m = crate::gpu_ntt::GpuMatrix::register(&scratch[..n]);
            if self.hiding {
                scrub_plain(&mut scratch[..n]);
            }
            let backing = match m {
                Some(m) => Backing::Device { handle: std::sync::Arc::new(m), mirror: host },
                None => Backing::Host(host),
            };
            *r = DeviceResident { backing, residency: Residency::Device, id, absent: false };
        }
    }

    /// Batch-restore all host-only resident weights of a layer in one contiguous device slab
    /// through the persistent double-buffered pinned transfer ring (`k2::xfer::adopt_batch`).
    /// Falls back to [`Self::restore_device_with_scratch`] if the pinned path errors.
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn restore_device_batch(&mut self, items: &mut [&mut DeviceResident<B>]) {
        let mut idxs: Vec<usize> = Vec::with_capacity(items.len());
        let mut total_elems: usize = 0;
        let mut max_len: usize = 0;
        for (i, r) in items.iter().enumerate() {
            if !r.on_device() && !r.is_absent() {
                let n = r.len();
                if n > 0 {
                    idxs.push(i);
                    total_elems += n;
                    max_len = max_len.max(n);
                }
            }
        }
        if idxs.is_empty() {
            return;
        }
        let _g = crate::profile::scope("res.upload");
        let slices: Vec<&[B]> = idxs
            .iter()
            .filter_map(|&i| match &items[i].backing {
                Backing::Host(h) => Some(h.as_slice()),
                Backing::Device { .. } => None,
            })
            .collect();
        if slices.len() == idxs.len() {
            if let Ok(mats) = crate::gpu1to1::k2::xfer::adopt_batch(&slices) {
                self.ledger.record_h2d(total_elems * BASE_ELEM_BYTES);
                for (idx, m) in idxs.into_iter().zip(mats.into_iter()) {
                    let r = &mut *items[idx];
                    let Backing::Host(host) = std::mem::replace(&mut r.backing, Backing::Host(Vec::new())) else {
                        unreachable!()
                    };
                    let id = r.id;
                    *r = DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(m), mirror: host },
                        residency: Residency::Device,
                        id,
                        absent: false,
                    };
                }
                return;
            }
        }
        let mut scratch = zkml_reduction::wipe::SecretVec::new(vec![0u64; max_len]);
        for idx in idxs {
            self.restore_device_with_scratch(items[idx], &mut scratch);
        }
    }

    /// [`Self::upload_base`], but the caller HANDS THE BUFFER OVER.
    ///
    /// The host mirror is a full copy on both builds (see [`back_base_owned`]),
    /// so `upload_base(&v)` followed by dropping `v` holds the same 2^n elements
    /// twice for the length of the borrow. Where the host buffer is dead after
    /// the upload, this moves it into the mirror instead. Read it back with
    /// [`DeviceResident::host_view`] if a later step still needs the values —
    /// that is a borrow of the mirror, not a third copy.
    ///
    /// Identical resident buffer, identical ledger bytes, identical arithmetic
    /// downstream: the vector is moved, not transformed.
    pub fn upload_base_owned(&mut self, host: Vec<B>) -> DeviceResident<B> {
        let absent = false;
        let _g = crate::profile::scope("res.upload");
        self.ledger.record_h2d(host.len() * BASE_ELEM_BYTES);
        let id = self.fresh_id();
        DeviceResident { backing: back_base_owned(host, self.hiding), residency: Residency::Device, id, absent }
    }

    /// H→D: upload an already-extension operand and keep it resident. Stage 3:
    /// under `cuda_kernels` this lands on the GPU (`back_ext`) so a resident
    /// sum-check consumes it in place; the default build keeps the mirror.
    pub fn upload_ext(&mut self, host: &[E]) -> DeviceResident<E> {
        let absent = false;
        // KEYED (M0 instrumentation): this recorded ledger bytes but no time, so
        // ext-operand PCIe was invisible next to `res.upload`'s base-operand PCIe.
        let _g = crate::profile::scope("res.upload_ext");
        self.ledger.record_h2d(host.len() * EXT_ELEM_BYTES);
        let id = self.fresh_id();
        DeviceResident { backing: back_ext(host), residency: Residency::Device, id, absent }
    }

    /// Build a sparse extension-field buffer of length `1 << n_vars` directly on device
    /// (zero-filled + `entries` scattered via H2D memcpy), avoiding a 200+ MiB host alloc
    /// and upload for boolean-point `eq` weights.
    pub fn sparse_ext_resident(&mut self, n_vars: usize, entries: &[(usize, E)]) -> DeviceResident<E> {
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.upload_ext");
        let n_elems = 1usize << n_vars;
        self.ledger.record_h2d(entries.len() * EXT_ELEM_BYTES);
        #[cfg(feature = "cuda_kernels")]
        {
            if let Some(gm) = crate::gpu_ntt::GpuMatrix::register_sparse_ext(n_elems, entries) {
                let skip = self.skip_crypto_oracle();
                let mirror = if skip {
                    Vec::new()
                } else {
                    let mut w = vec![E::zero(); n_elems];
                    for &(idx, v) in entries {
                        w[idx] = v;
                    }
                    w
                };
                let id = self.fresh_id();
                return DeviceResident {
                    backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror },
                    residency: Residency::Device,
                    id,
                    absent,
                };
            }
        }
        let mut w = vec![E::zero(); n_elems];
        for &(idx, v) in entries {
            w[idx] = v;
        }
        let id = self.fresh_id();
        DeviceResident { backing: Backing::Host(w), residency: Residency::Device, id, absent }
    }

    /// On-device base×ext GEMV (the `gl2_restrict` workhorse): restrict a resident
    /// base matrix `m` (rows×cols, row-major) by a SMALL host eq-vector, producing
    /// a resident ext operand. Only `eq` crosses H→D; the O(2ⁿ) result STAYS on the
    /// device (no D→H) so it can feed the next op directly.
    ///
    /// `collapse_rows`: `out[c]=Σ_r eq[r]·m[r][c]` (len cols); else
    /// `out[r]=Σ_c eq[c]·m[r][c]` (len rows). Numerically identical to
    /// `sumcheck_ext::restrict_base_by_ext` (same reduction), so results are
    /// bit-exact with the production path.
    pub fn restrict(
        &mut self,
        m: &DeviceResident<B>,
        eq: &[E],
        rows: usize,
        cols: usize,
        collapse_rows: bool,
    ) -> DeviceResident<E> {
        let absent = false;
        let _g = crate::profile::scope("res.restrict");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.restrict");
        assert_eq!(m.len(), rows * cols, "restrict shape must match resident buffer");
        assert_eq!(eq.len(), if collapse_rows { rows } else { cols }, "eq length");
        // Only the small eq-vector transfers H→D; the base matrix is already
        // resident and the ext result never comes back.
        self.ledger.record_h2d(eq.len() * EXT_ELEM_BYTES);
        // The mirror is always computed as the bit-exact oracle (the value the
        // transcript would absorb). Stage 3: under `cuda_kernels`, if `m` is truly
        // device-resident, ALSO run the device-to-device restrict against its
        // resident buffer and keep the O(2ⁿ) result on the GPU (`Backing::Device`)
        // so the next resident op (sum-check) consumes it without a host round-trip.
        // No-mirror TIMING path (box-only): when the input is resident, skip the
        // O(2ⁿ) `restrict_base_by_ext` oracle and restrict against the device
        // buffer alone (empty mirror). Degrades gracefully (falls through if the
        // input isn't resident), sound once every op honors timing_only.
        #[cfg(feature = "cuda_kernels")]
        if self.skip_oracle() {
            if let Some(h) = m.backing.device_handle() {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::restrict_resident_dev_single(&h, eq, rows, cols, collapse_rows)) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        // LAZY-MIRROR path: `m` is a witness buffer the forward left on the device
        // with no mirror, so the host `restrict_base_by_ext` oracle below has
        // nothing to read. Restrict on the device and bring the RESULT back — which
        // is cheap and bounded: a restrict collapses a whole dimension, so the
        // output is `rows` or `cols` elements against an O(rows·cols) input. That
        // keeps the entire CRYPTO side (sum-check operands, claim batching) mirrored
        // and untouched by the lazy policy — which is why lazy mode is sound even
        // though the ext ops still compute their mirrors. (The ext ops DO have
        // device paths now — `eq_ext_resident` / `rlc_ext_resident` /
        // `lift_ext_resident` / `product_sum` — but they run them ALONGSIDE the
        // mirror, for residency, not instead of it: see `skip_crypto_oracle`.)
        #[cfg(feature = "cuda_kernels")]
        if self.lazy_mirror {
            if let Some(h) = m.backing.device_handle() {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::restrict_resident_dev_single(&h, eq, rows, cols, collapse_rows)) {
                    _dp.hit();
                    let n_out = if collapse_rows { cols } else { rows };
                    let u = gm.download_u64().expect("restrict: D→H of the ext result");
                    assert_eq!(u.len(), crate::goldilocks::EXT_DEGREE * n_out, "restrict: ext result length");
                    let mirror: Vec<E> = crate::backend::conv_ext_from_u64(&u);
                    self.ledger.record_d2h(n_out * EXT_ELEM_BYTES);
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror },
                        residency: Residency::Device,
                        id,
                        absent: false,
                    };
                }
            }
        }
        let out =
            {
            let mut om = Vec::new();
            restrict_base_by_ext(self.host_values(m, &mut om), eq, rows, cols, collapse_rows)
        };
        let id = self.fresh_id();
        #[cfg(feature = "cuda_kernels")]
        {
            if let Some(h) = m.backing.device_handle() {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::restrict_resident_dev_single(&h, eq, rows, cols, collapse_rows)) {
                    _dp.hit();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: out },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    /// Device-only [`Self::restrict`] for callers whose output feeds GPU reductions
    /// (`sumcheck_*`, `product_sum`) and never reads the host mirror directly: under
    /// `lazy_mirror` skips the per-call D2H + `conv_ext_from_u64` copy (`absent: true`).
    pub fn restrict_dev(
        &mut self,
        m: &DeviceResident<B>,
        eq: &[E],
        rows: usize,
        cols: usize,
        collapse_rows: bool,
    ) -> DeviceResident<E> {
        #[cfg(feature = "cuda_kernels")]
        if self.lazy_mirror {
            if let Some(h) = m.backing.device_handle() {
                let _g = crate::profile::scope("res.restrict");
                let mut _dp = crate::gpu_dispatch::Probe::new("res.restrict");
                assert_eq!(m.len(), rows * cols, "restrict shape must match resident buffer");
                assert_eq!(eq.len(), if collapse_rows { rows } else { cols }, "eq length");
                self.ledger.record_h2d(eq.len() * EXT_ELEM_BYTES);
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::restrict_resident_dev_single(&h, eq, rows, cols, collapse_rows)) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent: true,
                    };
                }
            }
        }
        self.restrict(m, eq, rows, cols, collapse_rows)
    }

    /// Like [`restrict_dev`], but builds `eq(point, .)` on device from the small public point.
    pub fn restrict_dev_point(
        &mut self,
        m: &DeviceResident<B>,
        point: &[E],
        rows: usize,
        cols: usize,
        collapse_rows: bool,
    ) -> DeviceResident<E> {
        #[cfg(feature = "cuda_kernels")]
        if self.lazy_mirror {
            if let Some(h) = m.backing.device_handle() {
                let _g = crate::profile::scope("res.restrict");
                let mut _dp = crate::gpu_dispatch::Probe::new("res.restrict");
                let n_eq = if collapse_rows { rows } else { cols };
                assert_eq!(m.len(), rows * cols, "restrict shape must match resident buffer");
                assert_eq!(1usize << point.len(), n_eq, "point length");
                self.ledger.record_h2d(point.len() * EXT_ELEM_BYTES);
                if let Some(gm) =
                    _dp.attempt(crate::gpu_ntt::restrict_resident_dev_point(&h, point, rows, cols, collapse_rows))
                {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent: true,
                    };
                }
            }
        }
        let eq = crate::resident::reduce::eq_weights_ext(point);
        self.restrict_dev(m, &eq, rows, cols, collapse_rows)
    }

    /// On-device product-sum `Σ_x f(x)·g(x)` over two resident ext operands (the
    /// claimed sum a sum-check round 0 needs; the fold loop that follows keeps the
    /// same operands resident). Nothing O(2ⁿ) crosses the bus — only the scalar
    /// result returns D→H (one GF(p²) element). Consumes the handles by reference
    /// so they remain resident for further use.
    ///
    /// DEVICE PATH (`gpu_ntt::product_sum_ext_gpu`): fires whenever BOTH operands
    /// carry a device handle — the reduction runs on the resident buffers and only
    /// the scalar comes back. The host fold stays the bit-exact ORACLE and is what
    /// this RETURNS while [`GpuPipeline::skip_crypto_oracle`] is false; the device
    /// scalar is `debug_assert`-cross-checked against it, which is the gate that
    /// pins the kernel on the box. After the flip the O(2ⁿ) host fold disappears
    /// and the device scalar is the result. The host fold is also the FALLBACK
    /// whenever either operand lacks a handle (or the kernel returns `None`), so a
    /// partly-resident chain never panics for a reason the device introduced.
    pub fn product_sum(&mut self, f: &DeviceResident<E>, g: &DeviceResident<E>) -> E {
        let _s = crate::profile::scope("res.product_sum");
        // CENSUS: `res.product_sum` had a device kernel and NO probe at all, so
        // the site was invisible to both the census and the A-set. It is now a
        // declared site (`gpu_dispatch::SITES`).
        #[cfg_attr(not(feature = "cuda_kernels"), allow(unused_mut))]
        let mut _dp = crate::gpu_dispatch::Probe::new("res.product_sum");
        assert_eq!(f.len(), g.len(), "operand length mismatch");
        // Only the scalar crosses either way — the ledger is path-independent.
        self.ledger.record_d2h(EXT_ELEM_BYTES); // just the scalar
        #[cfg(feature = "cuda_kernels")]
        let dev: Option<E> = match (f.backing.device_handle(), g.backing.device_handle()) {
            (Some(hf), Some(hg)) => {
                _dp.attempt(crate::gpu_ntt::product_sum_ext_gpu(&hf, &hg, f.len()))
            }
            _ => None,
        };
        #[cfg(feature = "cuda_kernels")]
        if self.skip_crypto_oracle() {
            if let Some(s) = dev {
                return s;
            }
        }
        // Fallback (an operand without a handle, or the kernel returned `None`):
        // read through the ext materialize so a lazy-absent operand costs a
        // bounded D→H instead of a panic.
        let (mut of, mut og) = (Vec::new(), Vec::new());
        let s = {
            let fm = self.host_values_ext(f, &mut of).to_vec();
            let gm = self.host_values_ext(g, &mut og);
            fm.iter().zip(gm).fold(E::zero(), |acc, (&a, &b)| acc + a * b)
        };
        #[cfg(feature = "cuda_kernels")]
        debug_assert!(
            dev.is_none() || dev == Some(s),
            "product_sum: device scalar != host oracle — the resident reduction is \
             not bit-exact with Σ f·g"
        );
        s
    }

    /// The host tensor-product doubling `eq(point)[i] = Π_j (point_j if bit_j(i)
    /// else 1−point_j)` — the bit-exact ORACLE for [`GpuPipeline::eq_ext_resident`]
    /// (and the value the device kernel is validated against).
    ///
    /// # PARALLEL, and why this copy and not `goldilocks::eq_weights`
    ///
    /// `zkml_reduction::goldilocks::eq_weights` is the same doubling and is
    /// deliberately left SERIAL — all seven of its call sites together measured
    /// 0.23% of a step, because they are used at small arities. This copy is not
    /// that: it is the `res.eq` leaf of the resident reducer, it runs at the
    /// arities the resident buffers have, and it MEASURED ~10% of PROVE at real
    /// 1B dims. Same shape, two orders of magnitude apart in share — which is
    /// exactly why the share has to be measured before the shape is trusted.
    ///
    /// BIT-IDENTICAL. Each doubling is a per-element multiply, not a reduction,
    /// so nothing is reassociated; writing `lo` and `hi` into one preallocated
    /// buffer instead of two `collect()`s plus a `chain()` also drops two
    /// allocations and a copy of the whole vector per bit.
    ///
    /// # And then HALF the multiplies were removed as well
    ///
    /// The doubling does `Σ_{j<n} 2^(j+1) = 2^(n+1) − 2` multiplies to produce
    /// `2^n` outputs, because every intermediate level is rewritten. Splitting
    /// the point in two and taking the outer product of the halves does
    /// `2^n + 2^(h+1) + 2^(n−h+1)` — **half the multiplies, and half the stores**,
    /// since only the final level is ever written.
    ///
    /// It is bit-identical for the reason `goldilocks::eq_at`'s merge is, and
    /// NOT for the reason the doubling's is: this one really does reassociate.
    /// `eq(point)[i]` is a product over the coordinate index, and a product in a
    /// commutative field is exactly associative — unlike a floating-point sum,
    /// and unlike a sum-check fold where the order is a variable-binding order.
    /// `(Π_{j<h} f_j)·(Π_{j≥h} f_j)` is the identical field element to the
    /// left-to-right product, and `the_parallel_host_oracles_are_byte_equal_to_the_serial_loops`
    /// demands exactly that against the verbatim doubling.
    fn eq_host(point: &[E]) -> Vec<E> {
        use rayon::prelude::*;
        // Below this the split's two sub-builds and the extra pass cost more
        // than the multiplies they save; the doubling is already ~free there.
        const SPLIT_MIN: usize = 10;
        if point.len() < SPLIT_MIN {
            return Self::eq_doubling(point);
        }
        let h = point.len() / 2;
        let (lo, hi) = (Self::eq_doubling(&point[..h]), Self::eq_doubling(&point[h..]));
        // `eq` is little-endian, so bit `j < h` of `i` selects into `lo` and the
        // rest into `hi`: `out[i] = hi[i >> h] · lo[i & (2^h − 1)]`, i.e. one
        // contiguous `lo`-sized block of the output per element of `hi`.
        let mut out = vec![E::zero(); 1usize << point.len()];
        out.par_chunks_mut(lo.len()).zip(hi.par_iter()).for_each(|(block, &b)| {
            for (o, &a) in block.iter_mut().zip(&lo) {
                *o = a * b;
            }
        });
        out
    }

    /// The in-place doubling `eq(point)[i] = Π_j (point_j if bit_j(i) else
    /// 1−point_j)`. Used directly at small arities and on each half of the split
    /// in [`GpuPipeline::eq_host`].
    fn eq_doubling(point: &[E]) -> Vec<E> {
        use rayon::prelude::*;
        const PAR_MIN: usize = 1 << 12;
        let one = E::from(1u64);
        // `v[0] = 1` is the whole seed; the loop only ever reads `v[..n]`.
        let mut v = vec![one; 1usize << point.len()];
        let mut n = 1usize;
        for &zi in point {
            let om = one - zi;
            let (lo, hi) = v[..2 * n].split_at_mut(n);
            if n >= PAR_MIN {
                lo.par_iter_mut().zip(hi.par_iter_mut()).for_each(|(l, h)| {
                    *h = *l * zi;
                    *l *= om;
                });
            } else {
                for (l, h) in lo.iter_mut().zip(hi.iter_mut()) {
                    *h = *l * zi;
                    *l *= om;
                }
            }
            n *= 2;
        }
        v
    }

    /// Build the eq-weight vector `eq(point)[i] = Π_j (point_j if bit_j(i) else
    /// 1−point_j)` of an extension point ON DEVICE — the O(2ⁿ) weight vector a
    /// claim-batching sum-check needs. Only the O(n) point scalars cross H→D; the
    /// 2ⁿ result stays resident.
    ///
    /// DEVICE PATH (`gpu_ntt::eq_weights_ext_gpu`): the same doubling, run on the
    /// GPU, so the result is a RESIDENT `GpuMatrix`. That is what makes
    /// `resident::reduce::batch_claims`' RLC weight device-backed and therefore lets
    /// [`GpuPipeline::sumcheck_resident`] fold on the GPU. The host doubling still
    /// runs as the mirror/oracle until [`GpuPipeline::skip_crypto_oracle`] flips
    /// (box profile: `res.eq` = 1.30 s at real 1B dims). `None` from the kernel
    /// falls through to a plain host-backed buffer — byte-identical, just not
    /// resident.
    pub fn eq_ext_resident(&mut self, point: &[E]) -> DeviceResident<E> {
        // Marked LAZY-ABSENT even on the GPU-free build (the witness ops'
        // idiom): on hardware this output has no mirror at all under the flip,
        // so the laptop marks it that way while still computing the true values
        // — a host read that is not routed through `materialize_ext` /
        // `host_values_ext` then fails HERE, at 2-var dims.
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.eq");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.eq");
        self.ledger.record_h2d(point.len() * EXT_ELEM_BYTES);
        #[cfg(feature = "cuda_kernels")]
        {
            if let Some(gm) = _dp.attempt(crate::gpu_ntt::eq_weights_ext_gpu(point)) {
                _dp.hit();
                // Mirror present ⇒ NOT absent. Only the no-oracle branch emits an
                // empty mirror, and then the buffer is marked per `out_absent`.
                let skip = self.skip_crypto_oracle();
                let mirror = if skip { Vec::new() } else { Self::eq_host(point) };
                // (== the outer `absent`: `out_absent()` is false unless lazy,
                // and `skip` is implied by lazy — kept explicit for the reader.)
                let id = self.fresh_id();
                return DeviceResident {
                    backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror },
                    residency: Residency::Device,
                    id,
                    absent,
                };
            }
        }
        let v = Self::eq_host(point);
        let id = self.fresh_id();
        DeviceResident { backing: Backing::Host(v), residency: Residency::Device, id, absent }
    }

    /// Lift a resident BASE buffer into the extension (c0 = value, c1 = 0) so it
    /// can be an operand of an ext sum-check. Device-to-device — no transfer.
    ///
    /// DEVICE PATH (`gpu_ntt::lift_base_to_ext_gpu`): interleaves `(value, 0)` on
    /// the GPU from the operand's resident buffer, so the lifted operand of
    /// `batch_claims` / `hadamard_reduce` carries a device handle (which is what
    /// lets the sum-check that consumes it fold on the GPU).
    ///
    /// This is the ONE crypto-side op that consumes a WITNESS buffer directly
    /// (claim batching lifts `x`, `x2`, `n1_op`, `normed`; the degree-3 hadamard
    /// reduction lifts `silu`/`up`), so the host mirror below reads that witness —
    /// under lazy mode a full D→H materialize of an O(2ⁿ) forward tensor. The
    /// device lift does not touch the mirror at all: THAT is the transfer the
    /// no-oracle branch removes.
    pub fn lift_ext_resident(&mut self, b: &DeviceResident<B>) -> DeviceResident<E> {
        // See `eq_ext_resident`: lazy-absent on every build, values still real.
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.lift");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.lift");
        #[cfg(feature = "cuda_kernels")]
        {
            if let Some(hb) = b.backing.device_handle() {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::lift_base_to_ext_gpu(&hb, b.len())) {
                    _dp.hit();
                    let skip = self.skip_crypto_oracle();
                    // NOTE: `host_values` here is the D→H the device lift removes
                    // once `skip_crypto_oracle` includes `lazy_mirror`.
                    let mirror = if skip {
                        Vec::new()
                    } else {
                        let mut owned = Vec::new();
                        self.host_values(b, &mut owned)
                            .iter()
                            .map(|&x| crate::goldilocks::lift(x))
                            .collect()
                    };
                    // (== the outer `absent`: `out_absent()` is false unless lazy,
                // and `skip` is implied by lazy — kept explicit for the reader.)
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let mut owned = Vec::new();
        let out: Vec<E> =
            self.host_values(b, &mut owned).iter().map(|&x| crate::goldilocks::lift(x)).collect();
        let id = self.fresh_id();
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    /// The host RLC oracle `Σ_i coef_i·buf_i` for [`GpuPipeline::rlc_ext_resident`].
    /// Reads each term through [`GpuPipeline::host_values_ext`], so a term that is
    /// device-only under the lazy flip costs a bounded D→H rather than a panic.
    ///
    /// PARALLEL over the OUTPUT INDEX only. The loop over `terms` stays serial,
    /// so every output element still accumulates its terms in the original
    /// order and no field sum is reassociated — the result is bit-identical, not
    /// merely equal up to associativity. (It would be exactly equal either way
    /// over a prime field, but keeping the contracted axis serial means that
    /// argument does not have to be made.)
    fn rlc_host(&mut self, terms: &[(E, &DeviceResident<E>)], n: usize) -> Vec<E> {
        use rayon::prelude::*;
        const PAR_MIN: usize = 1 << 12;
        let mut out = vec![E::zero(); n];
        for (coef, buf) in terms {
            let mut owned = Vec::new();
            let v = self.host_values_ext(buf, &mut owned);
            if n >= PAR_MIN {
                out.par_iter_mut().zip(v.par_iter()).for_each(|(o, &x)| *o += *coef * x);
            } else {
                for (o, &x) in out.iter_mut().zip(v) {
                    *o += *coef * x;
                }
            }
        }
        out
    }

    /// Random-linear-combine resident ext buffers: `out = Σ_i coef_i · buf_i` (the
    /// `Σ αⁱ·eq_i` weight a multi-claim batching sum-check reduces against). Only
    /// the small coefficients are host-side; the O(2ⁿ) buffers stay resident.
    ///
    /// DEVICE PATH (`gpu_ntt::rlc_ext_gpu`): fires when EVERY term is
    /// device-resident — which they are in `batch_claims`, since each is an
    /// [`GpuPipeline::eq_ext_resident`] output. The combined weight then stays on
    /// the GPU, and together with the device-backed [`lift_ext_resident`] operand
    /// it is what makes `batch_claims`' [`sumcheck_resident`] take its GPU fold
    /// path instead of silently folding on the host. The host combination remains
    /// the mirror/oracle until [`GpuPipeline::skip_crypto_oracle`] flips (box
    /// profile: `res.rlc` = 0.67 s at real 1B dims).
    ///
    /// [`lift_ext_resident`]: GpuPipeline::lift_ext_resident
    /// [`sumcheck_resident`]: GpuPipeline::sumcheck_resident
    pub fn rlc_ext_resident(&mut self, terms: &[(E, &DeviceResident<E>)]) -> DeviceResident<E> {
        // See `eq_ext_resident`: lazy-absent on every build, values still real.
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.rlc");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.rlc");
        assert!(!terms.is_empty(), "rlc_ext_resident needs at least one term");
        let n = terms[0].1.len();
        for (_, buf) in terms {
            assert_eq!(buf.len(), n, "rlc_ext_resident length mismatch");
        }
        #[cfg(feature = "cuda_kernels")]
        {
            // All-or-nothing: one host-backed term and the whole combination has to
            // run on the host (the kernel reduces device buffers only).
            let handles: Option<Vec<(E, std::sync::Arc<crate::gpu_ntt::GpuMatrix>)>> =
                terms.iter().map(|(c, b)| b.backing.device_handle().map(|h| (*c, h))).collect();
            let dev = handles.as_ref().and_then(|hs| {
                let refs: Vec<(E, &crate::gpu_ntt::GpuMatrix)> =
                    hs.iter().map(|(c, h)| (*c, h.as_ref())).collect();
                crate::gpu_ntt::rlc_ext_gpu(&refs, n)
            });
            // CENSUS (2026-08-06): this device branch never called `_dp.hit()`,
            // so a box run in which `rlc_ext_gpu` fired on every call recorded
            // `res.rlc` as 100% host fall-through. The attempt is registered
            // ONLY when every operand was resident — the all-or-nothing
            // `handles` collect above is the `NotResident` case and must not be
            // reported as a launch failure.
            let dev = if handles.is_some() { _dp.attempt(dev) } else { dev };
            if let Some(gm) = dev {
                let skip = self.skip_crypto_oracle();
                let mirror = if skip { Vec::new() } else { self.rlc_host(terms, n) };
                // (== the outer `absent`: `out_absent()` is false unless lazy,
                // and `skip` is implied by lazy — kept explicit for the reader.)
                let id = self.fresh_id();
                return DeviceResident {
                    backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror },
                    residency: Residency::Device,
                    id,
                    absent,
                };
            }
        }
        let out = self.rlc_host(terms, n);
        let id = self.fresh_id();
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    /// The genuinely-needed D→H boundary: bring a resident ext buffer back to host
    /// (e.g. a final claim vector the transcript must absorb). Pays the full
    /// transfer — callers should only do this for SMALL results, never for the
    /// O(2ⁿ) working set (that is exactly the round-trip the pipeline removes).
    ///
    /// Precondition (2) of the [`GpuPipeline::skip_crypto_oracle`] flip: this used
    /// to read the mirror UNCONDITIONALLY, which under the flip would hand back an
    /// EMPTY vector for an `eq`/`rlc`/`lift` output on hardware. It now routes
    /// through [`GpuPipeline::materialize_ext`], which returns the mirror when
    /// there is one (unchanged, no extra transfer) and otherwise reads the device.
    pub fn download_ext(&mut self, d: &DeviceResident<E>) -> Vec<E> {
        self.ledger.record_d2h(d.len() * EXT_ELEM_BYTES);
        self.materialize_ext(d)
    }

    /// D→H a resident BASE buffer. Models a witness tensor forced back to host at
    /// an op boundary — precisely the residency-breaking round-trip Stage 1
    /// removes (the O(rows·cols) witness activation should never leave the GPU).
    pub fn download_base(&mut self, d: &DeviceResident<B>) -> Vec<B> {
        if d.absent {
            // Keyed inside `materialize` (`res.materialize`) — do NOT wrap here or
            // the leaf sum double-counts.
            return self.materialize(d);
        }
        // KEYED (M0 instrumentation): the D→H copy itself, previously unkeyed.
        let _g = crate::profile::scope("res.download_base");
        self.ledger.record_d2h(d.len() * BASE_ELEM_BYTES);
        d.backing.mirror_unchecked().to_vec()
    }

    /// On-device witness GEMM — models the Ozaki int8-limb GEMM + limb-recombine
    /// as ONE resident op. Consumes two resident base operands `a` (2^a_row_vars ×
    /// 2^a_col_vars) and `b` (2^a_col_vars × 2^b_col_vars), row-major, and produces
    /// the exact field product `c = a·b` as a NEW resident base buffer.
    ///
    /// On real hardware the int8 GEMM writes int32 planes on the device and the
    /// recombine (Σ 2^(8(i+j))·lift·2^-s) reduces them to field elements IN PLACE:
    /// the operands are already resident and the output stays resident to feed the
    /// next op (restrict), so NOTHING O(rows·cols) crosses the bus. Hence this op
    /// records no transfer. The mirror math is `matmul_int` with `matmul_field`
    /// as its off-grid fallback (both bit-identical to `ozaki_grad_gemm`), so the
    /// witness value equals the CPU integer engine bit-for-bit — the Stage-1 gate
    /// anchors this against an independent naive field GEMM as well.
    ///
    /// **MISLABEL, CORRECTED 2026-08-31 — the code won.** This comment used to
    /// call `matmul_field` "the production integer engine". It is not:
    /// `matmul_field` (`matmul.rs:158`) is the FIELD engine, one Montgomery mul
    /// per MAC; the integer engine is `matmul_int` (`matmul.rs:610`). The host arm
    /// really did run the field engine over on-grid fp8 operands for months,
    /// behind a comment saying the win was already taken.
    ///
    /// MEASURED, and both numbers carry their shape because the second is a
    /// SHARE: at L=4 seq 512 real 1B widths the two arms of this seam read
    /// 76.03 s (integer) vs 361.51 s (field) over 589 GEMM calls = **4.755×**,
    /// with byte-identical transcript and `.zkp`
    /// (`A1.log` vs `B1.log` in `full_zkp_training@12c5badc:bench_logs/int8gemm_ab_L4/`;
    /// `PROVE` differs by 0.1 % between the two, which is the load control). The
    /// leaf's share of prove+witness is 48.9 % AT THAT SHAPE and 86.0 % at
    /// L=1 seq 128 — do not carry either across shapes.
    pub fn witness_gemm(
        &mut self,
        a: &DeviceResident<B>,
        b: &DeviceResident<B>,
        a_row_vars: usize,
        a_col_vars: usize,
        b_col_vars: usize,
    ) -> DeviceResident<B> {
        // OFF-GRID default: no known scales → each operand's raw ~2^62 balanced
        // residue decomposes to ≤9 int8 limbs. All existing callers keep this
        // (backward/gradient GEMMs are genuinely off-grid).
        self.witness_gemm_scaled(a, b, None, None, a_row_vars, a_col_vars, b_col_vars)
    }

    /// Scale-threaded witness GEMM: identical to [`witness_gemm`] but passes the
    /// caller-known operand scales `s_a`/`s_b` into the resident Ozaki GEMM. A
    /// `Some(s)` operand (on-grid, e.g. an fp8 weight with `s = fp8_finest_frac`)
    /// is multiplied by `2^s` before int8 decomposition, collapsing it to a small
    /// integer → 1-3 limbs instead of ≤9. The recombine unconditionally unscales
    /// by `2^-(s_a+s_b)`, so the witness value is BIT-IDENTICAL for any scale
    /// (`None` or `Some`) — nothing about the proof changes, only the int8-limb
    /// count of the forward GEMM (up to 9×9=81 limb-GEMMs → 1-3×1-3). The CPU
    /// mirror (`matmul_int`, `matmul_field` off-grid) ignores scales entirely —
    /// it re-derives the grid from the operands with `to_small_ints` — so the
    /// default GPU-free build is byte-identical and the limb win only manifests
    /// under `cuda_kernels` on a box.
    pub fn witness_gemm_scaled(
        &mut self,
        a: &DeviceResident<B>,
        b: &DeviceResident<B>,
        s_a: Option<u32>,
        s_b: Option<u32>,
        a_row_vars: usize,
        a_col_vars: usize,
        b_col_vars: usize,
    ) -> DeviceResident<B> {
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.witness_gemm");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.witness_gemm");
        assert_eq!(a.len(), 1usize << (a_row_vars + a_col_vars), "witness_gemm: a shape");
        assert_eq!(b.len(), 1usize << (a_col_vars + b_col_vars), "witness_gemm: b shape");
        // Scales are only consumed by the resident device GEMM (below); the default
        // GPU-free build uses the host oracle engine and ignores them (it re-derives
        // the grid with `to_small_ints`), so the output is byte-identical either way.
        #[cfg(not(feature = "cuda_kernels"))]
        let _ = (s_a, s_b);
        // No-mirror TIMING path (box-only): when BOTH operands are resident, skip
        // the CPU `matmul_field` oracle and consume the device handles — the
        // wall-clock is then the true device GEMM. Degrades gracefully (falls
        // through to the mirror path if an operand isn't resident yet), so a
        // partly-threaded chain never panics; it is faithful once EVERY op honors
        // timing_only (this op's empty-mirror output is only sound if its consumers
        // also read the device handle, not the mirror — the broad-threading invariant).
        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let (Some(ah), Some(bh)) = (a.backing.device_handle(), b.backing.device_handle()) {
                let (m, k, n) = (1usize << a_row_vars, 1usize << a_col_vars, 1usize << b_col_vars);
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::ozaki_gemm_recombine_resident_dev(&ah, &bh, s_a, s_b, m, k, n)) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let (mut oa, mut ob) = (Vec::new(), Vec::new());
        let am = Matrix::new(self.host_values(a, &mut oa).to_vec(), a_row_vars, a_col_vars);
        // **NO `.to_vec()` ON B.** `host_values` borrows the mirror (it borrows
        // from `b`/`ob`, not from `self`), and B is the WEIGHT: the copy this line
        // used to make was 2.1 GB per unembed GEMM and 134 MB per MLP projection,
        // per forward. The paths that genuinely need an owned `Matrix` build one
        // through `bm()`; the integer engine reads the borrowed slice.
        let b_host: &[B] = self.host_values(b, &mut ob);
        let bm = || Matrix::new(b_host.to_vec(), a_col_vars, b_col_vars);
        // **LEVER A — `to_small_ints(B)` HOISTED OFF THE PER-CALL PATH.** See
        // [`GpuPipeline::b_small_ints`]. `None` = not retained (first sight, or
        // past the cap); the call below then does exactly what it always did.
        let b_small = self.b_small_ints(b.id, b_host);
        // `ZKML_OZAKI_STATS=1` — THE LIMB COUNT, READ RATHER THAN INFERRED. `l_a`
        // and `l_b` decide how many `int8×int8→int32` WMMA launches this GEMM
        // costs (`l_a·l_b`, one per limb pair — the double loop in
        // `cuda/ozaki_operand_planes.cu`), and until this line nothing in the tree
        // printed them for the resident path. Same operands, same scale policy and
        // the same `balanced_limb_count_exact` the decompose itself uses, so this
        // is the number `res.witness_gemm`'s seconds are made of — not a
        // projection off the `[OPERAND-EDGE]` bit widths.
        //
        // HOST-SIDE reading: it reports what the operands WOULD decompose to under
        // `s_a`/`s_b`. The host-rebuild fallback below does not in fact honor them
        // (`ozaki_gemm_recombine_resident` re-probes with `decompose_operand_auto`),
        // which is exactly the gap the `src` tag makes visible when both arms print.
        if crate::ozaki_grad::stats_enabled() {
            let (l_a, bits_a) = crate::ozaki_grad::operand_limbs(&am.evals, s_a);
            let (l_b, bits_b) = crate::ozaki_grad::operand_limbs(b_host, s_b);
            crate::ozaki_grad::report_gemm_limbs(
                "host",
                1usize << a_row_vars,
                1usize << a_col_vars,
                1usize << b_col_vars,
                s_a,
                s_b,
                l_a,
                l_b,
                Some(bits_a),
                Some(bits_b),
            );
        }
        // SHAPE-ATTRIBUTED GEMM COST (`ZKML_PROFILE=1`). `res.witness_gemm` is ONE
        // leaf key over every GEMM in the forward — projections, QK^T, AV and the
        // unembedding all land in it — so the leaf table cannot say which of them
        // the witness bucket is made of, and that is exactly the question an int8
        // tensor-core route has to answer (it can only help what is GEMM). The
        // histogram registry is separate from the leaf tree, so recording here
        // cannot double-count against the leaf partition or perturb the dispatch
        // census. The bucket packs the shape; `work` carries NANOSECONDS.
        //
        // HOST path only, on purpose: under `cuda_kernels` with both operands
        // resident the device recombine returns before this and the host mirror is
        // never built, so a box run reports only the GEMMs that actually fell back
        // to the CPU integer engine — which is the honest reading of this row.
        let t_mm = std::time::Instant::now();
        // INTEGER ENGINE FIRST. Every forward operand reaching this seam is on a
        // dyadic grid (fp8 weights, requantized activations), so `matmul_int` —
        // i128 accumulate over `to_small_ints`, ONE field conversion per OUTPUT
        // element instead of one Montgomery mul per MAC — is BIT-IDENTICAL to
        // `matmul_field` and MEASURED 4.755x faster over this leaf at L=4 seq 512
        // real 1B widths (`full_zkp_training@12c5badc:bench_logs/int8gemm_ab_L4/`), 2.40-2.57x on the
        // isolated projection shapes with the `to_small_ints` grid scan charged
        // (`examples/acc_width_probe.rs`, 6 threads, rows=128). Off-grid, or when
        // the accumulator bound fails, it returns `None` and this is the old line.
        //
        // FORMAT-INDEPENDENT: nothing here names fp8. `to_small_ints` recovers
        // whatever grid the operand is on, so an int8 operand rides the same seam
        // with a narrower `max_abs` — this does not spend the fp8 path's budget.
        //
        // `ZKML_WITNESS_FIELD_GEMM=1` forces the field engine: the A/B arm, and
        // the escape hatch if a shape is found where the scan does not pay. Both
        // arms are pinned equal by `witness_gemm_integer_arm_is_bit_identical`.
        let c = if std::env::var("ZKML_WITNESS_FIELD_GEMM").as_deref() == Ok("1") {
            matmul_field(&am, &bm())
        } else if let Some(sm) = &b_small {
            // Cached B: the scan is already paid. Same function, same bytes, so
            // the product is the one the uncached arm below would have produced.
            crate::matmul::matmul_int_pre(&am, &sm.0, sm.1, sm.2, b_col_vars)
                .unwrap_or_else(|| matmul_field(&am, &bm()))
        } else {
            let bm = bm();
            crate::matmul::matmul_int(&am, &bm).unwrap_or_else(|| matmul_field(&am, &bm))
        };
        crate::profile::hist(
            "gemm.host.ns [bucket=M_vars<<12|K_vars<<6|N_vars, work=ns]",
            ((a_row_vars as u64) << 12) | ((a_col_vars as u64) << 6) | b_col_vars as u64,
            t_mm.elapsed().as_nanos(),
        );
        // Device-to-device: operands resident, output resident — no bus traffic.
        let id = self.fresh_id();
        // Stage-1 FLIP (task 1): under `cuda_kernels`, run the Ozaki int8-limb GEMM
        // AND the limb-recombine ENTIRELY on device (`ozaki_gemm_recombine_resident`
        // → `ozaki_gemm_recombine_gpu`) so the O(rows·cols) witness tensor is a
        // resident `GpuMatrix` the next op (`restrict`) consumes IN PLACE — the
        // int32 planes never memcpy to host and the recombined tensor never
        // re-uploads. This closes the `witness → restrict` device-to-device gap:
        // the flipped output `on_device()`==true, so `GpuPipeline::restrict` takes
        // its device path (`restrict_resident_dev_single`) against the resident
        // witness. The host mirror `c` (the oracle engine above) stays the bit-exact
        // oracle: the box validates the device recombine bit-identical to
        // `recombine_planes_cpu` == `matmul_field` (a SIGN bug here was caught by
        // that gate), so the value the transcript absorbs is path-independent. On
        // any CUDA error / wide field the resident GEMM returns `None` and we keep
        // the host-backed output; the default GPU-free build is byte-identical.
        #[cfg(feature = "cuda_kernels")]
        {
            // TRUE device-only path (task 16): when BOTH operands are already
            // resident, consume their device buffers DIRECTLY — decompose to int8
            // planes ON DEVICE and GEMM+recombine, WITHOUT rebuilding `am/bm` from
            // the host mirror or re-uploading. Closes the partial-residency gap:
            // previously every GEMM re-uploaded its operands from the mirror, so the
            // "resident" spine still crossed the bus each op. Scales `None/None` =
            // off-grid (≤9 balanced-residue limbs each, always correct); threading
            // the known fp8/activation scales `Some(s)` for the 1-limb forward fast
            // path is the follow-up. The mirror `c` stays the bit-exact oracle.
            let (m, k, n) = (1usize << a_row_vars, 1usize << a_col_vars, 1usize << b_col_vars);
            if let (Some(ah), Some(bh)) = (a.backing.device_handle(), b.backing.device_handle()) {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::ozaki_gemm_recombine_resident_dev(&ah, &bh, s_a, s_b, m, k, n)) {
                    _dp.hit();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: c.evals },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
            // Fallback: operands not yet resident (e.g. first-layer inputs), OR the
            // fused arm above nulled — the host-matrix resident GEMM (rebuilds the
            // operands from the mirror, uploads once; output resident downstream).
            //
            // `attempt_FALLBACK`: this arm succeeding must NOT erase a `LaunchFailed`
            // the fused arm already recorded. It did, and the census consequently
            // reported `res.witness_gemm` 100% device while the operands were being
            // rebuilt on the host and the `matmul_field` above was paying for the GEMM.
            if let Some(gm) =
                _dp.attempt_fallback(crate::ozaki_grad::ozaki_gemm_recombine_resident(&am, &bm()))
            {
                return DeviceResident {
                    backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: c.evals },
                    residency: Residency::Device,
                    id,
                    absent,
                };
            }
        }
        DeviceResident { backing: Backing::Host(c.evals), residency: Residency::Device, id, absent }
    }

    /// On-device product sum-check over two RESIDENT extension operands (the
    /// `witness → operand-build → sum-check` chain's reduction stage). Runs the
    /// real [`prove_ext`] protocol on the resident operands; the O(2ⁿ) operands
    /// are folded IN PLACE on the device across rounds and never leave. The ONLY
    /// bus traffic is the transcript exchange: each round emits one round-poly
    /// (3 GF(p²) out, D→H) and absorbs one challenge (1 GF(p²) in, H→D). The
    /// returned proof + point are bit-identical to calling `prove_ext` directly,
    /// so the standard verifier accepts unchanged (the Stage-3 gate checks this).
    pub fn sumcheck_resident(
        &mut self,
        f: &DeviceResident<E>,
        g: &DeviceResident<E>,
        transcript: &mut Transcript,
    ) -> ResidentSumcheck {
        let _g = crate::profile::scope("res.sumcheck");
        if let Some((claimed_sum, proof, point, f_final, g_final)) = crate::gpu1to1_hook_t!(
            K3,
            "HK3c:k3.res2",
            transcript,
            crate::gpu1to1::k3::hook_sumcheck_resident(f, g, transcript)
        ) {
            let r = ResidentSumcheck { claimed_sum, proof, point, f_final, g_final };
            for _ in 0..r.point.len() {
                self.ledger.record_d2h(3 * EXT_ELEM_BYTES);
                self.ledger.record_h2d(EXT_ELEM_BYTES);
            }
            return r;
        }
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sumcheck");
        assert_eq!(f.len(), g.len(), "sum-check operand length mismatch");
        let n = f.len().trailing_zeros() as usize;
        debug_assert_eq!(1usize << n, f.len(), "power-of-two length");
        // Stage 3: when BOTH operands are truly device-resident, fold them in place
        // on the GPU (`sc_init_dev` + the resident round/fold loop) — the O(2ⁿ)
        // operands never cross the bus, only the transcript scalars do. The device
        // sum-check is bit-identical to `prove_ext` (same round-poly + Fiat–Shamir),
        // so the returned proof drives the ordinary verifier unchanged.
        #[cfg(feature = "cuda_kernels")]
        {
            // ARITY-0 FLOOR. `sc_run_from_ctx` initialises `claimed_sum = 0` and
            // runs `n` rounds, so at `n == 0` it never enters the loop and returns
            // 0 — while `prove_ext` special-cases arity 0 and returns f[0]·g[0]
            // (the weight-gradient matmul contracting over a single row). The
            // finals agree; only the claim differs, so this is a completeness
            // break rather than a soundness hole, but it is REACHABLE here: unlike
            // `prove_ext_accel`, this dispatch had no length floor. Found by the
            // GPU-free model (`sumcheck2_resident_model_zero_var_diverges_from_prove_ext`).
            if n > 0 {
            if let (Some(hf), Some(hg)) = (f.backing.device_handle(), g.backing.device_handle()) {
                let (claimed_sum, proof, point, f_final, g_final) =
                    crate::gpu_ntt::sumcheck_resident_dev(&hf, &hg, f.len(), transcript);
                // CENSUS (2026-08-06): this branch never called `_dp.hit()`, so
                // the resident sum-check — the crypto spine's largest device op —
                // recorded as a host fall-through on every call it served.
                // `sumcheck_resident_dev` returns a tuple and not an `Option`,
                // so there is no launch-failure signal to record here: it
                // panics or it worked.
                _dp.hit();
                for _ in 0..n {
                    self.ledger.record_d2h(3 * EXT_ELEM_BYTES); // round-poly out
                    self.ledger.record_h2d(EXT_ELEM_BYTES); // challenge in
                }
                return ResidentSumcheck { claimed_sum, proof, point, f_final, g_final };
            }
            }
        }
        // NO `.to_vec()`. `host_values_ext` returns a slice borrowed from `d` and
        // `owned`, NOT from `self` — so two of them coexist and `prove_ext` (which
        // copies its operands anyway, to fold them) can read the mirrors in place.
        // The copies these two lines used to make were pure waste: 2·2ⁿ extension
        // elements per call, 788 calls per training step.
        let (mut of, mut og) = (Vec::new(), Vec::new());
        let fv = self.host_values_ext(f, &mut of);
        let gv = self.host_values_ext(g, &mut og);
        let (claimed_sum, proof, point, f_final, g_final) = prove_ext(fv, gv, transcript);
        // Only the transcript scalars cross the bus, once per round.
        for _ in 0..n {
            self.ledger.record_d2h(3 * EXT_ELEM_BYTES); // round-poly out
            self.ledger.record_h2d(EXT_ELEM_BYTES); // challenge in
        }
        ResidentSumcheck { claimed_sum, proof, point, f_final, g_final }
    }

    /// Device form of the batched sum-check seam: the claimed sums come from the
    /// device (only scalars reach the host), the round loop reads the resident
    /// operands, no operand is downloaded. `None` before any transcript write when
    /// an operand is not a resident device buffer; a device failure after that
    /// aborts by name (the transcript has moved, no host resume exists).
    #[cfg(feature = "cuda_kernels")]
    fn sumcheck_batch_dev(
        &mut self,
        fs: &[&DeviceResident<E>],
        gs: &[&DeviceResident<E>],
        n: usize,
        transcript: &mut Transcript,
    ) -> Option<(Vec<E>, crate::sumcheck_ext::BatchInstancesExtProof)> {
        use crate::gpu1to1::{k2::Class, mirror::DevView};
        let len = 1usize << n;
        if n < 1 || !crate::gpu1to1::flags::on(crate::gpu1to1::flags::Wp::K3) {
            return crate::gpu1to1::portdev::refuse(0).map(|()| unreachable!());
        }
        let mut hs = Vec::with_capacity(2 * fs.len());
        for d in fs.iter().chain(gs) {
            if d.len() != len {
                return crate::gpu1to1::portdev::refuse(1).map(|()| unreachable!());
            }
            match d.backing.device_handle() {
                Some(h) if h.len_u64() == crate::gpu1to1::core::EXT_D * len => hs.push(h),
                _ => return crate::gpu1to1::portdev::refuse(2).map(|()| unreachable!()),
            }
        }
        let m = fs.len();
        let (fp, gp): (Vec<usize>, Vec<usize>) =
            (hs[..m].iter().map(|h| h.dev_ptr() as usize).collect(), hs[m..].iter().map(|h| h.dev_ptr() as usize).collect());
        // Operands come from stream-0 kernels (rlc_eq_resident, lift_ext_resident): stream order covers the dot.
        let sums = match crate::gpu1to1::k3::dot_sums_dev(&fp, &gp, len) {
            Ok(v) => v,
            Err(_) => {
                let _ = crate::gpu1to1::k3::clear_pending_error();
                if let Err(msg) = crate::gpu1to1::portdev::setup_fallback_ok() {
                    drop(hs);
                    panic!("{msg}");
                }
                return crate::gpu1to1::portdev::refuse(3).map(|()| unreachable!());
            }
        };
        transcript.absorb_ext_slice(&sums);
        let alpha = crate::goldilocks::challenge_goldilocks2(transcript);
        let mut powers = Vec::with_capacity(m);
        let mut pw = <E as ark_ff::One>::one();
        for _ in 0..m {
            powers.push(pw);
            pw *= alpha;
        }
        crate::gpu1to1::trace::mark("HK3b:k3.batch", &*transcript);
        let view = |h: &std::sync::Arc<crate::gpu_ntt::GpuMatrix>| {
            let c = if h.is_secret() { Class::Secret } else { Class::Persist };
            DevView::from_raw(h.dev_ptr() as usize, len, c)
        };
        let (fvw, gvw): (Vec<_>, Vec<_>) = (hs[..m].iter().map(view).collect(), hs[m..].iter().map(view).collect());
        let r = {
            let mut f2 = crate::gpu1to1::k3::fs2(transcript);
            crate::gpu1to1::k3::prove2_batched_dev(&fvw, &gvw, &powers, &mut f2)
        };
        match r {
            Ok((round_polys, point, f_finals, g_finals)) => {
                for _ in 0..n {
                    self.ledger.record_d2h(3 * EXT_ELEM_BYTES);
                    self.ledger.record_h2d(EXT_ELEM_BYTES);
                }
                crate::gpu1to1::portdev::SEAM_CALLS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                drop(hs);
                Some((point, crate::sumcheck_ext::BatchInstancesExtProof { round_polys, f_finals, g_finals }))
            }
            Err(crate::gpu1to1::k3::PdErr::Setup(e)) => {
                // Sums and alpha are absorbed, no round message is: under `open` the host loop
                // continues; every private profile aborts by name with fixed text (no host copy).
                if let Err(msg) = crate::gpu1to1::portdev::setup_fallback_ok() {
                    drop(hs);
                    panic!("{msg}");
                }
                crate::gpu1to1::portdev::fell_back("setup", &format!("{e:?}"));
                let (mut fv, mut gv) = (Vec::with_capacity(m), Vec::with_capacity(m));
                for (f, g) in fs.iter().zip(gs) {
                    let (mut of, mut og) = (Vec::new(), Vec::new());
                    fv.push(self.host_values_ext(f, &mut of).to_vec());
                    gv.push(self.host_values_ext(g, &mut og).to_vec());
                }
                drop(hs);
                Some(crate::sumcheck_ext::prove_batch_instances_host_tail(&fv, &gv, &powers, transcript))
            }
            Err(crate::gpu1to1::k3::PdErr::Run(e)) => {
                panic!("port device batch sum-check failed after round 0 reached the transcript: {e:?}")
            }
        }
    }

    /// Masked product sum-check (MSC form D, spec 11.6 (d)) over 2 device-resident
    /// operands: new entry, the hooks and the unmasked path stay as they are. The
    /// operands must be device-resident (device-first: no host fallback).
    #[cfg(feature = "cuda_kernels")]
    pub fn sumcheck_resident_masked(
        &mut self,
        f: &DeviceResident<E>,
        g: &DeviceResident<E>,
        transcript: &mut Transcript,
        effs: impl Into<crate::gpu_ntt::MaskEffs>,
        pre: &mut dyn FnMut(&mut Transcript, E) -> E,
    ) -> crate::gpu_ntt::MaskedRun {
        let _g = crate::profile::scope("res.sumcheck_masked");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sumcheck_masked");
        assert_eq!(f.len(), g.len(), "sum-check operand length mismatch");
        let n = f.len().trailing_zeros() as usize;
        assert!(n > 0, "masked sum-check needs at least 1 round");
        let (Some(hf), Some(hg)) = (f.backing.device_handle(), g.backing.device_handle()) else {
            panic!("masked sum-check: operands are not device-resident (no host fallback under MSC)");
        };
        let run = crate::gpu_ntt::sumcheck_resident_dev_masked(&hf, &hg, f.len(), transcript, effs, pre);
        _dp.hit();
        for _ in 0..n {
            self.ledger.record_d2h(3 * EXT_ELEM_BYTES);
            self.ledger.record_h2d(EXT_ELEM_BYTES);
        }
        run
    }

    /// MPORT-R: [`Self::sumcheck_resident_masked`] with a mask degree per round (`effs[j]` has
    /// `d'_j + 1` coefficients). Same residency rule; refused by name on a bad degree table.
    #[cfg(feature = "cuda_kernels")]
    pub fn sumcheck_resident_masked_d(
        &mut self,
        f: &DeviceResident<E>,
        g: &DeviceResident<E>,
        transcript: &mut Transcript,
        effs: impl Into<crate::gpu_ntt::MaskEffs>,
        pre: &mut dyn FnMut(&mut Transcript, E) -> E,
    ) -> Result<crate::gpu_ntt::MaskedRunD, String> {
        let _g = crate::profile::scope("res.sumcheck_masked");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sumcheck_masked");
        assert_eq!(f.len(), g.len(), "sum-check operand length mismatch");
        let n = f.len().trailing_zeros() as usize;
        assert!(n > 0, "masked sum-check needs at least 1 round");
        let (Some(hf), Some(hg)) = (f.backing.device_handle(), g.backing.device_handle()) else {
            panic!("masked sum-check: operands are not device-resident (no host fallback under MSC)");
        };
        let run = crate::gpu_ntt::sumcheck_resident_dev_masked_d(&hf, &hg, f.len(), transcript, effs, pre)?;
        _dp.hit();
        for _ in 0..n {
            self.ledger.record_d2h(3 * EXT_ELEM_BYTES);
            self.ledger.record_h2d(EXT_ELEM_BYTES);
        }
        Ok(run)
    }

    /// PORTMM: [`Self::sumcheck_resident_masked_d`] for an activation x activation unit
    /// (scores_mm, av_mm): both closing values `f_final` and `b_final` come back (public
    /// operands of a port unit, masked by the caller). No host fallback.
    #[cfg(feature = "cuda_kernels")]
    pub fn sumcheck_resident_masked_open_d(
        &mut self,
        f: &DeviceResident<E>,
        g: &DeviceResident<E>,
        transcript: &mut Transcript,
        effs: impl Into<crate::gpu_ntt::MaskEffs>,
        pre: &mut dyn FnMut(&mut Transcript, E) -> E,
    ) -> Result<crate::gpu_ntt::MaskedRunD, String> {
        let _g = crate::profile::scope("res.sumcheck_masked_open");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sumcheck_masked");
        assert_eq!(f.len(), g.len(), "sum-check operand length mismatch");
        let n = f.len().trailing_zeros() as usize;
        assert!(n > 0, "masked sum-check needs at least 1 round");
        let (Some(hf), Some(hg)) = (f.backing.device_handle(), g.backing.device_handle()) else {
            panic!("masked sum-check: operands are not device-resident (no host fallback under MSC)");
        };
        let run = crate::gpu_ntt::sumcheck_resident_dev_masked_open_d(&hf, &hg, f.len(), transcript, effs, pre)?;
        _dp.hit();
        for d in &run.degs {
            self.ledger.record_d2h((d + 2) * EXT_ELEM_BYTES);
            self.ledger.record_h2d(EXT_ELEM_BYTES);
        }
        self.ledger.record_d2h(2 * EXT_ELEM_BYTES);
        Ok(run)
    }

    /// P-CLAIM-78 (hadamard arm): the masked THREE-operand device round for `eq * a * b`, the
    /// masked twin of [`Self::sumcheck3_resident`]. `eq` is its own operand (never folded into
    /// one). `effs[j]` has `d'_j + 1` coefficients, `3 <= d'_j <= 7` (hadamard atoms 3, 4, 4).
    /// The closing values of `a` and `b` come back only when `open` opens them. No host
    /// fallback: operands that are not device-resident panic, a bad degree table is refused
    /// by name before any device work.
    #[cfg(feature = "cuda_kernels")]
    pub fn sumcheck3_resident_masked_d(
        &mut self,
        f_eq: &DeviceResident<E>,
        a: &DeviceResident<E>,
        b: &DeviceResident<E>,
        transcript: &mut Transcript,
        effs: impl Into<crate::gpu_ntt::MaskEffs>,
        open: crate::gpu_ntt::Sc3Open,
        pre: &mut dyn FnMut(&mut Transcript, E) -> E,
    ) -> Result<crate::gpu_ntt::MaskedRunD, String> {
        let _g = crate::profile::scope("res.sumcheck3_masked");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sumcheck3_masked");
        assert_eq!(f_eq.len(), a.len(), "masked sum-check3 operand length mismatch");
        assert_eq!(f_eq.len(), b.len(), "masked sum-check3 operand length mismatch");
        let n = f_eq.len().trailing_zeros() as usize;
        assert!(n > 0, "masked sum-check needs at least 1 round");
        let (Some(he), Some(ha), Some(hb)) =
            (f_eq.backing.device_handle(), a.backing.device_handle(), b.backing.device_handle())
        else {
            panic!("masked sum-check3: operands are not device-resident (no host fallback under MSC)");
        };
        let run = crate::gpu_ntt::sumcheck3_resident_dev_masked_d(&he, &ha, &hb, f_eq.len(), transcript, effs, open, pre)?;
        _dp.hit();
        for d in &run.degs {
            self.ledger.record_d2h((d + 2) * EXT_ELEM_BYTES); // h_j(0..=d') and mu0
            self.ledger.record_h2d(EXT_ELEM_BYTES);
        }
        Ok(run)
    }

    /// BATCHED-INSTANCES sum-check over `m` resident operand pairs sharing one
    /// arity: `Σ_h α^h·Σ_x f_h(x)·g_h(x)`, one walk, one shared point. This is
    /// the resident twin of [`crate::sumcheck_ext::prove_batch_instances_ext`]
    /// and the engine behind [`crate::resident::reduce::batch_claims_multi`].
    ///
    /// # Why there is no device arm here — AND WHY THAT IS NOW WRONG
    ///
    /// The original reason. `prove_batch_instances_ext` carries a device
    /// dispatch (`ZKML_GPU_BATCH_SUMCHECK`) that is **opt-in and off by default
    /// because it was measured up to 10× SLOWER for many tiny instances** — it
    /// spends `2m` kernel launches per round and is launch-latency bound. The
    /// claim-plumbing payloads this served in July are exactly that shape: 1–8 k
    /// elements per instance (COST_MODEL.md §9.2). So this routes through the
    /// host prover via [`Self::host_values_ext`] — which is a *bounded* D→H for
    /// a lazy-absent operand, not a panic — and bills the bus honestly.
    ///
    /// **THAT MEASUREMENT NO LONGER DESCRIBES THE DOMINANT CALLER.**
    /// `135a97c` (opening-batching) made `resident::attn::sound::fused_head_open`
    /// this function's biggest customer: **m = 32 instances of 2^17 = 131 072
    /// elements**, 16–128× the payload the "too tiny for the GPU" number was
    /// taken on, and `m · 2^n = 2^22` — **512× above `prove_batch_instances_ext`'s
    /// own `m · (1 << n) >= 1 << 13` dispatch gate**. The consequence is
    /// MEASURED and is the single largest line in the prover:
    /// `res.sumcheck_batch` is **9.36 s of a 15.62 s PROVE (57.2%)** on the
    /// 27.2-vCPU CUDA box, and **9.08–10.18 s on a 22-thread CPU-ONLY laptop** —
    /// the same, because this leaf is the one large prove leaf the GPU never
    /// touches, while the rest of PROVE is 2.3× cheaper on the box.
    /// `PROVE_APPORTIONMENT.md` §9 has the attribution and the two levers:
    /// (1) free — run the box with `ZKML_GPU_BATCH_SUMCHECK=1`, which moves the
    /// ≈4.8 s fold to the device with no code change; (2) a resident device arm
    /// here, which is the only thing that also removes the 4.6 s of
    /// `res.materialize_ext` D→H nested inside this scope (the eq weights and
    /// the lifted slices are BUILT on the device and then read straight back).
    ///
    /// The win this call delivers today is NOT device work; it is the removal of
    /// `(m−1)` per-walk fixed costs (transcript rounds, rayon fan-out,
    /// allocation). At the July payload that was what dominated the bucket. At
    /// the `fused_head_open` payload it is not.
    pub fn sumcheck_batch_instances_resident(
        &mut self,
        fs: &[&DeviceResident<E>],
        gs: &[&DeviceResident<E>],
        transcript: &mut Transcript,
    ) -> (Vec<E>, crate::sumcheck_ext::BatchInstancesExtProof) {
        let _g = crate::profile::scope("res.sumcheck_batch");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sumcheck_batch");
        assert_eq!(fs.len(), gs.len(), "batched sum-check instance count mismatch");
        assert!(!fs.is_empty(), "at least one instance");
        let n = fs[0].len().trailing_zeros() as usize;
        #[cfg(feature = "cuda_kernels")]
        if crate::gpu1to1::portdev::portdev_on(1) {
            if let Some(out) = self.sumcheck_batch_dev(fs, gs, n, transcript) {
                return out;
            }
        }
        let mut fv: Vec<Vec<E>> = Vec::with_capacity(fs.len());
        let mut gv: Vec<Vec<E>> = Vec::with_capacity(gs.len());
        let r_dl = crate::nvtx::range("sb.download");
        for (f, g) in fs.iter().zip(gs) {
            assert_eq!(f.len(), g.len(), "instance operand length mismatch");
            assert_eq!(f.len(), 1usize << n, "all instances share arity");
            let (mut of, mut og) = (Vec::new(), Vec::new());
            fv.push(self.host_values_ext(f, &mut of).to_vec());
            gv.push(self.host_values_ext(g, &mut og).to_vec());
        }
        drop(r_dl);
        let r_pv = crate::nvtx::range("sb.prove");
        let out = crate::sumcheck_ext::prove_batch_instances_ext(&fv, &gv, transcript);
        drop(r_pv);
        // ONE round loop for all m instances — the α-combined round poly out, the
        // shared challenge in. That the bus traffic no longer scales with m is
        // the same fact as the walk saving.
        for _ in 0..n {
            self.ledger.record_d2h(3 * EXT_ELEM_BYTES);
            self.ledger.record_h2d(EXT_ELEM_BYTES);
        }
        out
    }

    /// On-device DEGREE-3 product sum-check `Σ_x f(x)·g(x)·h(x)` over three
    /// resident ext operands — the reduction an elementwise-product claim needs
    /// (`H = A ⊙ B` weighted by the claim's eq-vector). Same residency profile as
    /// [`sumcheck_resident`]: the O(2ⁿ) operands fold in place and only the
    /// transcript crosses (4 GF(p²) out per round, 1 challenge in). The returned
    /// proof is bit-identical to calling [`prove3_ext`] directly, so the ordinary
    /// `verify3_ext` accepts unchanged.
    ///
    /// DEVICE PATH (`gpu_ntt::sumcheck3_resident_dev`, cuda/gl2_sumcheck3.cu):
    /// fires when ALL THREE operands carry a device handle — which they do in
    /// `resident::reduce::hadamard_reduce` (an `eq_ext_resident` weight and two
    /// `lift_ext_resident` operands). The degree-3 round polys and folds then run
    /// on the resident buffers and NO mirror is read. This is what unblocked
    /// [`GpuPipeline::skip_crypto_oracle`]'s lazy arm: while this op still `req`d
    /// all three mirrors, dropping the crypto-side oracle would have made
    /// `hadamard_reduce` panic on absent operands.
    ///
    /// The host `prove3_ext` remains the FALLBACK whenever an operand lacks a
    /// handle (or the device init fails) — reading through
    /// [`GpuPipeline::host_values_ext`], so a lazy-absent operand costs a bounded
    /// D→H rather than a panic. Both paths produce the identical proof
    /// (`gpu_ref_models::sumcheck3_resident_model` pins the convention on every
    /// build; `sumcheck3_resident_dev_matches_cpu` pins the kernel on the box).
    pub fn sumcheck3_resident(
        &mut self,
        f: &DeviceResident<E>,
        g: &DeviceResident<E>,
        h: &DeviceResident<E>,
        transcript: &mut Transcript,
    ) -> ResidentSumcheck3 {
        let _s = crate::profile::scope("res.sumcheck3");
        if let Some((claimed_sum, proof, point, f_final, g_final, h_final)) = crate::gpu1to1_hook_t!(
            K3,
            "HK3d:k3.res3",
            transcript,
            crate::gpu1to1::k3::hook_sumcheck3_resident(f, g, h, transcript)
        ) {
            let r = ResidentSumcheck3 { claimed_sum, proof, point, f_final, g_final, h_final };
            for _ in 0..r.point.len() {
                self.ledger.record_d2h(4 * EXT_ELEM_BYTES);
                self.ledger.record_h2d(EXT_ELEM_BYTES);
            }
            return r;
        }
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sumcheck3");
        assert_eq!(f.len(), g.len(), "sum-check3 operand length mismatch");
        assert_eq!(f.len(), h.len(), "sum-check3 operand length mismatch");
        let n = f.len().trailing_zeros() as usize;
        debug_assert_eq!(1usize << n, f.len(), "power-of-two length");
        #[cfg(feature = "cuda_kernels")]
        {
            if let (Some(hf), Some(hg), Some(hh)) =
                (f.backing.device_handle(), g.backing.device_handle(), h.backing.device_handle())
            {
                // `None` only on a device-init failure, i.e. before the transcript
                // has been touched — so the host fallback below is still sound.
                if let Some((claimed_sum, proof, point, f_final, g_final, h_final)) = _dp.attempt(crate::gpu_ntt::sumcheck3_resident_dev(&hf, &hg, &hh, f.len(), transcript)) {
                    _dp.hit();
                    for _ in 0..n {
                        self.ledger.record_d2h(4 * EXT_ELEM_BYTES); // degree-3 round-poly out
                        self.ledger.record_h2d(EXT_ELEM_BYTES); // challenge in
                    }
                    return ResidentSumcheck3 {
                        claimed_sum,
                        proof,
                        point,
                        f_final,
                        g_final,
                        h_final,
                    };
                }
            }
        }
        // As in `sumcheck_resident`: three needless copies of the operands, and
        // `prove3_ext` copies them again to fold. See the note there.
        let (mut of, mut og, mut oh) = (Vec::new(), Vec::new(), Vec::new());
        let fv = self.host_values_ext(f, &mut of);
        let gv = self.host_values_ext(g, &mut og);
        let hv = self.host_values_ext(h, &mut oh);
        let (claimed_sum, proof, point, f_final, g_final, h_final) =
            crate::sumcheck_ext::prove3_ext(fv, gv, hv, transcript);
        for _ in 0..n {
            self.ledger.record_d2h(4 * EXT_ELEM_BYTES); // degree-3 round-poly out
            self.ledger.record_h2d(EXT_ELEM_BYTES); // challenge in
        }
        ResidentSumcheck3 { claimed_sum, proof, point, f_final, g_final, h_final }
    }

    /// On-device layer-boundary cast: quantize a resident base activation to the
    /// target format (the now-integer `cast_values`, Stage 2) and re-embed as a
    /// resident base operand for the next matmul. Device-to-device — no transfer.
    /// Returns the resident re-embedded operand and the quantized values (for the
    /// bit-exact gate against the production `cast_values`).
    pub fn cast_resident<T>(&mut self, c: &DeviceResident<B>, frac_bits: u32) -> (DeviceResident<B>, Vec<T>)
    where
        T: crate::dyadic::Dyadic,
    {
        self.cast_resident_scaled::<T>(c, frac_bits, frac_bits)
    }

    /// [`GpuPipeline::cast_resident`] with a **per-tensor scale** — the operand-edge
    /// form (`CODESIGN_ARCHITECTURE.md` §2.2, and `cast::cast_values_scaled_checked`
    /// for the split this rests on).
    ///
    /// `wide_frac` is the exponent the resident WIDE buffer decodes at (a fact
    /// about the dataflow); `target_frac` is the exponent the quantized targets are
    /// stated at (the choice). The quantized output therefore denotes the wide
    /// value scaled by the public `2^(wide_frac − target_frac)`, and the re-embedded
    /// operand sits on `T`'s grid at `target_frac`. With the two equal this IS
    /// `cast_resident`, byte-identical.
    pub fn cast_resident_scaled<T>(
        &mut self,
        c: &DeviceResident<B>,
        wide_frac: u32,
        target_frac: u32,
    ) -> (DeviceResident<B>, Vec<T>)
    where
        T: crate::dyadic::Dyadic,
    {
        let frac_bits = wide_frac;
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.cast");
        if let Some(r) = crate::gpu1to1_hook!(
            A8,
            "H33d:a8.cast",
            crate::gpu1to1::a8::hook_cast::<T>(self, c, wide_frac, target_frac, absent)
        ) {
            return r;
        }
        let mut _dp = crate::gpu_dispatch::Probe::new("res.cast");
        // THE BUS BILL, UNGATED (2026-08-26). The cast quantizes on the host and
        // hands `c.len()` re-embedded field elements to the device, so in lazy mode
        // it is real H→D traffic — `adopt_marked`'s rule, for the same reason:
        // otherwise the ledger stops being a residency proof exactly in the mode
        // whose point is bus discipline. It is billed HERE, outside
        // `cfg(cuda_kernels)`, so the GPU-free suite can gate the residency policy
        // of the cast family (`the_blocked_operand_cast_places_its_output_resident_
        // under_lazy`); it was inside the gate below, which made the policy
        // invisible off a GPU and let `cast_resident_blocked` silently omit it.
        if self.lazy_mirror {
            self.ledger.record_h2d(c.len() * BASE_ELEM_BYTES);
        }
        // No-mirror TIMING path (box-only): keep the cast OUTPUT device-resident so
        // the next `witness_gemm` takes its device fast-path (the residency win).
        // The dyadic-rounding quantize is O(seq·features) and reads the cast
        // INPUT's mirror — which is always present here: a cast input is a host
        // upload or an `adopt_resident_base` output (the sanctioned host non-GEMM
        // result), NEVER an O(2ⁿ) crypto intermediate — then the re-embedded field
        // values are REGISTERED as a resident device buffer with an EMPTY mirror.
        // Bit-exact BY CONSTRUCTION (the same production `cast_values`); a fully-
        // on-device dyadic-cast quantize kernel is a follow-up (the quantize is not
        // the O(2ⁿ) bottleneck the timing number is about). Degrades gracefully:
        // if the input mirror is absent or the register fails, falls through to the
        // host-backed output — never panics.
        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            // The cast quantize has no device kernel yet: it MUST see real host
            // values, so a lazy-absent input is brought back here (one bounded D→H).
            let mut owned = Vec::new();
            let mirror = self.host_values(c, &mut owned);
            if !mirror.is_empty() {
                // A1: the CHECKED cast. `cast_values` aliases silently when the
                // declared frac is not the dataflow's (cap 64 is a no-op over
                // Goldilocks); this panics instead. See
                // `cast::cast_values_checked` for why the cap is only a
                // statistical net and the real barrier is `crate::scale`.
                let q: Vec<T> = crate::cast::cast_values_scaled_checked::<B, T>(mirror, wide_frac, target_frac)
                    .unwrap_or_else(|e| panic!("cast_resident: declared frac {frac_bits} does not decode this buffer ({e:?}) — the frac is not the dataflow's"));
                let reembed: Vec<B> = crate::backend::conv_map(&q, |&v| v.to_field::<B>());
                let u: Vec<u64> = crate::backend::conv_to_u64(&reembed);
                if let Some(gm) = crate::gpu_ntt::GpuMatrix::register(&u) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return (
                        DeviceResident {
                            backing: Backing::Device {
                                handle: std::sync::Arc::new(gm),
                                mirror: Vec::new(),
                            },
                            residency: Residency::Device,
                            id,
                            absent,
                        },
                        q,
                    );
                }
            }
        }
        let mut owned = Vec::new();
        let hv = self.host_values(c, &mut owned);
        crate::scale::trace_cast_site(hv, frac_bits);
        let q: Vec<T> = crate::cast::cast_values_scaled_checked::<B, T>(hv, wide_frac, target_frac)
            .unwrap_or_else(|e| panic!("cast_resident: declared frac {frac_bits} does not decode this buffer ({e:?}) — the frac is not the dataflow's{}", crate::scale::cast_site_diagnosis(hv, frac_bits, &e)));
        let reembed: Vec<B> = q.iter().map(|&v| v.to_field::<B>()).collect();
        let id = self.fresh_id();
        (DeviceResident { backing: Backing::Host(reembed), residency: Residency::Device, id, absent }, q)
    }

    /// **THE PER-BLOCK OPERAND CAST** (wall #6) — [`GpuPipeline::cast_resident_scaled`]
    /// with one [`crate::scale::operand_frac`] per contiguous block of `block`
    /// elements instead of one for the tensor.
    ///
    /// Two things come back: the RE-EMBEDDED operand
    /// ([`crate::cast::blocked_operand_field`] — each target divided by its block's
    /// residual, so the buffer sits on the ONE per-tensor scale the rest of the
    /// pipeline already accounts for) and the quantized targets, which are what the
    /// cast reveal carries.
    ///
    /// `fracs` is derived, not supplied: the caller obtains it from
    /// [`crate::scale::block_operand_fracs`] over the SAME magnitudes the reveal
    /// will carry, and the verifier recomputes it. Passing it in keeps this
    /// function a pure quantizer with no scan of its own.
    pub fn cast_resident_blocked<T>(
        &mut self,
        c: &DeviceResident<B>,
        wide_frac: u32,
        fracs: &[u32],
        block: usize,
        tensor_frac: u32,
    ) -> (DeviceResident<B>, Vec<T>)
    where
        T: crate::dyadic::Dyadic,
    {
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.cast");
        if let Some(r) = crate::gpu1to1_hook!(
            A2a,
            "H38:a2a.cast_blocked",
            crate::gpu1to1::a2a::hook_cast_blocked::<T>(self, c, wide_frac, fracs, block, tensor_frac, absent)
        ) {
            return r;
        }
        let mut _dp = crate::gpu_dispatch::Probe::new("res.cast");
        let mut owned = Vec::new();
        let hv = self.host_values(c, &mut owned);
        crate::scale::trace_cast_site(hv, wide_frac);
        let q: Vec<T> = crate::cast::cast_values_blocked_checked::<B, T>(hv, wide_frac, fracs, block)
            .unwrap_or_else(|e| {
                panic!(
                    "cast_resident_blocked: declared frac {wide_frac} does not decode this \
                     buffer ({e:?}) — the frac is not the dataflow's{}",
                    crate::scale::cast_site_diagnosis(hv, wide_frac, &e)
                )
            });
        let reembed: Vec<B> =
            crate::cast::blocked_operand_field::<B, T>(&q, fracs, block, tensor_frac);
        let id = self.fresh_id();
        // THE RESIDENCY PRECONDITION (2026-08-26). This tail was the ONLY cast in
        // the family that never registered its output on the device, and its one
        // production caller is the `h` operand edge feeding the W_down GEMM. With
        // `Backing::Host` the operand carries no device handle, so
        // `witness_gemm_scaled`'s no-oracle fast path — which requires a handle on
        // BOTH operands — could never fire at `m=seq, k=d_ff, n=d_model` and the
        // down-GEMM paid the full CPU `matmul_field` oracle on every layer.
        // MEASURED on the box (L=4, seq 4096, real Llama-3.2-1B, lazy mirror):
        // 20.2 s of a 28.3 s `res.witness_gemm`, 4 calls, all at that one bucket —
        // and the dispatch census read 100% device because the post-oracle
        // `attempt_fallback` arm still landed the GEMM on the GPU. `gemm.host.ns`
        // was the only honest signal.
        //
        // Same shape as [`GpuPipeline::cast_resident_scaled`]'s no-oracle path:
        // register the re-embedded operand and drop the mirror (the output is
        // `absent`, so any host read routes through `materialize`). Degrades
        // gracefully — a failed register falls through to the host-backed operand
        // and the GEMM's own fallback still runs, so a partly-threaded chain works.
        // The default GPU-free build computes the same values (no branch at all).
        //
        // The H→D is billed UNGATED, exactly as `adopt_marked` bills its adopt:
        // this cast computes on the host and hands the result to the device, so in
        // lazy mode it IS bus traffic, and the ledger is the only residency
        // instrument the GPU-free suite can read. That is what makes
        // `the_blocked_operand_cast_places_its_output_resident_under_lazy` a real
        // gate off a GPU rather than a `cuda_kernels`-only claim
        // (`MEMORY: a cuda-gated test is not a test`).
        if self.lazy_mirror {
            self.ledger.record_h2d(reembed.len() * BASE_ELEM_BYTES); // real upload
        }
        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            let u: Vec<u64> = crate::backend::conv_to_u64(&reembed);
            if let Some(gm) = crate::gpu_ntt::GpuMatrix::register(&u) {
                _dp.hit();
                return (
                    DeviceResident {
                        backing: Backing::Device {
                            handle: std::sync::Arc::new(gm),
                            mirror: Vec::new(),
                        },
                        residency: Residency::Device,
                        id,
                        absent,
                    },
                    q,
                );
            }
        }
        (
            DeviceResident { backing: Backing::Host(reembed), residency: Residency::Device, id, absent },
            q,
        )
    }

    /// Adopt a host-computed buffer as a RESIDENT base handle with NO bus traffic:
    /// the model of a device-to-device NON-GEMM kernel (the attention √d scale,
    /// softmax exp / rowsum-reembed / requant-reembed, RoPE apply, rmsnorm
    /// row-scale) that consumes resident operands and writes a resident output.
    /// The caller computes `out` from the inputs' `host_view` (the CPU-oracle
    /// mirror = the value the transcript would absorb); on device the kernel
    /// writes `out` in place and it stays resident to feed the next matmul /
    /// restrict, so nothing O(2ⁿ) crosses the bus — exactly like `witness_gemm`
    /// and `cast_resident`, which also record no transfer. Under `cuda_kernels`
    /// the box-draft flip backs this with the resident attn-ops kernels
    /// (`gpu_ntt::{gl_affine_resident, softmax_rowsum_resident, softmax_requant_gpu,
    /// gl_rowdot_resident}`, `wide_exp_fixed_gpu`, `rope_apply_gpu`); the mirror
    /// stays the oracle so the value is path-independent.
    pub fn adopt_resident_base(&mut self, out: Vec<B>) -> DeviceResident<B> {
        self.adopt_marked(out, false)
    }

    /// [`GpuPipeline::adopt_resident_base`] for an op whose DEVICE path emits no
    /// mirror: on hardware the adopted buffer would be absent, so the laptop marks
    /// it that way too and the GPU-free suite gates the conversion (see
    /// [`DeviceResident::absent`]).
    /// [`Self::adopt_device`] for an ext buffer (`2 n` interleaved u64), as
    /// `upload_ext` leaves it: device handle plus the full host mirror.
    #[cfg(feature = "cuda_kernels")]
    pub fn adopt_device_ext(&mut self, h: crate::gpu_ntt::GpuMatrix, mirror: Vec<E>) -> DeviceResident<E> {
        let id = self.fresh_id();
        DeviceResident {
            backing: Backing::Device { handle: std::sync::Arc::new(h), mirror },
            residency: Residency::Device,
            id,
            absent: false,
        }
    }

    fn adopt_marked(&mut self, out: Vec<B>, absent: bool) -> DeviceResident<B> {
        let _g = crate::profile::scope("res.adopt");
        // In LAZY mode this is a genuine host→device upload (the op computed on
        // the host because it has no device kernel), so record it — otherwise the
        // ledger silently stops being a residency proof exactly in the mode whose
        // whole point is bus discipline. Non-lazy accounting is unchanged: there
        // the adopt models a device kernel writing its result in place.
        if self.lazy_mirror {
            self.ledger.record_h2d(out.len() * BASE_ELEM_BYTES);
        }
        let id = self.fresh_id();
        let hiding = self.hiding;
        #[cfg(feature = "cuda_kernels")]
        if let Some(m) = crate::gpu1to1_hook!(K2, "H35:k2.adopt", crate::gpu1to1::k2::hook_adopt(&out)) {
            let backing = Backing::Device { handle: std::sync::Arc::new(m), mirror: out };
            let mut d = DeviceResident { backing, residency: Residency::Device, id, absent };
            if hiding {
                d.mark_secret();
            }
            return d;
        }
        // Device-back the adopted buffer (under cuda_kernels) so its output carries
        // a real device handle — otherwise, in a no-mirror timing chain, the next
        // GEMM/op finds no handle and falls back to the (empty) mirror. `back_base`
        // registers a resident GpuMatrix + keeps the mirror as the oracle; the
        // default GPU-free build stays `Backing::Host` (byte-identical). Under a
        // hiding profile the buffer moves (no plain copy is freed) and its handle
        // is secret: the mirror and the device block are zeroed at the free.
        let backing = if hiding || crate::backend::host_par_conv() {
            back_base_owned(out, hiding)
        } else {
            back_base(&out, false)
        };
        let mut d = DeviceResident { backing, residency: Residency::Device, id, absent };
        if hiding {
            d.mark_secret();
        }
        d
    }

    /// Wrap a device buffer a 1:1 twin produced, with its host mirror.
    /// No transfer is recorded: the twin's kernel wrote the buffer in place.
    #[cfg(feature = "cuda_kernels")]
    pub fn adopt_device(&mut self, h: crate::gpu_ntt::GpuMatrix, mirror: Vec<B>, absent: bool) -> DeviceResident<B> {
        let id = self.fresh_id();
        DeviceResident {
            backing: Backing::Device { handle: std::sync::Arc::new(h), mirror },
            residency: Residency::Device,
            id,
            absent,
        }
    }
}

impl GpuPipeline {
    /// On-device transpose of a resident base matrix (`rows × cols` row-major →
    /// `cols × rows`). Device-to-device — no transfer. Models the operand
    /// transpose the backward matmuls need (`xᵀ`, `Wᵀ`); on hardware it is an
    /// access-pattern rewrite, the buffer never leaves the GPU.
    pub fn transpose_resident(&mut self, m: &DeviceResident<B>, rows: usize, cols: usize) -> DeviceResident<B> {
        let absent = self.out_absent();
        assert_eq!(m.len(), rows * cols, "transpose shape");
        let _g = crate::profile::scope("res.transpose");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.transpose");
        // No-mirror TIMING path (box-only): transpose the resident buffer on device
        // (`resident_transpose_dev`, a pure index permute — bit-exact), keeping the
        // result RESIDENT with an EMPTY mirror. Degrades gracefully (falls through
        // to the mirror permute if the input isn't resident yet).
        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let Some(h) = m.backing.device_handle() {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_transpose_dev(&h, rows, cols)) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let mut om = Vec::new();
        let src = self.host_values(m, &mut om);
        let mut out = vec![B::zero(); rows * cols];
        Self::transpose_host(src, &mut out, rows, cols);
        let id = self.fresh_id();
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    /// The host transpose behind [`GpuPipeline::transpose_resident`]:
    /// `out[c·rows + r] = src[r·cols + c]`.
    ///
    /// **This is a PERMUTATION, not a reduction.** Every output index is written
    /// exactly once from exactly one input index, so splitting the output across
    /// threads is bit-identical *by construction* — there is no associativity
    /// question to argue, unlike `rlc_host`'s accumulation or `eq_host`'s
    /// product. `the_parallel_transpose_is_byte_equal_to_the_serial_loops` still
    /// demands it against the verbatim double loop, at shapes on both sides of
    /// `PAR_MIN` and both sides of `TILE`, including non-multiples of the tile.
    ///
    /// It is written over TILES rather than plain rows because the serial loop it
    /// replaces was not slow for want of threads — it measured **0.92×** against
    /// a `RAYON_NUM_THREADS=1` control while being 34.6% of `witness.bwd`. One of
    /// its two index streams is always strided by a whole row, so at the training
    /// shapes (up to 2048 × 8192 = 134 MiB) every element costs a cache line and,
    /// past the row count, a TLB entry. A `TILE × TILE` block keeps both streams
    /// inside a handful of lines; the parallelism is then over blocks of output
    /// rows, which is what a thread can own without sharing a cache line.
    fn transpose_host(src: &[B], out: &mut [B], rows: usize, cols: usize) {
        use rayon::prelude::*;
        /// 64 base elements = 512 B = 8 cache lines per tile row; a `TILE × TILE`
        /// pair of tiles is 64 KiB, comfortably inside L2.
        const TILE: usize = 64;
        const PAR_MIN: usize = 1 << 12;
        let body = |c0: usize, dst: &mut [B]| {
            // `dst` is the output rows `[c0, c0 + nc)`, contiguous, each `rows`
            // long. The inner loop runs over `c` so the SOURCE read is
            // sequential; the destination writes land in `nc ≤ TILE` distinct
            // lines, and the `r0` tiling is what keeps those lines resident
            // across the whole row block instead of evicting them `rows` times.
            let nc = dst.len() / rows;
            for r0 in (0..rows).step_by(TILE) {
                let r1 = (r0 + TILE).min(rows);
                for r in r0..r1 {
                    let base = r * cols + c0;
                    for c in 0..nc {
                        dst[c * rows + r] = src[base + c];
                    }
                }
            }
        };
        if rows * cols >= PAR_MIN {
            out.par_chunks_mut(TILE * rows).enumerate().for_each(|(t, dst)| body(t * TILE, dst));
        } else {
            body(0, out);
        }
    }

    /// On-device SGD master update `w_new = w − lr·grad` (field arithmetic on the
    /// fp32-master representation — the underflow-safe update). Device-to-device,
    /// no transfer: the master, the gradient, and the updated master all stay
    /// resident across the step. Consumes handles by reference.
    pub fn sgd_update(&mut self, w: &DeviceResident<B>, grad: &DeviceResident<B>, lr: B) -> DeviceResident<B> {
        let absent = self.out_absent();
        assert_eq!(w.len(), grad.len(), "sgd_update shape mismatch");
        let _g = crate::profile::scope("res.sgd");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.sgd");
        // No-mirror TIMING path (box-only): the master update `w − lr·g` on device
        // (`resident_sgd_dev`, Goldilocks sub/mul — bit-exact), result RESIDENT with
        // an EMPTY mirror. Degrades gracefully if either operand isn't resident.
        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let (Some(hw), Some(hg)) = (w.backing.device_handle(), grad.backing.device_handle()) {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_sgd_dev(&hw, &hg, lr, w.len())) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let out: Vec<B> =
            {
            let (mut ow, mut og) = (Vec::new(), Vec::new());
            let wm = self.host_values(w, &mut ow).to_vec();
            let gm = self.host_values(grad, &mut og);
            wm.iter().zip(gm).map(|(&a, &g)| a - lr * g).collect()
        };
        let id = self.fresh_id();
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }
}

// ===========================================================================
// Resident MLP NON-SPINE ops (arch §4): the elementwise / lookup / norm
// computations that sit BETWEEN the spine projection GEMMs in a faithful SwiGLU
// MLP block. Composed by `crate::resident::mlp::block` to run a whole MLP block
// device-to-device. Each mirrors the `transpose_resident`/`sgd_update` pattern:
// the CPU mirror (the bit-exact oracle) always runs via the `resident::mlp::ops`
// reference (== the `.cu` kernel byte-for-byte); under `cuda_kernels`, when the
// operands are truly device-resident, the op ALSO runs on the device kernel and
// keeps the O(2ⁿ) result RESIDENT (`Backing::Device`) so the next op consumes it
// in place. NONE record bus traffic — the tensors never cross PCIe. The only
// host inputs are the arch-sanctioned O(seq) scalars (rmsnorm `rf`/`coef`) and
// the gather `perm` (modeled as on-device leading-bit index extraction from the
// resident operand), NOT the O(2ⁿ) buffers the residency invariant forbids.
impl GpuPipeline {
    /// Elementwise hadamard product `out[i] = a[i]·b[i]` (the MLP forward
    /// `h = silu ⊙ up`, and the d-SiLU `grad_gate = grad_silu ⊙ silu'`).
    /// Device-to-device, no transfer.
    pub fn hadamard_resident(&mut self, a: &DeviceResident<B>, b: &DeviceResident<B>) -> DeviceResident<B> {
        let absent = self.out_absent();
        assert_eq!(a.len(), b.len(), "hadamard_resident shape mismatch");
        let _g = crate::profile::scope("res.hadamard");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.hadamard");
        // No-mirror TIMING path (box-only): device hadamard, empty mirror; skip the
        // CPU `hadamard_ref` oracle (which would read possibly-empty input mirrors).
        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let (Some(ha), Some(hb)) = (a.backing.device_handle(), b.backing.device_handle()) {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_hadamard_dev(&ha, &hb, a.len())) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let out = {
            let (mut oa, mut ob) = (Vec::new(), Vec::new());
            let am = self.host_values(a, &mut oa).to_vec();
            crate::resident::mlp::ops::hadamard_ref(&am, self.host_values(b, &mut ob))
        };
        let id = self.fresh_id();
        #[cfg(feature = "cuda_kernels")]
        {
            if let (Some(ha), Some(hb)) = (a.backing.device_handle(), b.backing.device_handle()) {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_hadamard_dev(&ha, &hb, a.len())) {
                    _dp.hit();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: out },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    /// Elementwise field add `out[i] = a[i] + b[i]` — the backward join
    /// `grad_normed = grad_normed_g + grad_normed_u` (the gate + up paths).
    /// Device-to-device, no transfer. Host-mirror-backed in the model (the device
    /// flip mirrors `transpose_resident`/`sgd_update`: a box-draft follow-up).
    pub fn add_resident(&mut self, a: &DeviceResident<B>, b: &DeviceResident<B>) -> DeviceResident<B> {
        let absent = self.out_absent();
        assert_eq!(a.len(), b.len(), "add_resident shape mismatch");
        let _g = crate::profile::scope("res.add");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.add");
        // No-mirror TIMING path (box-only): elementwise field add on device
        // (`resident_add_dev`, Goldilocks add — bit-exact), result RESIDENT with an
        // EMPTY mirror. Degrades gracefully if either operand isn't resident.
        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let (Some(ha), Some(hb)) = (a.backing.device_handle(), b.backing.device_handle()) {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_add_dev(&ha, &hb, a.len())) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let out: Vec<B> =
            {
            let (mut oa, mut ob) = (Vec::new(), Vec::new());
            let am = self.host_values(a, &mut oa).to_vec();
            am.iter().zip(self.host_values(b, &mut ob)).map(|(&x, &y)| x + y).collect()
        };
        let id = self.fresh_id();
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    /// The d-hadamard (VJP of `h = silu ⊙ up`): returns the two resident
    /// gradients `(grad_silu = grad_h ⊙ up, grad_up = grad_h ⊙ silu)`.
    /// Device-to-device, no transfer.
    pub fn dmul_resident(
        &mut self,
        grad_h: &DeviceResident<B>,
        up: &DeviceResident<B>,
        silu: &DeviceResident<B>,
    ) -> (DeviceResident<B>, DeviceResident<B>) {
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.dmul");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.dmul");
        let n = grad_h.len();
        // No-mirror TIMING path (box-only): device dmul (two resident outputs, empty
        // mirrors); skip the CPU `dmul_ref` oracle.
        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let (Some(hh), Some(hu), Some(hs)) =
                (grad_h.backing.device_handle(), up.backing.device_handle(), silu.backing.device_handle())
            {
                if let Some((dgs, dgu)) = _dp.attempt(crate::gpu_ntt::resident_dmul_dev(&hh, &hu, &hs, n)) {
                    _dp.hit();
                    let (id_s, id_u) = (self.fresh_id(), self.fresh_id());
                    return (
                        DeviceResident {
                            backing: Backing::Device { handle: std::sync::Arc::new(dgs), mirror: Vec::new() },
                            residency: Residency::Device,
                            id: id_s,
                            absent,
                        },
                        DeviceResident {
                            backing: Backing::Device { handle: std::sync::Arc::new(dgu), mirror: Vec::new() },
                            residency: Residency::Device,
                            id: id_u,
                            absent,
                        },
                    );
                }
            }
        }
        let (gs, gu) =
            {
            let (mut oh, mut ou, mut os) = (Vec::new(), Vec::new(), Vec::new());
            let hm = self.host_values(grad_h, &mut oh).to_vec();
            let um = self.host_values(up, &mut ou).to_vec();
            crate::resident::mlp::ops::dmul_ref(&hm, &um, self.host_values(silu, &mut os))
        };
        let (id_s, id_u) = (self.fresh_id(), self.fresh_id());
        #[cfg(feature = "cuda_kernels")]
        {
            if let (Some(hh), Some(hu), Some(hs)) =
                (grad_h.backing.device_handle(), up.backing.device_handle(), silu.backing.device_handle())
            {
                if let Some((dgs, dgu)) = _dp.attempt(crate::gpu_ntt::resident_dmul_dev(&hh, &hu, &hs, n)) {
                    _dp.hit();
                    return (
                        DeviceResident {
                            backing: Backing::Device { handle: std::sync::Arc::new(dgs), mirror: gs },
                            residency: Residency::Device,
                            id: id_s,
                            absent,
                        },
                        DeviceResident {
                            backing: Backing::Device { handle: std::sync::Arc::new(dgu), mirror: gu },
                            residency: Residency::Device,
                            id: id_u,
                            absent,
                        },
                    );
                }
            }
        }
        (
            DeviceResident { backing: Backing::Host(gs), residency: Residency::Device, id: id_s, absent },
            DeviceResident { backing: Backing::Host(gu), residency: Residency::Device, id: id_u, absent },
        )
    }

    /// silu / dsilu as a table gather `out[i] = table[perm[i]]` — the SiLU lookup
    /// (silu table) and its derivative (deriv table); only `table` differs. The
    /// public `table` is a resident one-time upload; `perm` is the per-element
    /// index (modeled as on-device leading-bit extraction from the resident
    /// operand — integer, no host round-trip). Device-to-device, no transfer.
    pub fn gather_resident(&mut self, table: &DeviceResident<B>, perm: &[usize]) -> DeviceResident<B> {
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.gather");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.gather");
        // No-mirror TIMING path (box-only): device gather, empty mirror; skip the
        // CPU `gather_ref` oracle. (`table` is a one-time resident upload.)
        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let Some(ht) = table.backing.device_handle() {
                use rayon::prelude::*;
                let perm_u32: Vec<u32> = if perm.len() >= (1 << 16) {
                    perm.par_iter().map(|&p| p as u32).collect()
                } else {
                    perm.iter().map(|&p| p as u32).collect()
                };
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_gather_dev(&ht, &perm_u32, perm.len())) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let out = {
            let mut ot = Vec::new();
            crate::resident::mlp::ops::gather_ref(self.host_values(table, &mut ot), perm)
        };
        let id = self.fresh_id();
        #[cfg(feature = "cuda_kernels")]
        {
            if let Some(ht) = table.backing.device_handle() {
                use rayon::prelude::*;
                let perm_u32: Vec<u32> = if perm.len() >= (1 << 16) {
                    perm.par_iter().map(|&p| p as u32).collect()
                } else {
                    perm.iter().map(|&p| p as u32).collect()
                };
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_gather_dev(&ht, &perm_u32, perm.len())) {
                    _dp.hit();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: out },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    /// SiLU gather from the resident gate with the bin index computed on the device
    /// (`gpu_ntt::silu_gather_dev`): the output of `derive_perm` + [`Self::gather_resident`]
    /// without the gate D2H, the host permutation or its H2D. `None` (the caller keeps the
    /// host path) unless the witness oracle is skipped and both buffers are resident.
    #[cfg(feature = "cuda_kernels")]
    pub fn silu_gather_fused(
        &mut self,
        table: &DeviceResident<B>,
        gate: &DeviceResident<B>,
        gate_frac: u32,
        gate_shift: i64,
    ) -> Option<DeviceResident<B>> {
        if !self.skip_witness_oracle() {
            return None;
        }
        let (ht, hg) = (table.backing.device_handle()?, gate.backing.device_handle()?);
        let absent = self.out_absent();
        let _g = crate::profile::scope("res.gather");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.gather");
        let gm = _dp.attempt(crate::gpu_ntt::silu_gather_dev(&ht, &hg, gate_frac, gate_shift))?;
        _dp.hit();
        let id = self.fresh_id();
        Some(DeviceResident {
            backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
            residency: Residency::Device,
            id,
            absent,
        })
    }

    #[cfg(not(feature = "cuda_kernels"))]
    pub fn silu_gather_fused(
        &mut self,
        _table: &DeviceResident<B>,
        _gate: &DeviceResident<B>,
        _gate_frac: u32,
        _gate_shift: i64,
    ) -> Option<DeviceResident<B>> {
        None
    }

    /// RMSNorm forward `normed[r,c] = x[r,c]·rf[r]`, `x` resident (`rows × cols`),
    /// `rf` the per-row (host) reciprocal-sqrt scalar — the arch's sanctioned
    /// O(seq) host-scalar split (no on-device rsqrt). Device-to-device, no
    /// O(2ⁿ) transfer.
    pub fn rmsnorm_resident(
        &mut self,
        x: &DeviceResident<B>,
        rf: &[B],
        rows: usize,
        cols: usize,
    ) -> DeviceResident<B> {
        let absent = self.out_absent();
        assert_eq!(x.len(), rows * cols, "rmsnorm_resident shape mismatch");
        let _g = crate::profile::scope("res.rmsnorm");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.rmsnorm");
        // No-mirror TIMING path (box-only): device rmsnorm (per-row host scalar rf),
        // empty mirror; skip the CPU `rmsnorm_ref` oracle.
        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let Some(hx) = x.backing.device_handle() {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_rmsnorm_dev(&hx, rf, rows, cols)) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let out = {
            let mut ox = Vec::new();
            crate::resident::mlp::ops::rmsnorm_ref(self.host_values(x, &mut ox), rf, rows, cols)
        };
        let id = self.fresh_id();
        #[cfg(feature = "cuda_kernels")]
        {
            if let Some(hx) = x.backing.device_handle() {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_rmsnorm_dev(&hx, rf, rows, cols)) {
                    _dp.hit();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: out },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }

    /// RMSNorm backward VJP `grad_x[r,c] = rf[r]·grad_normed[r,c] − cr[r]·x[r,c]`
    /// with `cr[r] = coef[r]·Σ_c grad_normed[r,c]·x[r,c]`, `coef[r] = rf[r]³·2^-nm`
    /// host-computed (O(seq)). `grad_normed`/`x` resident. Device-to-device, no
    /// O(2ⁿ) transfer.
    pub fn drmsnorm_resident(
        &mut self,
        grad_normed: &DeviceResident<B>,
        x: &DeviceResident<B>,
        rf: &[B],
        coef: &[B],
        rows: usize,
        cols: usize,
    ) -> DeviceResident<B> {
        let absent = self.out_absent();
        assert_eq!(grad_normed.len(), rows * cols, "drmsnorm_resident shape mismatch");
        assert_eq!(x.len(), rows * cols, "drmsnorm_resident shape mismatch");
        let _g = crate::profile::scope("res.drmsnorm");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.drmsnorm");
        // No-mirror TIMING path (box-only): device drmsnorm (host O(seq) rf/coef),
        // empty mirror; skip the CPU `drmsnorm_ref` oracle.
        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let (Some(hg), Some(hx)) = (grad_normed.backing.device_handle(), x.backing.device_handle()) {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_drmsnorm_dev(&hg, &hx, rf, coef, rows, cols)) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let (mut ogn, mut ox) = (Vec::new(), Vec::new());
        let gn_h = self.host_values(grad_normed, &mut ogn).to_vec();
        let out = crate::resident::mlp::ops::drmsnorm_ref(
            &gn_h,
            self.host_values(x, &mut ox),
            rf,
            coef,
            rows,
            cols,
        );
        let id = self.fresh_id();
        #[cfg(feature = "cuda_kernels")]
        {
            if let (Some(hg), Some(hx)) = (grad_normed.backing.device_handle(), x.backing.device_handle()) {
                if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_drmsnorm_dev(&hg, &hx, rf, coef, rows, cols)) {
                    _dp.hit();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: out },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        DeviceResident { backing: Backing::Host(out), residency: Residency::Device, id, absent }
    }
}

// ===========================================================================
// Resident ATTENTION NON-SPINE, NON-GEMM ops (arch §4): the elementwise / table /
// reduction / integer-division computations that sit BETWEEN the attention GEMM
// spine (QKᵀ, P·V, the projections) in a faithful GQA attention block. Composed
// by `crate::resident::attn::block` / `resident::model::faithful` / `..._inference` to
// run a WHOLE attention block device-to-device with NO host island (the residency
// INVARIANT: no O(2ⁿ) activation re-crosses the bus mid-proof — the attn non-GEMM
// ops must ALSO run on-device or they become CPU islands that break residency AND
// make the timing wall-clock UNDER-COUNT the attention cost).
//
// Each mirrors the MLP-resident pattern above: the CPU MIRROR (the bit-exact
// oracle == the value the transcript absorbs) always runs via the
// `resident::attn::ops` / `rope` / `wide_exp` reference in the DEFAULT build, and
// under `cuda_kernels` + `timing_only` + a truly device-resident input the op runs
// the REAL device kernel and keeps its result RESIDENT (empty mirror) so the
// wall-clock is the true device-only prover. Graceful fallthrough: if the input is
// not resident (or the kernel returns `None`), it degrades to the oracle — never
// panics. The DEFAULT (GPU-free) build is byte-identical to the old inline oracle.
//
// RESIDENCY FIDELITY (box-only, flagged): three ops have a device-RESIDENT
// (`_dev`) kernel — the √d affine (`gl_affine_resident`), the softmax row-sum
// (`softmax_rowsum_resident`) and the dsoftmax row-dot (`gl_rowdot_resident`) — so
// they consume the upstream device HANDLE with ZERO extra bus traffic. RoPE
// (`rope_apply_gpu`), the wide-exp recombine (`wide_exp_fixed_gpu`) and the softmax
// requant (`softmax_requant_gpu`) currently have ONLY a HOST-input device kernel
// (no `_dev` entry point in `cuda/`), so in timing they run the REAL GPU kernel via
// its host wrapper on a shape-correct buffer — this COUNTS the kernel's compute
// cost (fixing the omission the placeholders left) but still pays the wrapper's own
// H↔D copy a future `_dev` kernel would remove. The host inputs the arch sanctions
// (√d const, causal mask, RoPE cos/sin tables, exp digit tables, requant `up`) are
// NOT the O(2ⁿ) buffers the residency invariant forbids.
impl GpuPipeline {
    /// RoPE apply witness `y = C⊙x + S⊙swap(x)` (the per-head rotary embedding of
    /// the Q/K projections), `x` resident (`2^n_row_vars × 2^n_col_vars`). Bit-
    /// identical to `rope::rope_apply`. Device-to-device (see the module note:
    /// no `_dev` kernel yet, so timing runs the real kernel via the host wrapper).
    pub fn rope_resident(
        &mut self,
        x: &DeviceResident<B>,
        rope_cfg: &crate::rope::RopeConfig,
        n_row_vars: usize,
        n_col_vars: usize,
    ) -> DeviceResident<B> {
        let absent = self.out_absent();
        let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
        assert_eq!(x.len(), rows * cols, "rope_resident shape mismatch");
        let _g = crate::profile::scope("res.rope");
        if let Some(r) = crate::gpu1to1_hook!(
            A8,
            "H33b:a8.rope",
            crate::gpu1to1::a8::hook_rope(self, x, rope_cfg, n_row_vars, n_col_vars, absent)
        ) {
            return r;
        }
        let mut _dp = crate::gpu_dispatch::Probe::new("res.rope");
        // No-mirror TIMING path (box-only): run the real RoPE kernel and keep the
        // result RESIDENT with an EMPTY mirror; skip the CPU `rope_apply` oracle
        // (which would read the input's now-empty mirror). Degrades gracefully.
        // TIMING-ONLY DELIBERATELY (not `skip_witness_oracle`): the host RoPE
        // wrapper below is fed PLACEHOLDER zeros, so this branch is a COST MODEL,
        // not a computation. The SOUND lazy-mirror mode must keep the real oracle
        // — a `_dev` RoPE kernel is what would let lazy skip it too.
        #[cfg(feature = "cuda_kernels")]
        if self.timing_only && x.backing.device_handle().is_some() {
            let sp = rope_cfg.spec();
            let cu: Vec<u64> = sp.cos.iter().map(|&f| crate::gpu_ntt::to_u64(f)).collect();
            let su: Vec<u64> = sp.sin.iter().map(|&f| crate::gpu_ntt::to_u64(f)).collect();
            // No `_dev` RoPE kernel: the host wrapper needs a host `x`; the timing
            // wall-clock is data-independent at fixed shape, so feed a shape-correct
            // buffer (never a resident-intermediate read) and register the result.
            let xu = vec![0u64; rows * cols];
            if let Some(yu) = _dp.attempt(crate::gpu_ntt::rope_apply_gpu(&cu, &su, &xu, rows, cols)) {
                _dp.hit();
                if let Some(gm) = crate::gpu_ntt::GpuMatrix::register(&yu) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent,
                    };
                }
            }
        }
        let mut ox = Vec::new();
        let m = Matrix::new(self.host_values(x, &mut ox).to_vec(), n_row_vars, n_col_vars);
        let out = crate::rope::rope_apply(rope_cfg, &m).evals;
        self.adopt_marked(out, absent)
    }

    /// √d score scale `y = x·c + mask` (the `scaled = scores·2^-½ + mask` affine and
    /// its backward `grad_scores = grad_scaled·2^-½`), `x` resident. `c` is the
    /// host field constant `2^-½`; `mask` the public causal mask (host, sanctioned).
    /// Bit-identical to `resident::attn::ops::gl_affine_model`.
    /// Opens a scope in which every `affine_resident` call that passes the same
    /// `mask` slice (same address and length, borrowed unchanged for the whole
    /// scope) shares one device copy of it. Close it with `end_mask_scope`.
    pub fn begin_mask_scope(&mut self) {
        #[cfg(feature = "cuda_kernels")]
        match self.mask_scope.as_mut() {
            Some(m) => m.depth += 1,
            None => self.mask_scope = Some(MaskScope { ptr: 0, len: 0, dev: None, depth: 1 }),
        }
    }

    /// Closes the scope and frees the shared device mask when the outermost scope exits.
    pub fn end_mask_scope(&mut self) {
        #[cfg(feature = "cuda_kernels")]
        if let Some(m) = self.mask_scope.as_mut() {
            m.depth = m.depth.saturating_sub(1);
            if m.depth == 0 {
                self.mask_scope = None;
            }
        }
    }

    pub fn affine_resident(&mut self, x: &DeviceResident<B>, c: B, mask: &[B]) -> DeviceResident<B> {
        self.affine_resident_inner(x, c, mask, None)
    }

    pub(crate) fn affine_resident_u64(
        &mut self,
        x: &DeviceResident<B>,
        c: B,
        mask: &[B],
        mask_u64: &[u64],
    ) -> DeviceResident<B> {
        self.affine_resident_inner(x, c, mask, Some(mask_u64))
    }

    fn affine_resident_inner(
        &mut self,
        x: &DeviceResident<B>,
        c: B,
        mask: &[B],
        mask_u64: Option<&[u64]>,
    ) -> DeviceResident<B> {
        let absent = self.out_absent();
        assert_eq!(x.len(), mask.len(), "affine_resident mask/x length mismatch");
        let _g = crate::profile::scope("res.affine");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.affine");
        // No-mirror TIMING path (box-only): device √d scale against the resident
        // scores + a resident copy of the public mask, result RESIDENT (empty
        // mirror). Skip the CPU `gl_affine_model` oracle. Degrades gracefully.
        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let Some(hx) = x.backing.device_handle() {
                let key = (mask.as_ptr() as usize, mask.len());
                let in_scope = self.mask_scope.is_some();
                let shared = self.mask_scope.as_ref().is_some_and(|m| m.dev.is_some() && (m.ptr, m.len) == key);
                let mut local = None;
                if !shared {
                    let owned_u: Vec<u64>;
                    let mask_u: &[u64] = match mask_u64 {
                        Some(u) if u.len() == mask.len() => u,
                        _ => {
                            owned_u = crate::backend::conv_to_u64(mask);
                            &owned_u
                        }
                    };
                    if self.lazy_mirror {
                        // One public-mask upload per head, or per scope.
                        self.ledger.record_h2d(mask_u.len() * BASE_ELEM_BYTES);
                    }
                    let reg = crate::gpu1to1::k2::xfer::adopt_u64(mask_u)
                        .ok()
                        .or_else(|| crate::gpu_ntt::GpuMatrix::register(mask_u));
                    match self.mask_scope.as_mut() {
                        Some(m) => {
                            m.ptr = key.0;
                            m.len = key.1;
                            m.dev = reg;
                        }
                        None => local = reg,
                    }
                }
                let mask_dev = if in_scope { self.mask_scope.as_ref().and_then(|m| m.dev.as_ref()) } else { local.as_ref() };
                if let Some(mask_gm) = mask_dev {
                    _dp.hit();
                    if let Some(gm) = _dp.attempt(crate::gpu_ntt::resident_gl_affine_dev(
                        &hx,
                        crate::gpu_ntt::to_u64(c),
                        mask_gm,
                        x.len(),
                    )) {
                        let id = self.fresh_id();
                        return DeviceResident {
                            backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                            residency: Residency::Device,
                            id,
                            absent,
                        };
                    }
                }
            }
        }
        let out = {
            let mut ox = Vec::new();
            crate::resident::attn::ops::gl_affine_model(self.host_values(x, &mut ox), c, mask)
        };
        self.adopt_marked(out, absent)
    }

    /// Wide-softmax exp recombine `exp = wideexp(scaled)` — the committed-INTEGER
    /// softmax numerators (NO f64 exp/ln), `scaled` resident (`rows × cols`).
    /// Returns the exp field values RESIDENT (each `< 2^out_frac_bits`, so the field
    /// canonical == the integer). Bit-identical to the per-row `score_digits` +
    /// `WideExpTables::exp_fixed_from_digits` used by the faithful prover.
    pub fn wide_exp_resident(
        &mut self,
        scaled: &DeviceResident<B>,
        tables: &crate::wide_exp::WideExpTables<B>,
        cfg: &crate::wide_exp::WideExpConfig,
        rows: usize,
        cols: usize,
    ) -> DeviceResident<B> {
        assert_eq!(scaled.len(), rows * cols, "wide_exp_resident shape mismatch");
        let _g = crate::profile::scope("res.wide_exp");
        if let Some(r) = crate::gpu1to1_hook!(
            A8,
            "H33a:a8.wide_exp",
            crate::gpu1to1::a8::hook_wide_exp(self, scaled, tables, cfg, rows, cols)
        ) {
            return r;
        }
        let mut _dp = crate::gpu_dispatch::Probe::new("res.wide_exp");
        // No-mirror TIMING path (box-only): run the real wide-exp table recombine
        // kernel and keep the exp RESIDENT (empty mirror); skip the CPU oracle. No
        // `_dev` kernel (host wrapper), so feed shape-correct placeholder digits —
        // the recombine cost is per-element/table-size, data-independent at shape.
        // TIMING-ONLY DELIBERATELY (not `skip_oracle`): the placeholder digits make
        // this a cost model, not a correct computation, so the SOUND lazy-mirror
        // mode must keep running the real oracle here. Making wide_exp device-exact
        // is what would let lazy mode skip it too.
        #[cfg(feature = "cuda_kernels")]
        if self.timing_only && scaled.backing.device_handle().is_some() {
            let table_size = 1usize << cfg.digit_bits;
            let num_digits = cfg.num_digits as usize;
            let mut tables_flat = Vec::with_capacity(num_digits * table_size);
            for t in &tables.int_tables {
                tables_flat.extend_from_slice(t);
            }
            let n_elems = rows * cols;
            let digits_flat = vec![0u64; n_elems * num_digits];
            if let Some(expu) = _dp.attempt(crate::gpu_ntt::wide_exp_fixed_gpu(
                &tables_flat,
                table_size,
                num_digits,
                &digits_flat,
                n_elems,
                cfg.out_frac_bits,
            )) {
                if let Some(gm) = crate::gpu_ntt::GpuMatrix::register(&expu) {
                    _dp.hit();
                    let id = self.fresh_id();
                    return DeviceResident {
                        backing: Backing::Device { handle: std::sync::Arc::new(gm), mirror: Vec::new() },
                        residency: Residency::Device,
                        id,
                        absent: false,
                    };
                }
            }
        }
        // THE HOST WIDE-EXP — and on the sound path there is no other kind, because
        // the device arm above is `timing_only` (placeholder digits). This is
        // therefore what the largest measured bucket in the system is MADE of.
        //
        // MEASURED, box 2026-08-25, real Llama-3.2-1B, seq 4096, RTX PRO 6000,
        // `res.wide_exp` inside `fwd.witness`, fitted over L = 4,5,8,9,10:
        //   res.wide_exp     =   5.17 + 34.21·L  s
        //   res.witness_gemm = 176.10 + 12.02·L  s
        // so wide_exp OVERTAKES the witness GEMM at L ~ 7.7 (first visible at L=8:
        // 276.3 s vs 270.2 s), and at the L=16 reference shape it is ~552 s of a
        // ~1522 s forward — the single largest leaf in the prover, ~36%, against
        // the GEMM's ~24%. The residency census in the same run reads
        // `res.wide_exp  0 DEVICE / 384 notres / 0.0%`: all of it is host, on a box
        // whose GPU is 100% idle for this op.
        //
        // TWO THINGS WERE WRONG WITH IT, and neither needed new machinery:
        //
        //  1. **It was serial.** A `for i in 0..rows` over a pure per-row map, and
        //     `zkml-reduction/src/wide_exp.rs` contains no `par_iter` anywhere, so
        //     nothing underneath recovered the parallelism either. One core, over
        //     H·s^2 = 32·4096^2 elements per layer. (`MEMORY:
        //     serial-loop-in-parallel-code` — the same shape, again.)
        //  2. **It allocated a `Vec<u64>` PER ELEMENT.** `score_digits` builds a
        //     `Vec<Vec<u64>>`, i.e. 16.8 M heap allocations per call at this shape,
        //     purely to hand `exp_fixed_from_digits` a slice it immediately folds.
        //
        // Both are fixed by REUSE, not by new code: `score_deltas` is what
        // `score_digits` itself calls, minus the per-element `Vec`, and
        // `exp_fixed_from_delta` is the allocation-free fold — already in tree and
        // already pinned BIT-IDENTICAL to the digit form by
        // `stark::wide_exp_ext::tests::exp_fixed_from_delta_matches_the_digit_form`.
        // So this moves no value, which is the whole requirement (the witness IS
        // the statement), and the rewrite is pinned element-for-element by
        // `lazy_mirror_tests::the_parallel_allocation_free_wide_exp_is_bit_identical`.
        //
        // MEASURED here, laptop 22 threads, real 1B widths at L=1 seq 1024:
        // `res.wide_exp` 3.816 s -> 0.463 s, 8.24x, FS fingerprint unmoved.
        //
        // Left alone deliberately: `score_deltas`' own internal maps stay serial.
        // Rows are the outer axis and there are thousands of them, so the outer
        // parallelism is already enough — and that function lives in the VERIFIER
        // crate, which is not a place to add a dependency for a win nobody measured.
        let mut owned = Vec::new();
        let scaled_m = self.host_values(scaled, &mut owned);
        let mut exp_field = vec![B::default(); rows * cols];
        use rayon::prelude::*;
        exp_field.par_chunks_mut(cols.max(1)).enumerate().for_each(|(i, out): (usize, &mut [B])| {
            let (_m, deltas) = crate::wide_exp::score_deltas(&scaled_m[i * cols..(i + 1) * cols], cfg);
            for (o, d) in out.iter_mut().zip(deltas) {
                *o = B::from(tables.exp_fixed_from_delta(d));
            }
        });
        self.adopt_resident_base(exp_field)
    }

    /// Softmax per-row denominator `D[r] = Σ_c exp[r,c]` (u128) — the REVEALED
    /// softmax denominator, `exp` resident. Bit-identical to
    /// `resident::attn::ops::rowsum_u128_model`. The small per-row `D` vector is a
    /// transcript reveal (accounted by the caller), not a residency round-trip.
    pub fn softmax_rowsum(&mut self, exp: &DeviceResident<B>, rows: usize, cols: usize) -> Vec<u128> {
        assert_eq!(exp.len(), rows * cols, "softmax_rowsum shape mismatch");
        let _g = crate::profile::scope("res.rowsum");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.rowsum");
        // No-mirror path (box-only): device row-sum over the RESIDENT exp buffer;
        // only the per-row u128 reveal crosses D→H. Skip the CPU oracle.
        #[cfg(feature = "cuda_kernels")]
        // A WRONG DEVICE ROW-SUM IS LOUD, NOT SILENT. This guard was `timing_only`
        // on the grounds that nothing binds `D` to `Σ_j exp[i][j]`, so a bad device
        // result "would produce a proof that still VERIFIES". That described an
        // older tree. It is false of this one on EVERY consumer of this op:
        //
        //  * the sound resident path (`resident/model/faithful_inference.rs:915` →
        //    `resident/attn/sound.rs:436`/`:445`) — the VERIFIER DERIVES `d_int` as
        //    the row sums of its own exp matrix and never reads a prover copy
        //    (`zkml-reduction/src/resident/attn/sound.rs:886`, via
        //    `stark::wide_exp_ext::exp_denominators_blocks`; under the committed arm
        //    the block's `denom` enters `committed_wide_exp`'s zero-check target
        //    against the committed `e` column and is then matched slice-wise at
        //    `:1001`). The verifier says so in place at
        //    `zkml-reduction/src/resident/attn/sound.rs:938` — the tie "is now
        //    unrepresentable" (`:945`);
        //  * the faithful and CE-head paths (`resident/model/faithful.rs:933`,
        //    `:1426`) hand `D` over as a public parameter and the verifier ties it
        //    ELEMENTWISE to the exp row sums it reconstructs
        //    (`stark/attn/faithful_ext.rs:935` and `:1404`,
        //    `zkml-reduction/src/stark/train/ext.rs:516`).
        //
        // Either way `verify_softmax_requant_matrix_ext` ABSORBS the denominators
        // (`zkml-reduction/src/stark/requant_ext.rs:486`), so a prover that
        // requantized against a `D` the verifier did not derive diverges the
        // Fiat–Shamir stream at that absorb and at every challenge after it: the
        // proof is REFUSED, not silently accepted. Gate:
        // `resident/attn/sound.rs:1006`
        // `a_softmax_normalizer_that_is_not_the_exp_row_sum_is_refused`, which
        // zeroes head 0's output projection so `q` and `rem` are bit-identical for
        // every `D` — removing the incidental rejector — and is mutation-checked.
        //
        // So this joins the other resident `_dev` kernels on `skip_witness_oracle`:
        // it reads the REAL resident exp buffer, never a placeholder. The one
        // accurate clause of the old comment — the resident wrapper had no CPU
        // cross-check, unlike the host `softmax_rowsum_gpu` — is now
        // `lazy_mirror_tests::the_device_rowsum_lo_hi_split_is_bit_identical_to_the_host_model`,
        // UNGATED; and both wrappers launch the SAME `softmax_rowsum_kernel`
        // (`cuda/resident_attn_ops.cu:184` and `:209`).
        // Cost is O(seq^2) per head — nothing next to the GEMMs this mode is about.
        if self.skip_witness_oracle() {
            if let Some(he) = exp.backing.device_handle() {
                if let Some(d) = _dp.attempt(crate::gpu_ntt::resident_softmax_rowsum_dev(&he, rows, cols)) {
                    return d;
                }
            }
        }
        // The exp field values are `< 2^out_frac_bits < p`, so their canonical u64
        // limb IS the exp integer the CPU row-sum oracle expects (byte-identical).
        let mut owned = Vec::new();
        let exp_u: Vec<u64> =
            self.host_values(exp, &mut owned).iter().map(|&e| e.into_bigint().0[0]).collect();
        crate::resident::attn::ops::rowsum_u128_model(&exp_u, rows, cols)
    }

    /// Softmax division/requant witness (the REVEALED per-element quotient +
    /// remainder that normalizes the attention numerator to probabilities), via the
    /// exact integer `round_div` — NO f64 division. Bit-identical to
    /// `resident::attn::ops::requant_round_div_model`. `numerator_int` (i128, the exact
    /// signed numerator) and `d_int` (the per-row denominator) are the mirror-derived
    /// reveals; `up` the shared-frac shift. (No `_dev` kernel: timing runs the real
    /// `softmax_requant_gpu` on a shape-correct placeholder — see the module note.)
    pub fn requant(
        &mut self,
        numerator_int: &[i128],
        d_int: &[u128],
        up: u32,
        rows: usize,
        cols: usize,
    ) -> Vec<crate::resident::attn::ops::RequantCell> {
        let _g = crate::profile::scope("res.requant");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.requant");
        // No-mirror TIMING path (box-only): the numerator/denominator are host
        // reveals derived from now-empty resident mirrors, so run the real requant
        // kernel on shape-correct placeholders — this COUNTS the round_div compute
        // (the omission the placeholders left) without reading a resident mirror.
        // TIMING-ONLY DELIBERATELY: placeholder numerator/denominator = a cost
        // model. Lazy mode runs the real reveal (its inputs are host i128/u128
        // vectors the caller already materialized).
        #[cfg(feature = "cuda_kernels")]
        if self.timing_only {
            let num_ph = vec![0i128; rows * cols];
            let d_ph = vec![1u128; rows]; // denominators must be > 0 for round_div
            if let Some(cells) = _dp.attempt(crate::gpu_ntt::softmax_requant_gpu(&num_ph, &d_ph, up, rows, cols)) {
                _dp.hit();
                return cells;
            }
        }
        // In timing (box-only) the numerator/denominator reveals are empty (their
        // resident mirrors were dropped), and the oracle is not the measured path —
        // so feed shape-correct placeholders rather than the empty reveals (this
        // path is only reached on a GPU-free build with timing forced on; the
        // default suite runs the real reveals below, byte-identical).
        if self.timing_only {
            let num_ph = vec![0i128; rows * cols];
            let d_ph = vec![1u128; rows];
            return crate::resident::attn::ops::requant_round_div_model(&num_ph, &d_ph, up, rows, cols);
        }
        crate::resident::attn::ops::requant_round_div_model(numerator_int, d_int, up, rows, cols)
    }

    /// [`GpuPipeline::requant`] for the head domain: the same cells, and the host
    /// model refuses by name past `|av| < 2^50`, `up < 64` (the device twin's
    /// bound, `gpu1to1::fwd5`).
    pub fn requant_head(
        &mut self,
        numerator_int: &[i128],
        d_int: &[u128],
        up: u32,
        rows: usize,
        cols: usize,
    ) -> Vec<crate::resident::attn::ops::RequantCell> {
        if self.timing_only {
            return self.requant(numerator_int, d_int, up, rows, cols);
        }
        let _g = crate::profile::scope("res.requant");
        crate::resident::attn::ops::requant_round_div_bounded(
            numerator_int,
            d_int,
            up,
            rows,
            cols,
            Some(crate::resident::attn::ops::REQUANT_AV_LOG2),
        )
    }

    /// dsoftmax per-row dot `⟨p, grad_p⟩` (the softmax-VJP per-row inner product,
    /// REVEALED), `p`/`grad_p` resident (`rows × cols`). Bit-identical to
    /// `resident::attn::ops::gl_rowdot_model`. The small per-row dot vector is a
    /// transcript reveal (accounted by the caller), not a residency round-trip.
    pub fn rowdot(
        &mut self,
        p_buf: &DeviceResident<B>,
        grad_p: &DeviceResident<B>,
        rows: usize,
        cols: usize,
    ) -> Vec<B> {
        assert_eq!(p_buf.len(), rows * cols, "rowdot p shape mismatch");
        assert_eq!(grad_p.len(), rows * cols, "rowdot grad_p shape mismatch");
        let _g = crate::profile::scope("res.rowdot");
        let mut _dp = crate::gpu_dispatch::Probe::new("res.rowdot");
        // No-mirror TIMING path (box-only): device per-row dot over the RESIDENT
        // p / grad_p; only the per-row dot reveal crosses D→H. Skip the CPU oracle.
        #[cfg(feature = "cuda_kernels")]
        if self.skip_witness_oracle() {
            if let (Some(hp), Some(hg)) = (p_buf.backing.device_handle(), grad_p.backing.device_handle()) {
                if let Some(dots) = _dp.attempt(crate::gpu_ntt::resident_gl_rowdot_dev(&hp, &hg, rows, cols)) {
                    _dp.hit();
                    return dots.into_iter().map(B::from).collect();
                }
            }
        }
        {
            let (mut op, mut og) = (Vec::new(), Vec::new());
            let pm = self.host_values(p_buf, &mut op).to_vec();
            crate::resident::attn::ops::gl_rowdot_model(&pm, self.host_values(grad_p, &mut og), rows, cols)
        }
    }
}

/// Result of an on-device resident sum-check (mirrors `prove_ext`'s tuple; the
/// proof + point drive the ordinary verifier unchanged).
#[derive(Clone, Debug)]
pub struct ResidentSumcheck {
    pub claimed_sum: E,
    pub proof: SumcheckExtProof,
    pub point: Vec<E>,
    pub f_final: E,
    pub g_final: E,
}

/// Result of an on-device resident DEGREE-3 sum-check (mirrors `prove3_ext`).
#[derive(Clone, Debug)]
pub struct ResidentSumcheck3 {
    pub claimed_sum: E,
    pub proof: crate::sumcheck_ext::Sumcheck3ExtProof,
    pub point: Vec<E>,
    pub f_final: E,
    pub g_final: E,
    pub h_final: E,
}

// ---------------------------------------------------------------------------
// Reference chains: the SAME reduction computed two ways, to quantify the win.
//
// The hot chain modeled here is the head/weight-backward reduction in
// `stark::train::ext` (grad_nf) and the per-token weight open in `hash_pcs`:
//   restrict a committed weight by an eq-vector  →  ext operand g
//   product-sum g against a fresh operand f       →  claimed sum
// In the current per-op orchestration `restrict` (host path `restrict_gl2`)
// downloads g, and the sum-check `sc_init` re-uploads it — g crosses the bus
// D→H then H→D for no reason. The resident pipeline restricts on-device and
// reduces in place, so g never leaves.
// ---------------------------------------------------------------------------

/// Current per-op path: `restrict` result is downloaded, then re-uploaded into
/// the next op (models `restrict_gl2` → `prove_ext_gpu::sc_init`). Returns
/// `(claimed_sum, ledger)`.
pub fn chain_per_op(w: &[B], eq: &[E], f_host: &[E], rows: usize, cols: usize) -> (E, TransferLedger) {
    let mut p = GpuPipeline::new();
    let w_dev = p.upload_base(w);
    let g_dev = p.restrict(&w_dev, eq, rows, cols, true);
    // The needless round-trip: op boundary forces g back to host …
    let g_host = p.download_ext(&g_dev);
    // … then the sum-check op re-uploads it (a fresh device buffer).
    let g_reup = p.upload_ext(&g_host);
    let f_dev = p.upload_ext(f_host);
    let s = p.product_sum(&f_dev, &g_reup);
    (s, p.ledger())
}

/// Resident pipeline: upload the weight once, restrict on-device (g stays
/// resident), upload f once, reduce in place. g never round-trips. Returns
/// `(claimed_sum, ledger)` — the sum is bit-identical to [`chain_per_op`].
pub fn chain_resident(w: &[B], eq: &[E], f_host: &[E], rows: usize, cols: usize) -> (E, TransferLedger) {
    let mut p = GpuPipeline::new();
    let w_dev = p.upload_base(w);
    let g_dev = p.restrict(&w_dev, eq, rows, cols, true);
    let f_dev = p.upload_ext(f_host);
    let s = p.product_sum(&f_dev, &g_dev);
    (s, p.ledger())
}

/// Multi-point master evaluation (the #18 cast: one master, several claim points),
/// per-op: the master is re-uploaded for EVERY point (models
/// `eval_base_at_ext_gpu` called per point, freeing its `GpuMatrix` each time).
/// Returns `(one E per point, ledger)`.
pub fn eval_multi_per_op(w: &[B], eqs: &[Vec<E>], rows: usize, cols: usize) -> (Vec<E>, TransferLedger) {
    let mut p = GpuPipeline::new();
    let mut out = Vec::with_capacity(eqs.len());
    for eq in eqs {
        let w_dev = p.upload_base(w); // re-upload the master, every point
        let g_dev = p.restrict(&w_dev, eq, rows, cols, true);
        let g = p.download_ext(&g_dev);
        out.push(g.iter().fold(E::zero(), |a, &x| a + x));
    }
    (out, p.ledger())
}

/// Multi-point master evaluation, resident: upload the master ONCE, restrict per
/// point against the resident buffer (models `eval_base_at_ext_multi_gpu`'s
/// register-once design). Bit-identical to [`eval_multi_per_op`].
pub fn eval_multi_resident(w: &[B], eqs: &[Vec<E>], rows: usize, cols: usize) -> (Vec<E>, TransferLedger) {
    let mut p = GpuPipeline::new();
    let w_dev = p.upload_base(w); // once
    let mut out = Vec::with_capacity(eqs.len());
    for eq in eqs {
        let g_dev = p.restrict(&w_dev, eq, rows, cols, true);
        let g = p.download_ext(&g_dev);
        out.push(g.iter().fold(E::zero(), |a, &x| a + x));
    }
    (out, p.ledger())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    fn rand_base(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<B> {
        (0..n).map(|_| B::rand(rng)).collect()
    }
    fn rand_ext(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
        (0..n).map(|_| E::rand(rng)).collect()
    }

    /// GATE for the two rayon conversions in the resident reducer's host
    /// oracles, each against a VERBATIM re-implementation of the loop it
    /// replaced. Sized past the `PAR_MIN` of each so the parallel arm runs —
    /// `eq_host` at 15 vars crosses the threshold mid-doubling, so this exercises
    /// the serial arm for the first 12 bits and the parallel arm for the last 3
    /// in a single call.
    ///
    /// Neither conversion reassociates anything: `eq_host` is a per-element
    /// multiply per bit, and `rlc_host` parallelises only the output index while
    /// the sum over terms stays serial. The gate is byte equality, which is what
    /// that claim means.
    #[test]
    fn the_parallel_host_oracles_are_byte_equal_to_the_serial_loops() {
        let mut rng = test_rng();

        // --- eq_host: the serial `lo`/`hi` collect-and-chain doubling ---
        // Every arity from 0 up through both sides of `SPLIT_MIN` and past
        // `PAR_MIN`, and at an ODD length so the split's two halves differ.
        for n_vars in [0usize, 1, 9, 10, 11, 13, 15] {
            let point = rand_ext(n_vars, &mut rng);
            let want = {
                let mut v = vec![E::from(1u64)];
                for &zi in &point {
                    let om = E::from(1u64) - zi;
                    let lo: Vec<E> = v.iter().map(|&e| e * om).collect();
                    let hi: Vec<E> = v.iter().map(|&e| e * zi).collect();
                    v = lo.into_iter().chain(hi).collect();
                }
                v
            };
            assert_eq!(
                GpuPipeline::eq_host(&point),
                want,
                "eq_host must be byte-equal to the serial doubling at {n_vars} vars"
            );
        }
        assert_eq!(GpuPipeline::eq_host(&[]), vec![E::from(1u64)], "the empty point is still [1]");

        // --- rlc_host: the serial term-major accumulation ---
        let n_vars = 13usize; // 8192 > PAR_MIN
        let n = 1usize << n_vars;
        let mut p = GpuPipeline::new();
        let bufs: Vec<_> = (0..3)
            .map(|_| {
                let d = p.upload_base(&rand_base(n, &mut rng));
                p.lift_ext_resident(&d)
            })
            .collect();
        let coefs = rand_ext(3, &mut rng);
        let terms: Vec<(E, &DeviceResident<E>)> = coefs.iter().copied().zip(bufs.iter()).collect();
        let got = p.rlc_host(&terms, n);
        let want_rlc = {
            let mut out = vec![E::zero(); n];
            for (coef, buf) in &terms {
                let mut owned = Vec::new();
                let v = p.host_values_ext(buf, &mut owned).to_vec();
                for (o, &x) in out.iter_mut().zip(&v) {
                    *o += *coef * x;
                }
            }
            out
        };
        assert_eq!(got, want_rlc, "rlc_host must be byte-equal to the serial accumulation");
    }

    /// GATE for the tiled parallel transpose: byte equality against the verbatim
    /// double loop it replaced, at shapes that straddle every boundary the
    /// implementation has.
    ///
    /// The shape list is the whole point. `TILE = 64` and `PAR_MIN = 4096` split
    /// the input space four ways, and the parallel arm chunks the output by
    /// `TILE·rows`, so a `cols` that is not a multiple of `TILE` produces a SHORT
    /// final chunk whose `nc` differs — the one arrangement an off-by-one in the
    /// chunk arithmetic would survive. `3 × 5` and `1 × 1` cover the degenerate
    /// ends; `2048 × 8192` is the real training shape and is deliberately absent
    /// because 134 MiB per rep is not a unit test's business — the bench is the
    /// gate at that size, and its `FINGERPRINT` is the assertion.
    #[test]
    fn the_parallel_transpose_is_byte_equal_to_the_serial_loops() {
        let mut rng = test_rng();
        for (rows, cols) in [
            (1usize, 1usize),
            (3, 5),
            (64, 64),
            (65, 63),
            (1, 8192),
            (8192, 1),
            (67, 129),
            (128, 256),
            (256, 128),
        ] {
            let src = rand_base(rows * cols, &mut rng);
            let want = {
                let mut out = vec![B::zero(); rows * cols];
                for r in 0..rows {
                    for c in 0..cols {
                        out[c * rows + r] = src[r * cols + c];
                    }
                }
                out
            };
            let mut got = vec![B::zero(); rows * cols];
            GpuPipeline::transpose_host(&src, &mut got, rows, cols);
            assert_eq!(got, want, "transpose_host must be byte-equal at {rows}x{cols}");
        }
    }

    // =======================================================================
    // THE WEIGHT REGISTRY — `upload_weight` / `invalidate_weights`
    //
    // `RESIDENT_PROVER_ARCH.md` has said since 2026-07-23 that committed weights
    // are "registered ONCE at load and stay pinned"; `upload_base` has never had
    // a cache of any kind, and the MEASURED consequence at real Llama-3.2-1B
    // dims is 7.71 GiB H→D over 11 413 calls in one L=1 training step. These are
    // the gates for the registry that makes the sentence true — and, first, for
    // the failure mode it introduces.
    // =======================================================================

    /// GATE: the registry moves a weight's bytes ONCE and hands back the same
    /// resident buffer afterwards.
    ///
    /// The `id` equality is the load-bearing half: a resident buffer's id is its
    /// device-pointer analogue, so an equal id is the statement that the SECOND
    /// consumer is reading the FIRST one's allocation rather than a copy of it.
    #[test]
    fn the_registry_uploads_a_weight_once_and_reuses_the_resident_buffer() {
        let mut rng = test_rng();
        let w = rand_base(64, &mut rng);
        let mut p = GpuPipeline::new();
        let site = WeightSite::Gate { layer: 3, s: 0 };

        let a = p.upload_weight(site, || w.clone());
        let after_first = p.ledger();
        let b = p.upload_weight(site, || w.clone());
        let after_second = p.ledger();

        assert_eq!(a.id(), b.id(), "a registry hit must return the SAME resident buffer");
        assert_eq!(a.host_view(), b.host_view());
        assert_eq!(a.host_view(), &w[..]);
        assert_eq!(
            after_first, after_second,
            "the second ask must move ZERO bytes and make ZERO H2D calls — that is the \
             whole invariant"
        );
        let (pinned, bytes, hits, hit_bytes, epochs) = p.weight_cache_stats();
        assert_eq!((pinned, hits, epochs), (1, 1, 0));
        assert_eq!(bytes, 64 * BASE_ELEM_BYTES);
        assert_eq!(hit_bytes, 64 * BASE_ELEM_BYTES);
    }

    /// GATE: distinct places in the model are distinct keys — including the two
    /// coordinates that are easiest to drop.
    ///
    /// `layer` because the forward is re-entered per layer with a one-element
    /// slice (see `GpuPipeline::weight_site_layer`), and `s` because the SAME
    /// fp8 tensor has a DIFFERENT field embedding at a different per-tensor
    /// export scale (`scale::scaled_weight_field` returns `code·2^-s`) — the
    /// training spine uploads it at `s = 0` and the inference forward at the
    /// checkpoint's `s ∈ [8,12]`, and those are different bytes.
    #[test]
    fn the_registry_key_separates_layer_head_and_export_scale() {
        let mut rng = test_rng();
        let mut p = GpuPipeline::new();
        let sites = [
            WeightSite::Wq { layer: 0, head: 0, s: 0 },
            WeightSite::Wq { layer: 1, head: 0, s: 0 },
            WeightSite::Wq { layer: 0, head: 1, s: 0 },
            WeightSite::Wq { layer: 0, head: 0, s: 9 },
            WeightSite::Wo { layer: 0, head: 0, s: 0 },
            WeightSite::Wk { layer: 0, group: 0, s: 0 },
            WeightSite::Wv { layer: 0, group: 0, s: 0 },
            WeightSite::Gate { layer: 0, s: 0 },
            WeightSite::Up { layer: 0, s: 0 },
            WeightSite::Down { layer: 0, s: 0 },
            WeightSite::Unembed { s: 0 },
            WeightSite::Table { which: TableKind::Silu, idx: 0 },
        ];
        let mut vals = Vec::new();
        for (i, site) in sites.iter().enumerate() {
            let v = rand_base(8, &mut rng);
            let d = p.upload_weight(*site, || v.clone());
            assert_eq!(d.host_view(), &v[..], "site {i} ({site:?}) must not collide");
            vals.push(v);
        }
        let (pinned, _, hits, _, _) = p.weight_cache_stats();
        assert_eq!(pinned, sites.len(), "every listed site must be a DISTINCT key");
        assert_eq!(hits, 0);
        // …and every one of them is still served correctly afterwards.
        for (site, v) in sites.iter().zip(&vals) {
            assert_eq!(p.upload_weight(*site, || v.clone()).host_view(), &v[..]);
        }
    }

    /// **LEVER A'S KEY IS AN IDENTITY.** Three "forwards" at the decode STEP
    /// shape (`n_i = 1`) over TWO DISTINCT weights of the SAME SHAPE, and every
    /// product must equal a freshly-scanned `matmul_int` over the same operands.
    ///
    /// A mis-keyed memo here is the exact wrong-model failure the weight
    /// registry's own comment records being bitten by — layer 0's bytes served
    /// where layer 7 was asked for — and it would be SILENT, because the shapes
    /// agree and only the VALUES move. Hence two weights that differ only in
    /// content, and a per-forward A operand (a fresh `upload_base`, so a fresh
    /// id) that must NOT earn a cache slot.
    ///
    /// `b_small_stats` closes it from the other side: exactly two operands
    /// memoised means the activation side stayed out, which is what keeps the
    /// cap a cap.
    #[test]
    fn the_witness_gemm_small_int_memo_is_keyed_by_operand_identity() {
        // On the small-int grid, or the integer engine declines and there is
        // nothing to memoise.
        let grid = |n: usize, seed: u64| -> Vec<B> {
            (0..n as u64)
                .map(|i| {
                    let v = B::from((i.wrapping_add(seed).wrapping_mul(2654435761) >> 11) % 97);
                    if i % 3 == 0 { -v } else { v }
                })
                .collect()
        };
        let (rv, kv, cv) = (0usize, 4usize, 5usize);
        let (n_k, n_j) = (1usize << kv, 1usize << cv);
        let w = [grid(n_k * n_j, 7), grid(n_k * n_j, 11)];
        assert_ne!(w[0], w[1], "the two weights must actually differ");
        let sites = [WeightSite::Gate { layer: 0, s: 0 }, WeightSite::Gate { layer: 7, s: 0 }];
        let mut p = GpuPipeline::new();
        for pass in 0..3u64 {
            for (l, site) in sites.iter().enumerate() {
                let a_h = grid(1usize << (rv + kv), 100 + pass);
                let a_dev = p.upload_base(&a_h);
                let w_dev = p.upload_weight(*site, || w[l].clone());
                let got = p.witness_gemm(&a_dev, &w_dev, rv, kv, cv);
                let want = crate::matmul::matmul_int(
                    &Matrix::new(a_h.clone(), rv, kv),
                    &Matrix::new(w[l].clone(), kv, cv),
                )
                .expect("small-grid operands must take the integer engine");
                assert_eq!(
                    got.host_view(),
                    &want.evals[..],
                    "pass {pass}, weight {l}: the memoised GEMM is not the freshly-scanned one"
                );
            }
        }
        let (memoised, bytes) = p.b_small_stats();
        assert_eq!(memoised, 2, "the two WEIGHTS are memoised — and nothing else is");
        assert_eq!(bytes, 2 * n_k * n_j * std::mem::size_of::<i64>());
    }

    /// **THE POINTER-KEY GATE.** Two DIFFERENT weights of IDENTICAL SHAPE,
    /// uploaded back to back through freed temporaries, must not collide.
    ///
    /// This is not hypothetical. The attention sites read
    /// `p.upload_base(&scale::scaled_weight_field(w, s))`: the argument is a
    /// temporary dropped at the end of the STATEMENT, so the allocator is free to
    /// hand the very same address to the next call — and `Wk`, `Wv`, `Wq`, `Wo`
    /// of one layer are all the same shape. A `(ptr, len)` registry would
    /// therefore not merely MISS; it would FALSELY HIT and serve `Wk`'s buffer
    /// where `Wv` was asked for. Content-keying here is a CORRECTNESS
    /// requirement, not a performance choice.
    ///
    /// The address reuse is demonstrated rather than asserted, so the reason the
    /// pointer key was refused is executable and not a story.
    #[test]
    fn same_shape_weights_through_freed_temporaries_do_not_collide() {
        let mut rng = test_rng();
        const N: usize = 4096;
        // Four DISTINCT tensors of the SAME shape — one layer's Wq/Wk/Wv/Wo.
        let w: Vec<Vec<B>> = (0..4).map(|_| rand_base(N, &mut rng)).collect();
        for i in 0..4 {
            for j in 0..i {
                assert_ne!(w[i], w[j], "the four tensors must differ or this gate is vacuous");
            }
        }
        let sites = [
            WeightSite::Wq { layer: 0, head: 0, s: 0 },
            WeightSite::Wk { layer: 0, group: 0, s: 0 },
            WeightSite::Wv { layer: 0, group: 0, s: 0 },
            WeightSite::Wo { layer: 0, head: 0, s: 0 },
        ];

        let mut p = GpuPipeline::new();
        let got: Vec<_> = sites
            .iter()
            .zip(&w)
            .map(|(site, v)| p.upload_weight(*site, || v.clone()))
            .collect();
        for (i, (d, v)) in got.iter().zip(&w).enumerate() {
            assert_eq!(
                d.host_view(),
                &v[..],
                "site {i} ({:?}) was served the WRONG TENSOR",
                sites[i]
            );
        }
        let (pinned, _, hits, _, _) = p.weight_cache_stats();
        assert_eq!(pinned, 4, "four distinct keys");
        assert_eq!(hits, 0, "and NOT ONE of them may be a hit");
        assert_eq!(p.ledger().h2d_calls, 4, "all four must actually be uploaded");

        // The hazard itself, made visible: free a same-size buffer and watch the
        // allocator hand the address straight back. This is the address a
        // `(ptr, len)` key would have matched on.
        let mut seen = std::collections::HashSet::new();
        let mut reused = false;
        for _ in 0..8 {
            let t: Vec<B> = vec![B::zero(); N];
            reused |= !seen.insert(t.as_ptr() as usize);
        }
        assert!(
            reused,
            "the allocator did not reuse a freed same-size address in 8 tries. The gate above is \
             the normative one either way; this arm exists so the REASON the pointer key was \
             refused is executable rather than asserted."
        );
    }

    /// **THE INVALIDATION GATE.** A registry that survives an optimizer step
    /// serves the PREVIOUS step's weights into this step's forward.
    ///
    /// This is the failure mode the cache introduces and nothing else in the tree
    /// would catch: the resulting proof is internally consistent and VERIFIES —
    /// against the wrong model. Written before the cache was wired to a single
    /// caller, and it is red without [`GpuPipeline::invalidate_weights`].
    ///
    /// # It asserts in BOTH profiles, and it asserts DIFFERENT things
    ///
    /// A debug build catches the staleness at the key check inside
    /// `upload_weight` — the producer still runs and its fingerprint no longer
    /// matches — so the symptom is a PANIC. A release build compiles that check
    /// out, which is the point of it, so the symptom is the silent one: the old
    /// bytes come back. The gate pins both, because "it passed in release" has a
    /// documented history in this repo of meaning nothing, and here so does "it
    /// panicked in debug".
    #[test]
    fn a_registry_that_outlives_an_optimizer_step_serves_the_previous_steps_weights() {
        let mut rng = test_rng();
        let step1 = rand_base(32, &mut rng);
        let step2 = rand_base(32, &mut rng);
        assert_ne!(step1, step2, "the two steps must differ or this gate is vacuous");
        let site = WeightSite::Down { layer: 0, s: 0 };

        // ---- (a) THE HAZARD, executed. No invalidation between steps. ----
        let mut p = GpuPipeline::new();
        let _ = p.upload_weight(site, || step1.clone());
        let stale = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            p.upload_weight(site, || step2.clone()).host_view().to_vec()
        }));
        if cfg!(debug_assertions) {
            let e = stale.expect_err(
                "debug builds MUST catch a stale registry at the key check — if this \
                 returns Ok the fingerprint validation is not running and the ordinary \
                 test suite has stopped being a gate on the key",
            );
            let msg = e
                .downcast_ref::<String>()
                .cloned()
                .unwrap_or_else(|| "<non-string panic>".into());
            assert!(
                msg.contains("WEIGHT REGISTRY KEY IS NOT AN IDENTITY"),
                "the panic must name the defect, got: {msg}"
            );
        } else {
            assert_eq!(
                stale.expect("release builds compile the key check out, so nothing panics"),
                step1,
                "THE HAZARD: with the check compiled out, an un-invalidated registry hands \
                 the PREVIOUS step's weights to this step's forward, silently"
            );
        }

        // ---- (b) THE FIX. `invalidate_weights` between steps. ----
        let mut q = GpuPipeline::new();
        let _ = q.upload_weight(site, || step1.clone());
        let before = q.ledger();
        q.invalidate_weights();
        let got = q.upload_weight(site, || step2.clone());
        assert_eq!(
            got.host_view(),
            &step2[..],
            "after invalidation the registry must serve THIS step's weights"
        );
        assert_eq!(
            q.ledger().h2d_calls,
            before.h2d_calls + 1,
            "…and it must actually re-upload them"
        );
        let (pinned, _, _, _, epochs) = q.weight_cache_stats();
        assert_eq!((pinned, epochs), (1, 1));
    }

    /// GATE: the registry is a per-step budget, not an unbounded retainer.
    ///
    /// The box is host-RAM capped — an L=16 run has already been OOM-killed here
    /// on host RAM, not VRAM — and the mirror `back_base` keeps IS a full second
    /// copy on both builds. Past [`WEIGHT_CACHE_MAX_BYTES`] the weight is
    /// uploaded and used exactly as before and simply not retained: slower, never
    /// wrong. Asserted on the accounting rather than by allocating 8 GiB.
    #[test]
    fn the_registry_never_retains_more_than_its_cap() {
        let mut rng = test_rng();
        let mut p = GpuPipeline::new();
        for layer in 0..8 {
            let v = rand_base(128, &mut rng);
            let _ = p.upload_weight(WeightSite::Up { layer, s: 0 }, || v);
        }
        let (_, bytes, _, _, _) = p.weight_cache_stats();
        assert_eq!(bytes, 8 * 128 * BASE_ELEM_BYTES);
        assert!(bytes <= WEIGHT_CACHE_MAX_BYTES);
        p.invalidate_weights();
        assert_eq!(p.weight_cache_stats().1, 0, "invalidation releases the pinned bytes");
    }

    /// GATE (**THE WEIGHT LEAF MEMO**): the reading is bit-identical on the
    /// second and third ask, a DIFFERENT buffer of the SAME shape gets its own
    /// entry, and `invalidate_weights` drops both.
    ///
    /// # Why the fixture is two buffers of DIFFERENT width
    ///
    /// A memo whose contract is "the same answer, faster" is invisible to a test
    /// that feeds it one value — every wrong key still returns the right number.
    /// So the two buffers here are the same length and differ in what they READ:
    /// both are integer-valued (hence `frac 0`), but the widest element is 7 in
    /// one and 64 in the other, so `mantissa_bits` is 3 against 7. That is the
    /// field `DownMantissaBits::from_leaf` consumes and the one the wall-#7
    /// guard spends. The premise is asserted before anything else, because a
    /// fixture whose two readings coincided would be green against "layer 0's
    /// reading served to layer 7" — the defect [`WeightSite`] needs a content
    /// fingerprint to defend and an id key makes unreachable.
    ///
    /// `leaf_frac_and_mantissa_bits` REFUSES an element that is not a bounded
    /// dyadic, so `rand_base` is not usable here; small integers are exact
    /// dyadics by construction, which is what a real fp8-derived weight is.
    ///
    /// # MUTATION — not run, stated so the batch build can
    ///
    /// * key `weight_leaf` on `d.len()` instead of `d.id()` → the `b` ask is
    ///   served `a`'s reading; fails on "the two fixtures read differently" —
    ///   or, in a debug build, inside `weight_leaf`'s own identity assert first.
    /// * drop the `self.weight_leaf.clear()` from `invalidate_weights` → fails
    ///   on the `(0, 3)` line.
    /// * insert BEFORE returning on a hit (a double count) → fails on the hit
    ///   counts.
    #[test]
    fn the_weight_leaf_memo_is_keyed_by_buffer_and_dropped_on_invalidation() {
        let wa: Vec<B> = (0..64u64).map(|i| B::from((i % 7) + 1)).collect();
        let wb: Vec<B> = (0..64u64).map(|i| B::from(i + 1)).collect();
        let fresh_a = crate::scale::leaf_frac_and_mantissa_bits(&wa)
            .expect("an exact dyadic buffer must read");
        let fresh_b = crate::scale::leaf_frac_and_mantissa_bits(&wb)
            .expect("an exact dyadic buffer must read");
        assert_ne!(
            fresh_a, fresh_b,
            "THE PREMISE: the two fixtures must read differently, or a mis-keyed memo is \
             invisible here"
        );
        assert_eq!(wa.len(), wb.len(), "same shape — only the grid differs");

        let mut p = GpuPipeline::new();
        let a = p.upload_weight(WeightSite::Gate { layer: 0, s: 0 }, || wa.clone());
        let b = p.upload_weight(WeightSite::Gate { layer: 7, s: 0 }, || wb.clone());
        assert_ne!(a.id(), b.id(), "two distinct weights must be two distinct buffers");

        // (a) SECOND AND THIRD ASK: the same value, bit-identical, one entry.
        assert_eq!(p.weight_leaf(&a), Some(fresh_a));
        assert_eq!(p.weight_leaf_stats(), (1, 0), "the first ask is the scan");
        assert_eq!(p.weight_leaf(&a), Some(fresh_a));
        assert_eq!(p.weight_leaf(&a), Some(fresh_a));
        assert_eq!(p.weight_leaf_stats(), (1, 2), "two hits, still ONE entry");

        // (b) A DIFFERENT BUFFER OF THE SAME SHAPE gets its own entry, and does
        // not evict or overwrite the first one's.
        assert_eq!(p.weight_leaf(&b), Some(fresh_b));
        assert_eq!(p.weight_leaf_stats(), (2, 2));
        assert_eq!(p.weight_leaf(&a), Some(fresh_a), "b's entry did not displace a's");
        assert_eq!(p.weight_leaf_stats(), (2, 3));

        // (c) THE LIFETIME HOOK drops them — and the drop is real, not a counter
        // reset: the next ask scans again.
        p.invalidate_weights();
        assert_eq!(p.weight_leaf_stats(), (0, 3), "invalidation releases every entry");
        assert_eq!(p.weight_leaf(&a), Some(fresh_a));
        assert_eq!(p.weight_leaf_stats(), (1, 3), "the post-invalidation ask is a MISS");
    }

    #[test]
    fn leaf_reading_dedup_matches_full_scan_and_refuses_hostile() {
        let small: Vec<B> = (0..(1usize << 17)).map(|i| B::from((i as u64 % 31) + 1)).collect();
        assert_eq!(
            GpuPipeline::leaf_reading_dedup(&small),
            crate::scale::leaf_frac_and_mantissa_bits(&small)
        );
        let wide: Vec<B> = (0..(1usize << 17)).map(|i| B::from((i as u64 % 1024) + 1)).collect();
        assert_eq!(
            GpuPipeline::leaf_reading_dedup(&wide),
            crate::scale::leaf_frac_and_mantissa_bits(&wide)
        );
        let mut hostile = small.clone();
        hostile[90_000] = B::from(1u64 << 61);
        assert_eq!(
            GpuPipeline::leaf_reading_dedup(&hostile),
            crate::scale::leaf_frac_and_mantissa_bits(&hostile)
        );
    }

    /// GATE: the per-call-site census is the instrument the aggregate ledger is
    /// not, and its two columns reconcile with the ledger.
    ///
    /// `Σ moved == ledger.h2d_bytes` restricted to the base-upload sites, and
    /// `moved + hit` is the pre-registry regime read off the SAME run — which is
    /// what makes a before/after claim a measurement rather than two runs.
    #[test]
    fn the_upload_census_reconciles_with_the_transfer_ledger() {
        let mut rng = test_rng();
        let mut p = GpuPipeline::new();
        let a = rand_base(16, &mut rng);
        let b = rand_base(32, &mut rng);
        let _ = p.upload_base(&a);
        // ONE call site asked for the same weight three times — which is the
        // shape of the defect (`derive_row_scales` runs the forward twice, and
        // the forward loops over 32 q-heads inside that).
        for _ in 0..3 {
            let _ = p.upload_weight(WeightSite::Gate { layer: 0, s: 0 }, || b.clone());
        }

        let census = p.upload_census();
        let moved: usize = census.iter().map(|(_, s)| s.bytes).sum();
        let hit: usize = census.iter().map(|(_, s)| s.hit_bytes).sum();
        assert_eq!(moved, p.ledger().h2d_bytes, "the census must partition the ledger");
        assert_eq!(moved, (16 + 32) * BASE_ELEM_BYTES);
        assert_eq!(hit, 2 * 32 * BASE_ELEM_BYTES, "two hits of the 32-element weight");
        assert_eq!(census.len(), 2, "two distinct call sites");
        // Sorted by TOTAL demand (moved + would-have-moved), descending: the
        // registry must not hide a hot site by succeeding at it.
        assert!(census[0].1.bytes + census[0].1.hit_bytes >= census[1].1.bytes + census[1].1.hit_bytes);
    }

    /// GATE: the layer base is a SAVE/RESTORE, because the forward nests.
    ///
    /// `derive_row_scales` re-enters `run_forward_layers` from inside its own
    /// per-layer loop, so the base is set while a base is already set. A setter
    /// that did not return the previous value would leave the outer loop keying
    /// every remaining layer as the inner one.
    #[test]
    fn the_weight_site_layer_base_saves_and_restores() {
        let mut p = GpuPipeline::new();
        assert_eq!(p.weight_site_layer(), 0, "the default base is layer 0");
        let outer = p.set_weight_site_layer(5);
        assert_eq!(outer, 0);
        let inner = p.set_weight_site_layer(9);
        assert_eq!(inner, 5, "the setter must hand back what it displaced");
        p.set_weight_site_layer(inner);
        assert_eq!(p.weight_site_layer(), 5);
        p.set_weight_site_layer(outer);
        assert_eq!(p.weight_site_layer(), 0);
    }

    /// GATE: the resident-pipeline data flow must produce a result bit-identical
    /// to (a) the current per-op path and (b) a direct CPU reference using the
    /// production `restrict_base_by_ext` + Σ f·g. This is the soundness gate — the
    /// claim value the prover writes and the verifier checks must not depend on
    /// which path (per-op / resident / CPU) computed it. AND the resident path
    /// must move strictly less data (the eliminated round-trip), by exactly the
    /// operand size in both directions.
    #[test]
    fn resident_chain_bitexact_and_cheaper() {
        let mut rng = test_rng();
        for &(rl, cl) in &[(3usize, 4usize), (5, 6), (7, 5)] {
            let (rows, cols) = (1usize << rl, 1usize << cl);
            let w = rand_base(rows * cols, &mut rng);
            let eq = rand_ext(rows, &mut rng); // collapse_rows -> eq len == rows
            let f = rand_ext(cols, &mut rng); // g has len == cols

            let (s_per_op, l_per_op) = chain_per_op(&w, &eq, &f, rows, cols);
            let (s_res, l_res) = chain_resident(&w, &eq, &f, rows, cols);

            // Direct production reference (the anchor).
            let g_ref = restrict_base_by_ext(&w, &eq, rows, cols, true);
            let s_ref = f.iter().zip(&g_ref).fold(E::zero(), |a, (&x, &y)| a + x * y);

            assert_eq!(s_per_op, s_ref, "per-op != CPU reference (rows={rows} cols={cols})");
            assert_eq!(s_res, s_ref, "resident != CPU reference (rows={rows} cols={cols})");
            assert_eq!(s_res, s_per_op, "resident != per-op (rows={rows} cols={cols})");

            // The resident path eliminates the g round-trip: one D→H (of |g|=cols)
            // + one H→D (re-upload of |g|=cols) that the per-op path pays.
            let g_bytes = cols * EXT_ELEM_BYTES;
            assert_eq!(
                l_per_op.d2h_bytes - l_res.d2h_bytes,
                g_bytes,
                "eliminated D→H should equal the operand size"
            );
            assert_eq!(
                l_per_op.h2d_bytes - l_res.h2d_bytes,
                g_bytes,
                "eliminated H→D should equal the operand size"
            );
            assert!(l_res.total_bytes() < l_per_op.total_bytes(), "resident must move less total");
            // Only small things cross the bus in the resident path: the base
            // upload (rows*cols), the eq upload (rows), and the scalar result.
            // The O(operand) g never appears as a transfer.
            assert_eq!(l_res.d2h_bytes, EXT_ELEM_BYTES, "resident D→H is just the scalar sum");
        }
    }

    /// GATE: multi-point master eval — resident (upload once) vs per-op (re-upload
    /// per point) must agree bit-for-bit, and the resident H→D volume must be the
    /// per-op volume minus (points-1) extra master uploads.
    #[test]
    fn multi_point_resident_bitexact_and_cheaper() {
        let mut rng = test_rng();
        let (rl, cl) = (6usize, 5usize);
        let (rows, cols) = (1usize << rl, 1usize << cl);
        let w = rand_base(rows * cols, &mut rng);
        let n_points = 4;
        let eqs: Vec<Vec<E>> = (0..n_points).map(|_| rand_ext(rows, &mut rng)).collect();

        let (out_per_op, l_per_op) = eval_multi_per_op(&w, &eqs, rows, cols);
        let (out_res, l_res) = eval_multi_resident(&w, &eqs, rows, cols);

        assert_eq!(out_per_op, out_res, "multi-point per-op != resident");

        // Anchor to the production restrict.
        let out_ref: Vec<E> = eqs
            .iter()
            .map(|eq| {
                restrict_base_by_ext(&w, eq, rows, cols, true).iter().fold(E::zero(), |a, &x| a + x)
            })
            .collect();
        assert_eq!(out_res, out_ref, "resident != CPU reference");

        // Per-op uploads the master n_points times; resident uploads it once.
        let master_bytes = rows * cols * BASE_ELEM_BYTES;
        assert_eq!(
            l_per_op.h2d_bytes - l_res.h2d_bytes,
            (n_points - 1) * master_bytes,
            "resident should save (n_points-1) master uploads"
        );
        assert!(l_res.total_bytes() < l_per_op.total_bytes());
    }

    /// STAGE-0 SEAM GATE: the device-backable [`Backing`] must not perturb the
    /// oracle. On the GPU-free build every buffer is mirror-backed (`on_device()`
    /// false), `host_view` returns the mirror, and residency/ids are reported as
    /// before. Under `cuda_kernels` `upload_base` flips to a real device
    /// allocation (`on_device()` true) — validated on the box — but the mirror
    /// (hence every result here) is byte-identical either way. This pins that the
    /// seam is a pure internal swap: the value the transcript absorbs cannot depend
    /// on whether the weight physically lives on the GPU.
    #[test]
    fn stage0_seam_preserves_oracle() {
        let mut rng = test_rng();
        let (rows, cols) = (1usize << 5, 1usize << 4);
        let w = rand_base(rows * cols, &mut rng);
        let eq = rand_ext(rows, &mut rng);

        let mut p = GpuPipeline::new();
        let wd = p.upload_base(&w);
        // host_view is the mirror — bit-identical to the source, regardless of
        // whether the buffer is also resident on the device.
        assert_eq!(wd.host_view(), &w[..], "base mirror must equal source");
        assert_eq!(wd.residency(), Residency::Device, "uploaded buffer is Device-resident");
        // On the laptop (no cuda_kernels) nothing is on a real device.
        #[cfg(not(feature = "cuda_kernels"))]
        assert!(!wd.on_device(), "GPU-free build must be mirror-backed");
        // Under cuda_kernels the weight IS resident on the GPU (the base
        // registry). This positively validates that `GpuMatrix::register`
        // succeeded through the seam and `Drop` frees it — a silent fall-back to
        // the mirror (device alloc failed) would trip this. Box-only assertion.
        #[cfg(feature = "cuda_kernels")]
        assert!(wd.on_device(), "cuda_kernels build must place the base weight on the device");

        // A restrict through the seam still matches the production reference (the
        // mirror is the oracle either way). Stage 3 flipped the restrict OUTPUT to
        // device-resident under `cuda_kernels`; the GPU-free build keeps the mirror.
        let g = p.restrict(&wd, &eq, rows, cols, true);
        let g_ref = restrict_base_by_ext(&w, &eq, rows, cols, true);
        assert_eq!(g.host_view(), &g_ref[..], "restrict via seam must match reference");
        #[cfg(not(feature = "cuda_kernels"))]
        assert!(!g.on_device(), "GPU-free build: ext restrict result is mirror-backed");
        #[cfg(feature = "cuda_kernels")]
        assert!(g.on_device(), "cuda_kernels: Stage-3 restrict output is device-resident");
    }

    /// STAGE-3 DEVICE-PATH GATE: the resident weight-open chain
    /// `upload_base → restrict → sum-check` is device-to-device. On the GPU-free
    /// build the mirror runs (oracle, unchanged); under `cuda_kernels` (box) every
    /// buffer along the chain is a real device allocation — the uploaded weight, the
    /// TWO restricted operands, all `on_device()` — and the sum-check folds them in
    /// place. Regardless of path: the proof VERIFIES with the ordinary verifier, the
    /// claimed sum equals the production reference, and the ledger shows ONLY FS
    /// scalars + the one-time weight/eq uploads cross the bus (no O(2ⁿ) operand ever
    /// re-crosses). This is the Stage-3 flip's soundness+residency anchor, mirroring
    /// `stage0_seam_preserves_oracle` but for the flipped Device output.
    #[test]
    fn stage3_resident_open_chain_device_to_device() {
        use crate::sumcheck_ext::verify_ext;
        let mut rng = test_rng();
        for &(rl, cl) in &[(3usize, 4usize), (5, 3), (4, 5)] {
            let (rows, cols) = (1usize << rl, 1usize << cl);
            let w = rand_base(rows * cols, &mut rng);
            let eq_f = rand_ext(rows, &mut rng); // collapse_rows -> eq len == rows
            let eq_g = rand_ext(rows, &mut rng);

            let mut p = GpuPipeline::new();
            let w_dev = p.upload_base(&w);
            #[cfg(feature = "cuda_kernels")]
            assert!(w_dev.on_device(), "cuda: uploaded weight must be device-resident");

            let f_dev = p.restrict(&w_dev, &eq_f, rows, cols, true);
            let g_dev = p.restrict(&w_dev, &eq_g, rows, cols, true);

            // Oracle: the mirror equals the production restrict (either build).
            assert_eq!(f_dev.host_view(), &restrict_base_by_ext(&w, &eq_f, rows, cols, true)[..]);
            assert_eq!(g_dev.host_view(), &restrict_base_by_ext(&w, &eq_g, rows, cols, true)[..]);
            #[cfg(feature = "cuda_kernels")]
            {
                assert!(f_dev.on_device(), "cuda: restrict output f must be device-resident");
                assert!(g_dev.on_device(), "cuda: restrict output g must be device-resident");
            }
            #[cfg(not(feature = "cuda_kernels"))]
            {
                assert!(!f_dev.on_device(), "GPU-free: restrict output is mirror-backed");
                assert!(!g_dev.on_device(), "GPU-free: restrict output is mirror-backed");
            }

            let mut pt = Transcript::new(b"stage3-open");
            let rs = p.sumcheck_resident(&f_dev, &g_dev, &mut pt);

            // Ordinary verifier accepts (residency does not touch the transcript).
            let mut vt = Transcript::new(b"stage3-open");
            let verified = match verify_ext(rs.claimed_sum, cl, &rs.proof, &mut vt) {
                Some((point, expected)) => point == rs.point && expected == rs.f_final * rs.g_final,
                None => false,
            };
            assert!(verified, "resident open chain must verify (rows={rows} cols={cols})");

            // Claimed sum == independent production reference Σ f·g.
            let f_ref = restrict_base_by_ext(&w, &eq_f, rows, cols, true);
            let g_ref = restrict_base_by_ext(&w, &eq_g, rows, cols, true);
            let s_ref = f_ref.iter().zip(&g_ref).fold(E::zero(), |a, (&x, &y)| a + x * y);
            assert_eq!(rs.claimed_sum, s_ref, "claimed sum != reference");

            // Residency contract: D→H is EXACTLY the cl round-polys (no operand
            // comes back); H→D is EXACTLY the one-time weight + eq_f + eq_g + the
            // per-round challenges (no O(2ⁿ) buffer is re-uploaded).
            let l = p.ledger();
            assert_eq!(l.d2h_bytes, cl * 3 * EXT_ELEM_BYTES, "D→H must be only round-polys");
            let expected_h2d = (rows * cols) * BASE_ELEM_BYTES
                + (2 * rows) * EXT_ELEM_BYTES
                + cl * EXT_ELEM_BYTES;
            assert_eq!(l.h2d_bytes, expected_h2d, "H→D must be weight+eq+challenges only");
        }
    }

    /// STAGE-3: an uploaded EXT operand is device-resident under `cuda_kernels`
    /// (so a resident sum-check consumes it in place), mirror-backed otherwise —
    /// and the mirror always equals the source (the oracle is untouched).
    #[test]
    fn stage3_upload_ext_is_resident() {
        let mut rng = test_rng();
        let mut p = GpuPipeline::new();
        let f = rand_ext(1 << 5, &mut rng);
        let fd = p.upload_ext(&f);
        assert_eq!(fd.host_view(), &f[..], "ext mirror must equal source");
        assert_eq!(fd.residency(), Residency::Device);
        #[cfg(not(feature = "cuda_kernels"))]
        assert!(!fd.on_device(), "GPU-free build: uploaded ext is mirror-backed");
        #[cfg(feature = "cuda_kernels")]
        assert!(fd.on_device(), "cuda_kernels: uploaded ext operand is device-resident");
    }

    /// The ledger arithmetic itself is correct (upload/download/restrict/product
    /// account the right byte counts and call counts).
    #[test]
    fn ledger_accounting() {
        let mut p = GpuPipeline::new();
        let w = vec![B::from(1u64); 8 * 4];
        let eq = vec![E::from(1u64); 8];
        let wd = p.upload_base(&w);
        assert_eq!(p.ledger().h2d_bytes, 32 * BASE_ELEM_BYTES);
        assert_eq!(p.ledger().h2d_calls, 1);
        let gd = p.restrict(&wd, &eq, 8, 4, true); // eq len 8 -> out len 4
        assert_eq!(gd.len(), 4);
        assert_eq!(p.ledger().h2d_bytes, 32 * BASE_ELEM_BYTES + 8 * EXT_ELEM_BYTES);
        let _ = p.download_ext(&gd);
        assert_eq!(p.ledger().d2h_bytes, 4 * EXT_ELEM_BYTES);
        assert_eq!(p.ledger().d2h_calls, 1);
        assert_eq!(gd.residency(), Residency::Device);
    }
}

#[cfg(test)]
mod lazy_mirror_tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    /// GATE: `sgd_update` really computes `w − lr·grad` elementwise. The op had
    /// eleven call sites and no test of its own — and, until
    /// `resident::reduce::sgd_reduce`, no ARGUMENT binding its output either, so
    /// nothing anywhere pinned this arithmetic.
    #[test]
    fn sgd_update_is_w_minus_lr_grad() {
        let mut rng = test_rng();
        let n = 16;
        let w: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();
        let g: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();
        let lr = B::from(5u64);
        let mut p = GpuPipeline::new();
        let (wd, gd) = (p.upload_base(&w), p.upload_base(&g));
        let out = p.sgd_update(&wd, &gd, lr);
        let want: Vec<B> = w.iter().zip(&g).map(|(&a, &b)| a - lr * b).collect();
        assert_eq!(out.host_view(), &want[..], "sgd_update must be w - lr*grad");
        assert_eq!(out.len(), n, "shape preserved");
    }

    /// GATE: the LAZY-MIRROR policy is value-preserving. On a build with no
    /// device the ops fall through to the mirror, so every result must be
    /// byte-identical to the default policy — which is what makes it safe to
    /// turn on unconditionally in the sound prover (the win appears only where a
    /// device exists, the values never change).
    #[test]
    fn lazy_mirror_is_value_preserving() {
        let mut rng = test_rng();
        let (nr, nk, nc) = (2usize, 3usize, 2usize);
        let a: Vec<B> = (0..1 << (nr + nk)).map(|_| B::rand(&mut rng)).collect();
        let b: Vec<B> = (0..1 << (nk + nc)).map(|_| B::rand(&mut rng)).collect();
        let eq: Vec<E> = (0..1 << nr).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();

        let run = |lazy: bool| -> (Vec<B>, Vec<E>, E) {
            let mut p = GpuPipeline::new();
            p.set_lazy_mirror(lazy);
            let ad = p.upload_base(&a);
            let bd = p.upload_base(&b);
            let c = p.witness_gemm(&ad, &bd, nr, nk, nc);
            // `materialize` is how a lazy-mode caller reads values it needs.
            let cm = p.materialize(&c);
            let r = p.restrict(&c, &eq, 1 << nr, 1 << nc, true);
            let s = p.product_sum(&r, &r);
            (cm, r.host_view().to_vec(), s)
        };
        let (c0, r0, s0) = run(false);
        let (c1, r1, s1) = run(true);
        assert_eq!(c0, c1, "materialized GEMM output must not depend on the policy");
        assert_eq!(r0, r1, "restrict output must not depend on the policy");
        assert_eq!(s0, s1, "product-sum must not depend on the policy");
        assert!(!c0.is_empty(), "control: the values are real");
    }

    /// GATE: `materialize` returns the true values (and is a plain read when a
    /// mirror is present, so it costs nothing on the default path).
    #[test]
    fn materialize_returns_true_values() {
        let mut p = GpuPipeline::new();
        let v: Vec<B> = (0..16u64).map(B::from).collect();
        let d = p.upload_base(&v);
        let before = p.ledger().d2h_bytes;
        assert_eq!(p.materialize(&d), v);
        assert_eq!(p.ledger().d2h_bytes, before, "a present mirror costs no transfer");
    }

    /// THE 69% (2026-08-26). GATE: under lazy mirror the BLOCKED operand cast
    /// places its output RESIDENT, like every other cast in the family.
    ///
    /// `cast_resident_blocked` used to end in a bare `Backing::Host(reembed)` — the
    /// only cast with no no-oracle registration — and its one production caller is
    /// `resident::mlp::sound::cast_h_operand`, which builds the LEFT operand of the
    /// W_down GEMM. `witness_gemm_scaled`'s no-oracle fast path needs a device
    /// handle on BOTH operands, so that GEMM could never take it: MEASURED on the
    /// box at L=4 seq 4096 (real Llama-3.2-1B, `ZKML_LAZY_MIRROR=1`), 20.2 s of a
    /// 28.30 s `res.witness_gemm` was a CPU `matmul_field`, 4 calls, ALL at the one
    /// bucket `m4096·k8192·n2048`. The dispatch census reported 100.0% device
    /// throughout — the post-oracle `attempt_fallback` arm still landed the GEMM on
    /// the GPU — so `gemm.host.ns` was the only honest signal.
    ///
    /// WHY THE LEDGER IS THE ASSERTION. The registration itself is behind
    /// `cfg(cuda_kernels)` and there are no device handles on this build, so
    /// `on_device()` cannot express the invariant off a GPU. The transfer ledger
    /// can: an op that hands a host-computed buffer to the device bills an H→D in
    /// lazy mode (`adopt_marked`'s rule — "otherwise the ledger silently stops
    /// being a residency proof exactly in the mode whose whole point is bus
    /// discipline"). Reverting the fix drops that bill and this fails, on a laptop.
    ///
    /// MUTATION: delete the `record_h2d` and the first assertion fails; delete the
    /// `cfg(cuda_kernels)` registration and the *policy* assertion against the
    /// per-tensor cast still holds, which is why both are here.
    #[test]
    fn the_blocked_operand_cast_places_its_output_resident_under_lazy() {
        use crate::fp8::Fp8;
        // Two blocks with genuinely different scales (the wall-#6 shape), all
        // magnitudes exactly fp8-representable so the CHECKED cast is a no-op.
        let n = 256usize;
        let wide_frac = 8u32;
        let hv: Vec<B> = (0..n)
            .map(|i| B::from(((i % 16) as u64) * if i < 128 { 1 } else { 64 }))
            .collect();

        // Derived exactly as `cast_h_operand` derives them — no invented policy.
        let mags: Vec<u64> = hv
            .iter()
            .map(|&v| crate::wide::decompose_exact_dyadic::<B>(v, wide_frac, 64).map_or(0, |(_, m)| m))
            .collect();
        let tensor_frac = crate::scale::operand_frac::<Fp8>(mags.iter().copied().max().unwrap());
        let block = crate::scale::operand_block(n);
        let fracs = crate::scale::block_operand_fracs::<Fp8>(&mags, block);
        assert_eq!(fracs.len(), n / block, "control: more than one block");
        assert!(fracs.iter().any(|&f| f != fracs[0]), "control: the blocks really differ");

        let run = |lazy: bool| -> (Vec<B>, Vec<Fp8>, TransferLedger, TransferLedger) {
            let mut p = GpuPipeline::new();
            p.set_lazy_mirror(lazy);
            let c = p.upload_base(&hv);
            let base = p.ledger();
            let (op, q) = p.cast_resident_blocked::<Fp8>(&c, wide_frac, &fracs, block, tensor_frac);
            let after_blocked = p.ledger();
            // The PER-TENSOR sibling on the same buffer: the cast whose no-oracle
            // path the blocked one was missing. Its bill is the policy this asserts
            // against, so the two can never drift apart again unnoticed.
            let d = p.upload_base(&hv);
            let mark = p.ledger();
            let _ = p.cast_resident_scaled::<Fp8>(&d, wide_frac, tensor_frac);
            let after_tensor = p.ledger();
            (
                p.materialize(&op),
                q,
                TransferLedger {
                    h2d_bytes: after_blocked.h2d_bytes - base.h2d_bytes,
                    h2d_calls: after_blocked.h2d_calls - base.h2d_calls,
                    ..Default::default()
                },
                TransferLedger {
                    h2d_bytes: after_tensor.h2d_bytes - mark.h2d_bytes,
                    h2d_calls: after_tensor.h2d_calls - mark.h2d_calls,
                    ..Default::default()
                },
            )
        };

        let (v_eager, q_eager, led_eager, _) = run(false);
        let (v_lazy, q_lazy, led_lazy, led_tensor) = run(true);

        assert_eq!(
            (led_lazy.h2d_calls, led_lazy.h2d_bytes),
            (1, n * BASE_ELEM_BYTES),
            "the blocked operand cast must place its output RESIDENT under lazy — one H→D of \
             the re-embedded operand. Without it the W_down GEMM has no device handle on its \
             left operand and pays the CPU `matmul_field` oracle (20.2 s of 28.30 s at L=4)."
        );
        assert_eq!(
            (led_tensor.h2d_calls, led_tensor.h2d_bytes),
            (led_lazy.h2d_calls, led_lazy.h2d_bytes),
            "the BLOCKED and PER-TENSOR casts must agree on the residency policy — the blocked \
             one being the odd one out is precisely the defect this gate exists for"
        );
        // THE EAGER ARM IS THE GATE'S OWN BLAST RADIUS. `ZKML_POISON_ABSENT=1`
        // makes `set_lazy_mirror` sticky-ON, so under it `run(false)` is not an
        // eager arm and cannot be one: the knob exists precisely to deny a
        // non-lazy pipeline to every `set_lazy_mirror` caller in the process. The
        // differential is INVERTED rather than skipped, so the gate arm still
        // executes an assertion that fails if the poison stops working.
        if poison_absent_armed() {
            assert_eq!(
                (led_eager.h2d_calls, led_eager.h2d_bytes),
                (led_lazy.h2d_calls, led_lazy.h2d_bytes),
                "under `ZKML_POISON_ABSENT=1` `set_lazy_mirror(false)` is sticky-on, so the \
                 two arms are the SAME arm and must bill the same. A difference here means \
                 the poison is not reaching `set_lazy_mirror` — which is the one thing this \
                 environment is for."
            );
        } else {
            assert_eq!(
                (led_eager.h2d_calls, led_eager.h2d_bytes),
                (0, 0),
                "…and the bill is lazy-mode only: the eager path models a device kernel \
                 writing in place, so nothing crosses the bus"
            );
        }

        // WHERE the data lives, not WHAT is computed: the goldens cannot move.
        assert_eq!(v_eager, v_lazy, "the re-embedded operand must not depend on the policy");
        assert_eq!(q_eager, q_lazy, "the cast reveal's targets must not depend on the policy");
        assert!(v_eager.iter().any(|v| !v.is_zero()), "control: the values are real");
    }

    /// GATE (the `skip_crypto_oracle` FLIP, precondition 3): in lazy mode the
    /// CRYPTO-side ext ops mark their outputs `absent` on EVERY build. Without
    /// this the flip would be untestable off a GPU — `skip_crypto_oracle` is only
    /// READ inside `cfg(cuda_kernels)` blocks, so on the laptop the flip is
    /// compiled out and any consumer still reading a mirror would sail through
    /// here and return an EMPTY buffer on the box.
    ///
    /// Marking them absent while still computing the real values turns the
    /// GPU-free suite back into a faithful gate for the conversion: a host read
    /// that is not routed through `materialize_ext` / `host_values_ext` panics at
    /// these 3-var dims. `whole_model_inference_chains_to_committed_x0` is the
    /// end-to-end version of the same check.
    /// GATE (SEAM 19, `TRAIN_PORT_PLAN.md` §1C / I6): a TIMING-mode placeholder
    /// PANICS on a host read instead of returning `&[]`.
    ///
    /// `out_absent` used to be `lazy_mirror` alone, on the rationale that "the
    /// timing path already emits empty mirrors and its callers stub around them".
    /// The second half was false, and the asymmetry is *why* zeros reached the
    /// provers on the timing path rather than a crash: an op that skipped its
    /// oracle under `timing_only` emitted an EMPTY, UNMARKED mirror, so
    /// `host_view` returned `&[]` silently and a downstream prover read it as a
    /// legitimately empty tensor.
    ///
    /// The `absent` mark is what makes the GPU-FREE suite emulate the box
    /// (`MEMORY: lazy-mirror-absent-gate`), so leaving the timing path outside it
    /// meant the mode MOST likely to produce a silently-wrong proof was the one
    /// mode the mechanism did not cover. Both no-oracle modes mark their outputs
    /// now, and this gate is the executed difference.
    ///
    /// MUTATION: revert `out_absent` to `self.lazy_mirror` and the `host_view`
    /// arm below stops panicking — it returns an empty slice, which is exactly
    /// the silent read this closes.
    /// **THE UNGATED CPU GATE FOR THE PARALLEL, ALLOCATION-FREE WIDE-EXP.**
    ///
    /// `wide_exp_resident`'s host path is the biggest single leaf in the prover at
    /// the reference shape (box, seq 4096: `res.wide_exp = 5.17 + 34.21·L` s, so
    /// ~552 s of a ~1522 s forward at L=16, and 0.0% of it on the device). It was
    /// rewritten from a SERIAL `for i in 0..rows` over `score_digits` — which
    /// allocates a `Vec<u64>` per element — to a rayon row-parallel loop over
    /// `score_deltas` + `exp_fixed_from_delta`.
    ///
    /// The witness IS the statement: one differing element changes the transcript.
    /// So this pins the new body against the OLD algorithm, element for element,
    /// including the row-major placement that a `par_chunks_mut` rewrite is the
    /// obvious place to get wrong — a transposed or off-by-one chunk index still
    /// produces a plausible-looking matrix of correct-looking exps.
    ///
    /// Deliberately more than one row and more than one column, and with a per-row
    /// maximum that DIFFERS between rows: `score_deltas` subtracts each row's own
    /// max, so a fixture with a shared max would pass even if the rewrite leaked
    /// one row's max into another.
    #[test]
    fn the_parallel_allocation_free_wide_exp_is_bit_identical() {
        use crate::wide_exp::{score_digits, WideExpConfig, WideExpTables};
        // The production attention config (`ATTN_EXP_OUT_FRAC_BITS`).
        let cfg = WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 16, out_frac_bits: 30 };
        let tables = WideExpTables::<B>::new(cfg);
        let (rows, cols) = (5usize, 8usize);

        // Exact dyadics at `cfg.frac_bits` — what the affine/mask step feeds in.
        // Row `i` carries an `i`-dependent offset, so every row has its own max.
        let scores: Vec<B> = (0..rows * cols)
            .map(|idx| {
                let (i, j) = (idx / cols, idx % cols);
                let mag = ((i * 37 + j * 11) % 23) as u64 * 4099 + (i as u64) * 65536;
                crate::wide::fixed_point_to_field::<B>(j % 3 == 0, mag, cfg.frac_bits)
            })
            .collect();

        // THE OLD BODY, verbatim: serial rows, `Vec<Vec<u64>>` digits.
        let mut want = vec![0u64; rows * cols];
        for i in 0..rows {
            let (_m, digits) = score_digits(&scores[i * cols..(i + 1) * cols], &cfg);
            for j in 0..cols {
                want[i * cols + j] = tables.exp_fixed_from_digits(&digits[j]);
            }
        }
        // Not a vacuous fixture: the exps must actually vary, or "identical" is a
        // statement about a constant matrix.
        assert!(want.iter().collect::<std::collections::BTreeSet<_>>().len() > 1);

        let mut p = GpuPipeline::new();
        let scaled = p.upload_base(&scores);
        let got = p.wide_exp_resident(&scaled, &tables, &cfg, rows, cols);

        let got = got.host_view().to_vec();
        assert_eq!(got.len(), rows * cols);
        for (idx, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(
                *g,
                B::from(*w),
                "wide_exp element [{}][{}] moved — the transcript would move with it",
                idx / cols,
                idx % cols
            );
        }
    }

    #[test]
    fn a_timing_mode_placeholder_panics_on_a_host_read_instead_of_reading_empty() {
        let mut rng = test_rng();
        let n = 8usize;
        let a: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();
        let b: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();

        // CONTROL: with no no-oracle mode the output has a real mirror.
        let mut p = GpuPipeline::new();
        let (ad, bd) = (p.upload_base(&a), p.upload_base(&b));
        let out = p.witness_gemm(&ad, &bd, 2, 1, 2);
        assert!(!out.is_absent(), "the default path keeps its oracle");
        let control = out.host_view().to_vec();
        assert_eq!(control.len(), 16, "…and the mirror is real (4x2 · 2x4)");

        // TIMING: the output is a PLACEHOLDER and must say so.
        let mut p = GpuPipeline::new();
        p.set_timing_only(true);
        let (ad, bd) = (p.upload_base(&a), p.upload_base(&b));
        let out = p.witness_gemm(&ad, &bd, 2, 1, 2);
        assert!(
            out.is_absent(),
            "SEAM 19: a timing-mode output must be marked ABSENT. Unmarked, `host_view` \
             returns `&[]` and a downstream prover proves a statement about nothing."
        );
        let read = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            out.host_view().len()
        }));
        assert!(
            read.is_err(),
            "SEAM 19: reading a timing-mode placeholder through `host_view` must PANIC. It \
             returned a slice instead — which is the silent-wrong-proof conversion this gate \
             exists to catch."
        );
        // …and the SANCTIONED accessor does not abort where `host_view` does.
        //
        // WHAT THIS BUILD CAN AND CANNOT SHOW, stated. On a GPU-FREE build the
        // ops still compute their oracle under `timing_only` — only the MARK is
        // set, which is precisely how the mark makes this suite emulate the box.
        // So here the values exist and `host_or_absent` returns them; on the box
        // the mirror is genuinely empty and it returns `None`. Both are the
        // contract ("values, or nothing — never a silent empty"), and the half
        // this build can execute is that the accessor is VALUE-PRESERVING exactly
        // where the raw read aborts.
        let via_accessor = p.host_or_absent(&out).expect("the GPU-free build has the values");
        assert_eq!(
            via_accessor, control,
            "`host_or_absent` must yield the TRUE values, not a stub — it is what the timing \
             harnesses' reads were converted to"
        );
        assert_eq!(
            via_accessor.len(),
            16,
            "…and not an empty tensor, which is what `host_view` used to return here"
        );

        // LAZY: unchanged — still marked, and still the same distinction.
        let mut p = GpuPipeline::new();
        p.set_lazy_mirror(true);
        let (ad, bd) = (p.upload_base(&a), p.upload_base(&b));
        let out = p.witness_gemm(&ad, &bd, 2, 1, 2);
        assert!(out.is_absent(), "lazy still marks its outputs");
    }

    /// **THE LAZY-MIRROR INVARIANT GATE, STRUCTURAL HALF** (issue #21).
    ///
    /// The dangerous read is `Backing::mirror_unchecked` on a buffer whose
    /// `absent` flag was never consulted: on a GPU-free build it returns the TRUE
    /// values (the op had no device, so it computed the oracle) and on the box it
    /// returns an EMPTY slice, so no test at laptop dims can tell the two apart.
    /// `DeviceResident`'s fields are private and its only public slice accessor
    /// asserts, so the whole exposure is the reads inside THIS FILE — and this
    /// pins them to a census of functions that each either assert on `absent` or
    /// route it to the device.
    ///
    /// A new call site fails here. Either it belongs in the census (say why in the
    /// list) or it is the bug the gate exists for.
    #[test]
    fn every_mirror_read_is_absent_checked() {
        // Each entry states what discharges the read.
        const SANCTIONED: &[&str] = &[
            // Asserts `!absent` before returning the slice.
            "host_view",
            "req",
            // Materialize paths: an absent buffer is routed to the device (or, on a
            // GPU-free build, the mirror IS the truth and there is nowhere else to
            // read it from — that is the whole reason a value poison is impossible
            // here, see `poison_absent_armed`).
            "materialize_at",
            "materialize_ext_at",
            "host_values",
            "host_values_ext",
            "host_or_absent",
            "host_or_absent_ext",
            // `if d.absent { return self.materialize(d); }` on its first line.
            "download_base",
            // Emptiness test only (`!mirror.is_empty()`) behind `debug_assertions`: it reads
            // no element, so no Secret value and no absent-buffer value is read.
            "weight_leaf",
        ];
        let scan = |src: &str| -> (usize, Vec<String>) {
            let mut enclosing = String::from("<file scope>");
            let mut found = 0usize;
            let mut rogue: Vec<String> = Vec::new();
            for (i, line) in src.lines().enumerate() {
                let t = line.trim_start();
                for p in ["fn ", "pub fn ", "pub(crate) fn "] {
                    if let Some(rest) = t.strip_prefix(p) {
                        enclosing =
                            rest.split(|c: char| !(c.is_alphanumeric() || c == '_')).next().unwrap_or("").to_string();
                    }
                }
                if t.starts_with("//") {
                    continue;
                }
                if line.contains("mirror_unchecked()") && !line.contains("fn mirror_unchecked") {
                    found += 1;
                    if !SANCTIONED.contains(&enclosing.as_str()) {
                        rogue.push(format!("  gpu_pipeline.rs:{} in `{}`", i + 1, enclosing));
                    }
                }
            }
            (found, rogue)
        };
        let src = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/src/gpu_pipeline.rs"))
            .expect("gpu_pipeline.rs is readable from its own test");
        let (found, rogue) = scan(&src);
        // Failing control: an element read of the mirror in an unsanctioned fn is found;
        // a sanctioned `weight_leaf` emptiness test is not.
        let mu = ["mirror_", "unchecked()"].concat();
        let (cf, cr) = scan(&format!("fn leak(d: &D) {{\n    let v = d.backing.{mu}[0];\n}}\n"));
        assert_eq!((cf, cr.len()), (1, 1), "planted unsanctioned mirror read must be found");
        let (kf, kr) = scan(&format!("fn weight_leaf(d: &D) {{\n    if !d.backing.{mu}.is_empty() {{}}\n}}\n"));
        assert_eq!((kf, kr.len()), (1, 0), "the sanctioned weight_leaf emptiness test must pass");
        assert!(found >= 9, "the mirror-read scan found only {found} reads — it did not run");
        assert!(
            rogue.is_empty(),
            "AN UNCHECKED HOST-MIRROR READ IS NOT IN THE CENSUS:\n{}\n\nOn a GPU-free build \
             `mirror_unchecked` on a LAZY-absent buffer returns the true values; on the box it \
             returns NOTHING, and the witness is then built from an empty buffer with no error \
             anywhere. Read `absent` first: assert on it (`host_view`), or route the buffer \
             through `materialize`/`materialize_ext`. If the read really is one of those \
             sanctioned paths, add its function to `SANCTIONED` with the reason.",
            rogue.join("\n")
        );
    }

    /// GATE: `ZKML_POISON_ABSENT` is OFF here, so the default is untouched — the
    /// release-neutrality half of the claim in [`poison_absent_armed`]. (The suite
    /// runs both ways; this pins the direction a measurement run takes.)
    #[test]
    fn the_poison_gate_is_off_by_default_unless_armed() {
        let p = GpuPipeline::new();
        assert_eq!(
            p.is_lazy_mirror(),
            poison_absent_armed_everywhere(),
            "a fresh pipeline is lazy IF AND ONLY IF the gate is armed at `all`"
        );
        let mut q = GpuPipeline::new();
        q.set_lazy_mirror(false);
        assert_eq!(q.is_lazy_mirror(), poison_absent_armed(), "and `set_lazy_mirror(false)` is sticky under the gate");
    }

    /// `ZKML_LAZY_MIRROR` reaches a pipeline that is built INSIDE a function.
    ///
    /// The bug this pins is not "the setter works" — it is that the flag was
    /// declared, documented and printed while NO code read it, so the generation
    /// forward ran every CPU oracle under a header that said otherwise. Holds
    /// whichever way the environment is set, including under the poison gate, so
    /// it pins the WIRING rather than one environment.
    #[test]
    fn the_generation_pipeline_honours_the_lazy_mirror_flag() {
        assert_eq!(
            GpuPipeline::new_lazy_from_env().is_lazy_mirror(),
            lazy_mirror_enabled() || poison_absent_armed(),
            "`new_lazy_from_env` must consult `ZKML_LAZY_MIRROR` (sticky-on under the gate)"
        );
        // And the plain constructor must NOT consult it: `new()` is what the other
        // eleven in-function pipelines call, and silently flipping those is the
        // `=all` blast radius, not this flag's.
        assert_eq!(
            GpuPipeline::new().is_lazy_mirror(),
            poison_absent_armed_everywhere(),
            "`new()` answers to `ZKML_POISON_ABSENT=all` only, never to `ZKML_LAZY_MIRROR`"
        );
    }

    #[test]
    fn crypto_ext_ops_are_absent_under_lazy() {
        let mut rng = test_rng();
        let n_vars = 3usize;
        let n = 1usize << n_vars;
        let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
        let base: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();
        let coef = crate::test_ext::ext_draw(|| B::rand(&mut rng));

        let mut p = GpuPipeline::new();
        p.set_lazy_mirror(true);
        let eq = p.eq_ext_resident(&point);
        let lifted = {
            let bd = p.upload_base(&base);
            p.lift_ext_resident(&bd)
        };
        let rlc = p.rlc_ext_resident(&[(coef, &eq)]);
        assert!(eq.is_absent(), "eq_ext_resident output must be lazy-absent");
        assert!(lifted.is_absent(), "lift_ext_resident output must be lazy-absent");
        assert!(rlc.is_absent(), "rlc_ext_resident output must be lazy-absent");
        // …and the values are still real and reachable through the ext D→H.
        let eq_m = p.materialize_ext(&eq);
        assert_eq!(eq_m, GpuPipeline::eq_host(&point), "materialize_ext must yield the true eq");
        assert_eq!(
            p.materialize_ext(&lifted),
            base.iter().map(|&x| crate::goldilocks::lift(x)).collect::<Vec<_>>(),
            "materialize_ext must yield the true lift"
        );
        assert_eq!(
            p.materialize_ext(&rlc),
            eq_m.iter().map(|&v| coef * v).collect::<Vec<_>>(),
            "materialize_ext must yield the true RLC"
        );
        // `download_ext` (precondition 2) must work on an absent buffer.
        assert_eq!(p.download_ext(&eq), eq_m, "download_ext must route through materialize_ext");
    }

    /// GATE (the `skip_crypto_oracle` FLIP, preconditions 1 + 4): the two
    /// reductions that CONSUME those absent operands — the degree-2 batching
    /// sum-check, the degree-3 hadamard sum-check (`eq·a·b`, the one that had no
    /// device path and therefore blocked the flip) and `product_sum` — run
    /// unchanged in lazy mode and emit the IDENTICAL proof. Lazy is a cost
    /// switch, never a proof change.
    #[test]
    fn crypto_reductions_survive_lazy_absent_operands() {
        let mut rng = test_rng();
        let n_vars = 4usize;
        let n = 1usize << n_vars;
        let point: Vec<E> = (0..n_vars).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
        let a: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();
        let b: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();

        let run = |lazy: bool| -> (E, Vec<[E; 4]>, Vec<E>, E, E, E, E, E) {
            let mut p = GpuPipeline::new();
            p.set_lazy_mirror(lazy);
            let eq = p.eq_ext_resident(&point);
            let (ad, bd) = (p.upload_base(&a), p.upload_base(&b));
            let (ae, be) = (p.lift_ext_resident(&ad), p.lift_ext_resident(&bd));
            let mut t = Transcript::new(b"lazy-crypto-gate");
            let rs3 = p.sumcheck3_resident(&eq, &ae, &be, &mut t);
            let rs2 = p.sumcheck_resident(&eq, &ae, &mut t);
            let ps = p.product_sum(&ae, &be);
            (
                rs3.claimed_sum,
                rs3.proof.round_polys.clone(),
                rs3.point.clone(),
                rs3.f_final,
                rs3.g_final,
                rs3.h_final,
                rs2.claimed_sum,
                ps,
            )
        };
        let eager = run(false);
        let lazy = run(true);
        assert_eq!(eager.0, lazy.0, "degree-3 claimed sum must not depend on the policy");
        assert_eq!(eager.1, lazy.1, "degree-3 round polys must not depend on the policy");
        assert_eq!(eager.2, lazy.2, "degree-3 point must not depend on the policy");
        assert_eq!(
            (eager.3, eager.4, eager.5),
            (lazy.3, lazy.4, lazy.5),
            "degree-3 finals must not depend on the policy"
        );
        assert_eq!(eager.6, lazy.6, "degree-2 claimed sum must not depend on the policy");
        assert_eq!(eager.7, lazy.7, "product_sum must not depend on the policy");
        // Control: the degree-3 sum-check really discharged Σ eq·a·b.
        let eq_h = GpuPipeline::eq_host(&point);
        let want = (0..n).fold(E::zero(), |acc, i| acc + eq_h[i] * crate::goldilocks::lift(a[i]) * crate::goldilocks::lift(b[i]));
        assert_eq!(eager.0, want, "control: claimed sum is Σ eq·a·b");
    }

    /// **THE UNGATED CPU GATE FOR THE RESIDENT SOFTMAX ROW-SUM.**
    ///
    /// `softmax_rowsum`'s device arm was gated to `timing_only` partly because the
    /// resident wrapper had no CPU cross-check, unlike the host `softmax_rowsum_gpu`
    /// (`gpu_ntt::tests::softmax_rowsum_gpu_matches_cpu`) — the
    /// `cuda-gated-test-is-not-a-test` failure. This is that check, and it runs on a
    /// GPU-free build.
    ///
    /// What can actually differ between the two arms is not the addition. Both
    /// `zkml_softmax_rowsum_host` and `zkml_softmax_rowsum_dev` launch the SAME
    /// `softmax_rowsum_kernel` (`cuda/resident_attn_ops.cu:184` and `:209`), which
    /// accumulates a row in `u128` and then SPLITS the result into two `u64` limbs
    /// that `gpu_ntt::softmax_rowsum_resident` reassembles as `(hi << 64) | lo`. The
    /// host model `resident::attn::ops::rowsum_u128_model` never splits. So the
    /// split/reassembly round trip is the one place a bit can be lost, and the
    /// fixture deliberately drives rows PAST `2^64` so the high limb is non-zero —
    /// which `softmax_rowsum_gpu_matches_cpu`'s fixture never does (its largest
    /// entries are `1 << 40` over 13 columns, so `hi == 0` on every row of it and
    /// the whole upper limb goes untested).
    ///
    /// Also pins `GpuPipeline::softmax_rowsum` itself against the same model, since
    /// its CPU arm reaches the exps through `into_bigint().0[0]` rather than raw
    /// `u64`s.
    #[test]
    fn the_device_rowsum_lo_hi_split_is_bit_identical_to_the_host_model() {
        use crate::resident::attn::ops::rowsum_u128_model;
        // The kernel's own arithmetic, verbatim: u128 accumulate, then the (lo, hi)
        // split the FFI boundary imposes and the reassembly the wrapper does.
        fn kernel_model(exp: &[u64], rows: usize, cols: usize) -> Vec<u128> {
            (0..rows)
                .map(|r| {
                    let acc: u128 = (0..cols).map(|c| exp[r * cols + c] as u128).sum();
                    let (lo, hi) = (acc as u64, (acc >> 64) as u64);
                    ((hi as u128) << 64) | lo as u128
                })
                .collect()
        }
        // exp numerators are `< 2^out_frac_bits <= 2^62`; 64 of them at that width
        // carry a row well past 2^64, which is the case the gated test misses.
        let (rows, cols) = (5usize, 64usize);
        let mut exp = vec![0u64; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                exp[r * cols + c] = match (r, c % 3) {
                    // row 0 stays small, so hi == 0 there and both regimes are live
                    (0, _) => ((r * 31 + c * 7) as u64) << 12,
                    (_, 0) => (1u64 << 62) - 1,
                    (_, 1) => 0,
                    _ => (1u64 << 61) + (r as u64 * 1_000_003 + c as u64),
                };
            }
        }
        let want = rowsum_u128_model(&exp, rows, cols);
        assert_eq!(kernel_model(&exp, rows, cols), want, "the (lo, hi) split must round-trip");
        assert_eq!(want[0] >> 64, 0, "row 0 must exercise the hi == 0 regime");
        assert!(want[1..].iter().all(|&d| d >> 64 != 0), "rows 1.. must exercise a NON-ZERO hi limb");

        // The pipeline op, whichever arm this build takes.
        let mut p = GpuPipeline::new();
        let dev = p.adopt_resident_base(exp.iter().map(|&e| B::from(e)).collect());
        assert_eq!(p.softmax_rowsum(&dev, rows, cols), want, "softmax_rowsum must equal Σexp (u128)");

        // On a box, the resident kernel itself, against the same model.
        #[cfg(feature = "cuda_kernels")]
        if let Some(h) = dev.backing.device_handle() {
            let got = crate::gpu_ntt::resident_softmax_rowsum_dev(&h, rows, cols)
                .expect("resident rowsum kernel");
            assert_eq!(got, want, "resident_softmax_rowsum_dev must equal the host row-sum model");
        }
    }
    /// GATE (DRIVER, ZKML_PORTDEV bit 1): the device batched sum-check seam gives
    /// the host prover's point, proof and transcript state. Run with ZKML_1TO1_K3=1.
    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn device_batch_seam_equals_the_host_prover() {
        for (m, n) in [(4usize, 10usize), (3, 14)] {
            seam_case(m, n);
        }
    }

    /// GATE (DRIVER, Y1): a device failure before round 0 reaches the transcript
    /// falls back by name and the host tail gives the host prover's proof.
    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn device_batch_seam_setup_fault_falls_back() {
        use crate::gpu1to1::{k3, portdev};
        let before = portdev::REFUSED[4].load(std::sync::atomic::Ordering::Relaxed);
        k3::set_fault(Some(k3::Fault::Launch(0)));
        seam_run(3, 10, false);
        k3::set_fault(None);
        let after = portdev::REFUSED[4].load(std::sync::atomic::Ordering::Relaxed);
        assert!(after > before, "setup fault must count a named fall back");
    }

    /// GATE (DRIVER, Y1): a failure after round 0 reached the transcript is not
    /// retried on the host: it fails by name.
    #[cfg(feature = "cuda_kernels")]
    #[test]
    #[should_panic(expected = "port device batch sum-check failed after round 0")]
    fn device_batch_seam_run_fault_fails_by_name() {
        crate::gpu1to1::k3::set_fault(Some(crate::gpu1to1::k3::Fault::Launch(1)));
        seam_run(3, 10, false);
    }

    /// The K3 lease is one per process: the seam cases run one at a time.
    #[cfg(feature = "cuda_kernels")]
    static SEAM_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    /// GATE (DRIVER, hiding-on checklist): under a hiding profile the device port
    /// path is refused by name and the host prover gives the same proof; under
    /// `open` (control) the same call is served by the device seam.
    #[cfg(feature = "cuda_kernels")]
    #[test]
    fn portdev_is_refused_by_name_under_a_hiding_profile() {
        use crate::gpu1to1::portdev::{self, REFUSED, SEAM_CALLS};
        use std::sync::atomic::Ordering::Relaxed;
        use zkml_reduction::privacy_profile::ProfileOverride;
        use zkml_verifier::profile::Profile;
        let (m, n) = (3usize, 10usize);
        let run = |profile: Profile| {
            let _lk = SEAM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
            let _p = ProfileOverride::on(profile);
            let mut out = (0u64, 0u64);
            crate::gpu1to1::flags::with(crate::gpu1to1::flags::Wp::K3, true, || {
                out = portdev::with_flags(3, || {
                    use ark_ff::UniformRand;
                    let mut rng = ark_std::test_rng();
                    let mut col = || (0..1usize << n).map(|_| E::rand(&mut rng)).collect::<Vec<E>>();
                    let fs_h: Vec<Vec<E>> = (0..m).map(|_| col()).collect();
                    let gs_h: Vec<Vec<E>> = (0..m).map(|_| col()).collect();
                    let mut p = GpuPipeline::new();
                    let fd: Vec<DeviceResident<E>> = fs_h.iter().map(|v| p.upload_ext(v)).collect();
                    let gd: Vec<DeviceResident<E>> = gs_h.iter().map(|v| p.upload_ext(v)).collect();
                    let (fr, gr): (Vec<&DeviceResident<E>>, Vec<&DeviceResident<E>>) = (fd.iter().collect(), gd.iter().collect());
                    let mut t1 = Transcript::new(b"portdev-profile");
                    let want = crate::sumcheck_ext::prove_batch_instances_ext(&fs_h, &gs_h, &mut t1);
                    let mut t2 = Transcript::new(b"portdev-profile");
                    portdev::begin();
                    let (s0, r0) = (SEAM_CALLS.load(Relaxed), REFUSED[5].load(Relaxed));
                    let got = p.sumcheck_batch_instances_resident(&fr, &gr, &mut t2);
                    assert_eq!(want.0, got.0, "point");
                    assert_eq!(want.1.round_polys, got.1.round_polys, "round polys");
                    assert_eq!(t1.digest(), t2.digest(), "transcript state");
                    (SEAM_CALLS.load(Relaxed) - s0, REFUSED[5].load(Relaxed) - r0)
                });
            });
            out
        };
        let (served, refused) = run(Profile::Open);
        assert_eq!((served, refused), (1, 0), "control: open profile is served by the device seam");
        for prof in Profile::ALL.into_iter().filter(|p| *p != Profile::Open) {
            let (served, refused) = run(prof);
            assert_eq!((served, refused), (0, 1), "{}: refused by name, host path", prof.name());
        }
    }

    #[cfg(feature = "cuda_kernels")]
    fn seam_case(m: usize, n: usize) {
        seam_run(m, n, true);
    }

    #[cfg(feature = "cuda_kernels")]
    fn seam_run(m: usize, n: usize, honest: bool) {
        use crate::gpu1to1::portdev::{REFUSED, SEAM_CALLS};
        use std::sync::atomic::Ordering::Relaxed;
        let _g = SEAM_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (s0, r0) = (SEAM_CALLS.load(Relaxed), REFUSED.each_ref().map(|c| c.load(Relaxed)));
        crate::gpu1to1::flags::with(crate::gpu1to1::flags::Wp::K3, true, || seam_case_k3(m, n));
        if honest {
            // The honest case is served by the device, not by the host tail.
            assert_eq!(SEAM_CALLS.load(Relaxed), s0 + 1, "the device seam served the call");
            assert_eq!(REFUSED.each_ref().map(|c| c.load(Relaxed)), r0, "no refusal and no fall back");
        }
    }

    #[cfg(feature = "cuda_kernels")]
    fn seam_case_k3(m: usize, n: usize) {
        use ark_ff::UniformRand;
        let mut rng = ark_std::test_rng();
        fn col(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<E> {
            (0..1usize << n).map(|_| E::rand(rng)).collect()
        }
        let fs_h: Vec<Vec<E>> = (0..m).map(|_| col(n, &mut rng)).collect();
        let gs_h: Vec<Vec<E>> = (0..m).map(|_| col(n, &mut rng)).collect();
        let mut p = GpuPipeline::new();
        let fd: Vec<DeviceResident<E>> = fs_h.iter().map(|v| p.upload_ext(v)).collect();
        let gd: Vec<DeviceResident<E>> = gs_h.iter().map(|v| p.upload_ext(v)).collect();
        let (fr, gr): (Vec<&DeviceResident<E>>, Vec<&DeviceResident<E>>) = (fd.iter().collect(), gd.iter().collect());
        let mut t1 = Transcript::new(b"portdev-gate");
        let want = crate::sumcheck_ext::prove_batch_instances_ext(&fs_h, &gs_h, &mut t1);
        let mut t2 = Transcript::new(b"portdev-gate");
        let got = p.sumcheck_batch_dev(&fr, &gr, n, &mut t2).expect("device seam (ZKML_1TO1_K3=1)");
        assert_eq!(want.0, got.0, "point");
        assert_eq!(want.1.round_polys, got.1.round_polys, "round polys");
        assert_eq!(want.1.f_finals, got.1.f_finals, "f finals");
        assert_eq!(want.1.g_finals, got.1.g_finals, "g finals");
        assert_eq!(t1.digest(), t2.digest(), "transcript state");
    }
}

#[cfg(test)]
mod hiding_copy_tests {
    use super::*;

    fn vals(n: u64) -> Vec<B> {
        (1..=n).map(B::from).collect()
    }

    fn host_view_readback() -> Option<bool> {
        HOST_VIEW_DROP_READBACK.with(|c| c.borrow_mut().take())
    }

    #[test]
    fn an_owned_host_view_is_zero_after_its_drop_and_a_borrowed_one_leaves_its_source() {
        let v = vals(64);
        assert!(!zkml_reduction::wipe::is_zero(&v), "control: the planted words are nonzero");
        host_view_readback();
        let h = HostView::Owned(v.clone());
        assert_eq!(&*h, &v[..]);
        drop(h);
        assert_eq!(host_view_readback(), Some(true), "the owned view is zero before its free");
        let b = HostView::Borrowed(&v);
        assert_eq!(&*b, &v[..]);
        drop(b);
        assert_eq!(host_view_readback(), None, "a borrowed view scrubs nothing");
        assert_eq!(v, vals(64), "the mirror a borrowed view reads is left as it was");
    }

    #[test]
    fn an_owned_host_view_is_zero_after_an_unwind() {
        host_view_readback();
        let r = std::panic::catch_unwind(|| {
            let h = HostView::Owned(vals(64));
            assert_eq!(h.len(), 64);
            panic!("planted panic with a live owned view");
        });
        assert!(r.is_err(), "the planted panic unwound");
        assert_eq!(host_view_readback(), Some(true), "the unwind ran the scrub");
    }

    #[test]
    fn the_hiding_download_conversion_is_in_place_at_every_size() {
        for n in [1u64 << 12, 1 << 17] {
            let want = vals(n);
            let u: Vec<u64> = (1..=n).collect();
            let p = u.as_ptr() as usize;
            let v = d2h_convert(u, true, 0);
            assert_eq!(v, want, "n {n}: values");
            assert_eq!(v.as_ptr() as usize, p, "n {n}: hiding converts the download in place");
            let u: Vec<u64> = (1..=n).collect();
            let p = u.as_ptr() as usize;
            let v = d2h_convert(u, false, 0);
            assert_eq!(v, want, "n {n}: open values");
            assert_ne!(v.as_ptr() as usize, p, "n {n}: control: the open parallel form copies");
        }
    }

    #[test]
    fn the_download_cache_keeps_and_serves_nothing_under_hiding() {
        let v = vals(16);
        let mut c = DlCache::default();
        c.put(7, &v, true, false);
        assert_eq!(c.len(), 0, "hiding: no entry");
        assert_eq!(c.get(7, true), None);
        c.put(7, &v, false, false);
        assert_eq!(c.len(), 1, "control: the open profile keeps the copy");
        assert_eq!(c.get(7, false).as_deref(), Some(&v[..]), "control: and serves it");
        assert_eq!(c.get(7, true), None, "an open entry is not served to a hiding read");
        c.put(8, &v, false, true);
        assert_eq!(c.len(), 1, "a secret handle is never kept");
        assert_eq!(c.counts(), (1, 1, 1));
    }

    #[test]
    fn the_download_cache_is_zero_after_its_drop() {
        DL_CACHE_DROP_READBACK.with(|c| *c.borrow_mut() = None);
        {
            let mut c = DlCache::default();
            c.put(1, &vals(16), false, false);
            c.put(2, &vals(32), false, false);
            c.put(2, &vals(8), false, false);
            assert_eq!(c.len(), 2);
        }
        let got = DL_CACHE_DROP_READBACK.with(|c| c.borrow_mut().take());
        assert_eq!(got, Some(vec![true, true]), "every entry is zero before its free");
    }

    #[test]
    fn wipe_slice_zeroes_exactly_its_bytes_at_every_offset() {
        let base = vec![0xA5u8; 80];
        let mut cases = 0;
        for off in 0..9 {
            for len in [0usize, 1, 7, 8, 9, 23, 64, 71] {
                if off + len > base.len() {
                    continue;
                }
                let mut b = base.clone();
                wipe_slice(&mut b[off..off + len]);
                assert!(b[off..off + len].iter().all(|&x| x == 0), "off {off} len {len}: zeroed");
                assert!(b[..off].iter().chain(&b[off + len..]).all(|&x| x == 0xA5), "off {off} len {len}: rest kept");
                cases += 1;
            }
        }
        assert_eq!(cases, 72);
    }

    #[test]
    fn wipe_slice_and_scrub_plain_cover_large_buffers_with_odd_offset_and_tail() {
        // 5 MiB + odd tail: takes the rayon branch (>= 2 MiB, 4 MiB chunks) of wipe_slice
        // and the chunked branch of scrub_plain.
        let total = (5 << 20) + 13;
        let base = vec![0xA5u8; total + 16];
        for off in [0usize, 1, 3, 7] {
            let mut b = base.clone();
            wipe_slice(&mut b[off..off + total]);
            assert!(b[off..off + total].iter().all(|&x| x == 0), "off {off}: zeroed");
            assert!(b[..off].iter().chain(&b[off + total..]).all(|&x| x == 0xA5), "off {off}: rest kept");
        }
        let mut w = vec![0xA5A5_A5A5_A5A5_A5A5u64; (3 << 17) + 5];
        let n = w.len();
        scrub_plain(&mut w[1..n - 1]);
        assert!(w[1..n - 1].iter().all(|&x| x == 0));
        assert!(w[0] == 0xA5A5_A5A5_A5A5_A5A5 && w[n - 1] == 0xA5A5_A5A5_A5A5_A5A5);
    }

    #[test]
    fn wipe_slice_zeroes_in_a_drop_during_unwind_without_rayon() {
        struct G<'a>(&'a mut Vec<u8>);
        impl Drop for G<'_> {
            fn drop(&mut self) {
                assert!(std::thread::panicking());
                wipe_slice(&mut self.0[1..]);
            }
        }
        let mut v = vec![0xA5u8; (4 << 20) + 9];
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = G(&mut v);
            panic!("planted unwind");
        }));
        assert!(r.is_err());
        assert_eq!(v[0], 0xA5);
        assert!(v[1..].iter().all(|&x| x == 0));
    }
}

#[cfg(test)]
mod privfix1_sa;
