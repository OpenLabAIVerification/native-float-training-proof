//! Compute-backend dispatch for the prover's hot kernels.
//!
//! The single dominant kernel at scale is the Pedersen/Hyrax MSM
//! (multi-scalar multiplication): elliptic-curve group ops are ~two
//! orders of magnitude more expensive than field ops, and every
//! commitment is one MSM per matrix row. Everything else (sumcheck
//! rounds, witness matmul) is field-only and already rayon-parallel.
//!
//! Dispatch policy:
//! - default build: arkworks' internally-parallel CPU MSM.
//! - `--features cuda` build (cloud GPU VM only; local dev machines
//!   without the CUDA toolkit cannot compile it): try the ICICLE GPU
//!   MSM for BN254 G1, falling back to CPU transparently if no CUDA
//!   device is present or the curve isn't BN254. Fallback rather than
//!   hard failure keeps the same binary usable on CPU-only nodes.
//!
//! GPU results are bit-identical to CPU results (MSM is exact group
//! arithmetic; there is no floating point anywhere), so proofs and
//! Fiat-Shamir transcripts do not depend on which backend ran.

use crate::goldilocks::{Goldilocks, Ext};
use crate::gpu_ref_models::to_u64;
use ark_ec::CurveGroup;
use std::sync::OnceLock;

/// Worker stack size for the global rayon pool. See `ensure_parallel_pool`
/// for why 2MB is not enough. Shared with `crate::runtime::init_rayon_pool`,
/// which builds the same pool at entry points but ALSO sizes it to the cgroup
/// quota; whichever builder wins the race defines the pool for the whole
/// process, so the two must agree on this number.
// **MOVED to `zkml_reduction::runtime`** — the auditor's own binary builds its
// thread pool from it, so it crossed with `runtime`.
pub use zkml_reduction::runtime::WORKER_STACK_BYTES;

/// Builds the global rayon pool with large worker stacks (once). Nested
/// parallelism -- our per-row `par_chunks` over commitments, each leaf
/// calling arkworks' internally-parallel MSM -- drives deep work-stealing
/// join recursion that overflows rayon's default 2MB worker stacks at
/// ~2^20-entry matrices (observed, not hypothetical). Must run before
/// the first parallel call; if some other code already built the global
/// pool, we keep whatever exists (best effort).
pub fn ensure_parallel_pool() {
    static POOL: OnceLock<()> = OnceLock::new();
    POOL.get_or_init(|| {
        let _ = rayon::ThreadPoolBuilder::new().stack_size(WORKER_STACK_BYTES).build_global();
    });
}

/// Serial/parallel crossover for the small map-reduces in the crypto pile
/// (PCS opens' combined-row + eval, dyadic row/col combines, matmul
/// restrictions). Below this many output elements, run SERIALLY: at M=1
/// decode shapes these are tiny (n_row=0 => length-1 inner loops), so
/// rayon's per-call dispatch and the per-call `eq_evals` allocation dwarf
/// the arithmetic -- the same overhead-bound finding as the sumcheck rounds
/// (see sumcheck::par_min_pairs). Field addition is associative, so the
/// serial and parallel reductions are bit-identical. Env override
/// ZKML_PAR_MIN; default 1<<12 (matches the sumcheck default).
pub fn par_min() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("ZKML_PAR_MIN").ok().and_then(|s| s.parse().ok()).unwrap_or(1 << 12)
    })
}

/// Cache-blocking tile for the witness GEMMs (`matmul::matmul_field` /
/// `matmul_int`), as `(rows_per_task, cols_per_panel)`.
///
/// The unblocked loop keeps `k` in the middle, so `B` is re-streamed once per
/// output ROW: at the unembedding shape (`B` = 2 GiB) that shape ran at 54% of
/// the throughput the same code reaches on a cache-resident one
/// (PARALLEL_EFFICIENCY.md §2.1). Blocking the `j` axis keeps a `n_k × jb` panel
/// of `B` live while `ib` output rows consume it, cutting its re-reads by `ib`.
/// Measured 2.19 → 3.86 Gmul/s at that shape, of which 1.28× is the indexed
/// output (R4) and 1.37× the blocking itself.
///
/// `ib` is capped so there are at least `current_num_threads()` tasks — on this
/// hybrid part fewer tasks than threads costs more than the bandwidth saves.
/// **That cap is a `div_ceil`, so `ib` is usually NOT a divisor of `n_i`** (13
/// threads, `n_i = 32` → 3) and the callers' last `par_chunks_mut` chunk is
/// short. By design: the kernels size themselves from `c_blk.len()`, so it stays
/// byte-identical, gated across pool sizes by `matmul::tests::`
/// `blocked_gemm_at_the_default_spec_is_byte_identical_at_every_thread_count`.
/// Rounding `ib` down to a divisor would cost row reuse and buy nothing.
/// Env override `ZKML_GEMM_BLOCK=<jb>` or `ZKML_GEMM_BLOCK=<ib>,<jb>`
/// (`<ib>,<n_j>` reproduces the unblocked loop; `1,<n_j>` the pre-R3 one).
/// Accumulation order per output element is unchanged (`k` ascending within a
/// panel), so every blocking is bit-identical.
pub fn gemm_blocks(n_i: usize, n_j: usize) -> (usize, usize) {
    static V: OnceLock<(usize, usize)> = OnceLock::new();
    let (ib, jb) = *V.get_or_init(|| {
        // Tuned at the unembedding shape on this 6P+8E+2LP laptop (probe minima
        // over 3 alternating rounds, contended box): jb 1024/2048/4096 =
        // 3.72/3.86/3.73 Gmul/s against 2.19 unblocked. Panels below ~1 k lose
        // more to `B`'s 1 MiB-stride row access than the reuse wins back — this
        // is a CALIBRATION, not a constant; re-tune per machine via the env.
        let (mut ib, mut jb) = (8usize, 2048usize);
        if let Ok(s) = std::env::var("ZKML_GEMM_BLOCK") {
            let mut it = s.split(',').filter_map(|f| f.trim().parse::<usize>().ok());
            match (it.next(), it.next()) {
                (Some(a), Some(b)) => (ib, jb) = (a, b),
                (Some(a), None) => jb = a,
                _ => {}
            }
        }
        (ib.max(1), jb.max(1))
    });
    let threads = rayon::current_num_threads().max(1);
    (ib.min(n_i.div_ceil(threads)).max(1), jb.min(n_j).max(1))
}

/// `src.to_vec()` with the copy — and, far more importantly, its FIRST-TOUCH
/// PAGE FAULTS — spread across the rayon pool.
///
/// Two of the flattest leaves on this box are a lone `to_vec` of a multi-GiB
/// buffer stranded inside otherwise-parallel code: `sub.commit.msgcopy` (the
/// lending [`crate::hash_pcs`] commit's `evals.to_vec()`) and `res.upload` (the
/// host mirror in `gpu_pipeline::back_base`). Each measured ~1.1 s and ~7.8% of
/// `setup.commit` at real Llama-3.2-1B widths, at a parallel factor of 0.8–0.9× —
/// i.e. slightly SLOWER with 22 threads than with one, which is the signature of
/// a serial body inside a program whose other threads are competing for memory
/// bandwidth.
///
/// The cost is not the `memcpy`. At ~2.6 GB in ~1.1 s the observed rate is
/// ~2.4 GB/s, well under this machine's stream bandwidth: what dominates is the
/// kernel zeroing and mapping ~640 k fresh pages one fault at a time on one
/// thread. Chunking the write across workers parallelises the FAULTS, which is
/// why this is not judged against the pure-stream ceiling a warm-buffer memcpy
/// would be.
///
/// **Bit-identity is not an argument here, it is the type.** This is a copy:
/// every output index is written exactly once with the corresponding input
/// element, so there is no reduction, no reassociation and no ordering question.
/// Gated by `par_to_vec_is_to_vec`.
pub fn par_to_vec<T: Copy + Send + Sync>(src: &[T]) -> Vec<T> {
    use rayon::prelude::*;
    let n = src.len();
    if n < par_min() {
        return src.to_vec();
    }
    // One chunk per `par_min()` elements: big enough that rayon's per-task
    // dispatch is noise next to a 32 KiB copy, small enough that 22 workers stay
    // fed on the smallest buffer that reaches here.
    let chunk = par_min();
    let mut out: Vec<T> = Vec::with_capacity(n);
    out.spare_capacity_mut()[..n]
        .par_chunks_mut(chunk)
        .zip(src.par_chunks(chunk))
        .for_each(|(dst, s)| {
            for (d, x) in dst.iter_mut().zip(s) {
                d.write(*x);
            }
        });
    // SAFETY: `par_chunks_mut` and `par_chunks` split the same length `n` at the
    // same stride, so the zip covers `[0, n)` exactly and the inner loop writes
    // every slot of every chunk before `set_len` makes them readable.
    unsafe { out.set_len(n) };
    out
}

/// Interleaved canonical `c0, c1` of GF(p^2) elements, built on the workers.
pub fn flat_ext_par(src: &[Ext]) -> Vec<u64> {
    if src.len() < par_min() {
        return src.iter().flat_map(|e| crate::goldilocks::ext_coords(e).map(to_u64)).collect();
    }
    flat_ext_par_at(src, par_min())
}

fn flat_ext_par_at(src: &[Ext], stride: usize) -> Vec<u64> {
    use crate::goldilocks::{ext_coords, EXT_DEGREE};
    use rayon::prelude::*;
    let n = EXT_DEGREE * src.len();
    let mut out: Vec<u64> = Vec::with_capacity(n);
    out.spare_capacity_mut()[..n]
        .par_chunks_mut(EXT_DEGREE * stride)
        .zip(src.par_chunks(stride))
        .for_each(|(dst, s)| {
            for (d, e) in dst.chunks_exact_mut(EXT_DEGREE).zip(s) {
                for (di, c) in d.iter_mut().zip(ext_coords(e)) {
                    di.write(to_u64(c));
                }
            }
        });
    // SAFETY: both sides split at one stride, so the zip writes all of [0, n).
    unsafe { out.set_len(n) };
    out
}

/// Below this many elements a conversion stays serial: dispatch costs more.
const CONV_PAR_MIN: usize = 1 << 16;
/// Smallest destination [`d2h_dest`] touches, in bytes.
const TOUCH_MIN_BYTES: usize = 1 << 21;
/// One write per this many bytes reaches every 4 KiB page of a destination.
const TOUCH_STRIDE_BYTES: usize = 4096;

/// `ZKML_HOST_PAR_CONV`: bus conversions and D2H faults use the workers.
pub fn host_par_conv() -> bool {
    crate::runtime::flag("ZKML_HOST_PAR_CONV")
}

pub(crate) fn conv_par_from() -> usize {
    if host_par_conv() { CONV_PAR_MIN } else { usize::MAX }
}

/// Order-preserving map, parallel from `par_from` elements up.
fn conv_map_at<S: Sync, T: Send>(src: &[S], par_from: usize, f: impl Fn(&S) -> T + Sync + Send) -> Vec<T> {
    use rayon::prelude::*;
    if src.len() < par_from {
        return src.iter().map(f).collect();
    }
    src.par_iter().map(f).collect()
}

/// The serial `iter().map(f).collect()`, on the workers under the flag at size.
pub fn conv_map<S: Sync, T: Send>(src: &[S], f: impl Fn(&S) -> T + Sync + Send) -> Vec<T> {
    conv_map_at(src, conv_par_from(), f)
}

/// Canonical u64 of each element.
pub fn conv_to_u64(src: &[Goldilocks]) -> Vec<u64> {
    conv_map(src, |&e| to_u64(e))
}

pub(crate) fn conv_from_u64_at(u: Vec<u64>, par_from: usize) -> Vec<Goldilocks> {
    use rayon::prelude::*;
    if u.len() < par_from {
        return u.into_iter().map(Goldilocks::from).collect();
    }
    u.par_iter().map(|&x| Goldilocks::from(x)).collect()
}

fn same_layout_as_u64() -> bool {
    std::mem::size_of::<Goldilocks>() == std::mem::size_of::<u64>()
        && std::mem::align_of::<Goldilocks>() == std::mem::align_of::<u64>()
}

/// The allocation of `u` converted in place; the caller checked the layout.
fn conv_in_place(u: Vec<u64>, par: bool) -> Vec<Goldilocks> {
    use rayon::prelude::*;
    debug_assert!(same_layout_as_u64());
    let mut u = std::mem::ManuallyDrop::new(u);
    let (ptr, len, cap) = (u.as_mut_ptr(), u.len(), u.capacity());
    let f = |x: &mut u64| {
        let v = Goldilocks::from(*x);
        // SAFETY: the slot is read once, then overwritten by a value of the
        // same size and alignment (the caller checked the layout).
        unsafe { (x as *mut u64 as *mut Goldilocks).write(v) };
    };
    // SAFETY: `ptr` owns `len` initialised u64 slots and no slot is shared
    // between workers; the allocation is handed back with its own capacity.
    unsafe {
        let s = std::slice::from_raw_parts_mut(ptr, len);
        if par {
            s.par_iter_mut().for_each(f);
        } else {
            s.iter_mut().for_each(f);
        }
        Vec::from_raw_parts(ptr as *mut Goldilocks, len, cap)
    }
}

/// As [`conv_from_u64`], but reuses the allocation (no second buffer).
pub fn conv_from_u64_inplace(u: Vec<u64>) -> Vec<Goldilocks> {
    if u.len() < conv_par_from() || !same_layout_as_u64() {
        return conv_from_u64(u);
    }
    conv_in_place(u, true)
}

/// [`conv_from_u64`] that leaves no plain u64 copy in freed memory, at every
/// size: in place, else the download is zeroed before its free.
pub fn conv_from_u64_no_copy(u: Vec<u64>) -> Vec<Goldilocks> {
    if !same_layout_as_u64() {
        let mut u = u;
        let v = conv_map(&u, |&x| Goldilocks::from(x));
        zkml_reduction::wipe::scrub_vec(&mut u);
        return v;
    }
    let par = u.len() >= CONV_PAR_MIN;
    conv_in_place(u, par)
}

/// Field elements of a canonical u64 download.
pub fn conv_from_u64(u: Vec<u64>) -> Vec<Goldilocks> {
    conv_from_u64_at(u, conv_par_from())
}

fn conv_ext_from_u64_at(u: &[u64], par_from: usize) -> Vec<Ext> {
    use rayon::prelude::*;
    use crate::goldilocks::{ext_from_coords, EXT_DEGREE};
    let mk = |c: &[u64]| ext_from_coords(core::array::from_fn(|i| Goldilocks::from(c[i])));
    if u.len() / EXT_DEGREE < par_from {
        return u.chunks_exact(EXT_DEGREE).map(mk).collect();
    }
    u.par_chunks_exact(EXT_DEGREE).map(mk).collect()
}

/// GF(p^2) elements of an interleaved `c0, c1` download.
pub fn conv_ext_from_u64(u: &[u64]) -> Vec<Ext> {
    conv_ext_from_u64_at(u, conv_par_from())
}

/// `src.to_vec()`, or [`par_to_vec`] under the flag at size.
pub fn conv_to_vec<T: Copy + Send + Sync>(src: &[T]) -> Vec<T> {
    if src.len() >= conv_par_from() { par_to_vec(src) } else { src.to_vec() }
}

fn touch_pages<T: Copy + Default + Send>(v: &mut [T]) {
    use rayon::prelude::*;
    let stride = TOUCH_STRIDE_BYTES.div_ceil(std::mem::size_of::<T>());
    v.par_chunks_mut(stride).for_each(|c| {
        // SAFETY: `c` is non-empty and exclusive; volatile keeps the fault.
        unsafe { std::ptr::write_volatile(c.as_mut_ptr(), T::default()) };
    });
}

/// Zeroed D2H destination. Under the flag the workers fault its pages first.
pub fn d2h_dest<T: Copy + Default + Send>(n: usize) -> Vec<T> {
    let mut v = vec![T::default(); n];
    if n * std::mem::size_of::<T>() >= TOUCH_MIN_BYTES && host_par_conv() {
        touch_pages(&mut v);
    }
    v
}

/// Single-MSM entry point (one commitment). Deliberately CPU-only even
/// under `--features cuda`: a lone small MSM (verify's per-opening
/// `commit_row`, size <= 2^n_col ~ a few thousand points) is faster on
/// rayon than a batch-of-1 GPU launch, and the first VM run confirmed
/// the launch overhead makes single GPU dispatch a net loss. The GPU
/// win lives entirely in `msm_batch` (whole-matrix commits). Kept as a
/// named entry point so callers document "single, small" intent.
pub fn msm<G: CurveGroup>(bases: &[G::MulBase], scalars: &[G::ScalarField]) -> G {
    assert_eq!(bases.len(), scalars.len(), "MSM length mismatch");
    ensure_parallel_pool();
    G::msm(bases, scalars).expect("equal-length MSM cannot fail")
}

/// Batched MSM with SHARED bases: one result per row of `scalars`
/// (row-major, `rows * bases.len()` scalars). This is the whole-matrix
/// commitment shape, and the form GPUs want: on the first VM run, the
/// naive one-small-MSM-per-row dispatch made the GPU 5x SLOWER than the
/// CPU (kernel-launch + base-conversion overhead per 2^10-point call,
/// re-converting the same generators every row); a single batched
/// launch with bases converted once is the fix.
pub fn msm_batch<G: CurveGroup>(bases: &[G::MulBase], scalars: &[G::ScalarField], rows: usize) -> Vec<G> {
    assert_eq!(scalars.len(), rows * bases.len(), "batched MSM shape mismatch");
    ensure_parallel_pool();

    #[cfg(feature = "cuda")]
    if scalars.len() >= gpu_min_scalars() {
        if let Some(results) = cuda::try_msm_batch::<G>(bases, scalars, rows) {
            return results;
        }
    }

    use rayon::prelude::*;
    // Size-split profile scopes: run-7 sub-profiling showed the CPU
    // small-commit floor (thousands of sub-threshold commits) dwarfing
    // the GPU share of pcs.commit; this attributes it precisely.
    let scope = if scalars.len() >= (1 << 12) {
        "cpu.msm_large"
    } else if bases.len() <= FB_MAX_BASES {
        "cpu.msm_fb" // tiny fixed-base widths (32/64)
    } else {
        "cpu.msm_wide" // wide single-row commits (e.g. d_model=2048)
    };
    crate::profile::timed(scope, || {
        // Small-commit fast path: sub-threshold witness commits are (in
        // this codebase) exact dyadics on a common pow2 grid -- FP8/BF16
        // embeddings, digit values, wide accumulators with bounded frac.
        // A signed windowed-bucket MSM over their <=62-bit integer forms
        // replaces arkworks' 254-bit-window Pippenger (run 9: 13.3ms per
        // 2^10-2^11 commit, 66.6s/token). Random/full-width scalars
        // decline the grid and fall through.
        if scalars.len() < (1 << 12) {
            if let Some(results) = msm_batch_small_grid::<G>(bases, scalars, rows) {
                return results;
            }
        }
        // Nesting hazard: for LARGE per-row MSMs, arkworks parallelizes each MSM
        // internally (and may build its own thread pool); doing that under an
        // outer `par_chunks` nests pools and blows up at scale -- thread
        // exhaustion (EAGAIN) or a small-stack overflow (observed committing a
        // 1024x65536 unembedding on CPU). So parallelize the OUTER loop only when
        // each row's MSM is small; otherwise go sequential-outer and let each big
        // MSM use the (32MB-stack) global pool internally.
        const BIG_ROW: usize = 1 << 13; // 8192 points/row
        if bases.len() >= BIG_ROW {
            scalars
                .chunks(bases.len())
                .map(|row| G::msm(bases, row).expect("equal-length MSM cannot fail"))
                .collect()
        } else {
            scalars
                .par_chunks(bases.len())
                .map(|row| G::msm(bases, row).expect("equal-length MSM cannot fail"))
                .collect()
        }
    })
}

/// The small-commit fast path: view every scalar as a small signed
/// integer times a COMMON power of two (matmul::to_small_ints -- exact
/// dyadics all live on such a grid), run a signed windowed-bucket MSM
/// over the integers, and unscale each row result by 2^-s once. Exact:
/// sum_j (m_j 2^-s) G_j = 2^-s * sum_j m_j G_j, all in exact group
/// arithmetic, so commitments are bit-identical to the generic path.
fn msm_batch_small_grid<G: CurveGroup>(
    bases: &[G::MulBase],
    scalars: &[G::ScalarField],
    rows: usize,
) -> Option<Vec<G>> {
    use rayon::prelude::*;
    let (ints, _max_abs, s) = crate::matmul::to_small_ints(scalars)?;
    let unscale: G::ScalarField = crate::wide::pow2(-(s as i32));
    // Tiny widths run thousands of row-MSMs per token over the SAME
    // fixed generators: serve them from the precomputed window table
    // (mixed adds only). Wider rows keep the bucket path.
    let table = (bases.len() <= FB_MAX_BASES).then(|| fixed_base_table::<G>(bases));
    let results: Vec<G> = ints
        .par_chunks(bases.len())
        .map(|row| {
            let p = match table {
                Some(t) => msm_small_int_fixed_base::<G>(t, row),
                None => msm_small_int::<G>(bases, row),
            };
            if s != 0 { p * unscale } else { p }
        })
        .collect();
    Some(results)
}

/// Precomputed fixed-base window multiples for one TINY generator set:
/// `table[j][w][d-1] = d * 2^(8w) * G_j` for d in 1..256, w in 0..8
/// (covering the small-grid path's 62-bit integer range). Generators
/// are process-lifetime constants, so each width's table is built once
/// and leaked; a row-MSM then costs at most `windows_used * n` MIXED
/// ADDS -- no doublings, no bucket reduction (~2-3x over the bucket
/// path at the 32/64-point row shapes that dominate cpu.msm_small).
/// Memory: width 64 -> 64 * 8 * 255 affine points ~ 8MB; capped to
/// width <= 128 so only the hot tiny widths pay.
struct FixedBaseTable<G: CurveGroup> {
    /// [base j][window w][digit-1], flattened.
    entries: Vec<G::MulBase>,
    /// The generators this table was built from, for cache validation:
    /// a (ptr, len) key alone can collide when a short-lived generator
    /// Vec is freed and a different same-width set lands at the same
    /// address (bit us twice before; see pcs::OpeningBatch). At <= 128
    /// points the content check is an 8KB compare per commit call.
    bases: Vec<G::MulBase>,
}

const FB_WINDOW_BITS: u32 = 8;
const FB_WINDOWS: u32 = 8; // 8 x 8 = 64 bits, >= the 62-bit grid cap
const FB_MAX_BASES: usize = 128;

impl<G: CurveGroup> FixedBaseTable<G> {
    #[inline]
    fn entry(&self, j: usize, w: u32, digit: u64) -> &G::MulBase {
        &self.entries[(j * FB_WINDOWS as usize + w as usize) * 255 + (digit as usize - 1)]
    }

    fn build(bases: &[G::MulBase]) -> Self {
        use rayon::prelude::*;
        let per_base: Vec<Vec<G>> = bases
            .par_iter()
            .map(|b| {
                let mut out = Vec::with_capacity((FB_WINDOWS as usize) * 255);
                let mut window_base: G = (*b).into();
                for _ in 0..FB_WINDOWS {
                    let mut acc = G::zero();
                    for _ in 1..=255u32 {
                        acc += &window_base;
                        out.push(acc);
                    }
                    // window_base *= 2^8 for the next window.
                    for _ in 0..FB_WINDOW_BITS {
                        window_base.double_in_place();
                    }
                }
                out
            })
            .collect();
        let flat: Vec<G> = per_base.into_iter().flatten().collect();
        FixedBaseTable { entries: G::normalize_batch(&flat), bases: bases.to_vec() }
    }
}

/// Per-generator-set table cache. Keyed by (curve, slice identity) like
/// the GPU base cache -- PcsParams generator slices are process-lifetime
/// -- and leaked (bounded: one per tiny width). Racing builders both
/// build identical tables; the second insert wins the slot.
fn fixed_base_table<G: CurveGroup>(bases: &[G::MulBase]) -> &'static FixedBaseTable<G> {
    use std::any::{Any, TypeId};
    use std::collections::HashMap;
    use std::sync::Mutex;
    type Key = (TypeId, usize, usize);
    type Slot = &'static (dyn Any + Send + Sync);
    static CACHE: OnceLock<Mutex<HashMap<Key, Slot>>> = OnceLock::new();

    let key = (TypeId::of::<G>(), bases.as_ptr() as usize, bases.len());
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some(hit) = cache.lock().unwrap().get(&key) {
        let table = hit.downcast_ref::<FixedBaseTable<G>>().expect("cache keyed by curve TypeId");
        if table.bases == bases {
            return table;
        }
        // Stale entry: the keyed address was recycled by a different
        // generator set. Fall through and rebuild (replacing the slot).
    }
    let built: &'static FixedBaseTable<G> = Box::leak(Box::new(FixedBaseTable::<G>::build(bases)));
    cache.lock().unwrap().insert(key, built);
    built
}

/// Fixed-base row MSM over small signed integers using the window table:
/// `sum_j ints[j] * G_j` as pure mixed adds/subs on precomputed multiples.
fn msm_small_int_fixed_base<G: CurveGroup>(table: &FixedBaseTable<G>, ints: &[i64]) -> G {
    let mut acc = G::zero();
    for (j, &x) in ints.iter().enumerate() {
        if x == 0 {
            continue;
        }
        let mag = x.unsigned_abs();
        let mut w = 0u32;
        let mut rest = mag;
        while rest != 0 {
            let digit = rest & 0xff;
            if digit != 0 {
                if x >= 0 {
                    acc += *table.entry(j, w, digit);
                } else {
                    acc -= *table.entry(j, w, digit);
                }
            }
            rest >>= FB_WINDOW_BITS;
            w += 1;
        }
    }
    acc
}

/// Signed windowed-bucket MSM over small-integer scalars:
/// `sum_j ints[j] * bases[j]`. Window width stays small because these
/// rows are short (32-2048 points): with c=4 a 33-bit row costs ~9
/// windows x (n bucket-adds + 30 reduce-adds), a fraction of a 254-bit
/// Pippenger pass. Negative scalars subtract into the bucket (mixed
/// affine subtraction is a CurveGroup bound).
fn msm_small_int<G: CurveGroup>(bases: &[G::MulBase], ints: &[i64]) -> G {
    let max_abs = ints.iter().map(|v| v.unsigned_abs()).max().unwrap_or(0);
    if max_abs == 0 {
        return G::zero();
    }
    let max_bits = 64 - max_abs.leading_zeros();
    let c: u32 = if bases.len() >= 512 { 8 } else { 4 };
    let windows = max_bits.div_ceil(c);
    let mut total = G::zero();
    let mut buckets = vec![G::zero(); 1 << c];
    for w in (0..windows).rev() {
        for _ in 0..(c * (w != windows - 1) as u32) {
            total.double_in_place();
        }
        for b in buckets.iter_mut() {
            *b = G::zero();
        }
        for (j, &x) in ints.iter().enumerate() {
            let digit = ((x.unsigned_abs() >> (w * c)) & ((1u64 << c) - 1)) as usize;
            if digit != 0 {
                if x >= 0 {
                    buckets[digit] += bases[j];
                } else {
                    buckets[digit] -= bases[j];
                }
            }
        }
        // Running-sum reduction: sum_b b * buckets[b].
        let mut acc = G::zero();
        let mut sum = G::zero();
        for b in (1..(1usize << c)).rev() {
            acc += buckets[b];
            sum += acc;
        }
        total += sum;
    }
    total
}

/// GPU routing threshold on total scalar count. Small batches lose on
/// GPU: per-call launch + conversion overhead dwarfs the compute
/// (measured on an RTX 4090: KV-cached decode — all 1-row/tiny-matrix
/// commits — ran 5x slower than CPU when every batched commit was
/// dispatched to the GPU, while >=2^17-entry commits were 24-52x FASTER).
/// Tunable without rebuilds via ZKML_GPU_MIN_SCALARS. Default from an
/// RTX 4090 sweep WITH device-cached bases (medium preset): 2^12 was
/// the knee — prove 34.7s -> 12.1s vs the old 2^16 default, flat at
/// 2^10 (decode-path 1-row commits stay CPU).
#[cfg(feature = "cuda")]
fn gpu_min_scalars() -> usize {
    static MIN: OnceLock<usize> = OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("ZKML_GPU_MIN_SCALARS").ok().and_then(|v| v.parse().ok()).unwrap_or(1 << 12)
    })
}

/// Batched MSM with shared bases over SMALL-ALPHABET dyadic values
/// (FP8/BF16 weights and embeddings), committing straight from the packed
/// bits. On the GPU path this uploads 1-2 bytes per element instead of 32
/// and expands to field elements ON DEVICE from a cached per-format
/// embedding table, so the host-side per-element Montgomery conversion
/// pass and the 16-32x fatter PCIe transfer both disappear. The CPU path
/// expands through the same table host-side (dyadic.rs) -- both routes
/// produce bit-identical commitments.
pub fn msm_batch_dyadic<T, G>(bases: &[G::MulBase], values: &[T], rows: usize) -> Vec<G>
where
    T: crate::dyadic::Dyadic + Send + Sync,
    G: CurveGroup,
{
    assert_eq!(values.len(), rows * bases.len(), "batched MSM shape mismatch");
    ensure_parallel_pool();

    #[cfg(feature = "cuda")]
    if values.len() >= gpu_min_scalars() {
        if let Some(results) = cuda::try_msm_batch_dyadic::<T, G>(bases, values, rows) {
            return results;
        }
    }

    use rayon::prelude::*;
    let evals: Vec<G::ScalarField> = values.par_iter().map(|v| v.to_field()).collect();
    msm_batch::<G>(bases, &evals, rows)
}

/// Weighted row-combination of a packed small-alphabet dyadic matrix:
/// `out[j] = sum_k weights[k] * M[k,j]` (length `n_cols`) -- the shape of
/// a PCS opening's combined row. On the GPU path the matrix travels as
/// 1-2 bytes/element, expands on device via the cached embedding table,
/// and folds with ICICLE vec-ops; the CPU path is the same rayon loop
/// pcs::open runs, reading elements through the host table.
pub fn row_combine_dyadic<T, F>(values: &[T], n_rows: usize, n_cols: usize, weights: &[F]) -> Vec<F>
where
    T: crate::dyadic::Dyadic + Send + Sync,
    F: ark_ff::PrimeField,
{
    assert_eq!(values.len(), n_rows * n_cols, "matrix shape mismatch");
    assert_eq!(weights.len(), n_rows, "one weight per row");
    ensure_parallel_pool();

    #[cfg(feature = "cuda")]
    if values.len() >= gpu_min_scalars() {
        if let Some(out) = cuda::try_combine_dyadic::<T, F>(values, n_rows, n_cols, weights, true) {
            return out;
        }
    }

    use rayon::prelude::*;
    let combine = |j: usize| {
        let mut acc = F::zero();
        for (k, w) in weights.iter().enumerate() {
            acc += *w * values[k * n_cols + j].to_field::<F>();
        }
        acc
    };
    if n_cols >= par_min() {
        (0..n_cols).into_par_iter().map(combine).collect()
    } else {
        (0..n_cols).map(combine).collect()
    }
}

/// Weighted column-combination: `out[k] = sum_j weights[j] * M[k,j]`
/// (length `n_rows`) -- the shape of the matmul sumcheck's weight-side
/// restriction (fix the output-dimension variables to a random point).
pub fn col_combine_dyadic<T, F>(values: &[T], n_rows: usize, n_cols: usize, weights: &[F]) -> Vec<F>
where
    T: crate::dyadic::Dyadic + Send + Sync,
    F: ark_ff::PrimeField,
{
    assert_eq!(values.len(), n_rows * n_cols, "matrix shape mismatch");
    assert_eq!(weights.len(), n_cols, "one weight per column");
    ensure_parallel_pool();

    #[cfg(feature = "cuda")]
    if values.len() >= gpu_min_scalars() {
        if let Some(out) = cuda::try_combine_dyadic::<T, F>(values, n_rows, n_cols, weights, false) {
            return out;
        }
    }

    use rayon::prelude::*;
    let combine = |k: usize| {
        let row = &values[k * n_cols..(k + 1) * n_cols];
        let mut acc = F::zero();
        for (v, w) in row.iter().zip(weights.iter()) {
            acc += *w * v.to_field::<F>();
        }
        acc
    };
    if n_rows >= par_min() {
        (0..n_rows).into_par_iter().map(combine).collect()
    } else {
        (0..n_rows).map(combine).collect()
    }
}

/// Registers a STATIC packed-dyadic buffer (model weights) for
/// device-resident serving: folds and openings over registered buffers
/// read the bytes already on the GPU instead of re-packing and
/// re-uploading per call. Explicit OPT-IN by the loader only -- a
/// transparent by-pointer cache would be the fourth instance of the
/// recycled-(ptr,len) hazard; registered buffers must stay alive and
/// unmodified for the process lifetime (true for loader-owned weights).
/// No-op on CPU-only builds or when no device is available.
pub fn register_resident_bytes<T: crate::dyadic::Dyadic + Send + Sync>(values: &[T]) {
    #[cfg(feature = "cuda")]
    cuda::register_resident_bytes(values);
    #[cfg(not(feature = "cuda"))]
    let _ = values;
}

/// Exact int64 GEMV for the M=1 (decode) witness matmul:
/// `out[j] = sum_k a_int[k] * itable[W[k*out_dim + j]]`, returned as raw
/// i64 accumulators for the caller to unscale into the field. Runs on the
/// GPU's integer units over the device-resident weight bytes -- reading
/// each weight once as a byte instead of expanding it to a 254-bit field
/// element -- so it is the fast inference-front path the field fold could
/// not be. Returns None (caller falls back) unless the weights are
/// registered-resident and 1-byte-indexed and a device is available; the
/// caller owns the i64 range guard (a_max * w_max * k_dim < 2^63).
pub fn try_matmul_gemv_i64<T: crate::dyadic::Dyadic + Send + Sync>(
    w: &[T],
    k_dim: usize,
    out_dim: usize,
    a_int: &[i64],
    itable: &[i64],
) -> Option<Vec<i64>> {
    #[cfg(feature = "cuda")]
    {
        cuda::try_matmul_gemv_i64(w, k_dim, out_dim, a_int, itable)
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (w, k_dim, out_dim, a_int, itable);
        None
    }
}

/// Reports which backend `msm` will actually use for BN254 at runtime,
/// for benchmark logs.
pub fn active_backend_name() -> &'static str {
    #[cfg(feature = "cuda")]
    {
        if cuda::device_available() {
            return "icicle-cuda";
        }
        return "cpu-arkworks (cuda feature on, no device)";
    }
    #[allow(unreachable_code)]
    "cpu-arkworks"
}

/// ICICLE-backed CUDA MSM for BN254 G1.
///
/// STATUS: written against the ICICLE v3 Rust API but NOT compiled or
/// run on this repo's dev machine (no NVIDIA GPU / CUDA toolkit / cmake
/// locally) -- first build happens on the cloud GPU VM via
/// scripts/setup_gpu_vm.sh, and minor API drift fixes there are
/// expected. Keep all CUDA-specific code inside this module.
#[cfg(feature = "cuda")]
mod cuda {
    use ark_ec::CurveGroup;
    use ark_ff::{BigInteger, PrimeField};
    use core::any::TypeId;
    use std::sync::OnceLock;

    use icicle_bn254::curve::{CurveCfg as IcicleBn254, G1Affine as IcicleAffine, ScalarField as IcicleScalar};
    use icicle_core::curve::{Affine, Curve};
    use icicle_core::msm::{msm, MSMConfig};
    use icicle_core::traits::FieldImpl;
    use icicle_runtime::memory::{DeviceVec, HostOrDeviceSlice, HostSlice};
    use std::os::raw::c_void;

    unsafe extern "C" {
        /// cuda/expand.cu: `out[i] = table[indices[i]]` over 32-byte
        /// records; all pointers are device pointers. Launch-only: work
        /// enqueued later on the default stream is ordered after it, but
        /// consumers that may use their own streams (ICICLE MSM) need
        /// `zkml_device_sync` first. Returns a cudaError_t (0 = success).
        fn zkml_expand_table32(
            d_indices: *const c_void,
            index_bytes: i32,
            d_table: *const c_void,
            d_out: *mut c_void,
            n: usize,
        ) -> i32;

        /// Strided gather from a DEVICE-RESIDENT packed matrix
        /// (optionally transposed), for fold/open passes over registered
        /// weights: no host pack, no per-call index upload. Launch-only,
        /// same ordering contract as `zkml_expand_table32`.
        fn zkml_expand_gather32(
            d_src: *const c_void,
            index_bytes: i32,
            d_table: *const c_void,
            d_out: *mut c_void,
            n_rows: usize,
            n_cols: usize,
            src_stride: usize,
            row_offset: usize,
            transposed: i32,
        ) -> i32;

        /// cudaDeviceSynchronize, for the boundaries where launch-only
        /// kernels or async vec-ops meet a stream-agnostic consumer.
        fn zkml_device_sync() -> i32;

        /// Exact int64 GEMV over a device-resident row-major byte matrix
        /// W (k_dim x out_dim) against int64 activations `d_a` (len k_dim)
        /// through a 256-entry int64 table: out[j] = sum_k a[k] *
        /// itable[W[k*out_dim+j]]. Launch-only; caller syncs before
        /// copy-back. Returns a cudaError_t (0 = success).
        fn zkml_gemv_i64(
            d_w: *const c_void,
            d_itable: *const c_void,
            d_a: *const c_void,
            d_out: *mut c_void,
            k_dim: i32,
            out_dim: i32,
        ) -> i32;
    }

    /// Device-resident packed bytes of one REGISTERED static buffer.
    struct ResidentBytes {
        dev: DeviceVec<u8>,
        index_bytes: i32,
    }
    unsafe impl Send for ResidentBytes {}
    unsafe impl Sync for ResidentBytes {}

    fn resident_registry() -> &'static std::sync::Mutex<std::collections::HashMap<(TypeId, usize, usize), &'static ResidentBytes>> {
        static REG: OnceLock<std::sync::Mutex<std::collections::HashMap<(TypeId, usize, usize), &'static ResidentBytes>>> =
            OnceLock::new();
        REG.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
    }

    /// Opt-in registration (see backend::register_resident_bytes): packs
    /// to 1-2 bytes/element and uploads ONCE. Keyed by (type, ptr, len);
    /// the caller guarantees process lifetime + immutability.
    pub(super) fn register_resident_bytes<T: crate::dyadic::Dyadic + Send + Sync>(values: &[T]) {
        use rayon::prelude::*;
        let Some(bits) = T::table_bits() else { return };
        let index_bytes: i32 = if bits <= 8 { 1 } else if bits <= 16 { 2 } else { return };
        if !device_available() || values.is_empty() {
            return;
        }
        let key = (TypeId::of::<T>(), values.as_ptr() as usize, values.len());
        if resident_registry().lock().unwrap().contains_key(&key) {
            return;
        }
        let packed: Vec<u8> = if index_bytes == 1 {
            values.par_iter().map(|v| v.to_bits() as u8).collect()
        } else {
            values.par_iter().flat_map_iter(|v| (v.to_bits() as u16).to_le_bytes()).collect()
        };
        let Ok(mut dev) = DeviceVec::<u8>::device_malloc(packed.len()) else { return };
        if dev.copy_from_host(HostSlice::from_slice(&packed)).is_err() {
            return;
        }
        let leaked: &'static ResidentBytes = Box::leak(Box::new(ResidentBytes { dev, index_bytes }));
        resident_registry().lock().unwrap().insert(key, leaked);
    }

    fn resident_lookup<T: crate::dyadic::Dyadic>(values: &[T]) -> Option<&'static ResidentBytes> {
        let key = (TypeId::of::<T>(), values.as_ptr() as usize, values.len());
        resident_registry().lock().unwrap().get(&key).copied()
    }

    /// One-time runtime + device initialization, PLUS per-thread device
    /// activation. ICICLE loads its backend libraries from the
    /// environment (ICICLE_BACKEND_INSTALL_DIR or the default install
    /// path); if no CUDA device is available we remember that and never
    /// retry. The active device however is THREAD-LOCAL icicle state:
    /// every thread that allocates/frees/launches must set it once.
    /// Missing that only bites multi-threaded callers -- observed as two
    /// tests in one harness, where the second thread's DeviceVec::drop
    /// aborted with "releasing memory failed due to invalid active
    /// device".
    pub(super) fn device_available() -> bool {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        let global_ok = *AVAILABLE.get_or_init(|| {
            if icicle_runtime::load_backend_from_env_or_default().is_err() {
                return false;
            }
            icicle_runtime::is_device_available(&icicle_runtime::Device::new("CUDA", 0))
        });
        if !global_ok {
            return false;
        }
        thread_local! {
            static THREAD_SET: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
        }
        THREAD_SET.with(|s| {
            if s.get() {
                return true;
            }
            let ok = icicle_runtime::set_device(&icicle_runtime::Device::new("CUDA", 0)).is_ok();
            s.set(ok);
            ok
        })
    }

    fn convert_scalars(ark_scalars: &[ark_bn254::Fr]) -> Vec<IcicleScalar> {
        use rayon::prelude::*;
        // Stack byte buffer, not `into_bigint().to_bytes_le()`: that form
        // heap-allocates a Vec PER SCALAR, and this runs once per element
        // of every GPU-routed commit (1.2B+ scalars in a Llama weight
        // load). The Montgomery reduction (into_bigint) stays; only the
        // allocator round-trip goes.
        crate::profile::timed("gpu.convert", || {
            ark_scalars
                .par_iter()
                .map(|s| {
                    let limbs = s.into_bigint().0;
                    let mut bytes = [0u8; 32];
                    for (i, l) in limbs.iter().enumerate() {
                        bytes[i * 8..(i + 1) * 8].copy_from_slice(&l.to_le_bytes());
                    }
                    IcicleScalar::from_bytes_le(&bytes)
                })
                .collect()
        })
    }

    /// Device-resident copy of a generator set. Wrapped so it can live in
    /// a global cache: device memory is usable from any host thread on
    /// the (single) selected CUDA device.
    struct DeviceBases(icicle_runtime::memory::DeviceVec<IcicleAffine>);
    unsafe impl Send for DeviceBases {}
    unsafe impl Sync for DeviceBases {}

    /// PCS generator sets are few (one per row width) and live for the
    /// whole process, so cache their converted+uploaded form keyed by
    /// slice identity. Entries are leaked (bounded: ~one per width).
    /// CAVEAT: keying by (ptr, len) assumes generator slices are never
    /// freed and reallocated at the same address with different contents
    /// -- true for this prototype's long-lived PcsParams.
    fn cached_device_bases(ark_bases: &[ark_bn254::G1Affine]) -> Option<&'static DeviceBases> {
        use std::collections::HashMap;
        use std::sync::Mutex;
        static CACHE: OnceLock<Mutex<HashMap<(usize, usize), &'static DeviceBases>>> = OnceLock::new();

        let key = (ark_bases.as_ptr() as usize, ark_bases.len());
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        if let Some(hit) = cache.lock().unwrap().get(&key) {
            return Some(*hit);
        }
        // Convert + upload OUTSIDE the lock (a racing thread at worst
        // uploads the same bases twice; the second insert wins the slot).
        let host = convert_bases(ark_bases);
        let mut dev = icicle_runtime::memory::DeviceVec::<IcicleAffine>::device_malloc(host.len()).ok()?;
        dev.copy_from_host(HostSlice::from_slice(&host)).ok()?;
        let leaked: &'static DeviceBases = Box::leak(Box::new(DeviceBases(dev)));
        cache.lock().unwrap().insert(key, leaked);
        Some(leaked)
    }

    fn convert_bases(ark_bases: &[ark_bn254::G1Affine]) -> Vec<IcicleAffine> {
        use rayon::prelude::*;
        ark_bases
            .par_iter()
            .map(|p| {
                // xy() is None at infinity (ark 0.6 keeps the flag private).
                match ark_ec::AffineRepr::xy(p) {
                    None => Affine::<IcicleBn254>::zero(),
                    Some((x, y)) => Affine::<IcicleBn254> {
                        x: <IcicleBn254 as Curve>::BaseField::from_bytes_le(&x.into_bigint().to_bytes_le()),
                        y: <IcicleBn254 as Curve>::BaseField::from_bytes_le(&y.into_bigint().to_bytes_le()),
                    },
                }
            })
            .collect()
    }

    fn convert_result(p: icicle_core::curve::Projective<IcicleBn254>) -> ark_bn254::G1Projective {
        // Back to ark: ICICLE returns projective; go through affine bytes.
        let affine: IcicleAffine = p.into();
        let x_bytes = affine.x.to_bytes_le();
        let y_bytes = affine.y.to_bytes_le();
        let is_zero = x_bytes.iter().all(|b| *b == 0) && y_bytes.iter().all(|b| *b == 0);
        if is_zero {
            ark_bn254::G1Projective::default() // identity
        } else {
            ark_bn254::G1Affine::new_unchecked(
                ark_bn254::Fq::from_le_bytes_mod_order(&x_bytes),
                ark_bn254::Fq::from_le_bytes_mod_order(&y_bytes),
            )
            .into()
        }
    }

    /// Device-resident embedding table for one small-alphabet format:
    /// entry b = `T::from_bits(b).to_field()` in ICICLE's canonical byte
    /// layout -- built from the SAME host table dyadic.rs serves, so the
    /// device gather is bit-identical to the CPU conversion. Wrapped for
    /// the registry (device memory is usable from any host thread on the
    /// single selected device).
    struct DeviceTable(DeviceVec<IcicleScalar>);
    unsafe impl Send for DeviceTable {}
    unsafe impl Sync for DeviceTable {}

    /// Built once per format and leaked (FP8: 8KB, BF16/FP16: 2MB on
    /// device). A failed upload caches `None`, permanently degrading that
    /// format to the CPU path -- if a KB-scale table allocation fails the
    /// device is in no shape for the MSMs either.
    fn device_table<T: crate::dyadic::Dyadic>(bits: u32) -> Option<&'static DeviceTable> {
        static TABLES: crate::registry::Registry = crate::registry::Registry::new();
        TABLES
            .get_or_build((TypeId::of::<T>(), TypeId::of::<IcicleScalar>()), || {
                // The kernel gathers fixed 32-byte records.
                assert_eq!(core::mem::size_of::<IcicleScalar>(), 32, "expand kernel assumes 32-byte scalars");
                let host: Vec<ark_bn254::Fr> = (0..1u64 << bits).map(|b| T::from_bits(b as u32).to_field()).collect();
                let icicle = convert_scalars(&host);
                let mut dev = DeviceVec::<IcicleScalar>::device_malloc(icicle.len()).ok()?;
                dev.copy_from_host(HostSlice::from_slice(&icicle)).ok()?;
                Some(DeviceTable(dev))
            })
            .as_ref()
    }

    /// A device-resident int64 lookup table (the byte->integer map for the
    /// GEMV path), leaked and cached per operand type. `DeviceVec` isn't
    /// Send/Sync on its own, so wrap like `ResidentBytes`.
    struct DeviceI64Table(DeviceVec<i64>);
    unsafe impl Send for DeviceI64Table {}
    unsafe impl Sync for DeviceI64Table {}

    fn device_i64_table<T: crate::dyadic::Dyadic>(itable: &[i64]) -> Option<&'static DeviceI64Table> {
        static CACHE: OnceLock<std::sync::Mutex<std::collections::HashMap<TypeId, &'static DeviceI64Table>>> =
            OnceLock::new();
        let cache = CACHE.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
        let key = TypeId::of::<T>();
        if let Some(hit) = cache.lock().unwrap().get(&key) {
            return Some(hit);
        }
        let mut dev = DeviceVec::<i64>::device_malloc(itable.len()).ok()?;
        dev.copy_from_host(HostSlice::from_slice(itable)).ok()?;
        let leaked: &'static DeviceI64Table = Box::leak(Box::new(DeviceI64Table(dev)));
        cache.lock().unwrap().insert(key, leaked);
        Some(leaked)
    }

    /// Cap on the device-side expanded-scalar buffer (2^26 scalars = 2GB):
    /// the unembedding matrix alone would expand to 2^28 scalars = 8GB,
    /// too greedy next to the MSM's own working memory on a 24GB card.
    /// Chunking splits along rows, so results concatenate exactly.
    const EXPAND_CHUNK_SCALARS: usize = 1 << 26;

    /// Upload packed u8 indices and expand into the front of
    /// `dev_scalars` via the gather kernel. The index upload is
    /// transient; the expanded scalars stay on device for whatever the
    /// caller runs next (MSM, vec-ops folds).
    fn upload_expand_u8(packed: &[u8], table: &DeviceTable, dev_scalars: &mut DeviceVec<IcicleScalar>) -> Option<()> {
        let mut d = DeviceVec::<u8>::device_malloc(packed.len()).ok()?;
        d.copy_from_host(HostSlice::from_slice(packed)).ok()?;
        let err = crate::profile::timed("gpu.expand", || unsafe {
            zkml_expand_table32(
                d.as_ptr() as *const c_void,
                1,
                table.0.as_ptr() as *const c_void,
                dev_scalars.as_mut_ptr() as *mut c_void,
                packed.len(),
            )
        });
        (err == 0).then_some(())
    }

    /// u16-index twin of `upload_expand_u8`.
    fn upload_expand_u16(packed: &[u16], table: &DeviceTable, dev_scalars: &mut DeviceVec<IcicleScalar>) -> Option<()> {
        let mut d = DeviceVec::<u16>::device_malloc(packed.len()).ok()?;
        d.copy_from_host(HostSlice::from_slice(packed)).ok()?;
        let err = crate::profile::timed("gpu.expand", || unsafe {
            zkml_expand_table32(
                d.as_ptr() as *const c_void,
                2,
                table.0.as_ptr() as *const c_void,
                dev_scalars.as_mut_ptr() as *mut c_void,
                packed.len(),
            )
        });
        (err == 0).then_some(())
    }

    /// Pack one row-chunk of dyadic values to their 1-2 byte indices,
    /// upload, and expand into the front of `dev_scalars`.
    fn expand_chunk<T>(
        vals: &[T],
        index_bytes: i32,
        table: &DeviceTable,
        dev_scalars: &mut DeviceVec<IcicleScalar>,
    ) -> Option<()>
    where
        T: crate::dyadic::Dyadic + Send + Sync,
    {
        use rayon::prelude::*;
        if index_bytes == 1 {
            let packed: Vec<u8> =
                crate::profile::timed("gpu.pack", || vals.par_iter().map(|v| v.to_bits() as u8).collect());
            upload_expand_u8(&packed, table, dev_scalars)
        } else {
            let packed: Vec<u16> =
                crate::profile::timed("gpu.pack", || vals.par_iter().map(|v| v.to_bits() as u16).collect());
            upload_expand_u16(&packed, table, dev_scalars)
        }
    }

    /// Batched MSM committing straight from packed dyadic bits: upload
    /// indices (1-2 bytes/element), expand on device via `device_table`,
    /// and feed the MSM from device memory. Returns None (caller falls
    /// back to the CPU table path) on any unsupported input or device
    /// error.
    pub(super) fn try_msm_batch_dyadic<T, G>(bases: &[G::MulBase], values: &[T], rows: usize) -> Option<Vec<G>>
    where
        T: crate::dyadic::Dyadic + Send + Sync,
        G: CurveGroup,
    {
        use rayon::prelude::*;

        if TypeId::of::<G>() != TypeId::of::<ark_bn254::G1Projective>() {
            return None;
        }
        let bits = T::table_bits()?;
        let index_bytes: i32 = if bits <= 8 {
            1
        } else if bits <= 16 {
            2
        } else {
            return None;
        };
        if !device_available() {
            return None;
        }

        // Same TypeId-checked transmute as try_msm_batch.
        let ark_bases: &[ark_bn254::G1Affine] = unsafe { core::mem::transmute(bases) };
        let table = device_table::<T>(bits)?;
        let dev_bases = cached_device_bases(ark_bases)?;

        let cols = bases.len();
        let rows_per_chunk = (EXPAND_CHUNK_SCALARS / cols).max(1);
        let mut dev_scalars = DeviceVec::<IcicleScalar>::device_malloc(rows.min(rows_per_chunk) * cols).ok()?;

        let mut out: Vec<ark_bn254::G1Projective> = Vec::with_capacity(rows);
        for chunk_start in (0..rows).step_by(rows_per_chunk) {
            let chunk_rows = rows_per_chunk.min(rows - chunk_start);
            let n = chunk_rows * cols;
            let vals = &values[chunk_start * cols..chunk_start * cols + n];

            expand_chunk(vals, index_bytes, table, &mut dev_scalars)?;
            // The MSM may run on ICICLE-internal streams; make sure the
            // launch-only expansion has landed before it reads.
            if unsafe { zkml_device_sync() } != 0 {
                return None;
            }

            let mut results = vec![icicle_core::curve::Projective::<IcicleBn254>::zero(); chunk_rows];
            crate::profile::timed("gpu.msm", || {
                msm(&dev_scalars[0..n], &dev_bases.0[..], &MSMConfig::default(), HostSlice::from_mut_slice(&mut results))
            })
            .ok()?;
            out.extend(results.into_iter().map(convert_result));
        }

        // Reverse of the bases transmute, same TypeId justification.
        let out: Vec<G> = unsafe { core::mem::transmute(out) };
        Some(out)
    }

    /// Folds need up to three chunk-sized device buffers live at once
    /// (expanded, transposed, scaled), so they chunk smaller than the MSM
    /// path: 3 x 2^25 x 32B = 3GB peak.
    const FOLD_CHUNK_SCALARS: usize = 1 << 25;

    /// Weighted row/column combination of a packed dyadic matrix, on
    /// device. Both orientations reduce to ONE routine -- scale each row
    /// by its weight, then column-sum -- because the column-combine packs
    /// its index bytes host-side TRANSPOSED (1-2 bytes/element, so the
    /// transpose is nearly free) before the device expansion.
    ///
    /// The installed CUDA backend (icicle-gnark build) registers only
    /// vector_add/sub/mul + scalar_mul_vec -- no reductions, no matrix
    /// transpose (missing ops throw foreign exceptions that ABORT, so
    /// nothing here may reach an unregistered op). Column sums are a
    /// log2(rows) ping-pong tree of vector_add over row-halves.
    ///
    /// `combine_rows: true`  -> out[j] = sum_k w[k] * M[k,j] (len cols)
    /// `combine_rows: false` -> out[k] = sum_j w[j] * M[k,j] (len rows)
    pub(super) fn try_combine_dyadic<T, F>(
        values: &[T],
        rows: usize,
        cols: usize,
        weights: &[F],
        combine_rows: bool,
    ) -> Option<Vec<F>>
    where
        T: crate::dyadic::Dyadic + Send + Sync,
        F: ark_ff::PrimeField,
    {
        use ark_ff::Zero;
        use icicle_core::vec_ops::{add_scalars, scalar_mul, VecOpsConfig};
        use rayon::prelude::*;

        if TypeId::of::<F>() != TypeId::of::<ark_bn254::Fr>() {
            return None;
        }
        let bits = T::table_bits()?;
        let index_bytes: i32 = if bits <= 8 {
            1
        } else if bits <= 16 {
            2
        } else {
            return None;
        };
        if !device_available() {
            return None;
        }

        // Normalized orientation: an (n_r x n_c) matrix whose ROWS get
        // scaled by `weights` (len n_r) and then summed; `transposed`
        // says how to read `values` when packing.
        let (n_r, n_c, transposed) = if combine_rows { (rows, cols, false) } else { (cols, rows, true) };
        debug_assert_eq!(weights.len(), n_r);
        debug_assert!(n_r.is_power_of_two() && n_c.is_power_of_two(), "pcs matrices are power-of-two sized");

        // Same TypeId-checked transmute as the MSM paths.
        let ark_weights: &[ark_bn254::Fr] = unsafe { core::mem::transmute(weights) };
        let table = device_table::<T>(bits)?;

        // The weight vector is small (one entry per row); upload once.
        let icicle_weights = convert_scalars(ark_weights);
        let mut wt_dev = DeviceVec::<IcicleScalar>::device_malloc(icicle_weights.len()).ok()?;
        wt_dev.copy_from_host(HostSlice::from_slice(&icicle_weights)).ok()?;

        // Power-of-two row chunks (both operands of the division are
        // powers of two) so every chunk tree-reduces cleanly.
        let rows_per_chunk = n_r.min((FOLD_CHUNK_SCALARS / n_c).max(1));
        let max_n = rows_per_chunk * n_c;
        // Persistent scratch: 2,353 folds/step paid a device_malloc/free
        // pair each (run-15 residual). One cached ping-pong pair serves
        // the (sequential) fold sites; a concurrent caller or an
        // oversized request just takes fresh allocations.
        struct FoldScratch(DeviceVec<IcicleScalar>, DeviceVec<IcicleScalar>, usize);
        unsafe impl Send for FoldScratch {}
        static SCRATCH: std::sync::Mutex<Option<FoldScratch>> = std::sync::Mutex::new(None);
        let mut scratch_slot = SCRATCH.try_lock().ok();
        let reuse = scratch_slot
            .as_deref_mut()
            .and_then(|slot| match slot.take() {
                Some(sc) if sc.2 >= max_n => Some(sc),
                _ => None,
            });
        let (mut dev_a, mut dev_b, scratch_cap) = match reuse {
            Some(FoldScratch(a, b, cap)) => (a, b, cap),
            None => (
                DeviceVec::<IcicleScalar>::device_malloc(max_n).ok()?,
                DeviceVec::<IcicleScalar>::device_malloc(max_n).ok()?,
                max_n,
            ),
        };

        let mut acc = vec![ark_bn254::Fr::zero(); n_c];
        // Everything below runs on the legacy default stream (launch-only
        // expand kernels, async vec-ops on the null stream_handle), so
        // in-stream order is the data order and ONE device sync per chunk
        // -- right before the copy-back -- replaces the per-kernel syncs
        // (run-16 residual: ~13 syncs per 2048-row fold chunk).
        let mut cfg = VecOpsConfig::default();
        cfg.is_async = true;

        for chunk_start in (0..n_r).step_by(rows_per_chunk) {
            let chunk_rows = rows_per_chunk.min(n_r - chunk_start);
            let n = chunk_rows * n_c;

            // Registered (device-resident) buffers: expand straight from
            // the resident bytes with the strided gather kernel -- no
            // host pack, no per-call index upload. This is the static-
            // weight fast path (mm.restrict_b / mm.open_b in the run-14
            // sub-profile).
            if let Some(res) = resident_lookup::<T>(values) {
                let src_stride = if transposed { n_r } else { n_c };
                let err = crate::profile::timed("gpu.expand", || unsafe {
                    zkml_expand_gather32(
                        res.dev.as_ptr() as *const c_void,
                        res.index_bytes,
                        table.0.as_ptr() as *const c_void,
                        dev_a.as_mut_ptr() as *mut c_void,
                        chunk_rows,
                        n_c,
                        src_stride,
                        chunk_start,
                        transposed as i32,
                    )
                });
                if err != 0 {
                    return None;
                }
            } else if !transposed {
                let vals = &values[chunk_start * n_c..chunk_start * n_c + n];
                expand_chunk(vals, index_bytes, table, &mut dev_a)?;
            } else if index_bytes == 1 {
                let packed: Vec<u8> = crate::profile::timed("gpu.pack", || {
                    (0..n)
                        .into_par_iter()
                        .map(|i| values[(i % n_c) * cols + chunk_start + i / n_c].to_bits() as u8)
                        .collect()
                });
                upload_expand_u8(&packed, table, &mut dev_a)?;
            } else {
                let packed: Vec<u16> = crate::profile::timed("gpu.pack", || {
                    (0..n)
                        .into_par_iter()
                        .map(|i| values[(i % n_c) * cols + chunk_start + i / n_c].to_bits() as u16)
                        .collect()
                });
                upload_expand_u16(&packed, table, &mut dev_a)?;
            }

            let mut partial = vec![IcicleScalar::zero(); n_c];
            crate::profile::timed("gpu.fold", || {
                // Scale row r by w[chunk_start + r] (a=scalars batch,
                // b=row-major rows), into the ping-pong partner...
                scalar_mul(&wt_dev[chunk_start..chunk_start + chunk_rows], &dev_a[0..n], &mut dev_b[0..n], &cfg)
                    .ok()?;
                // ...then column-sum by adding halves: rows are 2^k, so
                // the tree lands exactly on one row of length n_c.
                let (mut cur, mut other) = (&mut dev_b, &mut dev_a);
                let mut live_rows = chunk_rows;
                while live_rows > 1 {
                    let half = live_rows / 2 * n_c;
                    add_scalars(&cur[0..half], &cur[half..2 * half], &mut other[0..half], &cfg).ok()?;
                    core::mem::swap(&mut cur, &mut other);
                    live_rows /= 2;
                }
                if unsafe { zkml_device_sync() } != 0 {
                    return None;
                }
                cur[0..n_c].copy_to_host(HostSlice::from_mut_slice(&mut partial)).ok()
            })?;

            for (a, p) in acc.iter_mut().zip(partial.iter()) {
                *a += ark_bn254::Fr::from_le_bytes_mod_order(&p.to_bytes_le());
            }
        }

        if let Some(slot) = scratch_slot.as_deref_mut() {
            *slot = Some(FoldScratch(dev_a, dev_b, scratch_cap));
        }
        // Reverse of the weights transmute, same TypeId justification.
        Some(unsafe { core::mem::transmute::<Vec<ark_bn254::Fr>, Vec<F>>(acc) })
    }

    /// Exact int64 GEMV over device-resident weight bytes:
    /// `out[j] = sum_k a_int[k] * itable[W[k*out_dim + j]]`, returned as
    /// raw i64 accumulators (the caller applies the 2^-s field unscale,
    /// so this is bit-identical to the CPU integer matmul). Returns None
    /// (caller falls back) unless the weights are REGISTERED-resident,
    /// 1-byte-indexed, and the device is available. `itable` is the
    /// 256-entry byte->integer map; the range guard is the caller's.
    pub(super) fn try_matmul_gemv_i64<T>(
        w: &[T],
        k_dim: usize,
        out_dim: usize,
        a_int: &[i64],
        itable: &[i64],
    ) -> Option<Vec<i64>>
    where
        T: crate::dyadic::Dyadic + Send + Sync,
    {
        debug_assert_eq!(w.len(), k_dim * out_dim);
        debug_assert_eq!(a_int.len(), k_dim);
        debug_assert_eq!(itable.len(), 256);
        if !device_available() {
            return None;
        }
        // The 256-entry table covers only 1-byte (<=8-bit) alphabets.
        let res = resident_lookup::<T>(w)?;
        if res.index_bytes != 1 {
            return None;
        }
        let tab = device_i64_table::<T>(itable)?;

        let mut a_dev = DeviceVec::<i64>::device_malloc(k_dim).ok()?;
        a_dev.copy_from_host(HostSlice::from_slice(a_int)).ok()?;
        let mut out_dev = DeviceVec::<i64>::device_malloc(out_dim).ok()?;

        let err = crate::profile::timed("gpu.gemv", || unsafe {
            zkml_gemv_i64(
                res.dev.as_ptr() as *const c_void,
                tab.0.as_ptr() as *const c_void,
                a_dev.as_ptr() as *const c_void,
                out_dev.as_mut_ptr() as *mut c_void,
                k_dim as i32,
                out_dim as i32,
            )
        });
        if err != 0 || unsafe { zkml_device_sync() } != 0 {
            return None;
        }
        let mut out_host = vec![0i64; out_dim];
        out_dev.copy_to_host(HostSlice::from_mut_slice(&mut out_host)).ok()?;
        Some(out_host)
    }

    /// Attempts the GPU MSM. Returns None (caller falls back to CPU) if
    /// the curve isn't BN254 G1 or no CUDA device is usable.
    pub(super) fn try_msm<G: CurveGroup>(bases: &[G::MulBase], scalars: &[G::ScalarField]) -> Option<G> {
        Some(try_msm_batch::<G>(bases, scalars, 1)?.pop().expect("batch of 1"))
    }

    /// Batched MSM with shared bases: ONE kernel launch for all rows and
    /// ONE conversion of the shared bases -- the per-row dispatch was 5x
    /// slower than CPU on the first VM run purely from per-call
    /// conversion + launch overhead.
    pub(super) fn try_msm_batch<G: CurveGroup>(
        bases: &[G::MulBase],
        scalars: &[G::ScalarField],
        rows: usize,
    ) -> Option<Vec<G>> {
        // Only BN254 G1 is wired up; ICICLE types are concrete per-curve.
        if TypeId::of::<G>() != TypeId::of::<ark_bn254::G1Projective>() {
            return None;
        }
        if !device_available() {
            return None;
        }

        // Safe in effect (we just proved G == ark_bn254::G1Projective via
        // TypeId, and associated types are determined by G), but the
        // compiler can't see through the generic, hence the transmutes.
        let ark_bases: &[ark_bn254::G1Affine] = unsafe { core::mem::transmute(bases) };
        let ark_scalars: &[ark_bn254::Fr] = unsafe { core::mem::transmute(scalars) };

        let icicle_scalars = convert_scalars(ark_scalars);

        let mut results = vec![icicle_core::curve::Projective::<IcicleBn254>::zero(); rows];
        let mut cfg = MSMConfig::default();
        cfg.batch_size = rows as i32;
        cfg.are_points_shared_in_batch = true;
        // Bases come from the device-resident cache (generators are
        // fixed per width): no per-call conversion or upload. Fall back
        // to a host-side one-shot if device allocation fails.
        crate::profile::timed("gpu.msm", || match cached_device_bases(ark_bases) {
            Some(dev) => msm(
                HostSlice::from_slice(&icicle_scalars),
                &dev.0[..],
                &cfg,
                HostSlice::from_mut_slice(&mut results),
            ),
            None => {
                let icicle_bases = convert_bases(ark_bases);
                msm(
                    HostSlice::from_slice(&icicle_scalars),
                    HostSlice::from_slice(&icicle_bases),
                    &cfg,
                    HostSlice::from_mut_slice(&mut results),
                )
            }
        })
        .ok()?;

        let ark_results: Vec<ark_bn254::G1Projective> = results.into_iter().map(convert_result).collect();
        // Reverse of the transmute above, same TypeId justification.
        let out: Vec<G> = unsafe { core::mem::transmute(ark_results) };
        Some(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_bn254::{Fr, G1Projective};
    use ark_ec::VariableBaseMSM;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    /// THE BYTE-EQUALITY GATE for [`par_to_vec`], demanded of the loop it
    /// replaced (`to_vec`) verbatim.
    ///
    /// Lengths are chosen to straddle every boundary the implementation has: the
    /// `par_min()` serial cutoff itself, one element either side of it, a length
    /// that is NOT a multiple of the chunk stride (so the final partial chunk is
    /// exercised), and a length that is. Empty is included because
    /// `spare_capacity_mut()[..0]` and `set_len(0)` are the degenerate case that
    /// an off-by-one in the SAFETY argument would break.
    #[test]
    fn par_to_vec_is_to_vec() {
        let pm = par_min();
        let big = 4 * pm + 37;
        let src: Vec<u64> = (0..big as u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();
        for &n in &[0, 1, pm - 1, pm, pm + 1, 3 * pm, big] {
            assert_eq!(par_to_vec(&src[..n]), src[..n].to_vec(), "len {n}");
        }
        // Non-`Copy`-cheap payload: a wide element whose per-slot write is a
        // struct move, which is what the field types that actually reach this
        // function are.
        let wide: Vec<[u64; 4]> = (0..big as u64).map(|i| [i, !i, i ^ 0xff, i << 7]).collect();
        assert_eq!(par_to_vec(&wide), wide);
    }

    fn positional_u64(n: usize) -> Vec<u64> {
        (0..n as u64).map(|i| (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect()
    }

    /// Each position of the parallel flat equals the serial flat.
    #[test]
    fn flat_ext_par_is_the_serial_flat() {
        for n in [1usize << 12, 1 << 16] {
            use crate::goldilocks::{ext_coords, ext_from_coords, EXT_DEGREE};
            let u = positional_u64(EXT_DEGREE * n);
            let v: Vec<Ext> = u
                .chunks_exact(EXT_DEGREE)
                .map(|c| ext_from_coords(core::array::from_fn(|i| Goldilocks::from(c[i]))))
                .collect();
            let want: Vec<u64> = v.iter().flat_map(|e| ext_coords(e).map(to_u64)).collect();
            for stride in [1usize, 1 << 8, par_min(), 4093] {
                assert_eq!(flat_ext_par_at(&v, stride), want, "n {n} stride {stride}");
            }
            assert_eq!(flat_ext_par(&v), want, "n {n}");
        }
        assert!(flat_ext_par(&[]).is_empty());
    }

    /// Each conversion equals its serial map, either side of the threshold.
    #[test]
    fn host_conversions_are_the_serial_map() {
        assert!((1usize << 12) < CONV_PAR_MIN && CONV_PAR_MIN < (1 << 20));
        for n in [0, 1usize << 12, CONV_PAR_MIN - 1, CONV_PAR_MIN, 1 << 20] {
            let u = positional_u64(n);
            let base: Vec<Goldilocks> = u.iter().map(|&x| Goldilocks::from(x)).collect();
            assert_eq!(conv_from_u64_at(u.clone(), 0), base, "from_u64 forced, n {n}");
            assert_eq!(conv_from_u64_at(u.clone(), CONV_PAR_MIN), base, "from_u64, n {n}");
            assert_eq!(conv_from_u64(u.clone()), base, "from_u64 entry, n {n}");

            let canon: Vec<u64> = base.iter().map(|&e| to_u64(e)).collect();
            let to = |&e: &Goldilocks| to_u64(e);
            assert_eq!(conv_map_at(&base, 0, to), canon, "to_u64 forced, n {n}");
            assert_eq!(conv_map_at(&base, CONV_PAR_MIN, to), canon, "to_u64, n {n}");
            assert_eq!(conv_to_u64(&base), canon, "to_u64 entry, n {n}");

            use crate::goldilocks::{ext_from_coords, EXT_DEGREE};
            let wide = positional_u64(EXT_DEGREE * n);
            let ext: Vec<Ext> = wide
                .chunks_exact(EXT_DEGREE)
                .map(|c| ext_from_coords(core::array::from_fn(|i| Goldilocks::from(c[i]))))
                .collect();
            assert_eq!(conv_ext_from_u64_at(&wide, 0), ext, "ext forced, n {n}");
            assert_eq!(conv_ext_from_u64_at(&wide, CONV_PAR_MIN), ext, "ext, n {n}");
            assert_eq!(conv_ext_from_u64(&wide), ext, "ext entry, n {n}");
            assert_eq!(conv_to_vec(&ext), ext, "copy entry, n {n}");
        }
    }

    /// The touch keeps a destination all default, either side of the cutoff.
    #[test]
    fn d2h_dest_is_a_zeroed_vec() {
        for n in [0usize, 1, 511, 512, 513, (TOUCH_MIN_BYTES / 8) - 1, TOUCH_MIN_BYTES / 8, 1 << 20] {
            let mut v = d2h_dest::<u64>(n);
            assert_eq!(v.len(), n);
            assert!(v.iter().all(|&x| x == 0), "u64 n {n}");
            touch_pages(&mut v);
            assert!(v.iter().all(|&x| x == 0), "u64 touched n {n}");
        }
        let mut b = d2h_dest::<u8>(TOUCH_MIN_BYTES + 3);
        touch_pages(&mut b);
        assert!(b.iter().all(|&x| x == 0));
        let mut w = vec![[0u64; 4]; 1 << 10];
        touch_pages(&mut w);
        assert!(w.iter().flatten().all(|&x| x == 0));
    }

    #[test]
    fn backend_msm_matches_arkworks_reference() {
        // On CPU-only builds this is trivially the same code path, but it
        // pins the dispatch wrapper's correctness; on `--features cuda`
        // builds (GPU VM) this same test becomes the GPU-vs-CPU
        // equivalence check, since backend::msm will route to ICICLE.
        let mut rng = test_rng();
        let n = 1usize << 8;
        let bases_proj: Vec<G1Projective> = (0..n).map(|_| G1Projective::rand(&mut rng)).collect();
        let bases = G1Projective::normalize_batch(&bases_proj);
        let scalars: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();

        let via_backend: G1Projective = msm::<G1Projective>(&bases, &scalars);
        let reference = G1Projective::msm(&bases, &scalars).unwrap();
        assert_eq!(via_backend, reference);
        // Log which backend ran (visible with `cargo test -- --nocapture`).
        println!("active backend: {}", active_backend_name());
    }

    /// Committing from packed dyadic bits must equal committing the
    /// host-expanded field elements, row for row. Sized past the GPU
    /// routing threshold (2^12 scalars) so on a `--features cuda` build
    /// this exercises the device table + expand kernel for BOTH index
    /// widths (FP8: u8, BF16: u16) and pins GPU/CPU bit-identity.
    #[test]
    fn msm_batch_dyadic_matches_expanded_msm_batch() {
        use crate::bf16::Bf16;
        use crate::dyadic::Dyadic;
        use crate::fp8::Fp8;

        fn check<T: Dyadic + Send + Sync>() {
            let mut rng = test_rng();
            let (rows, cols) = (16usize, 1usize << 8); // 2^12 scalars
            let bases_proj: Vec<G1Projective> = (0..cols).map(|_| G1Projective::rand(&mut rng)).collect();
            let bases = G1Projective::normalize_batch(&bases_proj);
            // Cycle a mixed stride through the full alphabet (from_bits is
            // total for the tabled formats, per dyadic.rs's exhaustive test).
            let mask = (1u64 << T::table_bits().unwrap()) - 1;
            let values: Vec<T> =
                (0..rows * cols).map(|i| T::from_bits(((i as u64).wrapping_mul(0x9E3779B9) & mask) as u32)).collect();

            let via_dyadic = msm_batch_dyadic::<T, G1Projective>(&bases, &values, rows);
            let expanded: Vec<Fr> = values.iter().map(|v| v.to_field()).collect();
            let reference = msm_batch::<G1Projective>(&bases, &expanded, rows);
            assert_eq!(via_dyadic, reference);
        }
        check::<Fp8>();
        check::<Bf16>();
    }

    /// The small-grid fast path must produce bit-identical results to
    /// arkworks' generic MSM over every scalar shape the witness commits
    /// use: dyadic embeddings (negative exponents -> huge canonical
    /// values on a common grid), signed values, zeros -- and full-width
    /// random scalars must decline the grid and still match through the
    /// generic path.
    #[test]
    fn small_grid_msm_batch_matches_generic() {
        use crate::bf16::Bf16;
        use crate::dyadic::Dyadic;
        use crate::fp8::Fp8;

        let mut rng = test_rng();
        let (rows, cols) = (8usize, 32usize);
        let bases_proj: Vec<G1Projective> = (0..cols).map(|_| G1Projective::rand(&mut rng)).collect();
        let bases = G1Projective::normalize_batch(&bases_proj);

        let mut cases: Vec<Vec<Fr>> = Vec::new();
        // FP8 embeddings (subnormals + negatives), cycling the alphabet.
        cases.push((0..rows * cols).map(|i| Fp8::from_bits((i % 256) as u32).to_field()).collect());
        // BF16 embeddings (much wider exponent range).
        cases.push(
            (0..rows * cols)
                .map(|i| Bf16::quantize(((i as f64) - 128.0) * 0.037).to_field())
                .collect(),
        );
        // Wide-accumulator-like values: ints scaled by 2^-24.
        let inv24 = crate::wide::pow2::<Fr>(-24);
        cases.push((0..rows * cols).map(|i| Fr::from((i * i) as u64 - (i as u64)) * inv24).collect());
        // Full-width random scalars (must fall through to the generic path).
        cases.push((0..rows * cols).map(|_| Fr::rand(&mut rng)).collect());
        // All zeros.
        cases.push(vec![Fr::from(0u64); rows * cols]);

        for (ci, scalars) in cases.iter().enumerate() {
            let via_batch = msm_batch::<G1Projective>(&bases, scalars, rows);
            for (r, got) in via_batch.iter().enumerate() {
                let reference =
                    G1Projective::msm(&bases, &scalars[r * cols..(r + 1) * cols]).unwrap();
                assert_eq!(*got, reference, "case {ci} row {r}");
            }
        }
    }

    /// The device folds (row/column combination via ICICLE vec-ops over
    /// expanded bits) must reproduce the CPU reference exactly. Sized
    /// past the GPU routing threshold so a `--features cuda` build
    /// exercises transpose + scalar_mul + column-sum on device; multiple
    /// row-chunks are NOT exercised here (needs > 2^25 scalars) but the
    /// chunk loop is shared with the (tested) MSM path.
    #[test]
    fn combine_dyadic_matches_cpu_reference() {
        use crate::dyadic::Dyadic;
        use crate::fp8::Fp8;

        let (rows, cols) = (64usize, 128usize); // 2^13 scalars
        let values: Vec<Fp8> =
            (0..rows * cols).map(|i| Fp8::from_bits(((i as u64).wrapping_mul(0x9E3779B9) & 0xFF) as u32)).collect();
        // On a cuda build, ALSO exercise the device-resident gather path
        // (both orientations); a CPU build ignores the registration.
        register_resident_bytes(values.as_slice());
        let mut rng = test_rng();
        let row_weights: Vec<Fr> = (0..rows).map(|_| Fr::rand(&mut rng)).collect();
        let col_weights: Vec<Fr> = (0..cols).map(|_| Fr::rand(&mut rng)).collect();

        let row_combined = row_combine_dyadic(&values, rows, cols, &row_weights);
        let col_combined = col_combine_dyadic(&values, rows, cols, &col_weights);

        // Independent scalar reference.
        for j in [0usize, 1, cols / 2, cols - 1] {
            let expect: Fr =
                (0..rows).map(|k| row_weights[k] * values[k * cols + j].to_field::<Fr>()).sum();
            assert_eq!(row_combined[j], expect, "row combine mismatch at col {j}");
        }
        for k in [0usize, 1, rows / 2, rows - 1] {
            let expect: Fr =
                (0..cols).map(|j| col_weights[j] * values[k * cols + j].to_field::<Fr>()).sum();
            assert_eq!(col_combined[k], expect, "col combine mismatch at row {k}");
        }
    }
}
