//! Stage 4 (GPU-residency refactor): BATCHED cast-reveal SHA-256.
//!
//! The cast reveal/absorb step is launch-bound: the last box run spent ~28s over
//! ~6617 tiny per-cast SHA-256 hashes, because each cast's reveal is hashed in a
//! SEPARATE device call (`gpu_ntt::sha256_chunk_digests_pooled`, one launch +
//! transfer per cast). Most casts are small (one chunk), so each
//! contributes a single chunk digest — i.e. thousands of tiny launches.
//!
//! Stage 4 reorganizes this into a HANDFUL of big multi-message hashes: lay out
//! every chunk of every cast as an independent SHA-256 MESSAGE in one
//! concatenated buffer, hash them all in ONE pass, then regroup the resulting
//! digests back per cast. This module is the format-agnostic model + CPU
//! reference of that layout, and the soundness gate that pins it BIT-IDENTICAL
//! to the current per-cast chunk tree (`cast::chunk_sha256_cpu`).
//!
//! ## Why the transcript is unchanged (soundness)
//!
//! A cast's per-chunk digest depends ONLY on the exact bytes of that chunk (a
//! SHA-256 of one independent byte range), NEVER on transcript state or on what
//! other casts are hashed alongside it. The current path computes, per cast,
//! `chunk_sha256_cpu(flat, n_records, REVEAL_RECORD_LEN, reveal_chunk_records(n))`:
//! with `C = reveal_chunk_records(n_records)`, chunk `j` covers records
//! `[j·C .. (j+1)·C)` of that cast's
//! flat buffer (last chunk short). The batched layout CONCATENATES the casts'
//! flat buffers and emits one message per chunk with the SAME `(offset, len)`
//! byte range — concatenation does not alter any byte, and each message is
//! hashed in isolation, so message `(c, j)`'s digest equals cast `c` chunk `j`'s
//! digest exactly. Regrouping in cast order then chunk order reproduces the
//! per-cast digest lists in the SAME order they are absorbed into the transcript.
//! Hence every digest byte and its absorb order are preserved: the Fiat-Shamir
//! transcript — and thus every challenge and the proof — is unchanged. This is a
//! pure performance reorganization; the gate test below catches any divergence.

use crate::cast::{chunk_sha256_cpu, reveal_chunk_records, REVEAL_CHUNK_MAX};

/// One cast's contribution to a batched reveal hash: its flat reveal-record
/// buffer (`n_records * cast::reveal_record_len::<T>()` bytes, laid out exactly
/// as `cast::serialize_reveal` produces it).
#[derive(Clone, Copy)]
pub struct RevealSpan<'a> {
    pub flat: &'a [u8],
    pub n_records: usize,
}

impl RevealSpan<'_> {
    /// The record stride, DERIVED from the span rather than carried: the buffer
    /// is exactly `n_records` records wide. It stopped being one constant when
    /// the cast-record compaction made the record per-format (9 B FP8, 10 B
    /// BF16), and a batch legitimately mixes formats — so reading it off the
    /// span keeps all nine construction sites unchanged and cannot disagree
    /// with the bytes it is describing.
    fn record_len(&self) -> usize {
        if self.n_records == 0 {
            return 0;
        }
        debug_assert_eq!(self.flat.len() % self.n_records, 0, "a reveal span is a whole number of records");
        self.flat.len() / self.n_records
    }
}

/// The batched multi-message layout for a set of casts: one concatenated byte
/// buffer plus, for every chunk of every cast (cast order, then chunk order), a
/// `(offset, len)` message descriptor into that buffer. Feeding
/// `offsets`/`lens`/`concat` to a single multi-message SHA-256 pass (device
/// `gpu_ntt::sha256_batched_digests`, or [`batched_digests_cpu`]) yields all the
/// per-chunk digests in ONE launch instead of one launch per cast.
pub struct BatchedRevealLayout {
    /// All casts' flat buffers concatenated in cast order.
    pub concat: Vec<u8>,
    /// Per-message global byte offset into `concat`.
    pub offsets: Vec<usize>,
    /// Per-message byte length: `chunk_bytes` for every chunk except each cast's
    /// short last chunk (matches the `cast::chunk_sha256_cpu` boundary exactly).
    pub lens: Vec<usize>,
    /// Messages (chunks) contributed by each cast, in cast order — the key that
    /// regroups the flat digest list back into per-cast lists ([`regroup`]).
    pub chunks_per_cast: Vec<usize>,
}

impl BatchedRevealLayout {
    /// Total number of messages (chunks) across all casts.
    pub fn n_messages(&self) -> usize {
        self.offsets.len()
    }
}

/// Build the batched layout for `casts`. The chunk boundaries and byte ranges
/// mirror `cast::chunk_sha256_cpu` per cast — chunk = `cast::reveal_chunk_records(
/// c.n_records)` records, last short — so hashing each emitted message
/// independently reproduces the per-cast digests bit-for-bit.
///
/// **The granularity is now PER CAST** (`reveal_chunk_records` is a function of
/// that cast's own `n_records`), not one global constant. A batch of casts of
/// different sizes therefore emits messages of different lengths — which the
/// `(offset, len)` descriptor list already expresses, and which the device
/// multi-message kernel already honours.
pub fn build_batched_layout(casts: &[RevealSpan]) -> BatchedRevealLayout {
    let total: usize = casts.iter().map(|c| c.flat.len()).sum();
    let mut concat = Vec::with_capacity(total);
    let mut offsets = Vec::new();
    let mut lens = Vec::new();
    let mut chunks_per_cast = Vec::with_capacity(casts.len());
    for c in casts {
        debug_assert_eq!(
            c.flat.len(),
            c.n_records * c.record_len(),
            "reveal span length must be a whole number of records"
        );
        let base = concat.len();
        concat.extend_from_slice(c.flat);
        if c.n_records == 0 {
            chunks_per_cast.push(0);
            continue;
        }
        let chunk_bytes = reveal_chunk_records(c.n_records) * c.record_len();
        let n_chunks = c.n_records.div_ceil(reveal_chunk_records(c.n_records));
        for j in 0..n_chunks {
            let start = j * chunk_bytes;
            let len = chunk_bytes.min(c.flat.len() - start);
            offsets.push(base + start);
            lens.push(len);
        }
        chunks_per_cast.push(n_chunks);
    }
    BatchedRevealLayout { concat, offsets, lens, chunks_per_cast }
}

/// CPU reference multi-message SHA-256: hash every message (`offsets[i]`,
/// `lens[i]`) of the concatenated buffer independently. Byte-for-byte identical
/// to the device `gpu_ntt::sha256_batched_digests` (same messages) and — per
/// message — to `cast::chunk_sha256_cpu` (same chunk bytes). This is the CPU
/// mirror the box-only device test gates against.
pub fn batched_digests_cpu(layout: &BatchedRevealLayout) -> Vec<[u8; 32]> {
    use rayon::prelude::*;
    use sha2::{Digest, Sha256};
    layout
        .offsets
        .par_iter()
        .zip(layout.lens.par_iter())
        .map(|(&off, &len)| {
            let mut h = Sha256::new();
            h.update(&layout.concat[off..off + len]);
            h.finalize().into()
        })
        .collect()
}

/// Regroup a flat message-digest list (in the layout's message order) back into
/// one digest vector per cast, using `chunks_per_cast`. The per-cast vectors are
/// exactly what each cast absorbs into the transcript, in absorb order.
pub fn regroup(layout: &BatchedRevealLayout, flat_digests: &[[u8; 32]]) -> Vec<Vec<[u8; 32]>> {
    debug_assert_eq!(flat_digests.len(), layout.n_messages(), "digest count must match message count");
    let mut out = Vec::with_capacity(layout.chunks_per_cast.len());
    let mut k = 0usize;
    for &nc in &layout.chunks_per_cast {
        out.push(flat_digests[k..k + nc].to_vec());
        k += nc;
    }
    out
}

/// Per-cast digests via the CURRENT per-cast chunk tree — the reference the
/// batched path must reproduce. Equals `cast::chunk_sha256_cpu` for each cast.
pub fn per_cast_digests_reference(casts: &[RevealSpan]) -> Vec<Vec<[u8; 32]>> {
    casts
        .iter()
        .map(|c| chunk_sha256_cpu(c.flat, c.n_records, c.record_len(), reveal_chunk_records(c.n_records)))
        .collect()
}

/// Dispatch the batched multi-message hash: the device kernel
/// (`gpu_ntt::sha256_batched_digests`, ONE launch for the whole step) when the
/// CUDA feature is built AND residency is enabled, else the CPU reference. Both
/// are byte-for-byte identical (gated by the box device test + `batched_digests_cpu`),
/// so the digests — and thus the transcript — do not depend on which ran.
fn batched_digests(layout: &BatchedRevealLayout) -> Vec<[u8; 32]> {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if crate::sumcheck_ext::resident_enabled() {
            if let Some(d) =
                // ZKML-DISPATCH-UNREGISTERED: the batched-reveal HARVEST
                // (`ZKML_BATCH_REVEAL_PROBE`), which runs BESIDE the prove and is not
                // on any keyed leaf. Probing it would put harvest dispatches in the
                // same numerator as the step's.
                crate::gpu_ntt::sha256_batched_digests(&layout.concat, &layout.offsets, &layout.lens, true)
            {
                return d;
            }
        }
    }
    batched_digests_cpu(layout)
}

// ---------------------------------------------------------------------------
// Task #6 integration: the PRECOMPUTED per-cast digest QUEUE.
//
// The prover visits its casts in a fixed order (the traversal is a fixed
// circuit — control flow never depends on Fiat-Shamir challenges). A HARVEST
// walk over the step's witnesses produces those casts' reveal buffers in that
// same order (`RevealSpan`s); [`RevealBatch::precompute`] hashes them ALL in one
// batched pass and regroups per cast. The batch is installed thread-locally; as
// the real prove runs, each cast's absorb POPS its precomputed digests instead
// of launching a per-cast device hash (the ~6617-launch wall). Because a cast's
// digests are the SAME bytes whether hashed alone or in the batch, and are
// absorbed in the SAME order, the Fiat-Shamir transcript is byte-identical — the
// whole-proof verify gate pins this.
// ---------------------------------------------------------------------------

/// A precomputed batch of per-cast reveal digests, consumed in prove-order.
/// Held thread-locally during a prove (see [`install_batch`]); each cast absorb
/// pops the next entry via [`pop_next_digests`].
pub struct RevealBatch {
    per_cast: Vec<Vec<[u8; 32]>>,
    cursor: usize,
}

impl RevealBatch {
    /// Precompute every cast's per-chunk digests from the ordered reveals in ONE
    /// batched hashing pass (device kernel when available, else CPU reference).
    /// `casts` MUST be in the exact order the prover absorbs them.
    pub fn precompute(casts: &[RevealSpan]) -> RevealBatch {
        let layout = build_batched_layout(casts);
        let flat = batched_digests(&layout);
        RevealBatch { per_cast: regroup(&layout, &flat), cursor: 0 }
    }

    /// Construct directly from already-regrouped per-cast digest lists (test /
    /// alternate-source constructor).
    pub fn from_per_cast(per_cast: Vec<Vec<[u8; 32]>>) -> RevealBatch {
        RevealBatch { per_cast, cursor: 0 }
    }

    /// Number of casts remaining to be popped.
    pub fn remaining(&self) -> usize {
        self.per_cast.len() - self.cursor
    }

    /// True once every precomputed cast has been popped (asserted at prove end
    /// so a harvest that recorded MORE casts than the prove consumed is caught).
    pub fn is_exhausted(&self) -> bool {
        self.cursor >= self.per_cast.len()
    }

    /// Pop the next cast's digests, asserting the chunk count matches the number
    /// expected for `n_records` (`ceil(n_records / reveal_chunk_records(n))`). A mismatch
    /// means the harvest and the prove disagree on cast order — a loud, correct
    /// failure rather than a silently divergent transcript. Returns `None` once
    /// exhausted, so a prove that runs MORE casts than were harvested falls back
    /// to inline hashing (byte-identical digests) for the tail.
    fn next(&mut self, n_records: usize) -> Option<Vec<[u8; 32]>> {
        if self.cursor >= self.per_cast.len() {
            return None;
        }
        let idx = self.cursor;
        let expected = if n_records == 0 { 0 } else { n_records.div_ceil(reveal_chunk_records(n_records)) };
        assert_eq!(
            self.per_cast[idx].len(),
            expected,
            "batched reveal cast {idx}: harvested {} chunks but prove cast has {n_records} records ({expected} chunks) \
             — harvest/prove cast order disagree",
            self.per_cast[idx].len(),
        );
        self.cursor += 1;
        Some(self.per_cast[idx].clone())
    }
}

thread_local! {
    /// The batch installed for the current prove on this thread (see the module
    /// note on why prove-order is deterministic).
    static ACTIVE_BATCH: std::cell::RefCell<Option<RevealBatch>> = const { std::cell::RefCell::new(None) };
}

/// Install a precomputed batch for the current thread. While installed, cast
/// absorbs pop their digests from it. Returns any previously-installed batch
/// (normally `None`); callers should restore/clear via [`take_batch`].
pub fn install_batch(batch: RevealBatch) -> Option<RevealBatch> {
    ACTIVE_BATCH.with(|b| b.borrow_mut().replace(batch))
}

/// Remove and return the installed batch (call at prove end; assert
/// `is_exhausted()` to catch an over-long harvest).
pub fn take_batch() -> Option<RevealBatch> {
    ACTIVE_BATCH.with(|b| b.borrow_mut().take())
}

/// True when a batch is installed on this thread.
pub fn batch_installed() -> bool {
    ACTIVE_BATCH.with(|b| b.borrow().is_some())
}

/// Pop the next cast's precomputed digests when a batch is installed, else
/// `None` (the caller then hashes this cast inline). Used by
/// `cast::absorb_revealed_resident`.
pub fn pop_next_digests(n_records: usize) -> Option<Vec<[u8; 32]>> {
    ACTIVE_BATCH.with(|b| b.borrow_mut().as_mut().and_then(|batch| batch.next(n_records)))
}

// ---------------------------------------------------------------------------
// Recording harvest: capture every cast's reveal in prove-order.
//
// The perf-critical production harvest walks the WITNESS to emit reveals cheaply
// in prove-order. This recorder is the ground-truth REFERENCE for that order and
// the driver of the whole-proof soundness gate: run the ordinary prove once with
// recording on (a normal prove that additionally logs each cast's flat reveal
// bytes as it is absorbed), so the captured list is prove-order BY CONSTRUCTION.
// Precomputing a batch from it and re-proving must yield a byte-identical proof —
// which pins the batch mechanism against the real prover without hand-tracing the
// (dozens of) interleaved cast sites. A cheap witness-walk harvest is then gated
// to reproduce this exact list.
// ---------------------------------------------------------------------------

thread_local! {
    static RECORDER: std::cell::RefCell<Option<Vec<(Vec<u8>, usize)>>> =
        const { std::cell::RefCell::new(None) };
}

/// Begin recording cast reveals on this thread. The prove that follows behaves
/// normally (inline absorb) but each cast additionally logs its `(flat, n_records)`.
pub fn start_recording() {
    RECORDER.with(|r| *r.borrow_mut() = Some(Vec::new()));
}

/// Stop recording and return the captured reveals in prove-order.
pub fn stop_recording() -> Option<Vec<(Vec<u8>, usize)>> {
    RECORDER.with(|r| r.borrow_mut().take())
}

/// True while a recording pass is active (cheap thread-local probe; lets the
/// cast site skip serialization when not recording).
pub fn recording_active() -> bool {
    RECORDER.with(|r| r.borrow().is_some())
}

/// Log one cast's reveal (called from `cast::absorb_revealed_resident` when
/// recording is active). `flat` is `cast::serialize_reveal(revealed)`.
pub fn record_reveal(flat: Vec<u8>, n_records: usize) {
    RECORDER.with(|r| {
        if let Some(v) = r.borrow_mut().as_mut() {
            v.push((flat, n_records));
        }
    });
}

/// Precompute a [`RevealBatch`] from recorded (or witness-harvested) reveals.
pub fn batch_from_recorded(recorded: &[(Vec<u8>, usize)]) -> RevealBatch {
    let casts: Vec<RevealSpan> =
        recorded.iter().map(|(flat, n)| RevealSpan { flat, n_records: *n }).collect();
    RevealBatch::precompute(&casts)
}

thread_local! {
    /// Per-thread override for [`batch_reveal_enabled`] (takes precedence over the
    /// env var). Lets tests exercise the self-harvest path deterministically
    /// without a process-global env race across parallel tests.
    static FORCE_BATCH_REVEAL: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// `ZKML_BATCH_REVEAL` opt-in (default OFF): when set, a prover with a
/// witness-walk harvest self-harvests + installs a per-step [`RevealBatch`] so
/// its cast absorbs pop precomputed digests (one batched hash/step) instead of
/// launching a per-cast hash. Kept separate from `ZKML_GPU_RESIDENT` so the box
/// can A/B the batched-reveal lever in isolation; the batched hash itself runs
/// on the GPU (`sha256_batched_digests`) only when resident+cuda are also on,
/// else on the CPU reference (bit-identical either way). A per-thread override
/// ([`set_batch_reveal_for_thread`]) wins over the env var.
pub fn batch_reveal_enabled() -> bool {
    FORCE_BATCH_REVEAL.with(|f| f.get()).unwrap_or_else(|| {
        // Value-sensitive: `ZKML_BATCH_REVEAL=0` (or `false`/empty) is OFF, so an
        // A/B loop that sets 0 vs 1 works even without unsetting the var.
        match std::env::var("ZKML_BATCH_REVEAL") {
            Ok(v) => !matches!(v.trim(), "" | "0" | "false" | "off" | "no"),
            Err(_) => false,
        }
    })
}

/// Force [`batch_reveal_enabled`] on/off for the current thread (test hook).
pub fn set_batch_reveal_for_thread(on: bool) {
    FORCE_BATCH_REVEAL.with(|f| f.set(Some(on)));
}

/// Clear the per-thread [`batch_reveal_enabled`] override (fall back to the env).
pub fn clear_batch_reveal_for_thread() {
    FORCE_BATCH_REVEAL.with(|f| f.set(None));
}

#[cfg(test)]
mod tests;
