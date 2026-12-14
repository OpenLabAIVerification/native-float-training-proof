//! Fiat-Shamir transcript: turns the interactive sumcheck protocol into a
//! non-interactive one by deriving verifier challenges from a running hash
//! of everything absorbed so far (label, statement, and prover messages).

use ark_ff::{BigInteger, PrimeField};
use rayon::prelude::*;
use crate::fasr_next::sha_state::ShaState;
use sha2::{Digest, Sha256};
use sha3::Keccak256;

/// Bytes per staging block in [`Transcript::absorb_records`]. Bounds the
/// temporary buffers so a multi-GiB reveal does not double its own peak RSS,
/// while staying large enough to amortize the rayon fan-out.
const ABSORB_BLOCK_BYTES: usize = 1 << 19;

/// [`ABSORB_BLOCK_BYTES`], overridable ONCE per process by `ZKML_ABSORB_BLOCK`
/// (bytes, rounded up to a power of two >= 4096).
///
/// **This is a TUNING knob, not a protocol parameter.** Sha256 is a streaming
/// hash, so how the concatenated image is diced into `update` calls is invisible
/// to the transcript state — pinned by `the_block_size_does_not_move_the_image`.
/// It exists because the box and the laptop disagree about what the blocked
/// staging costs: at L=4 seq 4096 `arg.requant.absorb`, which hand-builds ONE
/// flat buffer and makes a single `absorb_bytes`, runs at 1.78 GB/s, while
/// `sub.wexp.absorb` on the same run and the same box, going through this
/// blocked path, runs at 0.92 GB/s on 17.18 GB — a 2x gap that is 6% on a
/// 22-thread laptop. The suspect WAS the per-block `rayon::join`, which from a
/// non-worker caller is an inject-and-park round trip; a bigger block makes
/// proportionally fewer of them. That join is now gone (see
/// [`Transcript::absorb_records_blocked`]), so the knob only moves the `update`
/// granularity; it is kept because it is free and because the block size is
/// still the one thing that bounds the staging buffer.
fn absorb_block_bytes() -> usize {
    static V: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *V.get_or_init(|| {
        std::env::var("ZKML_ABSORB_BLOCK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .map(|n| n.max(4096).next_power_of_two())
            .unwrap_or(ABSORB_BLOCK_BYTES)
    })
}

/// Records per rayon work item in the RETIRED parallel staging fill. Kept
/// because the gate that pins the current serial fill against the body it
/// replaced (`serial_staging_matches_the_parallel_staged_body`) transcribes
/// that body literally, and because the size sweeps straddle it.
#[cfg(test)]
const ABSORB_GRAIN: usize = 1 << 9;

/// Records below which the retired fill ran serially anyway. See
/// [`ABSORB_GRAIN`].
#[cfg(test)]
const ABSORB_PAR_MIN: usize = 1 << 12;

/// Absorbs up to this many bytes are staged on the stack (no allocation at
/// all). Covers sumcheck round polynomials, claim tuples and shape headers --
/// the sites that are hot by call count rather than by element count.
const SMALL_ABSORB_BYTES: usize = 512;

pub struct Transcript {
    state: ShaState,
    #[cfg(feature = "fs_trace")]
    id: u32,
}

/// Statement version 4 draws every challenge in GF(p^3) (`squeeze_coords`
/// with 3 coordinates). A single-coordinate squeeze is a base-field challenge
/// (about d / 2^64 per round); it is refused by name, in prover and verifier.
#[track_caller]
fn refuse_base_field_challenge(what: &str) {
    if zkml_verifier::fasr_next::base_version(crate::skel::stmt_version()) >= zkml_verifier::statement_v14::STMT_V14 {
        let l = std::panic::Location::caller();
        panic!(
            "REFUSED: base-field challenge at statement version 4 ({what}) at {}:{}",
            l.file(),
            l.line()
        );
    }
}

/// Domain tag of [`Transcript::squeeze_coords`]'s per-coordinate digests.
const SQUEEZE_COORDS_TAG: &[u8] = b"zkml.squeeze-coords.v1";

/// `field_k3` init frame: a tag and `field_id` 0x474C0307 (u32 LE, spec 2.2).
#[cfg(feature = "field_k3")]
const FIELD_K3_FRAME: &[u8] = b"zkml.field-id\x07\x03\x4c\x47";

impl Transcript {
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn new(label: &'static [u8]) -> Self {
        Self::new_from_label(label)
    }

    /// [`Transcript::new`] without the `'static` bound.
    ///
    /// The label is hashed immediately and never retained (the struct holds only
    /// the `Sha256` state), so the lifetime was never load-bearing. The auditor
    /// boundary needs this form because a statement that crosses a wire owns its
    /// domain-separation label as DATA — a `&'static [u8]` is a compile-time
    /// constant of the prover's own binary, which is exactly the kind of thing an
    /// out-of-process verifier cannot have.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn new_from_label(label: &[u8]) -> Self {
        let mut state = ShaState::new();
        state.absorb(label);
        // k = 3 builds bind the field before any absorb; k = 2 bytes are unchanged.
        #[cfg(feature = "field_k3")]
        state.absorb(FIELD_K3_FRAME);
        Self {
            state,
            #[cfg(feature = "fs_trace")]
            id: crate::fs_trace::new_id(label, std::panic::Location::caller()),
        }
    }

    /// Absorb raw bytes into the transcript, changing all future challenges.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_bytes(&mut self, bytes: &[u8]) {
        #[cfg(feature = "fs_trace")]
        crate::fs_trace::absorb(self.id, "bytes", std::panic::Location::caller(), bytes.len());
        // M0-A: the transcript is a budget line item of its own (§6), so every
        // absorb is metered into two relaxed atomics. Measurement only — the
        // hashed byte image, and therefore every challenge, is untouched.
        //
        // 2026-08-06: ALSO a profile LEAF (`fs.absorb`), so its seconds land in
        // the apportionment instead of in the residue the GPU roadmap turned on.
        // The key becomes `nfs.absorb` when this absorb is already inside a keyed
        // leaf, so the two can never double-count — see `profile::FsOp`. Both
        // paths hash the SAME bytes in the SAME order: this is a timer, and a
        // timer that moved a Fiat–Shamir byte would be a soundness bug.
        if crate::profile::enabled() {
            let _g = crate::profile::fs_scope(crate::profile::FsOp::Absorb);
            let t = std::time::Instant::now();
            self.state.absorb(bytes);
            crate::profile::add_hash(t.elapsed().as_nanos() as u64, bytes.len() as u64);
            return;
        }
        self.state.absorb(bytes);
    }

    /// Absorb a field element (canonical little-endian byte encoding).
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_field_element<F: PrimeField>(&mut self, elem: &F) {
        let mut bytes = [0u8; MAX_FE_BYTES];
        let w = fe_bytes::<F>();
        encode_fe(elem, &mut bytes[..w]);
        self.absorb_bytes(&bytes[..w]);
    }

    /// Absorb a run of field elements in their canonical little-endian
    /// encoding. See [`Transcript::absorb_records`] for why this is batched.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_field_elements<F: PrimeField>(&mut self, elems: &[F]) {
        self.absorb_records(elems, fe_bytes::<F>(), encode_fe);
    }

    /// Absorb a run of `Ext` elements as their base limbs, coordinate 0 first
    /// (`c0, c1` at k = 2; `c2` follows under `field_k3`): the exact
    /// image of `for x in xs { absorb_field_elements(&crate::goldilocks::ext_coords(&x)) }`, in ONE
    /// call instead of one per element (issue #121; the per-element loop in
    /// `hash_pcs::absorb_opening_ext` was ~9k calls per Ligero opening).
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_ext_slice(&mut self, xs: &[crate::goldilocks::Ext]) {
        use crate::goldilocks::{ext_coords, EXT_DEGREE};
        const W: usize = fe_bytes::<crate::goldilocks::Goldilocks>();
        self.absorb_records(xs, EXT_DEGREE * W, |x, out| {
            for (i, c) in ext_coords(x).iter().enumerate() {
                encode_fe(c, &mut out[i * W..(i + 1) * W]);
            }
        });
    }

    /// Absorb `items` as fixed-`width` byte records, `encode`d into a reused
    /// staging buffer -- **the repo's bulk-reveal primitive**.
    ///
    /// This codebase is reveal-based: cast, lookup, wide_exp, softmax requant
    /// and the master/fp8 tie all push O(2^n) witness values through the
    /// transcript, on the prover AND the verifier side. Doing that one record
    /// at a time heap-allocated a fresh `Vec<u8>` per record and handed Sha256
    /// an 8-byte `update`; the allocator traffic and the per-call overhead
    /// dominated the actual hashing (52% of one argument's prove time).
    ///
    /// Here the records are serialized into one bounded staging block, then
    /// handed to Sha256 as a single `update` per block. The fill is SERIAL and
    /// deliberately so — see [`Transcript::absorb_records_blocked`] for the
    /// core-second measurement that retired the parallel, double-buffered form.
    ///
    /// **Bit-identity.** Sha256 is a *streaming* hash: a sequence of `update`s
    /// is indistinguishable from a single `update` over their concatenation.
    /// So as long as the concatenated byte image is unchanged, the transcript
    /// state -- and therefore every downstream challenge and every proof in
    /// the repo -- is BIT-IDENTICAL to the per-record loop this replaces. That
    /// equivalence is pinned by `batched_absorb_matches_per_element` across
    /// the block and parallel-threshold boundaries, and by the whole-model
    /// gates, which would fail on any drift.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_records<T: Sync>(
        &mut self,
        items: &[T],
        width: usize,
        encode: impl Fn(&T, &mut [u8]) + Sync,
    ) {
        self.absorb_records_blocked(items, width, absorb_block_bytes(), encode)
    }

    /// [`Transcript::absorb_records`] with the staging block size named, so a
    /// gate can sweep it. The block size is a TUNING parameter and must not be
    /// observable in the image — `the_block_size_does_not_move_the_image`.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    fn absorb_records_blocked<T: Sync>(
        &mut self,
        items: &[T],
        width: usize,
        block_bytes: usize,
        encode: impl Fn(&T, &mut [u8]) + Sync,
    ) {
        if items.is_empty() || width == 0 {
            return;
        }
        #[cfg(feature = "fs_trace")]
        crate::fs_trace::absorb(self.id, "records", std::panic::Location::caller(), items.len() * width);
        // M0-A metering (see `absorb_bytes`): count the whole encode+hash of the
        // bulk primitive, since the encode is part of what a reveal costs.
        let _meter = crate::profile::enabled().then(std::time::Instant::now);
        let _n_bytes = (items.len() * width) as u64;
        struct Meter(Option<std::time::Instant>, u64);
        impl Drop for Meter {
            fn drop(&mut self) {
                if let Some(t) = self.0 {
                    crate::profile::add_hash(t.elapsed().as_nanos() as u64, self.1);
                }
            }
        }
        let _meter = Meter(_meter, _n_bytes);
        // …and the profile LEAF for the same span (`fs.absorb_bulk` /
        // `nfs.absorb_bulk`). Declared AFTER `_meter` so it is dropped BEFORE it
        // and therefore strictly contains no part of the meter's own work.
        let _fs = crate::profile::fs_scope(crate::profile::FsOp::Bulk);
        // Tiny absorbs are the common case by CALL count -- every sumcheck
        // round absorbs a degree-2/3 round polynomial -- so keep them off the
        // heap entirely.
        if items.len() * width <= SMALL_ABSORB_BYTES {
            let mut small = [0u8; SMALL_ABSORB_BYTES];
            let used = &mut small[..width * items.len()];
            for (e, out) in items.iter().zip(used.chunks_exact_mut(width)) {
                encode(e, out);
            }
            self.state.absorb(&*used);
            return;
        }
        // THE FILL IS SERIAL, AND IT IS NOT OVERLAPPED WITH THE HASH.
        //
        // It used to be neither: the block was filled with `par_chunks_mut` at a
        // 512-record grain, double-buffered one block ahead, and run against the
        // Sha256 under a per-block `rayon::join`. That looks free on a laptop
        // with idle cores — and it is, in WALL. It is not free in CORE-SECONDS,
        // which is the only currency a box with no spare cores can pay in.
        // Measured on a 22-thread laptop at the live lookup shape (2^25 indices
        // at width 4 = 134 MB, `lookup_absorb_caller_pool_ab`, best of 5):
        //
        //   par fill + join   173 ms wall   0.87 core-s   (core/wall 5.0)
        //   serial fill       102 ms wall   0.17 core-s   (core/wall 1.7)
        //
        // The Sha256 floor for that image is ~0.12 core-s, so the old form spent
        // 7x the useful work and the new one spends 1.4x. The waste is rayon
        // fan-out: the pool is woken and put back to sleep once per 512 KiB
        // block — 256 times for one lookup perm — and raising the grain to
        // 32768 records recovers only half of it (0.39 core-s), because the cost
        // is entering the pool at all, not the number of work items in it. On the
        // box `arg.lookup_absorb` runs at core/wall = 1.58: there are no idle
        // cores there, so every one of those wasted core-seconds is wall.
        //
        // Losing the overlap costs nothing here because the encode is far faster
        // than the hash it was hiding behind (measured: the whole serial-fill
        // absorb still runs at 1.3 GB/s against a 1.1 GB/s one-core Sha256
        // floor). If an encode is ever added that is NOT, put the parallelism
        // back for that encode, not for all of them.
        let per_block = (block_bytes / width).max(1);
        let mut buf = vec![0u8; width * per_block.min(items.len())];
        for block in items.chunks(per_block) {
            let used = &mut buf[..width * block.len()];
            for (e, out) in block.iter().zip(used.chunks_exact_mut(width)) {
                encode(e, out);
            }
            self.state.absorb(&*used);
        }
    }

    /// Absorb indices as little-endian `u64` records -- byte-for-byte the
    /// encoding the index reveals in this repo build by hand
    /// (`perm.iter().flat_map(|p| (*p as u64).to_le_bytes()).collect()`), but
    /// without the reallocating `flat_map` collect.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_indices(&mut self, items: &[usize]) {
        self.absorb_records(items, 8, |p: &usize, out| out.copy_from_slice(&(*p as u64).to_le_bytes()));
    }

    /// [`Transcript::absorb_indices`] at **`width` BYTES per index** — the
    /// packed encoding for a reveal into a table small enough not to need eight.
    ///
    /// # Why, and what it is worth
    ///
    /// The lookup permutation is `arg.lookup`, the one reveal family the
    /// 2026-08-19 compaction round did not touch: one index per MLP activation,
    /// so `L·S·d_ff` of them — **4.00 GiB at L=16, seq 4096**, 3.5 % of the
    /// Fiat-Shamir image — every one of them an index into a table with far
    /// fewer than `2^64` entries, carried in a little-endian `u64`. The reveal
    /// image is MEASURED linear in `N` (`SUBLINEAR_REVEAL_SPIKE.md` §7: fitted
    /// exponent 0.998, R² 0.980), so a per-element encoding win on a reveal
    /// family is real and does not wash out with scale. The factor is `8/width`:
    /// **8× at an fp8-binned alphabet (256 entries), 4× at a bf16 one, 2× at the
    /// worst case this repo's own projection assumes** (every one of `s·d_ff`
    /// gate values distinct — `resident::mlp::sound::reveal_projection`).
    ///
    /// # It REFUSES rather than wraps
    ///
    /// An index that does not fit in `width` bytes has no encoding here, and
    /// truncating one would let two different permutations share a transcript
    /// image — which is the whole security property of a reveal. So this
    /// asserts, in every profile. It cannot fire from a verifier:
    /// [`crate::lookup::absorb_perm`] derives `width` from the table length and
    /// every verifier range-checks `perm[i] < table.inputs.len()` BEFORE
    /// absorbing.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_indices_packed(&mut self, items: &[usize], width: usize) {
        assert!((1..=8).contains(&width), "index width must be 1..=8 bytes, got {width}");
        let cap: u128 = (1u128 << (8 * width)) - 1;
        assert!(
            items.par_iter().all(|&p| (p as u128) <= cap),
            "absorb_indices_packed: an index past {width} bytes MUST NOT be truncated -- two \
             different perms would share a transcript image"
        );
        // EVERY width gets a CONSTANT-width encoder. With `width` a captured
        // runtime value the write is `copy_from_slice` of a dynamic length — a
        // `memcpy` CALL over a stack-spilled `[u8; 8]`, per record, which the
        // compiler cannot fold; with it a constant, it is `width` stores. That
        // was 1.4x on the SAME byte volume when the staging fill was parallel
        // and hid it (`absorb_rate_diagnosis`); now that the fill is serial
        // (`absorb_records_blocked`) the encode is ON the critical path and the
        // odd widths — 3 is live, a dedup SiLU table between 2^16 and 2^24
        // entries — measured 0.63 GB/s against 1.14 GB/s for a static arm.
        // Little-endian truncation to `W` bytes IS the cast to the `W`-byte
        // integer, so the image is unchanged for every width — pinned by
        // `packed_index_widths_all_agree_with_the_generic_encoder`.
        match width {
            1 => self.absorb_packed::<1>(items),
            2 => self.absorb_packed::<2>(items),
            3 => self.absorb_packed::<3>(items),
            4 => self.absorb_packed::<4>(items),
            5 => self.absorb_packed::<5>(items),
            6 => self.absorb_packed::<6>(items),
            7 => self.absorb_packed::<7>(items),
            _ => self.absorb_packed::<8>(items),
        }
    }

    /// [`Transcript::absorb_indices_packed`] with the width a CONSTANT, so the
    /// per-record write is `W` stores and not a `memcpy` call.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    fn absorb_packed<const W: usize>(&mut self, items: &[usize]) {
        self.absorb_records(items, W, |p: &usize, out| {
            let le = (*p as u64).to_le_bytes();
            out.copy_from_slice(&le[..W]);
        });
    }

    /// As [`Transcript::absorb_indices`], for reveals already held as `u64`
    /// (LogUp multiplicities, digit vectors).
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_u64s(&mut self, items: &[u64]) {
        self.absorb_records(items, 8, |v: &u64, out| out.copy_from_slice(&v.to_le_bytes()));
    }

    /// [`Transcript::absorb_u64s`] for a SIGNED reveal (the wide-exp mask
    /// residual `rho`), little-endian two's complement.
    ///
    /// Two's complement is injective over `i64` and agrees byte for byte with
    /// [`Transcript::absorb_u64s`] on every non-negative value, so a site that
    /// carries no mask (`stark::wide_exp_ext::exp_denominators`'s callers) keeps
    /// its Fiat-Shamir image exactly. Records, not a temporary `Vec<u64>`: the
    /// vectors here are `O(s²)` per head.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_i64s(&mut self, items: &[i64]) {
        self.absorb_records(items, 8, |v: &i64, out| out.copy_from_slice(&v.to_le_bytes()));
    }

    /// **PROTOTYPE, NO CALLERS YET.** Bind a bulk blob to the transcript via a
    /// PARALLEL Keccak-256 tree hash instead of streaming it through the serial
    /// Sha256 state.
    ///
    /// # Why
    ///
    /// The transcript does not need to *stream* a reveal, it needs to *bind*
    /// it. [`Transcript::absorb_records`] streams: it is already at the serial
    /// Sha256 floor (measured 1.3-1.7 GB/s single core, see
    /// `bulk_hash_throughput_bench`), so a multi-GB reveal is a wall no amount
    /// of staging can move. Tree-hashing the blob is embarrassingly parallel;
    /// only the 32-byte root then enters the serial state.
    ///
    /// # READ THIS BEFORE ADOPTING IT: what the measurement actually said
    ///
    /// Two results from `bulk_hash_throughput_bench` that cut against the
    /// obvious reading of this primitive.
    ///
    /// 1. **The big blob this was designed for is already tree-hashed.** The
    ///    22.35 GB/step master↔fp8 tie does NOT stream through this transcript:
    ///    `cast::absorb_revealed_cpu` has long fanned it out over a parallel
    ///    SHA-256 chunk tree (2^16 records per leaf) and absorbs only the leaf
    ///    digests. Measured ~10 GB/s on a 22-thread laptop, i.e. ~2.2 s/step,
    ///    not the ~11 s a serial stream would cost. So the speed argument for
    ///    this primitive is ALREADY BANKED there. What that path lacks, and what
    ///    this one adds, is the *framing*: it absorbs bare 32-byte digests with
    ///    no domain tag and no length/chunk-size framing.
    /// 2. **Keccak-256 is ~4x slower than SHA-256 per core on x86.** Measured
    ///    0.33-0.42 GB/s vs 1.3-1.7 GB/s, because `sha2` compiles to the `sha_ni`
    ///    hardware rounds this CPU has and Keccak has no equivalent. On the CPU
    ///    the parallel forms land at ~2.4 GB/s (Keccak) vs ~10 GB/s (SHA-256).
    ///    So swapping the cast tie onto a Keccak tree would make the CPU prover
    ///    AND verifier roughly 4x SLOWER on that blob. The GPU rationale below
    ///    is still sound, but it only pays once the hashing is actually on the
    ///    device; whoever adopts this must decide which side they are optimizing.
    ///    The tree construction here is hash-agnostic — pointing it at Sha256 is
    ///    a one-line change if the CPU side is what matters.
    ///
    /// # This is a PROTOCOL CHANGE, not an optimization
    ///
    /// The absorbed byte image differs from [`Transcript::absorb_records`], so
    /// every challenge — and every proof fingerprint — moves. Prover and
    /// verifier must adopt it together, per call site. That is why nothing
    /// calls it yet.
    ///
    /// # Soundness
    ///
    /// * **Domain separation.** The absorb emits [`BULK_DIGEST_TAG`] before the
    ///   framing and the root, so the image can never be confused with a raw
    ///   `absorb_bytes` of the same 32 bytes, nor with a raw absorb of the blob.
    ///   Note what this does and does not buy: the transcript is a byte stream,
    ///   so the guarantee is that *this* absorb's image is uniquely tagged and
    ///   self-delimiting — it is not a defence against a caller that absorbs
    ///   attacker-chosen unframed bytes elsewhere in the protocol.
    /// * **Explicit length framing.** `blob.len()` and `chunk_bytes` are both
    ///   absorbed as LE `u64` *before* the root. Two different blobs therefore
    ///   cannot be framed to the same transcript image by re-chunking: the tree
    ///   SHAPE (leaf count, and which digests are leaves vs internal nodes) is a
    ///   function of the two framed numbers alone, so there is no leaf/node
    ///   confusion to exploit and no need for per-level tag bytes. This is what
    ///   lets the internal node be exactly `Keccak(left || right)` — see below.
    /// * **Determinism.** Chunking is by fixed byte count from offset 0, and the
    ///   tree is built level by level over an ordered `Vec`; rayon only maps over
    ///   an already-fixed index space. The root is independent of thread count
    ///   and of scheduling (`bulk_root_is_thread_count_independent`).
    /// * **Collision resistance** is inherited from Keccak-256: a transcript
    ///   collision on two distinct blobs of the same framed length requires a
    ///   Keccak collision at some tree level.
    ///
    /// # Why Keccak-256 and not Blake3 / Poseidon
    ///
    /// `cuda/keccak_merkle.cu` already ships a hardware-validated GPU Keccak
    /// Merkle kernel (GPU root == CPU root, bit-exact) used by the Ligero PCS.
    /// The leaf and node preimages here are deliberately the SAME shapes that
    /// kernel already computes — a leaf is `Keccak(chunk)` (cf.
    /// `keccak256_col`, a streamed sponge over a contiguous run) and an internal
    /// node is `Keccak(left || right)` with NO tag byte (exactly
    /// `merge_kernel`'s 64-byte preimage). So this tree can move to the GPU with
    /// no new primitive and no new soundness surface. Poseidon is explicitly
    /// rejected: it is cheap inside a circuit and ~an order of magnitude slower
    /// natively, and nothing here hashes inside a proof.
    ///
    /// # Panics
    ///
    /// If `chunk_bytes` is not a power of two `>= 1024` — see
    /// [`bulk_keccak_root`].
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_bulk_digest_chunked(&mut self, blob: &[u8], chunk_bytes: usize) {
        #[cfg(feature = "fs_trace")]
        crate::fs_trace::absorb(self.id, "bulk_digest", std::panic::Location::caller(), 24 + 8 + 8 + 32);
        let root = bulk_keccak_root(blob, chunk_bytes);
        self.state.absorb(BULK_DIGEST_TAG);
        self.state.absorb(&(blob.len() as u64).to_le_bytes());
        self.state.absorb(&(chunk_bytes as u64).to_le_bytes());
        self.state.absorb(&root);
    }

    /// [`Transcript::absorb_bulk_digest_chunked`] at the default
    /// [`BULK_CHUNK_BYTES`] granularity.
    #[cfg_attr(feature = "fs_trace", track_caller)]
    pub fn absorb_bulk_digest(&mut self, blob: &[u8]) {
        self.absorb_bulk_digest_chunked(blob, BULK_CHUNK_BYTES);
    }

    /// **THE CANONICAL FIAT–SHAMIR FINGERPRINT.** The SHA-256 image of every
    /// byte absorbed so far, in order.
    ///
    /// READ-ONLY: the state is cloned before finalizing, so unlike
    /// [`Transcript::challenge_field_element`] this cannot perturb any
    /// challenge and is safe to call at any point — including mid-protocol.
    /// Taken at the END of a completed proof it is a collision-resistant
    /// summary of the whole FS record AND of the order it was assembled in:
    /// change a byte, drop an absorb, reorder two absorbs, and it moves.
    ///
    /// This is what the golden gate
    /// (`resident::model::sound::tests::fs_transcript_fingerprint_golden`) pins.
    pub fn digest(&self) -> [u8; 32] {
        self.state.digest()
    }

    /// Derive a pseudorandom field element from the current transcript
    /// state, then fold the derived digest back in so the *next* challenge
    /// differs even if nothing new is absorbed in between.
    /// One squeeze with `k` base coordinates (spec v1.3 item 2 shape on this
    /// SHA-256 chain): `s` = the state digest, coordinate `i` =
    /// `LE256(SHA-256(SQUEEZE_COORDS_TAG || s || u32 i)) mod p`, then 1 ratchet
    /// with `s`. Only the `field_k3` challenge calls it.
    #[track_caller]
    pub fn squeeze_coords<F: PrimeField>(&mut self, k: u32) -> Vec<F> {
        if k != 3 {
            refuse_base_field_challenge("squeeze_coords with a count other than 3");
        }
        let _g = crate::profile::fs_scope(crate::profile::FsOp::Challenge);
        let s = self.state.digest();
        #[cfg(feature = "fs_trace")]
        crate::fs_trace::squeeze(self.id, "squeeze_coords", std::panic::Location::caller(), k, &s);
        let out = (0..k)
            .map(|i| {
                let mut h = Sha256::new();
                h.update(SQUEEZE_COORDS_TAG);
                h.update(s);
                h.update(i.to_le_bytes());
                from_digest::<F>(&h.finalize().into())
            })
            .collect();
        self.state.absorb(&s);
        out
    }

    #[track_caller]
    pub fn challenge_field_element<F: PrimeField>(&mut self) -> F {
        refuse_base_field_challenge("challenge_field_element");
        // Keyed `fs.challenge` / `nfs.challenge`. By CALL count this is the
        // hottest transcript site in the tree — every sum-check round of every
        // argument draws one — and it is the part that is SEQUENTIAL BY
        // CONSTRUCTION: the challenge depends on the whole prior state, so no
        // amount of hardware can start round `i+1` before round `i` is absorbed.
        // That is why it is worth naming separately from the absorbs.
        let _g = crate::profile::fs_scope(crate::profile::FsOp::Challenge);
        let digest = self.state.digest();
        #[cfg(feature = "fs_trace")]
        crate::fs_trace::squeeze(self.id, "challenge_field_element", std::panic::Location::caller(), 1, &digest);
        self.state.absorb(&digest);
        from_digest::<F>(&digest)
    }
}

/// `LE256(d) mod p` for a challenge. Goldilocks takes the exact fixed-width form `fs::b_from_digest` (equal to
/// `from_le_bytes_mod_order`: `b_from_digest_equals_from_le_bytes_mod_order`); any other field the generic one.
#[inline]
fn from_digest<F: PrimeField>(d: &[u8; 32]) -> F {
    if std::any::TypeId::of::<F>() == std::any::TypeId::of::<crate::goldilocks::Goldilocks>() {
        let b = crate::fasr_next::fs::b_from_digest(d);
        if let Some(f) = (&b as &dyn std::any::Any).downcast_ref::<F>() {
            return *f;
        }
    }
    F::from_le_bytes_mod_order(d)
}

/// Domain-separation tag for [`Transcript::absorb_bulk_digest_chunked`]. Any
/// change to the tree construction below MUST bump the version suffix.
const BULK_DIGEST_TAG: &[u8] = b"zkml.bulk-keccak-tree.v1";

/// Default leaf granularity for [`Transcript::absorb_bulk_digest`]: 1 MiB.
///
/// Chosen so the leaf count stays small (22.35 GB of training reveal is ~21 315
/// leaves, i.e. the tree above the leaves is negligible) while each leaf is far
/// larger than a rayon work item's overhead. It is absorbed explicitly, so it is
/// a protocol parameter, not a tuning knob a prover may vary per proof.
pub const BULK_CHUNK_BYTES: usize = 1 << 20;

/// Minimum (and alignment) for a bulk chunk size. Being `>= 1024` also keeps a
/// leaf preimage from ever being 64 bytes, so a leaf can never be mistaken for
/// an internal node's preimage even without a level tag — belt and braces on
/// top of the shape-determinism argument in
/// [`Transcript::absorb_bulk_digest_chunked`].
const BULK_CHUNK_MIN: usize = 1024;

/// Root of the deterministic Keccak-256 tree over `blob`, split into
/// `chunk_bytes` leaves (the last leaf is short if the length is not a
/// multiple).
///
/// * leaf `i` = `Keccak256(blob[i*c .. min((i+1)*c, len)])`
/// * internal node = `Keccak256(left || right)` — the exact 64-byte preimage of
///   the GPU `merge_kernel`
/// * an odd node at a level is PROMOTED unchanged to the next level (never
///   duplicated: duplication is the classic Merkle malleability footgun, and the
///   leaf count is pinned by the framed length anyway)
/// * the empty blob has zero leaves and root `Keccak256("")`
///
/// The tree shape is a pure function of `(blob.len(), chunk_bytes)`, both of
/// which the caller absorbs; see the soundness notes on
/// [`Transcript::absorb_bulk_digest_chunked`].
///
/// # Panics
/// If `chunk_bytes` is not a power of two `>= BULK_CHUNK_MIN` — a caller-chosen
/// chunk size is part of the statement, so a malformed one is a bug, not a
/// silently-accepted variant.
pub fn bulk_keccak_root(blob: &[u8], chunk_bytes: usize) -> [u8; 32] {
    assert!(
        chunk_bytes >= BULK_CHUNK_MIN && chunk_bytes.is_power_of_two(),
        "bulk chunk size must be a power of two >= {BULK_CHUNK_MIN}, got {chunk_bytes}"
    );
    if blob.is_empty() {
        return Keccak256::new().finalize().into();
    }
    // Level 0: one Keccak per fixed-size chunk, fully data-parallel. The index
    // space is fixed by `chunk_bytes`, so rayon's split points cannot move it.
    let mut level: Vec<[u8; 32]> =
        blob.par_chunks(chunk_bytes).map(|c| Keccak256::digest(c).into()).collect();
    // Levels 1..: pair up left-to-right, promote a lone tail node.
    while level.len() > 1 {
        const PAR_MIN: usize = 256;
        let fold = |p: &[[u8; 32]]| -> [u8; 32] {
            if p.len() == 1 {
                return p[0];
            }
            let mut h = Keccak256::new();
            h.update(p[0]);
            h.update(p[1]);
            h.finalize().into()
        };
        level = if level.len() >= PAR_MIN {
            level.par_chunks(2).map(fold).collect()
        } else {
            level.chunks(2).map(fold).collect()
        };
    }
    level[0]
}

/// Widest canonical encoding we need to stage on the stack for a single
/// element (8 limbs = 512-bit field; bn254 and Goldilocks are 4 and 1).
pub(crate) const MAX_FE_BYTES: usize = 64;

/// Width in bytes of `F`'s canonical little-endian encoding. Constant per
/// field: `BigInt::as_ref()` always yields exactly `NUM_LIMBS` u64 limbs.
#[inline]
pub(crate) const fn fe_bytes<F: PrimeField>() -> usize {
    8 * <F::BigInt as BigInteger>::NUM_LIMBS
}

/// The exact byte image the per-element absorb emitted for `e`, written into a
/// caller-provided slice instead of a freshly heap-allocated `Vec`.
#[inline]
pub(crate) fn encode_fe<F: PrimeField>(e: &F, out: &mut [u8]) {
    debug_assert_eq!(out.len(), fe_bytes::<F>());
    for (limb, dst) in e.into_bigint().as_ref().iter().zip(out.chunks_exact_mut(8)) {
        dst.copy_from_slice(&limb.to_le_bytes());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks;
    use ark_bn254::Fr;

    /// **Literal transcription of the RETIRED parallel staging body** — the
    /// `absorb_records_blocked` loop as it stood before 2026-08-26: a
    /// `par_chunks_mut` fill at [`ABSORB_GRAIN`] above [`ABSORB_PAR_MIN`],
    /// double-buffered one block ahead, run against the Sha256 under a per-block
    /// `rayon::join`. Character for character except that it writes into a bare
    /// `Sha256` instead of a `Transcript`, and it has no metering.
    ///
    /// The current serial fill must produce the SAME byte image, and the same
    /// image at every block size, or every challenge in the repo moves.
    fn legacy_staged_absorb<T: Sync>(
        state: &mut Sha256,
        items: &[T],
        width: usize,
        block_bytes: usize,
        encode: impl Fn(&T, &mut [u8]) + Sync,
    ) {
        if items.is_empty() || width == 0 {
            return;
        }
        if items.len() * width <= SMALL_ABSORB_BYTES {
            let mut small = [0u8; SMALL_ABSORB_BYTES];
            let used = &mut small[..width * items.len()];
            for (e, out) in items.iter().zip(used.chunks_exact_mut(width)) {
                encode(e, out);
            }
            state.update(&*used);
            return;
        }
        let fill = |dst: &mut [u8], src: &[T]| {
            let grain = |(dst, src): (&mut [u8], &[T])| {
                for (e, out) in src.iter().zip(dst.chunks_exact_mut(width)) {
                    encode(e, out);
                }
            };
            if src.len() >= ABSORB_PAR_MIN {
                dst.par_chunks_mut(width * ABSORB_GRAIN)
                    .zip(src.par_chunks(ABSORB_GRAIN))
                    .for_each(grain);
            } else {
                grain((dst, src));
            }
        };
        let per_block = (block_bytes / width).max(1);
        let blocks: Vec<&[T]> = items.chunks(per_block).collect();
        let cap = width * blocks[0].len();
        let mut cur = vec![0u8; cap];
        let mut next = if blocks.len() > 1 { vec![0u8; cap] } else { Vec::new() };
        fill(&mut cur[..cap], blocks[0]);
        for (i, block) in blocks.iter().enumerate() {
            let done = &cur[..width * block.len()];
            match blocks.get(i + 1) {
                Some(ahead) => {
                    let ahead_bytes = &mut next[..width * ahead.len()];
                    rayon::join(|| state.update(done), || fill(ahead_bytes, ahead));
                    std::mem::swap(&mut cur, &mut next);
                }
                None => state.update(done),
            }
        }
    }

    /// The RETIRED `absorb_indices_packed` in full: the old width dispatch
    /// (static arms for 1/2/4/8 only, a dynamic-length `memcpy` for the rest)
    /// over [`legacy_staged_absorb`]. The "before" arm of `staged_absorb_ab`;
    /// the range assert is kept because both arms pay it.
    fn legacy_packed_absorb(state: &mut Sha256, items: &[usize], width: usize) {
        let cap: u128 = (1u128 << (8 * width)) - 1;
        assert!(items.par_iter().all(|&p| (p as u128) <= cap));
        let blk = absorb_block_bytes();
        match width {
            1 => legacy_staged_absorb(state, items, 1, blk, |p: &usize, out| out[0] = *p as u8),
            2 => legacy_staged_absorb(state, items, 2, blk, |p: &usize, out| {
                out.copy_from_slice(&(*p as u16).to_le_bytes())
            }),
            4 => legacy_staged_absorb(state, items, 4, blk, |p: &usize, out| {
                out.copy_from_slice(&(*p as u32).to_le_bytes())
            }),
            8 => legacy_staged_absorb(state, items, 8, blk, |p: &usize, out| {
                out.copy_from_slice(&(*p as u64).to_le_bytes())
            }),
            w => legacy_staged_absorb(state, items, w, blk, |p: &usize, out| {
                out.copy_from_slice(&(*p as u64).to_le_bytes()[..w])
            }),
        }
    }

    /// A NON-UNIFORM, NON-IDENTITY permutation into a `table_len`-entry table.
    /// An identity or uniform fixture cannot see an ordering bug: every block
    /// would carry the same bytes and a swapped, dropped or duplicated record
    /// would hash to the same image. This one walks the table with an odd
    /// stride and then perturbs, so consecutive records differ in every byte
    /// lane and no two blocks are translates of one another.
    fn nonuniform_perm(n: usize, table_len: usize) -> Vec<usize> {
        (0..n)
            .map(|i| {
                let a = i.wrapping_mul(2_654_435_761) ^ (i >> 3).wrapping_mul(0x9E37_79B9);
                (a ^ (a >> 11)) % table_len
            })
            .collect()
    }

    /// **THE GATE for the serial staging fill.** The current
    /// `absorb_records_blocked` must be byte-identical to
    /// [`legacy_staged_absorb`] — the parallel, double-buffered, `rayon::join`ed
    /// body it replaced — at every size that straddles a block boundary, at
    /// every index width the lookup reveal can pick (including the odd widths
    /// that take the dynamic-length encoder), and at every staging block size,
    /// on a permutation that is neither the identity nor uniform.
    #[test]
    fn serial_staging_matches_the_parallel_staged_body() {
        for width in [1usize, 2, 3, 4, 5, 8] {
            for block_bytes in [4096usize, 1 << 19, 1 << 22] {
                let per_block = (block_bytes / width).max(1);
                // Sizes that land inside, exactly on, and just past a block
                // boundary, plus the small-absorb and parallel thresholds.
                for n in [
                    0usize,
                    1,
                    7,
                    SMALL_ABSORB_BYTES / width,
                    SMALL_ABSORB_BYTES / width + 1,
                    ABSORB_PAR_MIN - 1,
                    ABSORB_PAR_MIN + 1,
                    per_block - 1,
                    per_block,
                    per_block + 1,
                    2 * per_block,
                    2 * per_block + 137,
                ] {
                    let table_len = 1usize << (8 * width).min(20);
                    let perm = nonuniform_perm(n, table_len);
                    let enc = |p: &usize, out: &mut [u8]| {
                        out.copy_from_slice(&(*p as u64).to_le_bytes()[..width])
                    };
                    let mut t = Transcript::new(b"stage-ab");
                    t.absorb_records_blocked(&perm, width, block_bytes, enc);
                    let mut old = Sha256::new();
                    old.update(b"stage-ab");
                    #[cfg(feature = "field_k3")]
                    old.update(FIELD_K3_FRAME);
                    legacy_staged_absorb(&mut old, &perm, width, block_bytes, enc);
                    assert_eq!(
                        t.digest(),
                        <[u8; 32]>::from(old.finalize()),
                        "serial staging drifted from the parallel body at \
                         width={width} block_bytes={block_bytes} n={n}"
                    );
                }
            }
        }
        // …and through the production entry point, at the live lookup shape
        // (one 2^20 slice of it), for each width `perm_index_bytes` can return.
        for table_len in [256usize, 4096, 1 << 20, 1 << 25] {
            let width = crate::lookup::perm_index_bytes(table_len);
            let perm = nonuniform_perm(1 << 20, table_len);
            let mut t = Transcript::new(b"stage-ab");
            crate::lookup::absorb_perm(&mut t, &perm, table_len);
            let mut old = Sha256::new();
            old.update(b"stage-ab");
            #[cfg(feature = "field_k3")]
            old.update(FIELD_K3_FRAME);
            legacy_staged_absorb(&mut old, &[table_len as u64], 8, absorb_block_bytes(), |v: &u64, out| {
                out.copy_from_slice(&v.to_le_bytes())
            });
            legacy_staged_absorb(&mut old, &perm, width, absorb_block_bytes(), |p: &usize, out| {
                out.copy_from_slice(&(*p as u64).to_le_bytes()[..width])
            });
            assert_eq!(
                t.digest(),
                <[u8; 32]>::from(old.finalize()),
                "lookup::absorb_perm drifted at table_len={table_len} (width={width})"
            );
        }
    }

    /// Verbatim copy of the pre-optimization primitive: one heap-allocated
    /// `Vec<u8>` and one Sha256 `update` per element.
    fn legacy_absorb_field_elements<F: PrimeField>(t: &mut Transcript, elems: &[F]) {
        for e in elems {
            let mut bytes = Vec::new();
            for limb in e.into_bigint().as_ref() {
                bytes.extend_from_slice(&limb.to_le_bytes());
            }
            t.absorb_bytes(&bytes);
        }
    }

    fn sample<F: PrimeField>(n: usize) -> Vec<F> {
        (0..n)
            .map(|i| {
                // Cover 0, 1, -1 and a spread of wide values so the multi-limb
                // encodings and the Montgomery round-trip are all exercised.
                match i % 4 {
                    0 => F::ZERO,
                    1 => -F::ONE,
                    2 => F::from((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                    _ => -F::from((i as u64).wrapping_mul(0xD1B5_4A32_D192_ED03)),
                }
            })
            .collect()
    }

    /// The blocked/parallel batched absorb must leave the transcript in the
    /// EXACT state the per-element loop did -- otherwise every challenge
    /// downstream moves and every proof in the repo changes. Checked across
    /// the serial/parallel threshold AND the staging-block boundary, on both a
    /// 1-limb (Goldilocks) and a 4-limb (bn254) field.
    #[test]
    fn batched_absorb_matches_per_element() {
        fn check<F: PrimeField>(tag: &str) {
            // Records per staging block at this field's width.
            let blk = ABSORB_BLOCK_BYTES / fe_bytes::<F>();
            let sizes = [
                0usize,
                1,
                2,
                3,
                4,
                7,
                // Straddle the stack/heap boundary for both widths
                // (SMALL_ABSORB_BYTES / 32 for bn254, / 8 for Goldilocks).
                15,
                16,
                17,
                63,
                64,
                65,
                ABSORB_PAR_MIN - 1,
                ABSORB_PAR_MIN,
                ABSORB_PAR_MIN + 3,
                8192,
                blk - 1,
                blk,
                blk + 1,
                2 * blk + ABSORB_PAR_MIN - 1,
            ];
            for n in sizes {
                let elems: Vec<F> = sample(n);
                let mut t_new = Transcript::new(b"absorb-ab");
                t_new.absorb_field_elements(&elems);
                let mut t_old = Transcript::new(b"absorb-ab");
                legacy_absorb_field_elements(&mut t_old, &elems);
                assert_eq!(
                    t_new.digest(),
                    t_old.digest(),
                    "{tag}: batched absorb changed the transcript state at n={n}"
                );
                // ...and the transcripts stay in lockstep afterwards.
                assert_eq!(
                    t_new.challenge_field_element::<F>(),
                    t_old.challenge_field_element::<F>(),
                    "{tag}: challenge diverged at n={n}"
                );
            }
        }
        check::<Goldilocks>("goldilocks");
        check::<Fr>("bn254");
    }

    /// **Issue #121 gate.** A whole message absorbed in ONE call must leave the
    /// transcript exactly where the per-element loop it replaces left it — same
    /// bytes, same order, no framing. Base field: `absorb_field_elements` vs a
    /// loop of `absorb_field_element`. Extension: `absorb_ext_slice` vs the
    /// `for x in xs { absorb_field_elements(&crate::goldilocks::ext_coords(&x)) }` loop the call
    /// sites used. State AND the next squeezed challenge must agree.
    #[test]
    fn bulk_absorb_is_the_per_element_absorb_byte_for_byte() {
        use crate::goldilocks::Ext;
        for n in [0usize, 1, 2, 7, 1 << 10, 1 << 14] {
            let base: Vec<Goldilocks> = sample(n);
            let mut bulk = Transcript::new(b"bulk-gate");
            bulk.absorb_field_elements(&base);
            let mut each = Transcript::new(b"bulk-gate");
            for x in &base {
                each.absorb_field_element(x);
            }
            assert_eq!(bulk.digest(), each.digest(), "base: state drifted at n={n}");
            assert_eq!(
                bulk.challenge_field_element::<Goldilocks>(),
                each.challenge_field_element::<Goldilocks>(),
                "base: challenge drifted at n={n}"
            );

            let other: Vec<Goldilocks> = sample(n + 3);
            let ext: Vec<Ext> = base
                .iter()
                .zip(other.iter().rev())
                .map(|(&c0, &c1)| crate::goldilocks::ext_from_coords(core::array::from_fn(|i| [c0, c1, c0 + c1][i])))
                .collect();
            let mut bulk = Transcript::new(b"bulk-gate-ext");
            bulk.absorb_ext_slice(&ext);
            let mut each = Transcript::new(b"bulk-gate-ext");
            for x in &ext {
                #[cfg(not(feature = "field_k3"))]
                each.absorb_field_elements(&[x.c0, x.c1]);
                #[cfg(feature = "field_k3")]
                each.absorb_field_elements(&[x.c0, x.c1, x.c2]);
            }
            assert_eq!(bulk.digest(), each.digest(), "ext: state drifted at n={n}");
            assert_eq!(
                bulk.challenge_field_element::<Goldilocks>(),
                each.challenge_field_element::<Goldilocks>(),
                "ext: challenge drifted at n={n}"
            );
        }
    }

    /// **Issue #121 A/B** — the per-element GF(p²) loop vs `absorb_ext_slice`,
    /// in-process, ALTERNATING, min of 5, at the Ligero opening-row length the
    /// reference prove sees (~2^13 elements: 458 M `nfs.absorb_bulk` calls over
    /// 51 000 `open.absorb`), profile OFF (production wall) and ON (the bucket,
    /// keyed inside `open.absorb` exactly as `hash_pcs` keys it).
    /// `cargo test --release -p zkml-reduction --lib absorb_ext_slice_ab -- --ignored --nocapture`
    #[test]
    #[ignore = "bench"]
    fn absorb_ext_slice_ab() {
        use crate::goldilocks::Ext;
        use std::time::{Duration, Instant};
        const N: usize = 1 << 13;
        const OPENS: usize = 200;
        let a: Vec<Goldilocks> = sample(N);
        let v: Vec<Ext> = a
            .iter()
            .rev()
            .zip(&a)
            .map(|(&c0, &c1)| crate::goldilocks::ext_from_coords(core::array::from_fn(|i| [c0, c1, c0][i])))
            .collect();
        let old = |t: &mut Transcript| {
            for e in &v {
                t.absorb_field_elements(&crate::goldilocks::ext_coords(&e));
            }
        };
        let new = |t: &mut Transcript| t.absorb_ext_slice(&v);
        for on in [false, true] {
            crate::profile::set_enabled(on);
            let (mut best_old, mut best_new) = (Duration::MAX, Duration::MAX);
            for _ in 0..5 {
                for (arm, best) in [(0, &mut best_old), (1, &mut best_new)] {
                    let mut t = Transcript::new(b"ab");
                    let t0 = Instant::now();
                    for _ in 0..OPENS {
                        crate::profile::timed("open.absorb", || if arm == 0 { old(&mut t) } else { new(&mut t) });
                    }
                    std::hint::black_box(t.digest());
                    *best = (*best).min(t0.elapsed());
                }
            }
            let per = |d: Duration| d.as_secs_f64() * 1e6 / OPENS as f64;
            println!(
                "profile={on}: per opening (2^13 GF(p^2)) old {:.1} us, new {:.1} us; old/new = {:.2} (old slower)",
                per(best_old),
                per(best_new),
                best_old.as_secs_f64() / best_new.as_secs_f64()
            );
        }
        crate::profile::set_enabled(false);
    }

    /// The single-element absorb switched from a heap `Vec` to a stack buffer;
    /// it must emit the same bytes, and must agree with the bulk form.
    #[test]
    fn single_absorb_matches_per_element_and_bulk() {
        fn check<F: PrimeField>(tag: &str) {
            let elems: Vec<F> = sample(5);
            let mut t_single = Transcript::new(b"absorb-one");
            for e in &elems {
                t_single.absorb_field_element(e);
            }
            let mut t_bulk = Transcript::new(b"absorb-one");
            t_bulk.absorb_field_elements(&elems);
            let mut t_old = Transcript::new(b"absorb-one");
            legacy_absorb_field_elements(&mut t_old, &elems);
            let d = t_old.digest();
            assert_eq!(t_single.digest(), d, "{tag}: single-element absorb drifted");
            assert_eq!(t_bulk.digest(), d, "{tag}: bulk absorb drifted");
        }
        check::<Goldilocks>("goldilocks");
        check::<Fr>("bn254");
    }

    /// `absorb_records` / `absorb_indices` must reproduce, byte for byte, the
    /// hand-rolled `flat_map(..to_le_bytes()).collect()` + one `absorb_bytes`
    /// that the index/digit reveals used, and the per-row `absorb_bytes` loop
    /// the wide-exp digit reveal used -- at every size, including across the
    /// staging-block boundary.
    #[test]
    fn absorb_records_matches_hand_rolled_encodings() {
        // Index reveals (lookup perms, `arg.lookup_absorb`): one flat buffer.
        for n in [0usize, 1, 7, 64, ABSORB_PAR_MIN, ABSORB_BLOCK_BYTES / 8 + 5, 1 << 18] {
            let perm: Vec<usize> = (0..n).map(|i| i.wrapping_mul(2_654_435_761) % 4096).collect();
            let mut t_new = Transcript::new(b"rec-ab");
            t_new.absorb_indices(&perm);
            let mut t_old = Transcript::new(b"rec-ab");
            t_old.absorb_bytes(&perm.iter().flat_map(|p| (*p as u64).to_le_bytes()).collect::<Vec<_>>());
            assert_eq!(
                t_new.digest(),
                t_old.digest(),
                "absorb_indices drifted at n={n}"
            );
        }
        // Digit reveals (wide_exp): one `absorb_bytes` PER ROW previously.
        for digits_per_row in [1usize, 8] {
            for n in [0usize, 1, 7, ABSORB_PAR_MIN, ABSORB_BLOCK_BYTES / 8 + 5] {
                let rows: Vec<Vec<u64>> = (0..n)
                    .map(|i| (0..digits_per_row).map(|d| (i * 31 + d) as u64).collect())
                    .collect();
                let w = 8 * digits_per_row;
                let mut t_new = Transcript::new(b"rec-ab");
                t_new.absorb_records(&rows, w, |row: &Vec<u64>, out| {
                    for (d, o) in row.iter().zip(out.chunks_exact_mut(8)) {
                        o.copy_from_slice(&d.to_le_bytes());
                    }
                });
                let mut t_old = Transcript::new(b"rec-ab");
                for row in &rows {
                    t_old.absorb_bytes(&row.iter().flat_map(|d| d.to_le_bytes()).collect::<Vec<_>>());
                }
                assert_eq!(
                    t_new.digest(),
                    t_old.digest(),
                    "absorb_records drifted at {n} rows x {digits_per_row} digits"
                );
            }
        }
    }

    /// **THE IMAGE MUST NOT MOVE.** `ZKML_ABSORB_BLOCK` retunes how the
    /// concatenated byte image is diced into Sha256 `update` calls. Sha256 is a
    /// streaming hash, so it must be invisible — a prover and a verifier running
    /// with different values of the knob must agree, or it is a consensus split,
    /// not a tuning knob.
    #[test]
    fn the_block_size_does_not_move_the_image() {
        let items: Vec<u64> =
            (0..70_000u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();
        for width in [1usize, 4, 8] {
            let want = {
                let mut t = Transcript::new(b"blk");
                t.absorb_records_blocked(&items, width, 1 << 19, |v: &u64, out| {
                    out.copy_from_slice(&v.to_le_bytes()[..width])
                });
                t.digest()
            };
            for block in [4096usize, 1 << 13, 1 << 19, 1 << 23, 1 << 30] {
                let mut t = Transcript::new(b"blk");
                t.absorb_records_blocked(&items, width, block, |v: &u64, out| {
                    out.copy_from_slice(&v.to_le_bytes()[..width])
                });
                assert_eq!(t.digest(), want, "block={block} width={width} moved the image");
            }
        }
    }

    /// **THE IMAGE MUST NOT MOVE.** The constant-width encoders in
    /// [`Transcript::absorb_indices_packed`] must be byte-identical to the
    /// generic `to_le_bytes()[..width]` they specialize, at every width and
    /// across the bulk primitive's thresholds.
    #[test]
    fn packed_index_widths_all_agree_with_the_generic_encoder() {
        for width in 1usize..=8 {
            let cap = if width == 8 { usize::MAX } else { (1usize << (8 * width)) - 1 };
            for n in [0usize, 1, 7, 63, 64, 65, ABSORB_PAR_MIN + 3, ABSORB_BLOCK_BYTES / width + 5] {
                let items: Vec<usize> =
                    (0..n).map(|i| i.wrapping_mul(2_654_435_761) & cap).collect();
                let mut new = Transcript::new(b"packed-ab");
                new.absorb_indices_packed(&items, width);
                let mut old = Transcript::new(b"packed-ab");
                old.absorb_records(&items, width, |p: &usize, out| {
                    out.copy_from_slice(&(*p as u64).to_le_bytes()[..width])
                });
                assert_eq!(new.digest(), old.digest(), "packed image moved at width={width} n={n}");
            }
        }
    }

    /// Before/after for the bulk primitive at reveal-sized element counts.
    /// `cargo test --release --lib absorb_bulk_bench -- --ignored --nocapture`.
    #[test]
    #[ignore = "bench"]
    fn absorb_bulk_bench() {
        // Warm the rayon pool and the allocator so the first size measured is
        // not paying for both.
        {
            let warm: Vec<Goldilocks> = sample(1 << 20);
            let mut t = Transcript::new(b"warm");
            t.absorb_field_elements(&warm);
            legacy_absorb_field_elements(&mut t, &warm[..1 << 16]);
        }
        // Best of REPS runs: the absorb is memory-bandwidth sensitive and a
        // single sample on a shared laptop is dominated by scheduler noise.
        fn best(reps: usize, mut f: impl FnMut()) -> std::time::Duration {
            (0..reps)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed()
                })
                .min()
                .unwrap()
        }
        for log_n in [16usize, 20, 24] {
            let n = 1usize << log_n;
            let elems: Vec<Goldilocks> = sample(n);
            // Floor: hashing the identical byte image, fill already done.
            let mut pre = vec![0u8; n * fe_bytes::<Goldilocks>()];
            for (e, out) in elems.iter().zip(pre.chunks_exact_mut(8)) {
                encode_fe(e, out);
            }
            let reps = if log_n >= 24 { 5 } else { 20 };
            let old = best(reps, || {
                let mut t = Transcript::new(b"bench");
                legacy_absorb_field_elements(&mut t, &elems);
            });
            let new = best(reps, || {
                let mut t = Transcript::new(b"bench");
                t.absorb_field_elements(&elems);
            });
            let hash_only = best(reps, || {
                let mut t = Transcript::new(b"bench");
                t.absorb_bytes(&pre);
            });
            let mut t_old = Transcript::new(b"bench");
            legacy_absorb_field_elements(&mut t_old, &elems);
            let mut t_new = Transcript::new(b"bench");
            t_new.absorb_field_elements(&elems);
            assert_eq!(t_new.digest(), t_old.digest());
            println!(
                "absorb 2^{log_n} Goldilocks: per-element {old:>9.3?}  batched {new:>9.3?}  \
                 ({:.2}x)  [sha256-only floor {hash_only:>9.3?}]",
                old.as_secs_f64() / new.as_secs_f64()
            );
        }
        // Index reveal (lookup perms: `arg.lookup_absorb`).
        for log_n in [20usize, 24] {
            let perm: Vec<usize> = (0..1usize << log_n).map(|i| i.wrapping_mul(2_654_435_761) % 4096).collect();
            let reps = if log_n >= 24 { 5 } else { 20 };
            let old = best(reps, || {
                let mut t = Transcript::new(b"bench");
                t.absorb_bytes(&perm.iter().flat_map(|p| (*p as u64).to_le_bytes()).collect::<Vec<_>>());
            });
            let new = best(reps, || {
                let mut t = Transcript::new(b"bench");
                t.absorb_indices(&perm);
            });
            println!(
                "absorb 2^{log_n} indices: flat_map-collect {old:>9.3?}  batched {new:>9.3?}  ({:.2}x)",
                old.as_secs_f64() / new.as_secs_f64()
            );
        }
        // Hot-by-call-count case: a degree-3 sumcheck round polynomial.
        let poly: Vec<Goldilocks> = sample(4);
        const REPS: usize = 200_000;
        let old = best(5, || {
            let mut t = Transcript::new(b"bench");
            for _ in 0..REPS {
                legacy_absorb_field_elements(&mut t, &poly);
            }
        });
        let new = best(5, || {
            let mut t = Transcript::new(b"bench");
            for _ in 0..REPS {
                t.absorb_field_elements(&poly);
            }
        });
        println!(
            "absorb 4-elem round poly x{REPS}: per-element {old:>9.3?}  batched {new:>9.3?}  ({:.2}x)",
            old.as_secs_f64() / new.as_secs_f64()
        );
    }

    /// DIAGNOSIS (ignored; `cargo test --release -p zkml-reduction --lib
    /// absorb_rate_diagnosis -- --ignored --nocapture`).
    ///
    /// The box profile at L=4 seq 4096 puts `nfs.absorb_bulk` + `nfs.absorb` at
    /// 40.9 s of a 201.8 s PROVE over a 29.9 GB reveal image — ~730 MB/s
    /// aggregate, i.e. HALF a single `sha_ni` core. This separates the
    /// candidates: raw hash floor, the record encode, the per-block
    /// `rayon::join`, and whether the caller is on a rayon worker (where `join`
    /// is inline) or not (where it is a cold latch round-trip).
    #[test]
    #[ignore = "bench"]
    fn absorb_rate_diagnosis() {
        use std::time::Instant;
        const N: usize = 1 << 24; // 16 Mi records
        let u64s: Vec<u64> = (0..N as u64).map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();
        let idx: Vec<usize> = (0..N).map(|i| i & 0xff).collect();
        let bytes8: Vec<u8> = u64s.iter().flat_map(|v| v.to_le_bytes()).collect();

        let go = |tag: &str, nbytes: usize, reps: usize, mut f: &mut dyn FnMut()| {
            let d = (0..reps)
                .map(|_| {
                    let t = Instant::now();
                    f();
                    t.elapsed()
                })
                .min()
                .unwrap();
            println!("  {tag:<44} {:>8.3?}  {:>7.3} GB/s", d, nbytes as f64 / d.as_secs_f64() / 1e9);
        };
        println!("\n--- absorb rate diagnosis ({} rayon threads) ---", rayon::current_num_threads());
        // (0) The floor: one Sha256 over the already-encoded image.
        go("sha256 of pre-encoded image (1 core)", bytes8.len(), 5, &mut || {
            std::hint::black_box::<[u8; 32]>(Sha256::digest(&bytes8).into());
        });
        // (1) The production bulk absorb, called from THIS (non-rayon) thread.
        go("absorb_u64s from main thread", bytes8.len(), 5, &mut || {
            let mut t = Transcript::new(b"d");
            t.absorb_u64s(&u64s);
            std::hint::black_box(t.digest());
        });
        // (2) The SAME call from inside the rayon pool: `rayon::join` is then a
        //     local push instead of an inject+latch round trip.
        go("absorb_u64s from a rayon worker", bytes8.len(), 5, &mut || {
            rayon::scope(|_| {
                let mut t = Transcript::new(b"d");
                t.absorb_u64s(&u64s);
                std::hint::black_box(t.digest());
            });
        });
        // (3) Encode only, no hashing: is the staging fill the cost?
        go("encode only (par fill, no hash)", bytes8.len(), 5, &mut || {
            let mut buf = vec![0u8; N * 8];
            buf.par_chunks_mut(8 * ABSORB_GRAIN)
                .zip(u64s.par_chunks(ABSORB_GRAIN))
                .for_each(|(d, s)| {
                    for (v, o) in s.iter().zip(d.chunks_exact_mut(8)) {
                        o.copy_from_slice(&v.to_le_bytes());
                    }
                });
            std::hint::black_box(buf[0]);
        });
        // (4) The lookup path AT THE LIVE SHAPE: n = s·d_ff = 2^25 per layer.
        let live: Vec<usize> = (0..1usize << 25).map(|i| i & 0xff).collect();
        for w in [1usize, 2, 4, 8] {
            go(&format!("absorb_indices_packed 2^25 width={w}"), (1 << 25) * w, 3, &mut || {
                let mut t = Transcript::new(b"d");
                t.absorb_indices_packed(&live, w);
                std::hint::black_box(t.digest());
            });
        }
        // …and the whole `lookup::absorb_perm` as the prover calls it.
        for tl in [256usize, 1 << 25] {
            let w = crate::lookup::perm_index_bytes(tl);
            let p: Vec<usize> = (0..1usize << 25).map(|i| i % tl).collect();
            go(&format!("lookup::absorb_perm 2^25 table_len={tl} (w={w})"), (1 << 25) * w, 3, &mut || {
                let mut t = Transcript::new(b"d");
                crate::lookup::absorb_perm(&mut t, &p, tl);
                std::hint::black_box(t.digest());
            });
        }
        drop(live);
        drop(idx);
        // (4b) THE FIX, at the live per-layer digest count: `absorb_chunk_digests`
        //      made one 32-byte `absorb_bytes` per digest (164 254 per layer at
        //      L=4 seq 4096) and now makes one bulk absorb.
        crate::profile::set_enabled(true);
        let digests: Vec<[u8; 32]> = (0..164_254).map(|i| [(i % 251) as u8; 32]).collect();
        go("164k digests: per-digest absorb_bytes (OLD)", digests.len() * 32, 3, &mut || {
            let mut t = Transcript::new(b"d");
            for d in &digests {
                t.absorb_bytes(d);
            }
            std::hint::black_box(t.digest());
        });
        go("164k digests: one absorb_records (NEW)", digests.len() * 32, 3, &mut || {
            let mut t = Transcript::new(b"d");
            t.absorb_records(&digests, 32, |d: &[u8; 32], out| out.copy_from_slice(d));
            std::hint::black_box(t.digest());
        });
        crate::profile::set_enabled(false);
        crate::profile::reset();
        drop(digests);
        // (5) The `nfs.absorb` shape: many tiny absorbs, profile OFF then ON.
        let small = [7u8; 32];
        for on in [false, true] {
            crate::profile::set_enabled(on);
            let t = Instant::now();
            let mut tr = Transcript::new(b"d");
            for _ in 0..200_000 {
                tr.absorb_bytes(&small);
            }
            std::hint::black_box(tr.digest());
            let d = t.elapsed();
            println!(
                "  {:<44} {:>8.3?}  {:>7.3} us/call",
                format!("200k x 32B absorb_bytes, profile={on}"),
                d,
                d.as_secs_f64() * 1e6 / 200_000.0
            );
        }
        crate::profile::set_enabled(false);
        // (6) Same, but with the profile on AND rayon workers hammering the
        //     registry mutex — the shape a real prove has.
        crate::profile::set_enabled(true);
        let t = Instant::now();
        rayon::scope(|s| {
            for _ in 0..rayon::current_num_threads() {
                s.spawn(|_| {
                    let mut tr = Transcript::new(b"d");
                    for _ in 0..200_000 {
                        tr.absorb_bytes(&small);
                    }
                    std::hint::black_box(tr.digest());
                });
            }
        });
        let d = t.elapsed();
        println!(
            "  {:<44} {:>8.3?}  {:>7.3} us/call",
            "200k x 32B x all threads, profile=ON",
            d,
            d.as_secs_f64() * 1e6 / 200_000.0
        );
        crate::profile::set_enabled(false);
        crate::profile::reset();
    }

    /// **`arg.lookup_absorb` before/after, alternating in-process.** Arm OLD is
    /// [`legacy_staged_absorb`] (parallel fill, double buffer, per-block
    /// `rayon::join`); arm NEW is the shipped serial fill. Same input, same
    /// process, arms interleaved rep by rep so a load excursion cannot land on
    /// one of them; wall AND core-seconds AND loadavg, because on this leaf wall
    /// is the metric that hid the problem.
    ///
    /// `cargo test --release -p zkml-reduction --lib staged_absorb_ab
    /// -- --ignored --nocapture`
    #[test]
    #[ignore = "bench"]
    fn staged_absorb_ab() {
        const LOG_N: usize = 25; // s·d_ff at seq 4096, i.e. one layer's perm
        const REPS: usize = 5;
        let n = 1usize << LOG_N;
        let loadavg = || {
            std::fs::read_to_string("/proc/loadavg")
                .ok()
                .and_then(|s| s.split_whitespace().next().map(str::to_owned))
                .unwrap_or_else(|| "?".into())
        };
        println!(
            "\n--- staged absorb A/B, 2^{LOG_N} indices ({} rayon threads) ---",
            rayon::current_num_threads()
        );
        // …and 2^57 for the width-8 case, which is what `sub.wexp.absorb` and
        // every field-element reveal look like (8 bytes in, 8 bytes out).
        for table_len in [256usize, 1 << 12, 1 << 20, 1 << 25, 1 << 57] {
            let width = crate::lookup::perm_index_bytes(table_len);
            let perm = nonuniform_perm(n, table_len);
            let bytes = n * width;
            let mut best = [f64::MAX; 2];
            let mut cpu = [0.0f64; 2];
            let mut image: Option<[u8; 32]> = None;
            for _ in 0..REPS {
                for arm in 0..2 {
                    let c0 = crate::profile::process_cpu_secs().unwrap_or(0.0);
                    let s = std::time::Instant::now();
                    let dig: [u8; 32];
                    if arm == 0 {
                        let mut old = Sha256::new();
                        legacy_packed_absorb(&mut old, &perm, width);
                        dig = old.finalize().into();
                    } else {
                        let mut t = Transcript::new(b"");
                        t.absorb_indices_packed(&perm, width);
                        dig = t.digest();
                    }
                    let d = s.elapsed().as_secs_f64();
                    let dc = crate::profile::process_cpu_secs().unwrap_or(0.0) - c0;
                    match image {
                        None => image = Some(dig),
                        // The A/B is worthless if the arms disagree; this is the
                        // same claim `serial_staging_matches_the_parallel_staged_body`
                        // makes, restated at the bench shape.
                        Some(e) => assert_eq!(e, dig, "arm {arm} moved the image"),
                    }
                    if d < best[arm] {
                        best[arm] = d;
                        cpu[arm] = dc;
                    }
                }
            }
            for (arm, tag) in ["OLD par+join", "NEW serial "].iter().enumerate() {
                println!(
                    "  tl={table_len:<9} w={width}  {tag}  {:>7.1} ms  {:>6.3} GB/s  \
                     {:>6.3} core-s (core/wall {:.2})  loadavg {}",
                    best[arm] * 1e3,
                    bytes as f64 / best[arm] / 1e9,
                    cpu[arm],
                    cpu[arm] / best[arm],
                    loadavg()
                );
            }
            println!(
                "  {:>22} wall {:.2}x   core-seconds {:.2}x",
                "-> NEW is",
                best[0] / best[1],
                cpu[0] / cpu[1].max(1e-9)
            );
        }
    }

    // ---------------------------------------------------------------------
    // Bulk Keccak tree (prototype primitive, no callers)
    // ---------------------------------------------------------------------

    /// Deliberately naive, obviously-correct, single-threaded restatement of
    /// [`bulk_keccak_root`]'s spec. If the parallel builder ever drifts from
    /// this, the root moves and every adopting proof breaks.
    fn reference_bulk_root(blob: &[u8], chunk_bytes: usize) -> [u8; 32] {
        if blob.is_empty() {
            return Keccak256::new().finalize().into();
        }
        let mut level: Vec<[u8; 32]> = Vec::new();
        let mut off = 0;
        while off < blob.len() {
            let end = (off + chunk_bytes).min(blob.len());
            level.push(Keccak256::digest(&blob[off..end]).into());
            off = end;
        }
        while level.len() > 1 {
            let mut next = Vec::new();
            let mut i = 0;
            while i < level.len() {
                if i + 1 == level.len() {
                    next.push(level[i]); // promote the lone tail
                } else {
                    let mut h = Keccak256::new();
                    h.update(level[i]);
                    h.update(level[i + 1]);
                    next.push(h.finalize().into());
                }
                i += 2;
            }
            level = next;
        }
        level[0]
    }

    fn blob(n: usize) -> Vec<u8> {
        (0..n).map(|i| (i.wrapping_mul(2_654_435_761) >> 7) as u8).collect()
    }

    /// The parallel tree must equal the spec restated serially, at every size
    /// that straddles a leaf boundary, the odd/even leaf-count split and the
    /// `PAR_MIN` level-parallel threshold.
    #[test]
    fn bulk_root_matches_serial_reference() {
        let c = BULK_CHUNK_MIN;
        for n in [
            0usize, 1, 2, 63, 64, 65, c - 1, c, c + 1, 2 * c, 2 * c + 1, 3 * c, 3 * c - 7, 7 * c + 5,
            // Past PAR_MIN (256) leaves, so the level fold goes parallel.
            300 * c, 511 * c + 13, 512 * c,
        ] {
            let b = blob(n);
            assert_eq!(
                bulk_keccak_root(&b, c),
                reference_bulk_root(&b, c),
                "parallel tree drifted from the serial reference at n={n}"
            );
        }
        // ...and at a second, larger chunk size.
        let b = blob(5 * (1 << 20) + 12345);
        assert_eq!(bulk_keccak_root(&b, BULK_CHUNK_BYTES), reference_bulk_root(&b, BULK_CHUNK_BYTES));
    }

    /// **Soundness requirement**: the chunking, and therefore the root, must not
    /// depend on how rayon happens to schedule the work. Run the same blobs on
    /// explicitly-sized pools (including a 1-thread pool, i.e. the
    /// `RAYON_NUM_THREADS=1` case) and demand a bit-identical root.
    #[test]
    fn bulk_root_is_thread_count_independent() {
        let c = BULK_CHUNK_MIN;
        // Sizes chosen to give odd leaf counts (which exercise promotion) and to
        // cross the level-parallel threshold.
        let blobs: Vec<Vec<u8>> = [3 * c + 1, 300 * c + 7, 513 * c].iter().map(|n| blob(*n)).collect();
        let want: Vec<[u8; 32]> = blobs.iter().map(|b| bulk_keccak_root(b, c)).collect();
        for threads in [1usize, 2, 3, 7, 16] {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let got: Vec<[u8; 32]> = pool.install(|| blobs.iter().map(|b| bulk_keccak_root(b, c)).collect());
            assert_eq!(got, want, "bulk root depends on the rayon thread count (threads={threads})");
        }
    }

    /// **Soundness requirement**: the tagged root absorb must be distinguishable
    /// from a raw absorb of the same 32 root bytes, from a raw absorb of the
    /// blob, and from the streaming `absorb_records` image of the same data.
    #[test]
    fn bulk_digest_absorb_is_domain_separated() {
        let b = blob(4 * BULK_CHUNK_MIN + 9);
        let root = bulk_keccak_root(&b, BULK_CHUNK_MIN);

        let fin = |f: &dyn Fn(&mut Transcript)| {
            let mut t = Transcript::new(b"dom-sep");
            f(&mut t);
            t.digest()
        };
        let tagged = fin(&|t: &mut Transcript| t.absorb_bulk_digest_chunked(&b, BULK_CHUNK_MIN));
        let raw_root = fin(&|t: &mut Transcript| t.absorb_bytes(&root));
        let raw_blob = fin(&|t: &mut Transcript| t.absorb_bytes(&b));
        assert_ne!(tagged, raw_root, "tagged root absorb collides with a raw 32-byte absorb");
        assert_ne!(tagged, raw_blob, "tagged root absorb collides with streaming the blob");
        assert_ne!(raw_root, raw_blob);
    }

    /// **Soundness requirement**: explicit length/chunk framing. Blobs that
    /// differ only in length (a zero-extension), and identical blobs bound at
    /// different chunk sizes, must land on different transcript states — and
    /// two adjacent bulk absorbs must not equal one absorb of the concatenation.
    #[test]
    fn bulk_digest_absorb_is_length_framed() {
        let fin = |f: &dyn Fn(&mut Transcript)| {
            let mut t = Transcript::new(b"framing");
            f(&mut t);
            t.digest()
        };
        // (a) Same prefix, different length.
        let short = blob(3 * BULK_CHUNK_MIN);
        let mut long = short.clone();
        long.extend(std::iter::repeat(0u8).take(BULK_CHUNK_MIN));
        assert_ne!(
            fin(&|t: &mut Transcript| t.absorb_bulk_digest_chunked(&short, BULK_CHUNK_MIN)),
            fin(&|t: &mut Transcript| t.absorb_bulk_digest_chunked(&long, BULK_CHUNK_MIN)),
            "zero-extension is not distinguished: length framing is broken"
        );
        // (b) Same blob, different chunk size => different root AND different image.
        assert_ne!(
            bulk_keccak_root(&long, BULK_CHUNK_MIN),
            bulk_keccak_root(&long, 2 * BULK_CHUNK_MIN),
            "re-chunking left the root unchanged"
        );
        assert_ne!(
            fin(&|t: &mut Transcript| t.absorb_bulk_digest_chunked(&long, BULK_CHUNK_MIN)),
            fin(&|t: &mut Transcript| t.absorb_bulk_digest_chunked(&long, 2 * BULK_CHUNK_MIN)),
            "the chunk size is not framed into the transcript"
        );
        // (c) Splitting one blob into two absorbs must not be re-framable as one.
        let (a, z) = long.split_at(2 * BULK_CHUNK_MIN);
        assert_ne!(
            fin(&|t: &mut Transcript| {
                t.absorb_bulk_digest_chunked(a, BULK_CHUNK_MIN);
                t.absorb_bulk_digest_chunked(z, BULK_CHUNK_MIN);
            }),
            fin(&|t: &mut Transcript| t.absorb_bulk_digest_chunked(&long, BULK_CHUNK_MIN)),
            "two framed absorbs collapsed onto the concatenated one"
        );
    }

    /// Any single-bit change anywhere in the blob must move the root: in the
    /// first leaf, in an interior leaf, and in the short trailing leaf.
    #[test]
    fn bulk_root_binds_every_byte() {
        let c = BULK_CHUNK_MIN;
        let base = blob(3 * c + 17);
        let root = bulk_keccak_root(&base, c);
        for pos in [0usize, c - 1, c, 2 * c + 3, 3 * c, base.len() - 1] {
            let mut m = base.clone();
            m[pos] ^= 1;
            assert_ne!(bulk_keccak_root(&m, c), root, "flipping byte {pos} left the root unchanged");
        }
    }

    /// The chunk size is part of the statement, so a malformed one must abort
    /// rather than silently select a different (unframeable) tree shape.
    #[test]
    #[should_panic(expected = "power of two")]
    fn bulk_root_rejects_a_non_power_of_two_chunk() {
        bulk_keccak_root(&blob(4096), 3000);
    }

    #[test]
    #[should_panic(expected = "power of two")]
    fn bulk_root_rejects_a_tiny_chunk() {
        bulk_keccak_root(&blob(4096), 64);
    }

    /// MEASUREMENT (ignored; `cargo test --release --lib bulk_hash_throughput_bench
    /// -- --ignored --nocapture`).
    ///
    /// Settles the DERIVED claim that the training master↔fp8 tie reveal
    /// (22.35 GB/step, `TRAINING_SOUNDNESS_PLAN.md` §T2) costs ~11 s/step of
    /// pure hashing at the serial-Sha256 transcript floor of ~2 GB/s.
    ///
    /// Measures, on the ACTUAL 18-byte reveal record shape at out-of-cache
    /// sizes: (1) the serial Sha256 stream the transcript state is, (2) the
    /// parallel Keccak tree of [`bulk_keccak_root`], (3) the parallel Sha256
    /// chunk tree the cast reveal ALREADY uses (`cast::absorb_revealed_cpu`,
    /// 2^16 records per leaf) — the production path, and the reason the 11 s
    /// figure needs checking before anything is engineered against it — (4)
    /// single-core Keccak-256, so the per-core hash rate is separable from the
    /// parallel scaling, and (5) a pure parallel read of the same buffer, as the
    /// memory-bandwidth ceiling every tree hash competes with. The buffer fill
    /// is timed separately so it cannot be mistaken for hashing.
    ///
    /// Read the single-core columns first: this box is an Intel Ultra 7 165H
    /// with `sha_ni` (hardware SHA-256 rounds) and NO Keccak acceleration, and a
    /// heterogeneous core mix (P / E / LP-E), so per-core Keccak lands well
    /// under per-core SHA-256 and "22 threads" is not 22 equal threads. Both
    /// facts move with the machine — re-run on the box before deciding.
    #[test]
    #[ignore = "bench"]
    fn bulk_hash_throughput_bench() {
        use std::time::{Duration, Instant};
        /// The training reveal, per optimizer step (TRAINING_SOUNDNESS_PLAN §T2):
        /// 1 241 513 984 padded params x the FP8 tie's record (9 B since the
        /// cast-record compaction; it was 18).
        const STEP_BYTES: f64 = 1_241_513_984.0 * 9.0;
        // T9: these were HARD COPIES (`REC = 18`, `CAST_LEAF_RECORDS = 1 << 16`)
        // of a chunking scheme `cast.rs` had already replaced — `REVEAL_CHUNK`
        // became the adaptive `cast::reveal_chunk_records` (target
        // `REVEAL_CHUNK_TARGET_LEAVES = 1 << 14`) in `8f45bcb`. Bench-only, so a
        // REPORTING defect rather than a soundness one, but the same stale-copy
        // shape. `resident/mlp/sound/tests.rs:1903` shows the pattern used here: alias
        // the real constant, then assert the width it assumes.
        let rec: usize = crate::reveal_record::reveal_record_len::<crate::fp8::Fp8>();
        assert_eq!(rec, 9, "the reveal record width this bench's byte counts assume");


        /// Total CPU seconds this PROCESS has burned (utime+stime over all
        /// threads, `/proc/self/stat` fields 14/15 in clock ticks).
        ///
        /// Wall clock is useless here: this repo is worked by several agents at
        /// once and the box sits at load ~30, so a wall-clock single-core rate
        /// measures the scheduler, not the hash. CPU time does not care how
        /// often the thread was descheduled, so `bytes / cpu_secs` is the real
        /// per-core rate, and `cpu_secs / n_threads` is the wall time the
        /// parallel form WOULD take on an idle box. Residual bias (all in the
        /// pessimistic direction): contention still costs frequency and
        /// last-level cache, and on this hybrid part some work lands on E-cores.
        fn cpu_secs() -> f64 {
            let s = std::fs::read_to_string("/proc/self/stat").unwrap();
            // Field 2 (comm) may contain spaces; split after the closing paren.
            let tail = &s[s.rfind(')').unwrap() + 2..];
            let f: Vec<&str> = tail.split_whitespace().collect();
            let ticks: u64 = f[11].parse::<u64>().unwrap() + f[12].parse::<u64>().unwrap();
            ticks as f64 / 100.0 // USER_HZ = 100 on Linux/x86-64
        }
        /// Best-of-`reps` by WALL time, reporting the CPU time of that same
        /// best run.
        fn best(reps: usize, mut f: impl FnMut()) -> (Duration, f64) {
            (0..reps)
                .map(|_| {
                    let (c0, t) = (cpu_secs(), Instant::now());
                    f();
                    (t.elapsed(), cpu_secs() - c0)
                })
                .min_by_key(|(d, _)| *d)
                .unwrap()
        }
        let wall_gbs = |bytes: usize, r: (Duration, f64)| bytes as f64 / r.0.as_secs_f64() / 1e9;
        // Per-CORE rate: bytes divided by core-seconds consumed.
        let core_gbs = |bytes: usize, r: (Duration, f64)| bytes as f64 / r.1.max(1e-9) / 1e9;

        // Warm the pool and the allocator.
        let _ = bulk_keccak_root(&blob(1 << 22), BULK_CHUNK_BYTES);

        let nthreads = rayon::current_num_threads();

        // --- A. PEAK single-core rate -------------------------------------
        //
        // The structural number, and the only one this contended box can give
        // honestly. Hash a CACHE-RESIDENT 1 MiB chunk thousands of times and
        // keep the single fastest iteration: over that many tries at least one
        // lands on an uninterrupted P-core at full clock, so the result is the
        // hardware's rate rather than the scheduler's. Legitimate because both
        // hashes are COMPUTE-bound, not bandwidth-bound -- the read-bandwidth
        // column below is an order of magnitude above either rate, so being in
        // cache is not what makes this fast.
        // The two hashes are INTERLEAVED across rounds spread over time: on a
        // contended box a single contiguous sampling window can sit in one bad
        // scheduling epoch and slander whichever hash drew it, which is exactly
        // the artefact that makes a hash-choice claim untrustworthy.
        let hot = blob(1 << 20);
        let mut b_sha = Duration::MAX;
        let mut b_kec = Duration::MAX;
        for _round in 0..8 {
            for _ in 0..500 {
                let t = Instant::now();
                std::hint::black_box::<[u8; 32]>(Sha256::digest(&hot).into());
                b_sha = b_sha.min(t.elapsed());
            }
            for _ in 0..250 {
                let t = Instant::now();
                std::hint::black_box::<[u8; 32]>(Keccak256::digest(&hot).into());
                b_kec = b_kec.min(t.elapsed());
            }
        }
        let rate = |d: Duration| hot.len() as f64 / d.as_secs_f64() / 1e9;
        let (peak_sha, peak_kec) = (rate(b_sha), rate(b_kec));
        println!(
            "\nPEAK 1-core hash rate (best of thousands over a 1 MiB resident chunk; \
             load-robust):\n  sha256 {peak_sha:>5.2} GB/s (this CPU has sha_ni)   \
             keccak256 {peak_kec:>5.2} GB/s (no hardware support)   ratio {:.1}x\n  \
             => 22.35 GB on ONE core: sha256 {:>6.2} s, keccak {:>6.2} s\n  \
             => 22.35 GB across {nthreads} threads at PERFECT scaling: sha256 {:>5.2} s, keccak {:>5.2} s",
            peak_sha / peak_kec,
            STEP_BYTES / (peak_sha * 1e9),
            STEP_BYTES / (peak_kec * 1e9),
            STEP_BYTES / (peak_sha * 1e9) / nthreads as f64,
            STEP_BYTES / (peak_kec * 1e9) / nthreads as f64,
        );

        // --- B. SUSTAINED, out-of-cache ------------------------------------
        // The load average is part of the result: an unquiet box moves the WALL
        // columns (which is exactly why the CORE columns exist).
        let loadavg = std::fs::read_to_string("/proc/loadavg").unwrap_or_default();
        println!(
            "\nmachine: {nthreads} rayon threads ({} logical cores); loadavg {}\nrecord shape: {rec} B; \
             training step = {:.2} GB ({:.2} GiB)\n\
             'core' = bytes/CPU-second (load-robust, the real per-core rate); \
             'wall' = observed under whatever load /proc/loadavg reports.\n",
            std::thread::available_parallelism().map(|n| n.get()).unwrap_or(0),
            loadavg.split_whitespace().take(3).collect::<Vec<_>>().join(" "),
            STEP_BYTES / 1e9,
            STEP_BYTES / (1u64 << 30) as f64,
        );
        println!(
            "{:>7} | {:>18} | {:>18} | {:>18} | {:>18} | {:>18}",
            "size", "sha256 1-core", "keccak 1-core", "keccak tree(par)", "sha256 tree(PROD)", "read bandwidth"
        );

        for gib in [1usize, 4] {
            let n_rec = (gib << 30) / rec;
            let n = n_rec * rec;
            // Timed separately: this is the buffer construction, NOT hashing.
            let t0 = Instant::now();
            let mut buf = vec![0u8; n];
            buf.par_chunks_mut(rec).enumerate().for_each(|(i, r)| {
                // Shaped like a real reveal record: sign, target-sign, mag(8),
                // target mantissa(4), target k(4).
                //
                // **TRUNCATED TO `rec`, WHICH IS NOT 18 ANY MORE.** This wrote the
                // full 18-byte shape unconditionally and panicked — `range end
                // index 10 out of range for slice of length 9` — because
                // `reveal_record_len::<Fp8>()` is 9 now: the reveal layer was
                // PACKED (`the_reveal_layer_is_packed_not_padded`) and this bench
                // is `#[ignore]`d, so nothing ever re-ran it. It rotted for
                // exactly as long as it was gated. Only the byte VOLUME matters to
                // a hash rate, so a prefix of the same pattern keeps the record
                // shape honest at whatever width the type currently packs to.
                let mut pat = [0u8; 18];
                let mag = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
                pat[0] = (i & 1) as u8;
                pat[1] = ((i >> 1) & 1) as u8;
                pat[2..10].copy_from_slice(&mag.to_le_bytes());
                pat[10..14].copy_from_slice(&(i as u32).to_le_bytes());
                pat[14..18].copy_from_slice(&((i as u32) >> 3).to_le_bytes());
                let w = r.len().min(pat.len());
                r[..w].copy_from_slice(&pat[..w]);
            });
            let fill = t0.elapsed();
            let reps = if gib >= 4 { 3 } else { 5 };
            // Touch every page once more so no measured run pays a page fault.
            std::hint::black_box(buf.par_chunks(1 << 16).map(|c| c[0] as u64).sum::<u64>());

            // (1) The serial Sha256 the transcript state actually is.
            let ser = best(reps, || {
                let mut t = Transcript::new(b"bulk-bench");
                t.absorb_bytes(&buf);
                std::hint::black_box(t.digest());
            });
            // (1b) Single-core Keccak-256, same blob: the per-core rate, which
            // is what makes the hash choice, independent of core count.
            let kec1 = best(reps, || {
                std::hint::black_box::<[u8; 32]>(Keccak256::digest(&buf).into());
            });
            // (2) The prototype: parallel Keccak tree -> 32-byte root.
            let kec = best(reps, || {
                std::hint::black_box(bulk_keccak_root(&buf, BULK_CHUNK_BYTES));
            });
            // (3) The production cast path: parallel Sha256 chunk tree, one leaf
            // per 2^16 records, all leaf digests streamed into the transcript.
            let shp = best(reps, || {
                let digests: Vec<[u8; 32]> = buf
                    .par_chunks(crate::reveal_record::reveal_chunk_records(buf.len() / rec) * rec)
                    .map(|c| Sha256::digest(c).into())
                    .collect();
                let mut t = Transcript::new(b"bulk-bench");
                for d in &digests {
                    t.absorb_bytes(d);
                }
                std::hint::black_box(t.digest());
            });
            // (4) Memory-bandwidth ceiling: read every byte, hash nothing.
            let rd = best(reps, || {
                let s: u64 = buf.par_chunks(1 << 16).map(|c| c.iter().fold(0u64, |a, b| a ^ *b as u64)).sum();
                std::hint::black_box(s);
            });

            let row = [ser, kec1, kec, shp, rd];
            print!("{gib:>4} GiB |");
            for r in row {
                print!(" core {:>5.2} GB/s |", core_gbs(n, r));
            }
            print!("\n         |");
            for r in row {
                print!(" wall {:>5.2} GB/s |", wall_gbs(n, r));
            }
            // Projected 22.35 GB step: from the CORE rate, both as-is (serial
            // forms) and divided across the pool (parallel forms) -- the idle-box
            // wall time each construction would take.
            println!(
                "\n         | buffer fill (EXCLUDED from every column above): {fill:.3?}\n\
                          | 22.35 GB step @ core rate: sha256-1c {:>6.2} s | keccak-1c {:>7.2} s || \
                 across {nthreads} threads: keccak-tree {:>5.2} s | sha256-tree(PROD) {:>5.2} s\n",
                STEP_BYTES / (core_gbs(n, ser) * 1e9),
                STEP_BYTES / (core_gbs(n, kec1) * 1e9),
                STEP_BYTES / (core_gbs(n, kec) * 1e9) / nthreads as f64,
                STEP_BYTES / (core_gbs(n, shp) * 1e9) / nthreads as f64,
            );
        }
    }

    #[test]
    fn same_absorbed_data_yields_same_challenge() {
        let mut t1 = Transcript::new(b"test");
        t1.absorb_field_element(&Fr::from(42u64));
        let c1: Fr = t1.challenge_field_element();

        let mut t2 = Transcript::new(b"test");
        t2.absorb_field_element(&Fr::from(42u64));
        let c2: Fr = t2.challenge_field_element();

        assert_eq!(c1, c2, "identical absorb sequences must yield identical challenges");
    }

    #[test]
    fn different_absorbed_data_yields_different_challenge() {
        let mut t1 = Transcript::new(b"test");
        t1.absorb_field_element(&Fr::from(42u64));
        let c1: Fr = t1.challenge_field_element();

        let mut t2 = Transcript::new(b"test");
        t2.absorb_field_element(&Fr::from(43u64));
        let c2: Fr = t2.challenge_field_element();

        assert_ne!(c1, c2, "different absorbed data must (overwhelmingly likely) diverge");
    }

    #[test]
    fn the_bulk_absorbs_ACTUALLY_BIND_their_input() {
        // TIER 2 OF THE MUTATION SWEEP, 2026-08-05. These two survived:
        //
        //     transcript.rs:185:9: replace Transcript::absorb_u64s with ()
        //     transcript.rs:285:9: replace Transcript::absorb_bulk_digest with ()
        //
        // An absorb that is DELETED OUTRIGHT and breaks nothing is the
        // `cancellation is not safety` defect in its purest form: prover and
        // verifier both stop absorbing, their transcripts stay in lockstep, every
        // challenge is unchanged and every proof in the repo still verifies. What
        // is lost is invisible from inside — the data is no longer BOUND, so it
        // can be changed after the fact without moving the challenges.
        //
        // `absorb_u64s` is not a corner: it is what binds row-scale vectors
        // (`scale.rs`), the training leaf counts and per-layer arities
        // (`resident/model/train_sound.rs`), the reduction scales
        // (`resident/reduce.rs`), the normalizer words (`stark/norm.rs`) and the
        // LogUp multiplicities (`logup_float_cast.rs`) — ten call sites, all on
        // the sound path.
        //
        // `different_absorbed_data_yields_different_challenge` above covers only
        // `absorb_field_element`. The pattern needed repeating per primitive, and
        // had not been: the `assert_ne!(.., empty)` arms are the ones that see a
        // DELETED absorb, which a data-vs-data comparison alone cannot.
        let ch = |f: &dyn Fn(&mut Transcript)| -> Fr {
            let mut t = Transcript::new(b"bind");
            f(&mut t);
            t.challenge_field_element::<Fr>()
        };
        let empty = ch(&|_t| {});

        // ---- absorb_u64s ----
        let a = ch(&|t| t.absorb_u64s(&[1, 2, 3]));
        let b = ch(&|t| t.absorb_u64s(&[1, 2, 4]));
        let c = ch(&|t| t.absorb_u64s(&[1, 2]));
        assert_ne!(a, b, "absorb_u64s must bind the VALUES");
        assert_ne!(a, c, "absorb_u64s must bind the LENGTH");
        assert_ne!(a, empty, "BREAK: absorb_u64s absorbed NOTHING — the data is unbound");

        // ---- absorb_bulk_digest / _chunked ----
        let blob: Vec<u8> = (0..4096u32).map(|i| (i % 251) as u8).collect();
        let mut blob2 = blob.clone();
        blob2[4095] ^= 1;
        let d = ch(&|t| t.absorb_bulk_digest(&blob));
        let e = ch(&|t| t.absorb_bulk_digest(&blob2));
        assert_ne!(d, e, "absorb_bulk_digest must bind every byte of the blob");
        assert_ne!(d, empty, "BREAK: absorb_bulk_digest absorbed NOTHING — the blob is unbound");

        // ---- absorb_records degenerate inputs ----
        //
        // `if items.is_empty() || width == 0 { return; }` also survived
        // (`|| -> &&`, 108:29). It is not decoration: with `&&` a `width == 0`
        // call falls through to `used.chunks_exact_mut(0)`, which PANICS. Both
        // degenerate shapes must be silent no-ops on a `pub` entry point.
        let zero_width = ch(&|t| t.absorb_records(&[1u64, 2u64], 0, |_v, _out| {}));
        assert_eq!(zero_width, empty, "absorb_records with width == 0 must be a no-op, not a panic");
        let no_items = ch(&|t| {
            t.absorb_records(&[] as &[u64], 8, |v: &u64, out| out.copy_from_slice(&v.to_le_bytes()))
        });
        assert_eq!(no_items, empty, "absorb_records with no items must be a no-op");
    }

    #[test]
    fn different_labels_yield_different_challenge() {
        let mut t1 = Transcript::new(b"protocol-a");
        let c1: Fr = t1.challenge_field_element();

        let mut t2 = Transcript::new(b"protocol-b");
        let c2: Fr = t2.challenge_field_element();

        assert_ne!(c1, c2, "domain-separated labels must not collide");
    }

    #[test]
    fn successive_challenges_from_same_transcript_differ() {
        let mut t = Transcript::new(b"test");
        t.absorb_field_element(&Fr::from(1u64));
        let c1: Fr = t.challenge_field_element();
        let c2: Fr = t.challenge_field_element();
        assert_ne!(c1, c2, "repeated challenges without new absorbs must still diverge");
    }

    #[test]
    fn absorbing_after_a_challenge_changes_subsequent_challenge() {
        let mut t1 = Transcript::new(b"test");
        let _c: Fr = t1.challenge_field_element();
        t1.absorb_field_element(&Fr::from(7u64));
        let c1: Fr = t1.challenge_field_element();

        let mut t2 = Transcript::new(b"test");
        let _c: Fr = t2.challenge_field_element();
        t2.absorb_field_element(&Fr::from(8u64));
        let c2: Fr = t2.challenge_field_element();

        assert_ne!(c1, c2);
    }
}

#[cfg(test)]
mod squeeze_coords_tests {
    use super::*;
    use ark_bn254::Fr;
    use crate::goldilocks::Goldilocks;

    /// `squeeze_coords` from its definition, with sha2 directly: 1 state digest,
    /// 1 tagged digest per coordinate, then 1 ratchet with the state digest.
    #[test]
    fn squeeze_coords_is_its_definition_and_ratchets_once() {
        let mut t = Transcript::new(b"gen-sc");
        t.absorb_bytes(b"payload");
        let mut model = Sha256::new();
        model.update(b"gen-sc");
        #[cfg(feature = "field_k3")]
        model.update(FIELD_K3_FRAME);
        model.update(b"payload");
        assert_eq!(t.digest(), <[u8; 32]>::from(model.clone().finalize()));
        let s = model.clone().finalize();
        let got = t.squeeze_coords::<Goldilocks>(3);
        for (i, g) in got.iter().enumerate() {
            let mut h = Sha256::new();
            h.update(b"zkml.squeeze-coords.v1");
            h.update(s);
            h.update((i as u32).to_le_bytes());
            assert_eq!(*g, Goldilocks::from_le_bytes_mod_order(&h.finalize()), "coordinate {i}");
        }
        model.update(s);
        assert_eq!(t.digest(), <[u8; 32]>::from(model.finalize()), "1 ratchet, by s");
        assert!(got[0] != got[1] && got[1] != got[2], "coordinates are distinct");
    }

    /// The init frame binds `field_id` at k = 3 and is absent at k = 2.
    #[test]
    fn the_init_frame_is_there_only_at_k3() {
        let mut plain = Sha256::new();
        plain.update(b"gen-sc");
        let bare = Transcript::new(b"gen-sc").digest() == <[u8; 32]>::from(plain.finalize());
        assert_eq!(bare, !cfg!(feature = "field_k3"), "k = 2 bytes unchanged, k = 3 framed");
        #[cfg(feature = "field_k3")]
        assert!(FIELD_K3_FRAME.ends_with(&0x474C_0307u32.to_le_bytes()));
    }

    // ---- GPURES GR-2 condition 3: the new ShaState-backed Transcript against a FROZEN copy of the old
    // Sha256-backed one (method bodies verbatim from 7a4ba8cf, metering and fs_trace removed), over one
    // scripted call sequence that uses every public method. Challenges and digests must be equal after every
    // step; a planted 1-byte change in the frozen copy must fail.

    struct OldT {
        state: Sha256,
        /// Test control: flip the first byte of the `plant`-th `absorb_bytes` call (0 = none).
        plant: usize,
        calls: usize,
    }

    impl OldT {
        fn new(label: &[u8], plant: usize) -> Self {
            let mut state = Sha256::new();
            state.update(label);
            #[cfg(feature = "field_k3")]
            state.update(FIELD_K3_FRAME);
            OldT { state, plant, calls: 0 }
        }
        fn absorb_bytes(&mut self, bytes: &[u8]) {
            self.calls += 1;
            if self.plant != 0 && self.calls == self.plant && !bytes.is_empty() {
                let mut b = bytes.to_vec();
                b[0] ^= 1;
                self.state.update(&b);
                return;
            }
            self.state.update(bytes);
        }
        fn absorb_field_element<F: PrimeField>(&mut self, elem: &F) {
            let mut bytes = [0u8; MAX_FE_BYTES];
            let w = fe_bytes::<F>();
            encode_fe(elem, &mut bytes[..w]);
            self.absorb_bytes(&bytes[..w]);
        }
        fn absorb_field_elements<F: PrimeField>(&mut self, elems: &[F]) {
            self.absorb_records(elems, fe_bytes::<F>(), encode_fe);
        }
        fn absorb_ext_slice(&mut self, xs: &[crate::goldilocks::Ext]) {
            use crate::goldilocks::{ext_coords, EXT_DEGREE};
            const W: usize = fe_bytes::<crate::goldilocks::Goldilocks>();
            self.absorb_records(xs, EXT_DEGREE * W, |x, out| {
                for (i, c) in ext_coords(x).iter().enumerate() {
                    encode_fe(c, &mut out[i * W..(i + 1) * W]);
                }
            });
        }
        fn absorb_records<T: Sync>(&mut self, items: &[T], width: usize, encode: impl Fn(&T, &mut [u8]) + Sync) {
            let block_bytes = absorb_block_bytes();
            if items.is_empty() || width == 0 {
                return;
            }
            if items.len() * width <= SMALL_ABSORB_BYTES {
                let mut small = [0u8; SMALL_ABSORB_BYTES];
                let used = &mut small[..width * items.len()];
                for (e, out) in items.iter().zip(used.chunks_exact_mut(width)) {
                    encode(e, out);
                }
                self.state.update(&*used);
                return;
            }
            let per_block = (block_bytes / width).max(1);
            let mut buf = vec![0u8; width * per_block.min(items.len())];
            for block in items.chunks(per_block) {
                let used = &mut buf[..width * block.len()];
                for (e, out) in block.iter().zip(used.chunks_exact_mut(width)) {
                    encode(e, out);
                }
                self.state.update(&*used);
            }
        }
        fn absorb_indices(&mut self, items: &[usize]) {
            self.absorb_records(items, 8, |p: &usize, out| out.copy_from_slice(&(*p as u64).to_le_bytes()));
        }
        fn absorb_indices_packed(&mut self, items: &[usize], width: usize) {
            assert!((1..=8).contains(&width));
            let cap: u128 = (1u128 << (8 * width)) - 1;
            assert!(items.iter().all(|&p| (p as u128) <= cap));
            self.absorb_records(items, width, |p: &usize, out| {
                let le = (*p as u64).to_le_bytes();
                out.copy_from_slice(&le[..width]);
            });
        }
        fn absorb_u64s(&mut self, items: &[u64]) {
            self.absorb_records(items, 8, |v: &u64, out| out.copy_from_slice(&v.to_le_bytes()));
        }
        fn absorb_i64s(&mut self, items: &[i64]) {
            self.absorb_records(items, 8, |v: &i64, out| out.copy_from_slice(&v.to_le_bytes()));
        }
        fn absorb_bulk_digest_chunked(&mut self, blob: &[u8], chunk_bytes: usize) {
            let root = bulk_keccak_root(blob, chunk_bytes);
            self.state.update(BULK_DIGEST_TAG);
            self.state.update((blob.len() as u64).to_le_bytes());
            self.state.update((chunk_bytes as u64).to_le_bytes());
            self.state.update(root);
        }
        fn digest(&self) -> [u8; 32] {
            self.state.clone().finalize().into()
        }
        fn squeeze_coords<F: PrimeField>(&mut self, k: u32) -> Vec<F> {
            if k != 3 {
                refuse_base_field_challenge("squeeze_coords with a count other than 3");
            }
            let s = self.state.clone().finalize();
            let out = (0..k)
                .map(|i| {
                    let mut h = Sha256::new();
                    h.update(SQUEEZE_COORDS_TAG);
                    h.update(s);
                    h.update(i.to_le_bytes());
                    F::from_le_bytes_mod_order(&h.finalize())
                })
                .collect();
            self.state.update(s);
            out
        }
        fn challenge_field_element<F: PrimeField>(&mut self) -> F {
            refuse_base_field_challenge("challenge_field_element");
            let digest = self.state.clone().finalize();
            self.state.update(digest);
            F::from_le_bytes_mod_order(&digest)
        }
    }

    /// The calls of the script, written once for both transcripts.
    trait Tx {
        fn bytes(&mut self, b: &[u8]);
        fn fe_g(&mut self, e: &Goldilocks);
        fn fes_g(&mut self, e: &[Goldilocks]);
        fn fe_fr(&mut self, e: &Fr);
        fn fes_fr(&mut self, e: &[Fr]);
        fn ext(&mut self, e: &[crate::goldilocks::Ext]);
        fn rec(&mut self, items: &[u64], width: usize);
        fn idx(&mut self, i: &[usize]);
        fn pk(&mut self, i: &[usize], width: usize);
        fn u64s(&mut self, v: &[u64]);
        fn i64s(&mut self, v: &[i64]);
        fn bulk(&mut self, blob: &[u8], chunk: usize);
        fn dig(&self) -> [u8; 32];
        fn sq(&mut self, k: u32) -> Vec<Goldilocks>;
        fn chal(&mut self) -> Goldilocks;
    }

    impl Tx for Transcript {
        fn bytes(&mut self, b: &[u8]) { self.absorb_bytes(b) }
        fn fe_g(&mut self, e: &Goldilocks) { self.absorb_field_element(e) }
        fn fes_g(&mut self, e: &[Goldilocks]) { self.absorb_field_elements(e) }
        fn fe_fr(&mut self, e: &Fr) { self.absorb_field_element(e) }
        fn fes_fr(&mut self, e: &[Fr]) { self.absorb_field_elements(e) }
        fn ext(&mut self, e: &[crate::goldilocks::Ext]) { self.absorb_ext_slice(e) }
        fn rec(&mut self, items: &[u64], width: usize) {
            self.absorb_records(items, width, |v: &u64, out| out.copy_from_slice(&v.to_le_bytes()[..width]))
        }
        fn idx(&mut self, i: &[usize]) { self.absorb_indices(i) }
        fn pk(&mut self, i: &[usize], width: usize) { self.absorb_indices_packed(i, width) }
        fn u64s(&mut self, v: &[u64]) { self.absorb_u64s(v) }
        fn i64s(&mut self, v: &[i64]) { self.absorb_i64s(v) }
        fn bulk(&mut self, blob: &[u8], chunk: usize) { self.absorb_bulk_digest_chunked(blob, chunk) }
        fn dig(&self) -> [u8; 32] { self.digest() }
        fn sq(&mut self, k: u32) -> Vec<Goldilocks> { self.squeeze_coords::<Goldilocks>(k) }
        fn chal(&mut self) -> Goldilocks { self.challenge_field_element::<Goldilocks>() }
    }

    impl Tx for OldT {
        fn bytes(&mut self, b: &[u8]) { self.absorb_bytes(b) }
        fn fe_g(&mut self, e: &Goldilocks) { self.absorb_field_element(e) }
        fn fes_g(&mut self, e: &[Goldilocks]) { self.absorb_field_elements(e) }
        fn fe_fr(&mut self, e: &Fr) { self.absorb_field_element(e) }
        fn fes_fr(&mut self, e: &[Fr]) { self.absorb_field_elements(e) }
        fn ext(&mut self, e: &[crate::goldilocks::Ext]) { self.absorb_ext_slice(e) }
        fn rec(&mut self, items: &[u64], width: usize) {
            self.absorb_records(items, width, |v: &u64, out| out.copy_from_slice(&v.to_le_bytes()[..width]))
        }
        fn idx(&mut self, i: &[usize]) { self.absorb_indices(i) }
        fn pk(&mut self, i: &[usize], width: usize) { self.absorb_indices_packed(i, width) }
        fn u64s(&mut self, v: &[u64]) { self.absorb_u64s(v) }
        fn i64s(&mut self, v: &[i64]) { self.absorb_i64s(v) }
        fn bulk(&mut self, blob: &[u8], chunk: usize) { self.absorb_bulk_digest_chunked(blob, chunk) }
        fn dig(&self) -> [u8; 32] { self.digest() }
        fn sq(&mut self, k: u32) -> Vec<Goldilocks> { self.squeeze_coords::<Goldilocks>(k) }
        fn chal(&mut self) -> Goldilocks { self.challenge_field_element::<Goldilocks>() }
    }

    /// One call sequence over every public method; returns the digest after each step and every challenge.
    fn legacy_script<T: Tx>(t: &mut T) -> Vec<Vec<u8>> {
        let mut tr: Vec<Vec<u8>> = Vec::new();
        let mut x: u64 = 0xC0FF_EE00_1234_5678;
        let mut nx = move || {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        };
        let coords = |c: Vec<Goldilocks>| -> Vec<u8> {
            c.iter().flat_map(|g| g.into_bigint().as_ref()[0].to_le_bytes()).collect()
        };
        for n in [0usize, 1, 2, 31, 32, 33, 55, 56, 57, 63, 64, 65, 100, 511, 512, 513, 4096, 100_000] {
            let b: Vec<u8> = (0..n).map(|_| nx() as u8).collect();
            t.bytes(&b);
            tr.push(t.dig().to_vec());
        }
        let k4 = zkml_verifier::fasr_next::base_version(crate::skel::stmt_version()) < zkml_verifier::statement_v14::STMT_V14;
        tr.push(coords(t.sq(3)));
        tr.push(t.dig().to_vec());
        for n in [0usize, 1, 3, 100, 5000, 70_000] {
            let g: Vec<Goldilocks> = (0..n).map(|_| Goldilocks::from(nx())).collect();
            t.fes_g(&g);
            tr.push(t.dig().to_vec());
            for e in g.iter().take(5) {
                t.fe_g(e);
            }
            tr.push(t.dig().to_vec());
        }
        for n in [0usize, 1, 5, 300] {
            let f: Vec<Fr> = (0..n).map(|_| Fr::from(nx())).collect();
            t.fes_fr(&f);
            for e in f.iter().take(3) {
                t.fe_fr(e);
            }
            tr.push(t.dig().to_vec());
        }
        for n in [0usize, 1, 5, 300, 20_000] {
            let xs: Vec<crate::goldilocks::Ext> = (0..n)
                .map(|_| {
                    let mut a = [Goldilocks::from(0u64); crate::goldilocks::EXT_DEGREE];
                    for c in a.iter_mut() {
                        *c = Goldilocks::from(nx());
                    }
                    crate::goldilocks::ext_from_coords(a)
                })
                .collect();
            t.ext(&xs);
            tr.push(t.dig().to_vec());
        }
        tr.push(coords(t.sq(3)));
        for n in [0usize, 1, 20, 21, 22, 5000, 200_000] {
            let v: Vec<u64> = (0..n).map(|_| nx() & 0xFF_FFFF_FFFF).collect();
            t.rec(&v, 5);
            tr.push(t.dig().to_vec());
        }
        for n in [0usize, 1, 70, 70_000] {
            let v: Vec<usize> = (0..n).map(|_| nx() as usize).collect();
            t.idx(&v);
            tr.push(t.dig().to_vec());
            for width in 1..=8usize {
                let cap: u64 = if width == 8 { u64::MAX } else { (1u64 << (8 * width)) - 1 };
                let p: Vec<usize> = (0..n).map(|_| (nx() & cap) as usize).collect();
                t.pk(&p, width);
            }
            tr.push(t.dig().to_vec());
            let u: Vec<u64> = (0..n).map(|_| nx()).collect();
            t.u64s(&u);
            let s: Vec<i64> = (0..n).map(|_| nx() as i64).collect();
            t.i64s(&s);
            tr.push(t.dig().to_vec());
        }
        for (n, chunk) in [(0usize, BULK_CHUNK_MIN), (7, BULK_CHUNK_MIN), (5000, BULK_CHUNK_MIN), (70_000, 1 << 12)] {
            let b: Vec<u8> = (0..n).map(|_| nx() as u8).collect();
            t.bulk(&b, chunk);
            tr.push(t.dig().to_vec());
        }
        for _ in 0..3 {
            tr.push(coords(t.sq(3)));
            t.bytes(b"between squeezes");
        }
        if k4 {
            tr.push(coords(t.sq(2)));
            tr.push(coords(t.sq(1)));
            tr.push(coords(vec![t.chal()]));
        }
        tr.push(t.dig().to_vec());
        tr
    }

    /// Condition 3: every public method on the new Transcript equals the frozen old one, step by step; the
    /// planted control (1 flipped byte in the frozen copy) must fail.
    #[test]
    fn new_transcript_equals_the_frozen_sha256_transcript_over_every_method() {
        let mut new_t = Transcript::new(b"frozen-kat");
        let mut old_t = OldT::new(b"frozen-kat", 0);
        let a = legacy_script(&mut new_t);
        let b = legacy_script(&mut old_t);
        assert_eq!(a.len(), b.len(), "same number of steps");
        assert!(a.len() > 60, "the script ran: {} steps", a.len());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(x, y, "step {i} differs between the new and the frozen transcript");
        }
        // the framed init is the old init
        assert_eq!(Transcript::new(b"frozen-kat").digest(), OldT::new(b"frozen-kat", 0).digest());
        // planted control: a flipped byte in the 3rd absorb_bytes call of the frozen copy
        let mut bad = OldT::new(b"frozen-kat", 3);
        let c = legacy_script(&mut bad);
        assert!(a.iter().zip(&c).any(|(x, y)| x != y), "control: the planted byte must be seen");
        let first_bad = a.iter().zip(&c).position(|(x, y)| x != y).unwrap_or(usize::MAX);
        assert_eq!(first_bad, 2, "the plant is seen at the step that absorbed it");
    }
}
