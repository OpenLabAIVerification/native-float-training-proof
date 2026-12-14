//! **The cast-reveal record layout and its Fiat-Shamir framing — SHARED.**
//!
//! `TCB_SPLIT_MAP.md` §4.2 classifies these items `S`: they are the single source
//! of truth for a byte image that four code paths (CPU absorb, GPU absorb,
//! resident-cached, batched pop) and BOTH parties must produce bit-identically.
//! An `S` item is the one category that must never be duplicated across the
//! prover/verifier split — a second copy of `REVEAL_RECORD_LEN` is exactly the
//! stale-copy defect this repo has already hit once (`transcript.rs`'s own T9
//! comment records it), and a drifted preimage desynchronises the transcript
//! with nothing in the type system noticing.
//!
//! They lived in `cast` until the TCB split; `cast` re-exports them under their
//! old paths, so every call site is unchanged and so is every proof fingerprint.

use crate::dyadic::Dyadic;
use crate::transcript::Transcript;

/// Buffer size for one serialized reveal record — the WIDEST any format needs.
///
/// The record itself is [`reveal_record_len`], which is per-format; this is the
/// stack buffer every writer uses, sliced to that length. (`FP32`/`Fixed12`,
/// which have no packed encoding, are the widest at 17 B.)
pub const REVEAL_RECORD_MAX: usize = 17;

/// **Bytes per serialized reveal record for `T`**: the revealed wide value as
/// ONE centred field element (8 B), then the target in the format's own PACKED
/// encoding — 1 B for FP8, 2 B for BF16/FP16, and the unpacked
/// `(sign, mantissa, k)` = 9 B for the formats that declare no
/// [`Dyadic::table_bits`].
///
/// It was a flat 18: `sign(1) ‖ target_sign(1) ‖ wide_mag(8) ‖
/// target_mantissa(4) ‖ target_k(4)`, and REQUANT_REVEAL_REDUCTION.md §4.1
/// counts two structural redundancies in that. `(sign, mag)` with
/// `mag ≤ (p−1)/2` enforced IS a centred Goldilocks element, so 9 bytes carried
/// 8 and `(sign = true, mag = 0)` was a second spelling of zero. And the target
/// was shipped as `(bool, u32, u32)` = 9 bytes while `Dyadic` already declares
/// `to_bits`/`from_bits`, a bijection onto the canonical alphabet, 1 byte wide
/// for FP8: 9 bytes carrying 1. **2.0x on bytes, 1.34x on absorb** `[M]`,
/// information-identical.
///
/// This layout is the Fiat-Shamir preimage; it MUST stay bit-identical across
/// the CPU and GPU absorb paths (and between prover and verifier), so both go
/// through [`write_reveal_record`], and [`absorb_chunk_digests`] absorbs the
/// length explicitly so the image stays self-delimiting at every width.
#[inline]
pub fn reveal_record_len<T: Dyadic>() -> usize {
    8 + match T::table_bits() {
        Some(bits) => bits.div_ceil(8) as usize,
        None => 9,
    }
}

/// Upper bound on reveal records per SHA-256 chunk-tree leaf. This was the FIXED
/// granularity until the adaptive scheme below; it is retained as the ceiling so
/// no leaf ever grows past the size that was already validated on hardware.
pub const REVEAL_CHUNK_MAX: usize = 1 << 16;

/// Lower bound on reveal records per leaf: `256 · 18 B = 4608 B = 72 SHA-256
/// blocks`. Below this a leaf stops amortising its own scheduling (a rayon work
/// item on the CPU, a thread's launch + digest store on the GPU) and the tree
/// starts paying more in overhead than it saves in parallelism.
pub const REVEAL_CHUNK_MIN: usize = 256;

/// Leaf-count target the adaptive granularity aims at.
///
/// The serial tail of this tree is the transcript absorb of `32 B × n_chunks`,
/// which runs single-threaded through the streaming SHA-256 transcript state.
/// Capping the leaf count at 2^14 caps that tail at 512 KiB (~0.3 ms at a
/// measured ~1.7 GB/s single-core `sha_ni` rate) while still handing the device
/// 16 384 independent messages.
pub const REVEAL_CHUNK_TARGET_LEAVES: usize = 1 << 14;

/// Records per SHA-256 chunk-tree leaf for a reveal of `n_records` records.
///
/// # Why this is adaptive (M0_GPU_REVIEW N6, corrected)
///
/// The granularity used to be the constant `1 << 16`. The review reported the
/// SHA-256 chunk tree as thread-starved at `chunk_records = 4096` (~911 threads
/// on a 188-SM GPU at a 64 MiB absorb, flat 7.2–7.5 ms from 64 MiB to 1 GiB) —
/// but 4096 was a value local to
/// `full_zkp_training@5a96b5bc:cpu/scripts/m0_gpu/hash_bench.cu`, not the
/// production granularity. **Production was 16× coarser**, so a 64 MiB absorb
/// launched ~57 threads, not ~911: the finding was understated, not overstated.
/// The same starvation hits the CPU: a `2^17`-record weight cast (1280 of them
/// per training step) fanned out over exactly **two** rayon tasks.
///
/// # The rule
///
/// `chunk = clamp(ceil(n_records / 2^14), 256, 2^16)` — enough leaves to saturate,
/// a floor so a leaf is never trivial, the previous constant as the ceiling.
///
/// # Why it is safe to make this data-dependent
///
/// It is a **pure function of `n_records` alone** — no env var, no device
/// capability, no thread count, no prover choice. Prover and verifier both reach
/// it through [`absorb_revealed`], and the verifier independently pins
/// `n_records` (`proof.revealed.len() == 1 << n_vars`) before absorbing, so both
/// sides derive the identical chunking from the identical input length. The
/// chunk size is additionally absorbed explicitly by [`absorb_chunk_digests`], so
/// even a future divergence cannot silently produce two readings of one image.
#[inline]
pub fn reveal_chunk_records(n_records: usize) -> usize {
    if n_records == 0 {
        return REVEAL_CHUNK_MAX;
    }
    n_records.div_ceil(REVEAL_CHUNK_TARGET_LEAVES).clamp(REVEAL_CHUNK_MIN, REVEAL_CHUNK_MAX)
}

/// Domain-separation tag for the cast-reveal SHA-256 chunk tree. **Any change to
/// the tree construction, the record layout or the framing MUST bump the version
/// suffix.** `v2` = adaptive chunking + this framing; `v1` (implicit, untagged)
/// was the bare digest stream at a fixed `1 << 16` granularity.
pub const REVEAL_TREE_TAG: &[u8] = b"zkml.cast-reveal-sha256-tree.v2";

/// Absorb a cast's per-chunk digests into the transcript, FRAMED.
///
/// The single absorb point for the chunk tree — CPU, GPU, resident-cached and
/// batched-pop paths all come through here, so the image cannot drift between
/// them (and prover and verifier take the same route through
/// [`absorb_revealed`] / the batched pop).
///
/// # The image
///
/// ```text
/// TAG("zkml.cast-reveal-sha256-tree.v2")
///   || n_records   as u64 LE
///   || record_len  as u64 LE
///   || chunk_recs  as u64 LE
///   || n_chunks    as u64 LE
///   || digest_0 || digest_1 || ... || digest_{n_chunks-1}
/// ```
///
/// # Why the framing is part of THIS change and not a follow-up
///
/// The un-framed stream was a known open item (`SOUNDNESS.md`: *"the deployed
/// parallel chunk-tree absorb has no domain tag and no length/chunk framing"*).
/// It was not obviously exploitable while the granularity was a compile-time
/// constant and `n_records` was separately pinned by the verifier's arity check —
/// but the ambiguity was real and structural: `k` back-to-back casts absorbing
/// bare 32-byte digests produce a transcript image that does not record WHERE one
/// cast's digest list ends and the next begins, so a `2c`-chunk cast and two
/// `c`-chunk casts write the same bytes.
///
/// **Adaptive chunking would widen exactly that hole**: the leaf count is now a
/// function of the input length, so a large cast's leaf list can be made to align
/// with a concatenation of smaller casts' leaf lists by choosing the sizes. The
/// framing closes it: `n_records` and `n_chunks` are absorbed before the digests,
/// so every cast's contribution is self-delimiting and length-committed. The
/// non-collision property is pinned by
/// `framing_disambiguates_concatenated_casts`.
///
/// This moves EVERY proof fingerprint. It is a protocol change, adopted by
/// prover and verifier together because both go through this function.
pub fn absorb_chunk_digests(
    transcript: &mut Transcript,
    n_records: usize,
    record_len: usize,
    chunk_records: usize,
    digests: &[[u8; 32]],
) {
    transcript.absorb_bytes(REVEAL_TREE_TAG);
    transcript.absorb_bytes(&(n_records as u64).to_le_bytes());
    // The record width is now PER FORMAT, so it is a parameter rather than a
    // constant — and it was already in the image, which is what keeps a 9-byte
    // FP8 reveal and a 10-byte BF16 reveal from ever reading as one another.
    transcript.absorb_bytes(&(record_len as u64).to_le_bytes());
    transcript.absorb_bytes(&(chunk_records as u64).to_le_bytes());
    transcript.absorb_bytes(&(digests.len() as u64).to_le_bytes());
    // ONE bulk absorb, not `digests.len()` of them. The digest list is up to
    // `REVEAL_CHUNK_TARGET_LEAVES` (2^14) entries PER CAST, and the box profile
    // at L=4 seq 4096 counted 657 014 `nfs.absorb` calls in PROVE — ~10 casts a
    // layer x 16 384 digests — for 21 MB of bytes, at 6.2 us per 32-byte
    // append. That is per-CALL cost (a profile scope, two clock reads and a
    // registry lock each), not hashing: the same 21 MB streams in ~14 ms.
    // Sha256 is a streaming hash, so a run of 32-byte `update`s and one
    // `update` over their concatenation are the same state — the image, and
    // therefore every FS golden, is UNCHANGED. Pinned by
    // `the_digest_list_absorbs_as_the_per_digest_loop_did`.
    transcript.absorb_records(digests, 32, |d: &[u8; 32], out| out.copy_from_slice(d));
}

/// Serialize one reveal record into its Fiat-Shamir preimage, returning the
/// number of bytes written ([`reveal_record_len::<T>`]). The single source of
/// truth for the byte order, shared by the CPU absorb, the flat serializer
/// feeding the GPU/CPU-reference chunk hash, and the gate test.
///
/// `value ‖ target`:
///
/// * the value is the CENTRED Goldilocks element `(-1)^sign · mag`, as the
///   canonical little-endian u64. Sign-folding is injective because every
///   caller has already established `mag ≤ (p−1)/2` — the prover because
///   `decompose_exact_dyadic` cannot emit more, the verifier because
///   `magnitude_is_canonical` runs BEFORE the absorb. That is also what makes
///   `(sign = true, mag = 0)` unrepresentable rather than merely refused.
/// * the target is `to_bits()` where the format declares a packed encoding, and
///   the unpacked triple otherwise. Note this does NOT retire
///   `Dyadic::is_canonical` at the call sites: `to_bits` ORs where `from_bits`
///   masks, so a non-canonical struct would alias onto a canonical one's bits,
///   and nothing here DECODES the target back out. The reveal loops check
///   `is_canonical` before absorbing, which is exactly what keeps this encoding
///   injective on the accepted set.
#[inline]
pub fn write_reveal_record<T: Dyadic>(buf: &mut [u8; REVEAL_RECORD_MAX], sign: bool, mag: u64, target: T) -> usize {
    /// Goldilocks `p = 2^64 − 2^32 + 1`.
    const P: u64 = 0xFFFF_FFFF_0000_0001;
    // TOTAL for any `u64`, which this must be: the PROVER serializes whatever it
    // is handed, and the red-team fixtures hand it forged magnitudes on purpose.
    // Reducing first makes this exactly `Goldilocks::from(mag)`'s canonical limb
    // (negated when `sign`), so on the accepted set — where
    // `magnitude_is_canonical` has already established `mag ≤ (p−1)/2` — it is
    // the centred element, and the fold is injective there. Above that bound
    // there is nothing to be injective about: the verifier refuses those records
    // before it absorbs them.
    let m = mag % P;
    let value = if sign && m != 0 { P - m } else { m };
    buf[0..8].copy_from_slice(&value.to_le_bytes());
    match T::table_bits() {
        Some(bits) => {
            let n = bits.div_ceil(8) as usize;
            buf[8..8 + n].copy_from_slice(&target.to_bits().to_le_bytes()[..n]);
            8 + n
        }
        None => {
            let (ts, tm, tk) = target.dyadic();
            buf[8] = ts as u8;
            buf[9..13].copy_from_slice(&tm.to_le_bytes());
            buf[13..17].copy_from_slice(&tk.to_le_bytes());
            17
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf16::Bf16;
    use crate::fp8::Fp8;

    /// **THE IMAGE MUST NOT MOVE.** `absorb_chunk_digests` batched its
    /// per-digest `absorb_bytes` loop into one `absorb_records`; Sha256 is a
    /// streaming hash, so the two are the same state. If this drifts, every FS
    /// golden and every `.zkp` in the tree drifts with it — checked across the
    /// stack/heap threshold, the staging-block boundary and the parallel
    /// threshold of the bulk primitive.
    #[test]
    fn the_digest_list_absorbs_as_the_per_digest_loop_did() {
        for n in [0usize, 1, 2, 15, 16, 17, 4095, 4096, 4097, 1 << 14, (1 << 14) + 3] {
            let digests: Vec<[u8; 32]> =
                (0..n).map(|i| [(i % 251) as u8; 32]).collect();
            let mut new = Transcript::new(b"chunk-digest-ab");
            absorb_chunk_digests(&mut new, 7 * n + 1, 9, 4096, &digests);

            let mut old = Transcript::new(b"chunk-digest-ab");
            old.absorb_bytes(REVEAL_TREE_TAG);
            old.absorb_bytes(&((7 * n + 1) as u64).to_le_bytes());
            old.absorb_bytes(&9u64.to_le_bytes());
            old.absorb_bytes(&4096u64.to_le_bytes());
            old.absorb_bytes(&(n as u64).to_le_bytes());
            for d in &digests {
                old.absorb_bytes(d);
            }
            assert_eq!(new.digest(), old.digest(), "the chunk-digest image moved at n={n}");
        }
    }

    /// **THE RECORD WRITER IS TOTAL** — the property the 18-byte layout had for
    /// free and the compacted one had to earn.
    ///
    /// The old record copied raw fields (`mag.to_le_bytes()`, the target's
    /// mantissa and `k`), so it could serialize any struct at all. The compacted
    /// record DERIVES its bytes: the value is a centred field element (defined
    /// only for `mag ≤ (p−1)/2`) and the target is `to_bits()` (which used to
    /// carry a per-format `debug_assert!`). Both partial. Ten tests across
    /// `cast` and `resident::spine::reveal` went down in the DEFAULT profile the moment
    /// they were, because the PROVER serializes whatever it is handed and the
    /// red-team fixtures hand it forged magnitudes and off-grid targets on
    /// purpose — a debug-build prover panicked where a release one returned
    /// bytes.
    ///
    /// So: adversarial input, no panic, right width, in whichever profile this
    /// runs.
    #[test]
    fn the_reveal_record_writer_is_total_on_adversarial_input() {
        let mut buf = [0u8; REVEAL_RECORD_MAX];
        // Magnitudes far above `(p−1)/2`, including `u64::MAX` and `p` itself.
        for mag in [0u64, 1, (u64::MAX >> 1) + 1, 0xFFFF_FFFF_0000_0001, u64::MAX] {
            for sign in [false, true] {
                assert_eq!(write_reveal_record(&mut buf, sign, mag, Fp8::quantize(1.5)), 9);
                // …and the off-grid BF16 whose mantissa spills its declared width.
                let off_grid = Bf16 { sign: false, exp: 126, mantissa: 213 };
                assert!(!crate::dyadic::Dyadic::is_canonical(off_grid), "the fixture must be off-grid");
                assert_eq!(write_reveal_record(&mut buf, sign, mag, off_grid), 10);
            }
        }
    }

    /// The record width is the format's, and `absorb_chunk_digests` carries it,
    /// so a 9-byte FP8 reveal and a 10-byte BF16 reveal can never read as one
    /// another.
    #[test]
    fn the_record_width_is_per_format() {
        assert_eq!(reveal_record_len::<Fp8>(), 9, "value + one packed alphabet byte");
        assert_eq!(reveal_record_len::<Bf16>(), 10, "value + two");
        assert!(reveal_record_len::<Fp8>() <= REVEAL_RECORD_MAX);
        assert!(reveal_record_len::<Bf16>() <= REVEAL_RECORD_MAX);
    }
}
