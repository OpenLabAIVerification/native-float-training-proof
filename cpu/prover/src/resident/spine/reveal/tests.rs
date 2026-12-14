#![cfg(test)]
use super::*;
use crate::cast::serialize_reveal;
use crate::fp8::Fp8;

/// A deterministic representative reveal for `n_records` casts: arbitrary
/// (sign, mag, Fp8) triples serialized by the PRODUCTION serializer, so the
/// flat bytes are exactly what the real absorb hashes.
fn make_reveal(n_records: usize, seed: u64) -> Vec<u8> {
    let mut state = seed ^ 0x9e37_79b9_7f4a_7c15;
    let revealed: Vec<(bool, u64, Fp8)> = (0..n_records)
        .map(|_| {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let sign = (state >> 63) & 1 == 1;
            let mag = state.rotate_left(17) ^ 0xdead_beef_cafe_f00d;
            // Arbitrary in-range Fp8 (exp 0..=15, mantissa 0..=7): absorb is
            // pure serialization, so any representable triple is valid input.
            let target = Fp8 {
                sign: (state >> 24) & 1 == 1,
                exp: ((state >> 25) & 0xf) as u8,
                mantissa: ((state >> 29) & 0x7) as u8,
            };
            (sign, mag, target)
        })
        .collect();
    serialize_reveal(&revealed)
}

/// THE KEY SOUNDNESS ARTIFACT. Over a representative multi-cast workload
/// (tiny single-chunk casts — the ~6617-launch reality — plus casts at and
/// across the adaptive-chunking boundaries, plus an empty cast), the batched
/// single-pass layout produces the EXACT SAME per-cast digest bytes, in the
/// same order, as the current per-cast chunk tree (`cast::chunk_sha256_cpu`).
/// Byte-equality here == an identical Fiat-Shamir transcript.
#[test]
fn batched_reveal_digests_match_per_cast_bit_exact() {
    // Sizes: empty; several tiny single-chunk casts (the launch-bound case);
    // exactly one full chunk; one-over (2 chunks, 1-record tail); and a
    // multi-chunk cast with a fat short tail. Distinct seeds per cast so no
    // two casts share bytes (a mis-wired offset would then diverge).
    let sizes: [usize; 12] = [
        0,
        1,
        7,
        100,
        // ADAPTIVE-CHUNKING boundary probes: below / at / above the
        // `REVEAL_CHUNK_MIN` floor, where a cast goes from one chunk to two.
        crate::cast::REVEAL_CHUNK_MIN - 1,
        crate::cast::REVEAL_CHUNK_MIN,
        crate::cast::REVEAL_CHUNK_MIN + 1,
        4096,
        REVEAL_CHUNK_MAX - 1,
        REVEAL_CHUNK_MAX,
        REVEAL_CHUNK_MAX + 1,
        2 * REVEAL_CHUNK_MAX + 123,
    ];
    let flats: Vec<Vec<u8>> = sizes.iter().enumerate().map(|(i, &n)| make_reveal(n, i as u64 * 0x1234567)).collect();
    let casts: Vec<RevealSpan> =
        sizes.iter().zip(&flats).map(|(&n, f)| RevealSpan { flat: f, n_records: n }).collect();

    // Reference: the current per-cast path.
    let reference = per_cast_digests_reference(&casts);

    // Batched: one layout, one multi-message pass, regroup per cast.
    let layout = build_batched_layout(&casts);
    let flat_digests = batched_digests_cpu(&layout);
    let batched = regroup(&layout, &flat_digests);

    // Per-cast, digest-by-digest byte-equality (pins bytes AND order).
    assert_eq!(batched.len(), reference.len(), "one digest list per cast");
    for (ci, (b, r)) in batched.iter().zip(&reference).enumerate() {
        assert_eq!(b.len(), r.len(), "cast {ci}: chunk count must match");
        for (j, (bd, rd)) in b.iter().zip(r).enumerate() {
            assert_eq!(bd, rd, "cast {ci} chunk {j}: digest bytes must be bit-identical");
        }
    }

    // Message count == total chunks; the flattened transcript-order digest
    // stream is identical (this is exactly what gets absorbed, in order).
    let total_chunks: usize = reference.iter().map(|d| d.len()).sum();
    assert_eq!(layout.n_messages(), total_chunks, "message count must equal total chunk count");
    let ref_stream: Vec<[u8; 32]> = reference.iter().flatten().copied().collect();
    assert_eq!(flat_digests, ref_stream, "flat batched digest stream must match the per-cast absorb order");
}

/// THE QUEUE SOUNDNESS ARTIFACT. Installing a precomputed [`RevealBatch`]
/// and popping it in prove-order absorbs the EXACT SAME digest bytes, in the
/// same order, as inline per-cast hashing — so the Fiat-Shamir transcript is
/// byte-identical (compared here via a squeezed challenge). This is the
/// property the whole-proof gate relies on.
#[test]
fn installed_batch_pops_byte_identical_to_inline_absorb() {
    use ark_bn254::Fr;
    use crate::transcript::Transcript;

    let sizes: [usize; 8] = [
        0,
        1,
        100,
        crate::cast::REVEAL_CHUNK_MIN,
        crate::cast::REVEAL_CHUNK_MIN + 1,
        REVEAL_CHUNK_MAX - 1,
        REVEAL_CHUNK_MAX,
        2 * REVEAL_CHUNK_MAX + 7,
    ];
    let flats: Vec<Vec<u8>> =
        sizes.iter().enumerate().map(|(i, &n)| make_reveal(n, i as u64 * 0xabcdef)).collect();
    let casts: Vec<RevealSpan> =
        sizes.iter().zip(&flats).map(|(&n, f)| RevealSpan { flat: f, n_records: n }).collect();

    // Reference transcript: absorb each cast's inline chunk digests in order.
    let reference = per_cast_digests_reference(&casts);
    let mut t_ref = Transcript::new(b"reveal-batch-gate");
    for cast_digests in &reference {
        for d in cast_digests {
            t_ref.absorb_bytes(d);
        }
    }
    let c_ref: Fr = t_ref.challenge_field_element();

    // Batched transcript: precompute + install, then pop per cast in order.
    assert!(!batch_installed(), "no batch should leak in from another test");
    install_batch(RevealBatch::precompute(&casts));
    let mut t_batch = Transcript::new(b"reveal-batch-gate");
    for &n in &sizes {
        let d = pop_next_digests(n).expect("a batch is installed for every harvested cast");
        for digest in &d {
            t_batch.absorb_bytes(digest);
        }
    }
    let batch = take_batch().expect("batch still installed");
    assert!(batch.is_exhausted(), "every harvested cast must be popped exactly once");
    let c_batch: Fr = t_batch.challenge_field_element();

    assert_eq!(c_ref, c_batch, "batched-pop transcript must be byte-identical to inline absorb");
}

/// A prove that runs MORE casts than were harvested pops `None` for the tail
/// and MUST fall back to inline hashing (byte-identical), never panic.
#[test]
fn exhausted_batch_pops_none_for_extra_casts() {
    let sizes = [10usize, 20];
    let flats: Vec<Vec<u8>> =
        sizes.iter().enumerate().map(|(i, &n)| make_reveal(n, 7 + i as u64)).collect();
    let casts: Vec<RevealSpan> =
        sizes.iter().zip(&flats).map(|(&n, f)| RevealSpan { flat: f, n_records: n }).collect();
    install_batch(RevealBatch::precompute(&casts));
    assert!(pop_next_digests(10).is_some());
    assert!(pop_next_digests(20).is_some());
    assert!(pop_next_digests(30).is_none(), "past the harvested tail => None (inline fallback)");
    let _ = take_batch();
}

/// A pop whose record count implies a different chunk count than what was
/// harvested at that position is a loud order-drift failure, not a silent
/// transcript divergence.
#[test]
#[should_panic(expected = "harvest/prove cast order disagree")]
fn pop_with_mismatched_chunk_count_panics() {
    // `REVEAL_CHUNK_MIN + 1` records => 2 chunks under the adaptive rule.
    let n2 = crate::cast::REVEAL_CHUNK_MIN + 1;
    let flat = make_reveal(n2, 1);
    let casts = [RevealSpan { flat: &flat, n_records: n2 }];
    install_batch(RevealBatch::precompute(&casts));
    // Claim this cast has only 1 record (1 chunk) — disagrees with the 2
    // harvested chunks, so the order-drift assert fires. (This test thread
    // dies with the install still set; the harness gives each test a fresh
    // thread, so the leaked thread-local cannot reach another test.)
    let _ = pop_next_digests(1);
}

/// Layout invariants: offsets/lens describe non-overlapping, in-order chunk
/// ranges that exactly tile each cast's flat buffer, and `chunks_per_cast`
/// sums to the message count.
#[test]
fn batched_layout_tiles_each_cast_exactly() {
    let sizes = [3usize, REVEAL_CHUNK_MAX + 5, 0, 2 * REVEAL_CHUNK_MAX];
    let flats: Vec<Vec<u8>> = sizes.iter().enumerate().map(|(i, &n)| make_reveal(n, 99 + i as u64)).collect();
    let casts: Vec<RevealSpan> =
        sizes.iter().zip(&flats).map(|(&n, f)| RevealSpan { flat: f, n_records: n }).collect();
    let layout = build_batched_layout(&casts);

    assert_eq!(layout.chunks_per_cast.iter().sum::<usize>(), layout.n_messages());
    // Walk messages per cast; each cast's messages must tile [base, base+len).
    let mut base = 0usize;
    let mut mi = 0usize;
    for (ci, c) in casts.iter().enumerate() {
        let nc = layout.chunks_per_cast[ci];
        // PER-CAST granularity under the adaptive rule.
        let chunk_bytes = reveal_chunk_records(c.n_records) * c.record_len();
        let mut cursor = base;
        for _ in 0..nc {
            assert_eq!(layout.offsets[mi], cursor, "cast {ci}: message offset must be contiguous");
            let expect = chunk_bytes.min(base + c.flat.len() - cursor);
            assert_eq!(layout.lens[mi], expect, "cast {ci}: message length must match chunk boundary");
            cursor += layout.lens[mi];
            mi += 1;
        }
        assert_eq!(cursor, base + c.flat.len(), "cast {ci}: messages must exactly cover the flat buffer");
        base += c.flat.len();
    }
    assert_eq!(base, layout.concat.len(), "concat length must equal the sum of flat buffers");
}
