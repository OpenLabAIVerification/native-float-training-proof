//! Wire helpers shared by training proof producers and their verifier.
//!
//! Inference integration tests lived here in the historical
//! `full_zkp_training@5a96b5bc:cpu/prover/src/proof_wire.rs`.

pub use zkml_reduction::proof_codec::*;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cast::CastProof;
    use crate::fp8::Fp8;
    use crate::goldilocks::Goldilocks as B;
    use crate::hash_pcs::LigeroProofExt;
    use crate::stark::requant_ext::SoftmaxRequantProofExt;
    use zkml_verifier::wire::{self, Reader, WireError};

    /// The 12-vs-18 finding, restated for a VARIABLE-width wire.
    ///
    /// `resident::mlp::sound::CAST_PROOF_BYTES_PER_ELEM` (= the Fiat–Shamir
    /// `REVEAL_RECORD_LEN`) and the wire cost are BOTH used as "bytes per
    /// revealed cast element", and they differ. This pins what the wire actually
    /// charges, so that if the encoding changes, the constant that is now wrong
    /// fails here instead of silently re-scaling a headline.
    ///
    /// Before the reveal packing the wire record was a fixed 12 B and the answer
    /// was a single number. It is now a sign BIT, a minimal varint magnitude and
    /// a 3-byte dyadic target — 4 B at best, 13 B at the unreachable worst — so
    /// the honest statement is a pair of bounds plus the linearity that makes
    /// them multipliable. **A per-element cast constant no longer exists**, and
    /// that is the thing a reader of any older figure most needs to know.
    #[test]
    fn the_cast_reveal_wire_record_is_measured_not_assumed() {
        let m = measured_cast_record_bytes(crate::fp8::Fp8::quantize(1.0));
        assert!(m.exact, "the sizing formula must reproduce the serializer byte for byte");
        // The Fp8 dyadic target: bool + u8 + u8.
        assert_eq!(m.dyadic_bytes, 3, "the fixed part of a packed record");
        // A sign bit (an eighth of a byte) + a one-byte varint + the target.
        assert!((m.min_bytes_per_record() - 4.125).abs() < 1e-9, "cheapest record");
        // A ten-byte varint at `u64::MAX`, which no honest prover can reach: a
        // revealed magnitude is a field element's and so is `< p`.
        assert!((m.max_bytes_per_record() - 13.125).abs() < 1e-9, "dearest record");
        assert_eq!(m.fs_record_bytes, 9, "an FP8 `reveal_record_len` is the FS buffer");
        assert_eq!(
            crate::resident::mlp::sound::cast_proof_bytes_per_elem(),
            m.fs_record_bytes,
            "training_reveal_projection's `master_tie_proof_bytes` is denominated in the \
             FIAT-SHAMIR record, despite the field name saying PROOF bytes. It is 9 B/element \
             since the cast-record compaction (it was 18), so tied-1B's 20.81 GiB/step is now \
             10.41 GiB/step. The WIRE packing did not change it either way — the transcript \
             image is built from the values, not the wire codec."
        );
        // **THE RELATIONSHIP INVERTED, and this is the thing to know.** The FS
        // record used to overstate even the DEAREST wire record (18 vs 13.125),
        // so "FS bytes" was a safe upper bound on "wire bytes" and several
        // figures leaned on that. At 9 B it is BRACKETED by the wire's range:
        // dearer than the cheapest record, cheaper than the dearest. Neither
        // number bounds the other any more, and a projection that silently
        // substitutes one for the other is now wrong in a direction that
        // depends on the DATA.
        assert!(
            m.fs_record_bytes as f64 > m.min_bytes_per_record(),
            "the FS record is still dearer than the cheapest wire record"
        );
        assert!(
            m.fs_over_wire() < 1.0,
            "the FS record no longer bounds the dearest wire record — see the comment above"
        );
        // The two sizing helpers must reproduce a real serialization exactly, since
        // the bench uses them INSTEAD of serializing 268 M records at real dims.
        for n in [0usize, 1, 7, 1000] {
            let mk = |mag: u64| CastProof::<B, crate::fp8::Fp8> {
                revealed: (0..n).map(|i| (i % 2 == 0, mag, crate::fp8::Fp8::quantize(1.0))).collect(),
                _marker: std::marker::PhantomData,
            };
            assert_eq!(m.cast_bytes_at(n, 1), part_bytes(&mk(0)), "1-byte magnitudes at n={n}");
            assert_eq!(m.cast_bytes_at(n, 3), part_bytes(&mk(70_000)), "3-byte magnitudes at n={n}");
            assert_eq!(m.max_cast_bytes(n), part_bytes(&mk(u64::MAX)), "worst case at n={n}");
        }
    }

    /// A degenerate probe must be REPORTED as degenerate, not silently believed.
    ///
    /// A zero marginal cost reported as usable is the failure mode an
    /// identical-record sample would produce under a run-length encoder: every
    /// downstream figure becomes `0.00 GiB` with nothing flagged. The
    /// `dyadic_bytes > 0` conjunct inside the probe is what makes that
    /// impossible, and the packing did not remove it.
    ///
    /// The old version of this gate asserted that the per-record cost was an
    /// exact integer. The sign bitmap costs an EIGHTH of a byte per record, so
    /// that predicate would now be false for a perfectly healthy encoding — which
    /// is why the probe's guarantee is stated as "the formula reproduces the
    /// serializer" instead. That is strictly stronger: it fails for any
    /// discrepancy, integral or not.
    #[test]
    fn a_zero_marginal_cost_can_never_be_reported_as_an_exact_measurement() {
        let m = MeasuredCastWire {
            container_overhead: 0,
            dyadic_bytes: 0,
            exact: 0 > 0, // the guard, evaluated
            fs_record_bytes: 18,
        };
        assert!(!m.exact, "a 0 B/record measurement must never claim exactness");
        let real = measured_cast_record_bytes(crate::fp8::Fp8::quantize(1.0));
        assert!(real.dyadic_bytes > 0 && real.exact);
        // And the bounds must be a real interval, or the "variable width" claim
        // is decoration.
        assert!(real.max_bytes_per_record() > real.min_bytes_per_record());
    }

    /// The tied-1B figures, and the constant each one follows from. Fails if any
    /// of the numbers quoted in `TRAIN_PORT_PLAN.md` / the session notes stops
    /// following from the dims.
    ///
    /// The WIRE row is a BOUND rather than an equality, because the packed
    /// record's width depends on the magnitudes a real step reveals.
    ///
    /// **The FS row HALVED with the cast-record compaction** (18 B/element →
    /// 9 for the FP8 master tie), so the figure quoted everywhere as 20.81
    /// GiB/step is 10.41. And the bound this gate used to assert — "the wire
    /// cannot exceed the FS projection" — no longer holds at the top of the
    /// wire's range: only its BEST case is still below.
    #[test]
    fn the_tied_1b_master_tie_figures_are_one_param_count_times_three_constants() {
        use crate::resident::mlp::sound::{training_reveal_projection, TrainingRevealDims};
        let p = training_reveal_projection(TrainingRevealDims::llama_3_2_1b());
        assert_eq!(p.params, 1_241_513_984, "tied-1B padded params");
        let gib = |b: usize| b as f64 / (1024.0 * 1024.0 * 1024.0);
        for (label, got, want) in [
            ("FS record   (was 20.81 at 18 B/elem)", gib(p.master_tie_proof_bytes), 10.41),
            ("host RAM    (quoted as 18.50)", gib(p.master_tie_ram_bytes), 18.50),
            ("wide D->H bus floor", gib(p.master_wide_d2h_bytes), 9.25),
        ] {
            assert!((got - want).abs() < 0.02, "{label}: got {got:.3} GiB, expected ~{want}");
        }
        let m = measured_cast_record_bytes(crate::fp8::Fp8::quantize(1.0));
        let wire_lo = gib(m.cast_bytes_at(p.params, 1));
        let wire_hi = gib(m.max_cast_bytes(p.params));
        println!(
            "tied-1B master tie: FS {:.2} GiB | wire {:.2}-{:.2} GiB (packed, magnitude-dependent)",
            gib(p.master_tie_proof_bytes),
            wire_lo,
            wire_hi
        );
        assert!(wire_lo < wire_hi, "the packed wire must be reported as an interval");
        assert!(
            wire_lo < gib(p.master_tie_proof_bytes),
            "the wire's best case must be below the FS projection, or the 12-vs-18 \
             distinction this gate exists for has inverted"
        );
        // …but its WORST case is now ABOVE it, where the 18-byte record dominated
        // the whole wire range. "FS bytes" is no longer an upper bound on "wire
        // bytes" and no projection may treat it as one.
        assert!(
            wire_hi > gib(p.master_tie_proof_bytes),
            "at 9 B/element the FS record sits INSIDE the wire's range; if this stops holding \
             the record width moved again"
        );
    }

    /// GATE: a non-canonical field limb is refused.
    ///
    /// `Goldilocks::from(u64)` reduces mod `p`, so without [`get_b`]'s check the
    /// limbs `k` and `k + p` would decode to the same element and the encoding
    /// would not be injective. MUTATION-CHECKED in the comment of `get_b`: remove
    /// the `>=` guard and this test fails while everything else stays green.
    #[test]
    fn a_non_canonical_field_limb_is_refused() {
        let mut w = Vec::new();
        wire::put_u64(&mut w, GOLDILOCKS_MODULUS);
        assert_eq!(get_b(&mut Reader::new(&w)), Err(WireError::NonCanonical));
        let mut w = Vec::new();
        wire::put_u64(&mut w, GOLDILOCKS_MODULUS - 1);
        assert!(get_b(&mut Reader::new(&w)).is_ok());
    }

    /// GATE: a dyadic target outside its format's range is refused. A decoded
    /// `Fp8 { exp: 200 }` is not something any prover can produce.
    #[test]
    fn an_out_of_range_dyadic_target_is_refused() {
        let mut w = Vec::new();
        wire::put_bool(&mut w, false);
        wire::put_u8(&mut w, 16);
        wire::put_u8(&mut w, 0);
        assert_eq!(Fp8::get_d(&mut Reader::new(&w)), Err(WireError::NonCanonical));
        let mut w = Vec::new();
        wire::put_bool(&mut w, false);
        wire::put_u8(&mut w, 0);
        wire::put_u8(&mut w, 8);
        assert_eq!(Fp8::get_d(&mut Reader::new(&w)), Err(WireError::NonCanonical));
    }

    /// The packed codec is INJECTIVE — a non-minimal varint, an over-long sign
    /// bitmap tail, and a sign-folded element written the wrong way round are all
    /// refused.
    ///
    /// This is the property that makes every bit-exact round-trip gate in this
    /// module mean something. LEB128 admits arbitrarily many trailing `0x80`
    /// bytes for one value, and the sign fold admits two spellings of every
    /// element unless the magnitude is bounded to `p/2` — so without these
    /// refusals a single proof would have unboundedly many encodings, and
    /// "the bytes round trip" would be a claim about nothing.
    /// **The shift-accumulate packer writes the bytes the bit loop wrote.**
    ///
    /// `put_mags`' fixed arm was rewritten from one read-modify-write per BIT to
    /// one store per BYTE out of a sliding window, because
    /// `full_zkp_training@12c5badc:docs/analysis/l16-profile.md` measured the leaf around it,
    /// `prove.layer_spill`, at 56.6 % of prove-only at L=16 seq 4096. That is a
    /// SPEED change and must not be a FORMAT change: a moved byte moves the
    /// `.zkp` and every Fiat–Shamir fingerprint pinned against it.
    ///
    /// So this carries the ORIGINAL loop, verbatim, and differences the two over
    /// every width the arm can pick — including the widths that break a naive
    /// `u64` window (57..=64, where up to 71 bits are live at once) and the
    /// `width = 0` all-zero run whose payload is empty.
    #[test]
    fn the_fast_mags_packer_is_byte_identical_to_the_bit_loop() {
        // The code as it stood at `1afa7b8`, fixed arm only.
        fn put_mags_bitwise(w: &mut Vec<u8>, mags: &[u64], width: usize) {
            let fixed = (mags.len() * width).div_ceil(8);
            let base = w.len();
            w.resize(base + fixed, 0);
            for (i, &m) in mags.iter().enumerate() {
                for k in 0..width {
                    if (m >> k) & 1 == 1 {
                        let b = i * width + k;
                        w[base + b / 8] |= 1 << (b % 8);
                    }
                }
            }
        }
        // A deterministic spread; no dev-dependency for four lines of LCG.
        let mut seed = 0x243f_6a88_85a3_08d3u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };
        let mut fixed_arms = 0;
        for width in 0..=64usize {
            for &n in &[0usize, 1, 2, 7, 8, 9, 63, 64, 65, 1000] {
                // Values needing EXACTLY `width` bits, so `put_mags` derives this
                // width: the first element saturates it, the rest fall below.
                let mut mags: Vec<u64> = Vec::with_capacity(n);
                if n > 0 && width > 0 {
                    mags.push(1u64 << (width - 1));
                }
                while mags.len() < n {
                    let m = if width == 0 { 0 } else { next() >> (64 - width) };
                    mags.push(m);
                }
                let mut want = Vec::new();
                put_mags_bitwise(&mut want, &mags, width);
                let mut got = Vec::new();
                put_mags(&mut got, &mags);
                // `put_mags` picks its own arm; only compare where it picked this one.
                if got.first() != Some(&(width as u8)) {
                    continue;
                }
                fixed_arms += 1;
                assert_eq!(&got[1..], &want[..], "fixed-arm payload differs, width {width}, n {n}");
                // …and the decoder still takes it. The arm rule is re-derived
                // there, so a packer that agreed byte-for-byte with the WRONG arm
                // would still be caught.
                //
                // Two framing details. The trailing filler is `read_len`'s OOM
                // guard, for the reason the next gate spells out at length, and
                // it has to be `n` bytes rather than a fixed few because a
                // zero-width run's payload is EMPTY and the guard wants a byte
                // per element still to come. And the door is a FIELD vector, so
                // it refuses a magnitude above `p/2` on sign-fold grounds that
                // have nothing to do with the packer — hence `width <= 62`.
                if width > 62 {
                    continue;
                }
                let mut w = Vec::new();
                wire::put_len(&mut w, n);
                wire::put_bits(&mut w, &vec![false; n]);
                w.extend_from_slice(&got);
                w.resize(w.len() + n + 64, 0);
                assert!(
                    SoftmaxRequantProofExt::get(&mut Reader::new(&w)).is_ok(),
                    "decoder refused the packer's own output at width {width}, n {n}"
                );
            }
        }
        assert!(fixed_arms > 100, "the fixed arm was barely exercised: {fixed_arms} cases");
    }

    /// **The parallel packers write the bytes the serial ones wrote.**
    ///
    /// `put_mags`' fixed arm and the sign fold under `put_bs_packed` /
    /// `put_is_packed` both go multi-threaded above a size threshold — the
    /// encode is 98.4 % of `prove.layer_spill` and the runs that matter are
    /// millions of elements each. The sibling gate above only ever reaches a
    /// thousand, so it exercises the SERIAL arm and nothing else; this one
    /// straddles the threshold deliberately.
    ///
    /// The threshold is not read from anywhere. It is 2^14 in
    /// `zkml_reduction::proof_codec` and hard-coded here on purpose: a gate that
    /// imported the constant would follow it if someone raised it past every
    /// size this tests, and stop testing the parallel path without failing.
    #[test]
    fn the_parallel_packers_agree_with_the_serial_ones() {
        use ark_ff::PrimeField;
        const HALF: u64 = (zkml_reduction::proof_codec::GOLDILOCKS_MODULUS - 1) / 2;
        const PAR_MIN: usize = 1 << 14;

        // Verbatim `1afa7b8`, fixed arm only — the same reference the sibling
        // gate differences against, restated so this one stands alone.
        fn put_mags_bitwise(w: &mut Vec<u8>, mags: &[u64], width: usize) {
            let base = w.len();
            w.resize(base + (mags.len() * width).div_ceil(8), 0);
            for (i, &m) in mags.iter().enumerate() {
                for k in 0..width {
                    if (m >> k) & 1 == 1 {
                        let b = i * width + k;
                        w[base + b / 8] |= 1 << (b % 8);
                    }
                }
            }
        }
        // Verbatim `1afa7b8`: two `collect`s and a `Vec<bool>`. It calls the
        // live `put_mags`, which the assertion above has already pinned, so what
        // this differences is the sign fold.
        fn put_bs_packed_ref(w: &mut Vec<u8>, v: &[B]) {
            wire::put_len(w, v.len());
            let signs: Vec<bool> = v.iter().map(|x| x.into_bigint().0[0] > HALF).collect();
            wire::put_bits(w, &signs);
            let mags: Vec<u64> = v
                .iter()
                .map(|x| {
                    let raw = x.into_bigint().0[0];
                    if raw > HALF {
                        zkml_reduction::proof_codec::GOLDILOCKS_MODULUS - raw
                    } else {
                        raw
                    }
                })
                .collect();
            put_mags(w, &mags);
        }
        fn put_is_packed_ref(w: &mut Vec<u8>, v: &[i64]) {
            wire::put_len(w, v.len());
            wire::put_bits(w, &v.iter().map(|&x| x < 0).collect::<Vec<_>>());
            put_mags(w, &v.iter().map(|&x| x.unsigned_abs()).collect::<Vec<_>>());
        }

        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = move || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            seed
        };
        // Widths chosen for their `gcd(width, 8)`, because that is what decides
        // where a parallel chunk may start: 8 -> the cut is free at any element,
        // 4 -> every 2, 2 -> every 4, odd -> every 8. All four classes appear.
        let mut compared = 0;
        for width in [1usize, 2, 3, 4, 8, 12, 17, 20] {
            for n in [PAR_MIN - 1, PAR_MIN, PAR_MIN + 1, PAR_MIN + 7, 2 * PAR_MIN + 3] {
                let mut mags: Vec<u64> = Vec::with_capacity(n);
                mags.push(1u64 << (width - 1));
                while mags.len() < n {
                    mags.push(next() >> (64 - width));
                }
                let mut want = vec![width as u8];
                put_mags_bitwise(&mut want, &mags, width);
                let mut got = Vec::new();
                put_mags(&mut got, &mags);
                assert_eq!(got, want, "put_mags differs, width {width}, n {n}");
                compared += 1;

                // …and `get_mags` — rewritten into the same sliding window, and
                // the half that VERIFY pays — reads the values back. Same door
                // the sibling gate uses; the trailing filler is `read_len`'s OOM
                // guard, which wants a byte per element still to come.
                let mut back = Vec::new();
                wire::put_len(&mut back, n);
                wire::put_bits(&mut back, &vec![false; n]);
                back.extend_from_slice(&got);
                back.resize(back.len() + n + 64, 0);
                let dec = SoftmaxRequantProofExt::get(&mut Reader::new(&back))
                    .unwrap_or_else(|e| panic!("decode refused at width {width}, n {n}: {e:?}"));
                assert!(
                    dec.z.len() == n && dec.z.iter().zip(&mags).all(|(z, &m)| *z == B::from(m)),
                    "get_mags lost a value at width {width}, n {n}"
                );

                // …and the two sign folds, on the same magnitudes. A negative
                // field element is `p - mag`, which is exactly what the fold
                // must recover.
                let v: Vec<B> = mags
                    .iter()
                    .enumerate()
                    .map(|(i, &m)| if i % 3 == 0 { -B::from(m) } else { B::from(m) })
                    .collect();
                let (mut a, mut b) = (Vec::new(), Vec::new());
                put_bs_packed(&mut a, &v);
                put_bs_packed_ref(&mut b, &v);
                assert_eq!(a, b, "put_bs_packed differs, width {width}, n {n}");

                let iv: Vec<i64> = mags
                    .iter()
                    .enumerate()
                    .map(|(i, &m)| if i % 3 == 0 { -(m as i64) } else { m as i64 })
                    .collect();
                let (mut c, mut d) = (Vec::new(), Vec::new());
                put_is_packed(&mut c, &iv);
                put_is_packed_ref(&mut d, &iv);
                assert_eq!(c, d, "put_is_packed differs, width {width}, n {n}");
            }
        }
        assert_eq!(compared, 40, "every width x size pair must have taken the fixed arm");
    }

    #[test]
    fn the_packed_codec_admits_exactly_one_encoding_of_each_value() {
        use zkml_verifier::wire::put_varint;
        // Minimal encodings round trip, at every width boundary.
        for v in [0u64, 1, 127, 128, 16383, 16384, u32::MAX as u64, u64::MAX] {
            let mut w = Vec::new();
            put_varint(&mut w, v);
            let mut r = Reader::new(&w);
            assert_eq!(r.varint(), Ok(v), "minimal varint round trip at {v}");
            assert!(r.finish().is_ok(), "minimal encoding of {v} used every byte");
        }
        // A non-minimal encoding of 0 (one continuation byte, then a zero group).
        assert_eq!(Reader::new(&[0x80, 0x00]).varint(), Err(WireError::NonCanonical));
        // A non-minimal encoding of 1.
        assert_eq!(Reader::new(&[0x81, 0x00]).varint(), Err(WireError::NonCanonical));
        // Past 64 bits.
        assert_eq!(
            Reader::new(&[0xFF; 11]).varint(),
            Err(WireError::NonCanonical),
            "a varint may not carry a bit past position 63"
        );
        // A bitmap whose unused tail bits are not zero.
        assert_eq!(Reader::new(&[0b1000_0000]).bits(3), Err(WireError::NonCanonical));
        assert_eq!(Reader::new(&[0b0000_0101]).bits(3), Ok(vec![true, false, true]));

        // --- the magnitude RUN, which has two arms and therefore two ways to
        // spell one vector. Driven through `SoftmaxRequantProofExt`'s `z`, the
        // only public door to `get_mags`. A run the decoder ACCEPTS decodes
        // (`None`); one it REFUSES reports `NonCanonical`.
        let run = |n: usize, body: &[u8]| -> Option<WireError> {
            let mut w = Vec::new();
            wire::put_len(&mut w, n);
            wire::put_bits(&mut w, &vec![false; n]);
            w.extend_from_slice(body);
            SoftmaxRequantProofExt::get(&mut Reader::new(&w)).err()
        };
        // `[1, 1]` is one bit each: bit-packed it is a mode byte and one payload
        // byte, as LEB128 it is a mode byte and two. The short arm is the only
        // legal spelling.
        assert_eq!(run(2, &[0x01, 0b0000_0011]), None, "canonical fixed run");
        assert_eq!(
            run(2, &[0xFF, 0x01, 0x01]),
            Some(WireError::NonCanonical),
            "LEB128 for a run the fixed arm encodes more cheaply is a second spelling"
        );
        // The same values at a width wider than they need.
        assert_eq!(
            run(2, &[0x02, 0b0000_0101]),
            Some(WireError::NonCanonical),
            "a non-minimal width is a second spelling"
        );
        // Slack in the unused high bits of the last payload byte.
        assert_eq!(
            run(2, &[0x01, 0b0000_0111]),
            Some(WireError::NonCanonical),
            "a payload tail bit that no value reads is a second spelling"
        );
        assert_eq!(run(1, &[65, 0]), Some(WireError::NonCanonical), "64 bits is the widest run");
        // An all-zero run costs NOTHING beyond its mode byte — this is the case
        // the requant remainders actually hit — and LEB128 may not respell it.
        assert_eq!(run(2, &[0x00]), None, "the zero-width run is canonical");
        assert_eq!(
            run(2, &[0xFF, 0x00, 0x00]),
            Some(WireError::NonCanonical),
            "a byte per zero is a second spelling of the empty payload"
        );
        // …and when the values are SPREAD the varint arm is the canonical one,
        // so the encoder never regresses on a run that LEB128 suits. (`1 << 62`
        // and below, so the sign fold's own `mag > p/2` refusal cannot be what
        // these two assertions are measuring.)
        let mut spread = vec![0xFFu8];
        put_varint(&mut spread, 0);
        put_varint(&mut spread, 1 << 62);
        assert_eq!(run(2, &spread), None, "canonical varint run");
        let mut wide = vec![63u8];
        wide.resize(1 + (2 * 63usize).div_ceil(8), 0);
        for (i, m) in [0u64, 1 << 62].into_iter().enumerate() {
            for k in 0..63 {
                if (m >> k) & 1 == 1 {
                    wide[1 + (i * 63 + k) / 8] |= 1 << ((i * 63 + k) % 8);
                }
            }
        }
        assert_eq!(
            run(2, &wide),
            Some(WireError::NonCanonical),
            "a 63-bit fixed run is longer than the varints it replaces"
        );
        // And the encoder emits exactly what the decoder calls canonical, at every
        // width the sign fold can carry.
        //
        // The trailing filler is not decoration. `put_len` is read back by
        // `read_len`, whose OOM guard refuses a length exceeding the bytes that
        // REMAIN — a guard that silently assumed at least one byte per element,
        // which was true while every payload was a varint and is not true of a
        // bit-packed run (a zero-width run is zero bytes for any count). So a
        // requant record only decodes when something follows it. In a real proof
        // something always does: the record is followed by its head's Wo matmul
        // and then the rest of the layer, megabytes of it. The guard erring
        // towards refusal is the safe direction and no reachable proof is
        // affected, but the assumption is now load-bearing and this is where it
        // is written down. (It BINDS HARDER since the recombination reveal: the
        // record used to carry three runs, so the `q` prefix was followed by the
        // remainder's own bytes; now there is one run and nothing after it.)
        for w in 0..=63u32 {
            let hi = if w == 0 { 0 } else { 1u64 << (w - 1) };
            for mags in [vec![hi; 8], vec![0, hi, hi / 2 + 1, hi, 0, 1, hi, hi]] {
                let p = SoftmaxRequantProofExt {
                    // Both signs, so the fold is exercised in each direction.
                    z: mags
                        .iter()
                        .enumerate()
                        .map(|(i, &m)| if i % 2 == 1 && m != 0 { -B::from(m) } else { B::from(m) })
                        .collect(),
                };
                let mut buf = Vec::new();
                p.put(&mut buf);
                let payload = buf.len();
                buf.extend_from_slice(&[0u8; 64]); // "the rest of the proof"
                let mut r = Reader::new(&buf);
                let back = SoftmaxRequantProofExt::get(&mut r)
                    .unwrap_or_else(|e| panic!("the encoder's own output must decode at width {w}: {e:?}"));
                assert_eq!(buf.len() - r.remaining(), payload, "the record read its own bytes and no more, at width {w}");
                assert_eq!(back.z, p.z, "z round trips at width {w}");
            }
        }
    }

    /// **ATTACK (round 9): an out-of-ORDER table index.**
    ///
    /// The encoder assigns table slots in first-appearance order, so the index
    /// stream is a restricted-growth string: the first reference to slot `k` can
    /// only appear after slots `0..k` have all been referenced. A table written
    /// in any other order encodes the same proof, so the decoder must pin the
    /// order too — refusing duplicates and unreferenced entries alone does not.
    ///
    /// Driven directly at `LigeroProofExt::get` rather than through a whole
    /// proof, because permuting a real table means rewriting every varint index
    /// in the opening, and the property under test is the decoder's.
    #[test]
    fn an_out_of_order_node_table_index_is_refused() {
        let a = [1u8; 32];
        let b = [2u8; 32];
        // A hand-built opening: no `v`, one column whose path is `[b, a]`, and a
        // table written in the order `[a, b]` — i.e. slot 1 is referenced before
        // slot 0. The encoder would have written the table `[b, a]`.
        let mut w = Vec::new();
        wire::put_len(&mut w, 0); // v
        wire::put_len(&mut w, 2); // table length
        wire::put_arr32(&mut w, &a);
        wire::put_arr32(&mut w, &b);
        wire::put_len(&mut w, 1); // one column
        wire::put_varint(&mut w, 0); // idx
        put_bs(&mut w, &[] as &[B]); // col
        wire::put_varint(&mut w, 2); // path length
        wire::put_varint(&mut w, 1); // -> b   (slot 1 before slot 0)
        wire::put_varint(&mut w, 0); // -> a
        assert_eq!(
            LigeroProofExt::get(&mut Reader::new(&w)).err(),
            Some(WireError::NonCanonical),
            "a table slot referenced out of first-appearance order is a second spelling"
        );

        // The canonical spelling of the same opening decodes.
        let mut ok = Vec::new();
        wire::put_len(&mut ok, 0);
        wire::put_len(&mut ok, 2);
        wire::put_arr32(&mut ok, &b);
        wire::put_arr32(&mut ok, &a);
        wire::put_len(&mut ok, 1);
        wire::put_varint(&mut ok, 0);
        put_bs(&mut ok, &[] as &[B]);
        wire::put_varint(&mut ok, 2);
        wire::put_varint(&mut ok, 0);
        wire::put_varint(&mut ok, 1);
        let mut r = Reader::new(&ok);
        let got = LigeroProofExt::get(&mut r).expect("the canonical spelling decodes");
        assert!(r.finish().is_ok());
        assert_eq!(part_bytes(&got), ok.len(), "and re-encodes to the same bytes");
    }

    /// **ATTACK (round 9): an out-of-RANGE table index, and an oversized table.**
    ///
    /// The clean-rejection half of the node-table surface. An index past the end
    /// of the table and a table claiming more entries than the buffer can hold
    /// must both be errors, never a panic and never a silent short read.
    #[test]
    fn an_out_of_range_table_index_and_an_oversized_table_reject_cleanly() {
        let a = [1u8; 32];
        let mut w = Vec::new();
        wire::put_len(&mut w, 0);
        wire::put_len(&mut w, 1);
        wire::put_arr32(&mut w, &a);
        wire::put_len(&mut w, 1);
        wire::put_varint(&mut w, 0);
        put_bs(&mut w, &[] as &[B]);
        wire::put_varint(&mut w, 1);
        wire::put_varint(&mut w, 7); // no slot 7
        assert_eq!(LigeroProofExt::get(&mut Reader::new(&w)).err(), Some(WireError::NonCanonical));

        // A table length larger than the remaining bytes: the OOM guard.
        let mut w = Vec::new();
        wire::put_len(&mut w, 0);
        wire::put_len(&mut w, u64::MAX as usize);
        assert_eq!(LigeroProofExt::get(&mut Reader::new(&w)).err(), Some(WireError::BadLength));

        // A table length that passes the OOM guard but cannot be filled.
        let mut w = Vec::new();
        wire::put_len(&mut w, 0);
        wire::put_len(&mut w, 2);
        wire::put_arr32(&mut w, &a);
        assert_eq!(LigeroProofExt::get(&mut Reader::new(&w)).err(), Some(WireError::Truncated));
    }

    /// **RED TEAM ROUND 9 — the SIGN FOLD's two refusals, which had no gate.**
    ///
    /// `b90ccd8` named three devices that keep the packed encoding injective and
    /// said `the_packed_codec_admits_exactly_one_encoding_of_each_value` "drives
    /// the three refusals directly at their boundaries". It drives two: the
    /// minimal varint and the zero bitmap tail. The third — `get_bs_packed`
    /// refusing `mag > p/2` and `(negative, 0)` — is unreachable from that test,
    /// because `get_bs_packed` is private to `zkml_reduction::proof_codec`.
    ///
    /// This drives it through the only public door, `SoftmaxRequantProofExt`,
    /// whose one field is a sign-folded vector. Both spellings the fold must
    /// refuse are refused; both spellings it must accept are accepted; and the
    /// boundary element `p/2` round-trips.
    #[test]
    fn the_sign_fold_refuses_both_second_spellings() {
        const HALF: u64 = (GOLDILOCKS_MODULUS - 1) / 2;
        // One sign-folded element, and it is now the WHOLE record — so a value
        // the fold ACCEPTS decodes (`None`) and one it REFUSES reports
        // `NonCanonical`. The two are distinguishable, which is the point.
        //
        // The magnitude goes through `put_mags`, which picks the arm — hand-rolling
        // a varint here would test the ARM check rather than the sign fold, and
        // `(negative, 0)` cannot be spelled as a varint at all now (an all-zero run
        // is a zero-width bit-packed run, which is shorter).
        let one = |sign: bool, mag: u64| -> Option<WireError> {
            let mut w = Vec::new();
            wire::put_len(&mut w, 1);
            wire::put_bits(&mut w, &[sign]);
            put_mags(&mut w, &[mag]);
            SoftmaxRequantProofExt::get(&mut Reader::new(&w)).err()
        };
        assert_eq!(
            one(false, HALF + 1),
            Some(WireError::NonCanonical),
            "`mag > p/2` is the second spelling of an element the negative branch already covers"
        );
        assert_eq!(
            one(true, 0),
            Some(WireError::NonCanonical),
            "`(negative, 0)` is the second spelling of zero"
        );
        assert_eq!(one(false, HALF), None, "`+p/2` is the canonical spelling");
        assert_eq!(one(true, HALF), None, "`-p/2` is a distinct element");
        assert_eq!(one(false, 0), None, "`+0` is the canonical zero");

        // And the encoder produces exactly what the decoder accepts, at both
        // ends of the fold and across the boundary.
        let vals: Vec<B> = [0u64, 1, HALF, HALF + 1, GOLDILOCKS_MODULUS - 1]
            .iter()
            .map(|&v| B::from(v))
            .collect();
        let p = SoftmaxRequantProofExt { z: vals.clone() };
        let bytes = { let mut w = Vec::new(); p.put(&mut w); w };
        let mut r = Reader::new(&bytes);
        let back = SoftmaxRequantProofExt::get(&mut r).expect("the folded vector decodes");
        assert!(r.finish().is_ok());
        assert_eq!(back.z, vals, "the sign fold round-trips across p/2");
    }

    /// **THE CAST REVEAL'S NEGATIVE ZERO** — an executed byte flip, found by
    /// `not_one_byte_of_a_serialized_proof_can_be_flipped_and_still_verify` the
    /// moment the record became `value ‖ target`.
    ///
    /// `(sign, mag)` is shipped as a sign BITMAP and a varint run, and the
    /// Fiat-Shamir record now folds the two into ONE centred field element. So
    /// `(true, 0)` and `(false, 0)` hash to the same image while remaining two
    /// distinct byte strings: flipping that bitmap bit on a real proof produced
    /// a DIFFERENT serialized proof that still verified. Not unsound — both
    /// spellings denote zero — but it is a relayer's free re-spelling, the same
    /// class the requant remainder had before it, and the sweep found the exact
    /// byte (33293 of 36135). The decoder refuses it; the encoder never emits it.
    #[test]
    fn the_cast_reveal_refuses_negative_zero() {
        let one = |sign: bool, mag: u64| -> Option<WireError> {
            let mut w = Vec::new();
            wire::put_len(&mut w, 1);
            wire::put_bits(&mut w, &[sign]);
            wire::put_varint(&mut w, mag);
            Fp8::quantize(1.5).put_d(&mut w);
            CastProof::<B, Fp8>::get(&mut Reader::new(&w)).err()
        };
        assert_eq!(one(true, 0), Some(WireError::NonCanonical), "`(negative, 0)` is a second spelling of zero");
        assert_eq!(one(false, 0), None, "`+0` is the canonical zero");
        assert_eq!(one(true, 7), None, "a real negative magnitude is untouched");
    }

    /// **RED TEAM ROUND 9 — "not one Fiat-Shamir byte moved", PINNED.**
    ///
    /// `b90ccd8` claims the reveal packing is a pure serialization change because
    /// `absorb_revealed` / `absorb_deltas` build the transcript image from the
    /// VALUES and have never read the wire codec. Checked three ways here, none
    /// of which is a reading of the diff:
    ///
    /// 1. The 18-byte record is a GOLDEN byte string. `REVEAL_RECORD_LEN` is
    ///    fixed-width, and it stays 18 B whatever the magnitude — while the wire
    ///    record for the same values is variable and much smaller. Two images of
    ///    different widths cannot be the same bytes.
    /// 2. `absorb_revealed` over a fixed reveal set squeezes a GOLDEN challenge.
    /// 3. `absorb_deltas` over a fixed delta vector squeezes a GOLDEN challenge.
    ///
    /// The goldens are what make this a gate rather than a restatement: if any
    /// future change routes a transcript image through `proof_wire` — the shape
    /// of every "same value, two encodings" desynchronisation this repo has hit —
    /// these three constants move and this test says so before a fingerprint does.
    ///
    /// Corroborating, and checkable with `git`: `zkml-reduction/src/reveal_record.rs`,
    /// `transcript.rs`, `stark/wide_exp_ext.rs` and `stark/requant_ext.rs` are
    /// byte-identical across the whole packing arc (`b90ccd8^..1f5c918`), and the
    /// three wire commits touched only `proof_wire`, `wire`, `hash_pcs`'s size
    /// accounting and the prove binary.
    #[test]
    fn the_packing_moved_no_fiat_shamir_byte() {
        use crate::transcript::Transcript;
        use ark_ff::PrimeField;
        use zkml_reduction::reveal_record::{reveal_record_len, write_reveal_record, REVEAL_RECORD_MAX};

        // 1. The record layout, as bytes. REBASELINED by the cast-record
        //    compaction: `value ‖ to_bits()`, 9 B for FP8, where it was the
        //    18-byte `sign ‖ target_sign ‖ mag ‖ mantissa ‖ k`. The value is the
        //    centred field element, so the negative sign folds into `p - mag`.
        let mut buf = [0u8; REVEAL_RECORD_MAX];
        let n = write_reveal_record(&mut buf, true, 0x0102_0304_0506_0708, Fp8::quantize(1.5));
        assert_eq!(n, 9, "an FP8 record is 8 B of value and 1 B of packed target");
        let value = (0xFFFF_FFFF_0000_0001u64).wrapping_sub(0x0102_0304_0506_0708);
        let mut want = [0u8; 9];
        want[0..8].copy_from_slice(&value.to_le_bytes());
        want[8] = <Fp8 as zkml_reduction::dyadic::Dyadic>::to_bits(Fp8::quantize(1.5)) as u8;
        assert_eq!(&buf[..n], &want, "the Fiat-Shamir reveal record layout moved");

        // The FS record is FIXED width at every magnitude; the wire record is
        // not. They are therefore not the same image, structurally.
        let mk = |mag: u64| CastProof::<B, Fp8> {
            revealed: vec![(false, mag, Fp8::quantize(1.5))],
            _marker: std::marker::PhantomData,
        };
        let (small, large) = (part_bytes(&mk(1)), part_bytes(&mk(u64::MAX)));
        assert!(small < large, "the wire record must be variable-width ({small} vs {large})");
        assert!(large < 8 + 18, "and smaller than the record the FS image used to be it is not");

        // 2. `absorb_revealed` — the cast reveal image.
        let revealed: Vec<(bool, u64, Fp8)> =
            (0..5u64).map(|i| (i % 2 == 0, i * 1_000_003, Fp8::quantize(i as f64 * 0.25))).collect();
        let mut t = Transcript::new(b"rt9-fs-pin");
        zkml_reduction::cast::absorb_revealed(&mut t, &revealed);
        assert_eq!(
            t.challenge_field_element::<B>().into_bigint().0[0],
            FS_PIN_REVEALED,
            "`absorb_revealed`'s transcript image moved"
        );

        // 3. `absorb_deltas` — the wide-exp image. Rebaselined by the delta
        //    reveal (WIDE_EXP_REDUCTION.md §3 row A2): one u64 per element
        //    instead of `num_digits`. UNTOUCHED by this break, which is what
        //    says the second one is confined to requant + cast.
        let deltas: Vec<u64> = (0..12u64).map(|i| i * 0x0001_0000_0001).collect();
        let mut t = Transcript::new(b"rt9-fs-pin");
        zkml_reduction::stark::wide_exp_ext::absorb_deltas(&mut t, &deltas);
        assert_eq!(
            t.challenge_field_element::<B>().into_bigint().0[0],
            FS_PIN_DELTAS,
            "`absorb_deltas`'s transcript image moved"
        );
    }

    /// Golden challenge for [`the_packing_moved_no_fiat_shamir_byte`] case 2.
    ///
    /// **REBASELINED by the cast-record compaction** (REQUANT_REVEAL_REDUCTION.md
    /// §4.2 row C-A): the record is `value ‖ to_bits()` — 9 B for FP8 — where it
    /// was the 18-byte `sign ‖ target_sign ‖ mag ‖ mantissa ‖ k`. It moved with
    /// the requant recombination reveal, deliberately, as ONE fingerprint break.
    const FS_PIN_REVEALED: u64 = 16036379880592391949;
    /// Golden challenge for [`the_packing_moved_no_fiat_shamir_byte`] case 3.
    const FS_PIN_DELTAS: u64 = 14788285622197852875;
}
