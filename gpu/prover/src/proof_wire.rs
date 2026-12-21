//! **The wire format's PRODUCTION half MOVED to `zkml_reduction::proof_wire`**
//! (TCB_SPLIT_MAP.md step 8).
//!
//! The proof DECODER is the auditor's: `zkml_verify_file` reads a file with it
//! before it can verify anything, and that binary must not link the prover. Every
//! proof record it names had already crossed, so the codec moved with no
//! item-level surgery.
//!
//! The ENCODER travelled too, deliberately: a wire format with the writer in one
//! crate and the reader in another is two definitions of one thing, which is the
//! duplication class this split keeps finding. `write_proof_file` names no prover
//! type — it takes the same plain statement and proof the verifier does.
//!
//! **The GATES stayed here**, and that is not an oversight. Half of them build a
//! real proof through `resident::model::sound::tests`, whose fixture owns
//! `DeviceResident` handles; a gate cannot cross ahead of the thing it drives.
//! Three codec helpers (`get_b`, `put_bs`, `put_es`) are `pub` in the auditor's
//! crate so those gates can still reach them.

pub use zkml_reduction::proof_wire::*;

/// Census over a spill decoded as the verifier decodes it: the masked tail is
/// keyed on byte 8 of the statement the prover adopted, restored afterwards.
#[cfg(feature = "skel")]
pub fn census_spilled_at_statement(
    p: &zkml_reduction::resident::model::sound::ModelSoundProof,
    layers: Option<&LayerSpill>,
) -> ProofSizeCensus {
    use zkml_reduction::resident::reduce::masked_port as mp;
    let prev = mp::statement_byte();
    mp::set_statement_byte(zkml_reduction::skel::sb13().and_then(|s| s.get(8).copied()).unwrap_or(0));
    let c = census_spilled(p, layers);
    mp::set_statement_byte(prev);
    c
}

#[cfg(test)]
mod tests {
    use super::*;
    // The codec primitives these gates drive, plus the types the moved module's
    // own `use` block used to bring in scope for them.
    use crate::bf16::Bf16;
    use crate::cast::CastProof;
    use crate::fp8::Fp8;
    use crate::goldilocks::{Goldilocks, Ext};
    use crate::hash_pcs::LigeroProofExt;
    use crate::matmul::EvalClaim;
    use crate::resident::model::sound::{LayerSource, ModelSoundProof};
    use zkml_reduction::resident::model::sound::layer_exp_probe;
    use crate::stark::requant_ext::SoftmaxRequantProofExt;
    use zkml_reduction::proof_wire::{get_b, proof_to_bytes_of, put_bs, put_es};
    use zkml_verifier::sound_inference::SoundInferenceStatement;
    use zkml_verifier::wire::{self, Reader, WireError};

    type B = Goldilocks;
    #[allow(dead_code)]
    type E = crate::goldilocks::Ext;
    use crate::resident::model::sound::tests as fx;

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

    /// GATE: the honest headline proof round-trips BIT-EXACTLY, both directions,
    /// and the decoded proof still VERIFIES through the boundary entry point.
    ///
    /// The second half is the one that matters. `decode(encode(p)) == p` is a
    /// claim about a codec; "a proof that has been through bytes still convinces
    /// the verifier" is a claim about the system, and it is what an auditor
    /// receiving a file actually needs.
    #[test]
    fn a_sound_inference_proof_round_trips_through_bytes_and_still_verifies() {
        let f = fx::serialization_fixture();
        let bytes = proof_to_bytes(&f.proof);
        assert!(!bytes.is_empty());

        let back = proof_from_bytes(&bytes).expect("the honest proof decodes");
        assert_eq!(proof_to_bytes(&back), bytes, "encode(decode(b)) must equal b");

        assert!(
            crate::verifier_boundary::verify_sound_inference(&f.stmt, &back),
            "a proof reconstructed FROM BYTES must still verify"
        );
    }

    /// **GATE: the streaming walk is byte-identical to `proof_to_bytes`.**
    ///
    /// [`zkml_reduction::proof_wire::for_each_proof_part`] is the one place in the
    /// tree that restates `ModelSoundProof::put`'s top-level field order, so it is
    /// the one place that can silently drift from the codec. Concatenating its
    /// parts and comparing against `proof_to_bytes` catches BOTH failure modes: a
    /// field added to `put` and not to the walk (short output) and two fields
    /// swapped (same length, different bytes).
    ///
    /// Also pins that the split is non-trivial — one part per layer plus the
    /// scalars — because a walk that emitted the whole proof as a single part
    /// would pass a bytes comparison while buying no memory at all.
    #[test]
    fn the_streaming_walk_is_byte_identical_to_proof_to_bytes() {
        use zkml_reduction::proof_wire::{for_each_proof_part, proof_len};
        let f = fx::serialization_fixture();
        let want = proof_to_bytes(&f.proof);

        let (mut got, mut parts, mut widest) = (Vec::new(), 0usize, 0usize);
        for_each_proof_part(&f.proof, &mut |b| {
            got.extend_from_slice(b);
            parts += 1;
            widest = widest.max(b.len());
        });

        assert_eq!(got, want, "the streamed parts must concatenate to the codec's own bytes");
        assert_eq!(proof_len(&f.proof), want.len(), "proof_len must be proof_to_bytes().len()");
        // head + layers-len + one per layer + final_rf + 2 lens + attn_r + mlp_rf
        // + x0_open + x0_claim + embed_gather. The exact count is layout, so pin
        // the property that matters instead: the layers are separated.
        assert!(
            parts >= f.proof.layers.len() + 2,
            "each layer must be its own part — {parts} parts for {} layers",
            f.proof.layers.len()
        );
        assert!(
            widest < want.len(),
            "the widest part ({widest} B) must be strictly smaller than the whole \
             proof ({} B), or the walk buys no memory",
            want.len()
        );
    }

    /// **GATE: a proof written from a SPILL is byte-identical to one written
    /// from `proof.layers`** — issue #36.
    ///
    /// Spilling is a memory change, not a protocol one, and this is the sentence
    /// that has to be true for that claim: the same run, held two ways, produces
    /// the same `.zkp`. It drives the whole path — `LayerSpill::push` encodes,
    /// `write_proof_file_spilled` splices the raw bytes back under the header —
    /// and then decodes the spilled file and verifies it, so a splice that
    /// produced plausible-but-wrong bytes fails twice.
    ///
    /// It also pins `proof_len_spilled`, which computes the size from the
    /// recorded lengths WITHOUT reading the file.
    #[test]
    fn a_spilled_file_is_byte_identical_to_a_resident_one() {
        use zkml_reduction::proof_wire::{
            proof_len, proof_len_spilled, write_proof_file, write_proof_file_spilled, LayerSpill,
        };
        let mut f = fx::serialization_fixture();
        assert!(!f.proof.layers.is_empty(), "the fixture must have layers to spill");

        let dir = std::env::temp_dir().join(format!("zkml-spill-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let resident = dir.join("resident.zkp");
        let spilled = dir.join("spilled.zkp");

        write_proof_file(&resident, &f.stmt, &f.proof).expect("the resident file writes");
        let want_len = proof_len(&f.proof);

        // MOVE the layers out, exactly as the prover does: the point is that the
        // spilled arm does not hold them.
        let mut sp = LayerSpill::create(dir.join("layers.spill")).expect("the spill opens");
        let layers = std::mem::take(&mut f.proof.layers);
        for l in &layers {
            sp.push(l).expect("the spill writes");
        }
        assert_eq!(sp.len(), layers.len(), "every layer must reach the spill");
        assert_eq!(
            proof_len_spilled(&f.proof, Some(&sp)),
            want_len,
            "`proof_len_spilled` must agree with `proof_len` without reading the file"
        );
        write_proof_file_spilled(&spilled, &f.stmt, &f.proof, Some(&sp))
            .expect("the spilled file writes");

        let a = std::fs::read(&resident).expect("resident reads");
        let b = std::fs::read(&spilled).expect("spilled reads");
        assert_eq!(
            b, a,
            "SPILLING MOVED THE PROOF BYTES. It is a memory change and nothing else — look at \
             `for_each_proof_part_spilled`'s layer arm, which must copy `LayerSpill::push`'s \
             bytes verbatim and never re-encode."
        );

        // …and the decoded layers are the ones that went in.
        for (i, l) in layers.iter().enumerate() {
            let back = sp.layer(i).expect("every spilled layer decodes");
            assert_eq!(
                zkml_reduction::proof_wire::part_bytes(&back),
                zkml_reduction::proof_wire::part_bytes(l),
                "layer {i} must round-trip through the spill"
            );
        }

        // The file an auditor gets still verifies.
        let (stmt, proof) =
            zkml_reduction::proof_wire::read_proof_file(&spilled).expect("the spilled file reads");
        assert!(
            crate::verifier_boundary::verify_sound_inference(&stmt, &proof),
            "a proof written from a spill must verify"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **GATE: the census over a spill equals the census over the layers.**
    ///
    /// `census_spilled` decodes one layer at a time instead of walking a `Vec`,
    /// and every published proof-composition figure (`[PROOFCSV]`) comes out of
    /// it. A spilled arm that silently reported zeros — which is what a census
    /// walking an emptied `proof.layers` does — would be worse than no number.
    #[test]
    fn a_spilled_census_matches_the_resident_one() {
        use zkml_reduction::proof_wire::{census, census_spilled, LayerSpill};
        let mut f = fx::serialization_fixture();
        let want = census(&f.proof);
        let want_reveal = f.proof.reveal_bytes();
        assert!(want.cast_elems > 0, "the fixture census must be non-trivial");
        assert!(want_reveal > 0, "the fixture must declare some reveal bytes");

        let dir = std::env::temp_dir().join(format!("zkml-spillcen-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let mut sp = LayerSpill::create(dir.join("layers.spill")).expect("the spill opens");
        let layers = std::mem::take(&mut f.proof.layers);
        for l in &layers {
            sp.push(l).expect("the spill writes");
        }
        let got = census_spilled(&f.proof, Some(&sp));
        assert_eq!(got.total, want.total, "census total");
        assert_eq!(got.cast_reveal, want.cast_reveal, "census cast_reveal");
        assert_eq!(got.cast_elems, want.cast_elems, "census cast_elems");
        assert_eq!(got.ligero, want.ligero, "census ligero");
        assert_eq!(got.sumcheck, want.sumcheck, "census sumcheck");
        assert_eq!(got.requant, want.requant, "census requant");
        assert_eq!(got.wide_exp, want.wide_exp, "census wide_exp");
        assert_eq!(got.claims, want.claims, "census claims");

        // **THE COUNTER THAT CANNOT BE RECOVERED FROM THE FILE.** `reveal_bytes` is
        // a prover-declared accounting field that deliberately does not cross the
        // wire, so a layer decoded back off the spill reports ZERO — and summing
        // the decoded layers is exactly how the first version of this change
        // printed `reveal=0.00 MiB` in a real A/B run. `LayerSpill::push` takes it
        // while the layer is still in hand; this pins both halves of that.
        assert_eq!(
            sp.reveal_bytes(),
            want_reveal,
            "the spill must carry the reveal accumulator forward"
        );
        assert_eq!(
            sp.layer(0).expect("layer 0 decodes").reveal_bytes(),
            0,
            "a DECODED layer reports zero reveal bytes — if this ever stops being true the \
             counter started crossing the wire and `LayerSpill::reveal_bytes` is redundant"
        );

        // **THE OTHER THING TAKEN WHILE THE LAYER IS IN HAND** — and unlike
        // `reveal_bytes` this one IS recoverable from the file, just at the price
        // of decoding every layer a second time. `LayerSource::probe` re-fetches
        // when handed an empty slice, which is how the in-process verify came to
        // decode 16 layers 32 times. The gate is that the cached probe equals the
        // one a decode would produce, element for element: if they can ever
        // differ, the cache is a semantic and not an optimisation.
        assert_eq!(sp.probes().len(), layers.len(), "one probe per spilled layer, in wire order");
        for (i, want) in layers.iter().map(layer_exp_probe).enumerate() {
            assert_eq!(sp.probes()[i], want, "cached probe of layer {i} vs the layer in hand");
            assert_eq!(
                layer_exp_probe(&sp.layer(i).expect("layer decodes")),
                want,
                "probe of layer {i} DECODED off the spill — the fallback arm must agree too"
            );
        }

        // And the spill file is GONE once the handle drops — tens of gigabytes at
        // the reference shape is not something to leave behind.
        let path = sp.path().to_path_buf();
        drop(sp);
        assert!(!path.exists(), "the spill must delete itself");
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// GATE: the streamed FILE is byte-identical to the in-memory `to_file_bytes`.
    ///
    /// `write_proof_file` no longer builds the file in memory, so the frame header
    /// — magic, version, the statement blob, the proof's length prefix — is now
    /// hand-written beside `wire::frame` rather than by it. This is the pin that
    /// the two agree, and that the result still decodes and verifies.
    #[test]
    fn streamed_file_is_byte_identical_to_to_file_bytes() {
        let f = fx::serialization_fixture();
        let want = to_file_bytes(&f.stmt, &f.proof);

        let dir = std::env::temp_dir().join(format!("zkml-stream-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let path = dir.join("streamed.zkp");
        let n = zkml_reduction::proof_wire::write_proof_file(&path, &f.stmt, &f.proof)
            .expect("the file writes");
        let got = std::fs::read(&path).expect("the file reads back");
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(n, want.len(), "the reported byte count must be the file's length");
        assert_eq!(got, want, "the streamed file must be the framed bytes, byte for byte");
        let (s2, p2) = from_file_bytes(&got).expect("the streamed file decodes");
        assert_eq!(s2, f.stmt);
        assert!(
            crate::verifier_boundary::verify_sound_inference(&s2, &p2),
            "a proof read back from a STREAMED file must still verify"
        );
    }

    /// A scratch file holding `bytes`, deleted when the returned guard drops.
    fn scratch(name: &str, bytes: &[u8]) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "zkml-rdstream-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        std::fs::create_dir_all(&dir).expect("tmp dir");
        let p = dir.join(name);
        std::fs::write(&p, bytes).expect("write the scratch file");
        p
    }

    /// **GATE: the STREAMED reader is the buffered reader.**
    ///
    /// `open_proof_file` is the read-side mirror of `for_each_proof_part` — the
    /// second place in the tree that restates `ModelSoundProof`'s top-level field
    /// order, and therefore the second place that can silently drift from the
    /// codec. Same answer as on the write side: reassemble what it produced and
    /// compare the BYTES against what `read_proof_file` produced from the same
    /// file. A field added to `get` and not to the walk, or two fields swapped,
    /// fails here.
    ///
    /// Then the part that matters to an auditor: the reassembled-from-disk proof
    /// still verifies, THROUGH the streaming entry point, with the layers never
    /// resident together.
    #[test]
    fn the_streamed_reader_is_identical_to_read_proof_file() {
        use zkml_reduction::proof_wire::{open_proof_file, read_proof_file};
        let f = fx::serialization_fixture();
        let path = scratch("honest.zkp", &to_file_bytes(&f.stmt, &f.proof));

        let (s1, p1) = read_proof_file(&path).expect("the buffered reader accepts it");
        let (s2, sp) = open_proof_file(&path).expect("the streamed reader accepts it");
        assert_eq!(s1, s2, "the two readers must agree on the statement");
        assert_eq!(sp.len(), p1.layers.len(), "the streamed reader must find every layer");
        assert!(!sp.is_empty(), "a fixture with no layers would make this gate vacuous");

        // THE LAYERS ARE NOT RESIDENT. `open_proof_file` leaves the field empty on
        // purpose, so anything that reads `proof.layers` on the streamed path is
        // verifying a zero-layer model — this is the pin on that.
        assert!(sp.proof.layers.is_empty(), "the streamed proof must not carry its layers");

        let layers: Vec<_> =
            (0..sp.len()).map(|i| sp.layer(i).expect("each layer decodes")).collect();

        // THE PROBES ARE THE LAYERS. `validate_exponent_rows` reads the streamed
        // proof through `LayerExpProbe`s the SCAN took, never through the layer, so
        // a probe that disagreed with the layer it came from would be a verifier
        // reading one thing and the reduction another. There is one extraction
        // function and both arms call it, so this pins the arms rather than two
        // copies of a field list: the resident source's probes, built off the
        // reassembled layers, against the streamed source's, built during the walk.
        let resident = LayerSource::Resident(&layers);
        assert_eq!(sp.probes().len(), layers.len(), "one probe per layer");
        for i in 0..layers.len() {
            assert_eq!(
                resident.probe(i),
                Some(sp.probes()[i].clone()),
                "layer {i}: the scan's exponent probe must be the layer's own"
            );
        }

        // …and the verdict comes out of the STREAM, not the reassembly.
        assert!(
            zkml_reduction::verifier_boundary::verify_sound_inference_streamed(
                &s2,
                &sp.proof,
                &LayerSource::Streamed {
                    n: sp.len(),
                    fetch: &|i| sp.layer(i),
                    probes: sp.probes(),
                },
            ),
            "a proof verified one layer at a time off the FILE must still verify"
        );
        // …and identically with the probes WITHHELD, which is the fallback arm
        // (`LayerSource::probe` re-decodes the layer). Same verdict, one more pass.
        assert!(
            zkml_reduction::verifier_boundary::verify_sound_inference_streamed(
                &s2,
                &sp.proof,
                &LayerSource::Streamed { n: sp.len(), fetch: &|i| sp.layer(i), probes: &[] },
            ),
            "the probe cache must be an optimisation, not a semantic"
        );

        let (nd, _) = sp.decode_cost();
        let mut p2 = sp.proof;
        p2.layers = layers;
        assert_eq!(
            proof_to_bytes(&p2),
            proof_to_bytes(&p1),
            "the streamed reader must produce the codec's own proof, byte for byte"
        );
        // The split is non-trivial — a reader that decoded the whole payload as
        // one part would pass the bytes comparison and buy no memory at all.
        assert!(
            nd >= p1.layers.len() + 2,
            "each layer must be its own part — {nd} decodes for {} layers",
            p1.layers.len()
        );
        let _ = std::fs::remove_dir_all(path.parent().unwrap());
    }

    /// **GATE (malformed input): the streamed reader fails EXACTLY where the
    /// buffered one does, with the same `WireError`, and never panics.**
    ///
    /// The whole tamper suite is written against `from_file_bytes`. A second
    /// reader that accepted one more file than that one would be a hole nothing
    /// else in this repo could see, so the property asserted is agreement rather
    /// than "the streamed reader also rejects something".
    ///
    /// Both halves the brief asks for: TRUNCATION at a sweep of cut points (every
    /// offset in the framing region, then a stride over the body), and CORRUPTION
    /// at a stride over the whole file.
    #[test]
    fn the_streamed_reader_rejects_exactly_what_the_buffered_reader_rejects() {
        use zkml_reduction::proof_wire::{open_proof_file, read_proof_file};
        let f = fx::serialization_fixture();
        let buf = to_file_bytes(&f.stmt, &f.proof);
        let dir = scratch("probe.zkp", &buf);

        // `read_proof_file` and `open_proof_file` both wrap a `WireError` in an
        // `io::Error`, so the message IS the variant.
        let both = |bytes: &[u8], what: &str| {
            std::fs::write(&dir, bytes).expect("rewrite the probe");
            let a = read_proof_file(&dir).map(|(s, p)| (s, proof_to_bytes(&p)));
            let b = open_proof_file(&dir).map(|(s, sp)| {
                let mut p = ModelSoundProof {
                    layers: (0..sp.len()).map(|i| sp.layer(i)).collect::<Option<Vec<_>>>()?,
                    ..sp.proof
                };
                p.layers.shrink_to_fit();
                Some((s, proof_to_bytes(&p)))
            });
            match (a, b) {
                (Err(x), Err(y)) => assert_eq!(
                    x.to_string(),
                    y.to_string(),
                    "{what}: the two readers must refuse for the SAME reason"
                ),
                (Ok(x), Ok(Some(y))) => {
                    assert_eq!(x, y, "{what}: both accepted, so both must decode the same proof")
                }
                (Ok(_), Ok(None)) => {
                    panic!("{what}: the buffered reader accepted and a streamed layer would not decode")
                }
                (a, b) => panic!(
                    "{what}: the readers disagree — buffered {:?}, streamed {:?}",
                    a.err().map(|e| e.to_string()),
                    b.err().map(|e| e.to_string())
                ),
            }
        };

        both(&buf, "control");

        // TRUNCATION. Every offset in the framing region, where the length
        // prefixes and the magic live, then a stride through the body.
        let stride = (buf.len() / 96).max(1);
        for cut in (0..buf.len()).filter(|&i| i < 40 || i % stride == 0) {
            both(&buf[..cut], &format!("truncated to {cut}"));
        }
        // …and one byte past the end.
        let mut extra = buf.clone();
        extra.push(0);
        both(&extra, "one byte stapled to the end");

        // CORRUPTION. A stride over the whole file — statement region and proof
        // region — flipping one bit.
        for i in (0..buf.len()).step_by(stride) {
            let mut m = buf.clone();
            m[i] ^= 1;
            both(&m, &format!("bit flipped at {i}"));
        }
        // …and the two forged length prefixes the brief names, which are the ones
        // that make a naive decoder allocate instead of refuse.
        for forged in [u64::MAX, 0u64, buf.len() as u64] {
            let mut m = buf.clone();
            m[12..20].copy_from_slice(&forged.to_le_bytes());
            both(&m, &format!("statement length forged to {forged}"));
        }
        let _ = std::fs::remove_dir_all(dir.parent().unwrap());
    }

    /// GATE: the framed `(statement, proof)` container round-trips, and the pair
    /// recovered from bytes verifies with NO object shared with the prover.
    #[test]
    fn the_framed_container_round_trips_and_the_recovered_pair_verifies() {
        let f = fx::serialization_fixture();
        let buf = to_file_bytes(&f.stmt, &f.proof);
        let (s2, p2) = from_file_bytes(&buf).expect("decodes");
        assert_eq!(s2, f.stmt);
        assert_eq!(to_file_bytes(&s2, &p2), buf, "re-encoding is byte-identical");
        assert!(crate::verifier_boundary::verify_sound_inference(&s2, &p2));
    }

    /// GATE (tamper): flipping ONE BIT of the serialized bytes must produce a
    /// rejection or a decode error — never a panic, never silent acceptance.
    ///
    /// Three named positions plus a stride sweep. The named ones are the
    /// structurally interesting targets the brief asks for:
    ///   * a byte inside a Merkle root (in a Ligero opening's path),
    ///   * a claimed value (`x0_claim.value`, the terminal claim),
    ///   * a length prefix.
    #[test]
    fn a_single_tampered_byte_rejects_and_never_panics() {
        let f = fx::serialization_fixture();
        let buf = to_file_bytes(&f.stmt, &f.proof);

        let outcome = |buf: &[u8]| -> &'static str {
            match from_file_bytes(buf) {
                Err(_) => "decode-error",
                Ok((s, p)) => {
                    if crate::verifier_boundary::verify_sound_inference(&s, &p) {
                        "ACCEPTED"
                    } else {
                        "rejected"
                    }
                }
            }
        };
        assert_eq!(outcome(&buf), "ACCEPTED", "control: the untampered bytes verify");

        // --- 1. a MERKLE ROOT byte, inside the x0 opening's first Merkle path.
        // Located honestly: read the node out of the proof (`wire_parts` is the
        // accessor added for the codec) and find its 32 bytes in the buffer.
        let (_, cols) = f.proof.x0_open.wire_parts();
        let node: [u8; 32] = cols
            .iter()
            .find_map(|(_, _, path)| path.first().copied())
            .expect("the x0 opening carries at least one Merkle path node");
        let hits: Vec<usize> =
            (0..buf.len().saturating_sub(32)).filter(|&i| buf[i..i + 32] == node).collect();
        // At these toy dims one node can appear in several columns' paths (a
        // 4-leaf tree shares siblings), so the count is not 1. Flipping the FIRST
        // occurrence corrupts exactly one path, which is the property under test.
        assert!(!hits.is_empty(), "the Merkle node appears in the encoding");
        let mut m = buf.clone();
        m[hits[0] + 7] ^= 1;
        assert_ne!(
            outcome(&m),
            "ACCEPTED",
            "a tampered Merkle node in a committed opening must not be accepted"
        );

        // --- 2. a CLAIMED VALUE: the low byte of `x0_claim.value.c0`. It is the
        // last field encoded, so it sits at a known offset from the end.
        let mut m = buf.clone();
        let n = m.len();
        m[n - 16] ^= 1; // c0's least-significant byte (c1 is the final 8)
        assert_ne!(outcome(&m), "ACCEPTED", "a tampered terminal claim must not be accepted");

        // --- 3. a LENGTH PREFIX: the framed statement length.
        let mut m = buf.clone();
        m[12..20].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(outcome(&m), "decode-error", "a forged length prefix must be a decode error");
        let mut m = buf.clone();
        m[12..20].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(outcome(&m), "decode-error", "a zeroed length prefix must be a decode error");

        // --- 4. a sweep. Nothing may panic, and NOTHING may be accepted — in the
        // proof region or the statement region.
        //
        // The statement half of that used to carry an exception: `silu_table` was
        // 256 entries of which 6 were load-bearing, so 250 bytes per layer could
        // be flipped and the proof still verified. Deriving the table from
        // `LayerStatement::silu_format` (2026-08-04, `archive:verifier-boundary`
        // finding (A)) removed the array, and with it the exception: "flip any
        // byte of the file and it rejects" is now TRUE without a footnote.
        let stmt_end = 20 + f.stmt.to_bytes().len();
        let stride = (buf.len() / 64).max(1);
        let mut accepted: Vec<usize> = Vec::new();
        for i in (0..buf.len()).step_by(stride) {
            let mut m = buf.clone();
            m[i] ^= 1;
            if outcome(&m) == "ACCEPTED" {
                accepted.push(i);
            }
        }
        // The PROOF region is covered EXHAUSTIVELY — every byte, not these 64
        // samples — by `not_one_byte_of_a_serialized_proof_can_be_flipped_and_still_verify`.
        // This gate keeps the two properties a sweep over the whole FILE can
        // give: nothing panics anywhere, and the statement region has no unbound
        // bytes.
        //
        // Sampling was not enough on its own, and that is worth remembering: when
        // the reveal packing and the Ligero node deduplication shrank the proof,
        // these 64 sample points moved and one landed on an unbound byte for the
        // first time. A sampled sweep can catch a systematically unbound region;
        // only an exhaustive one can prove there is none.
        let named: Vec<(usize, String)> = accepted
            .iter()
            .copied()
            .filter(|&i| (20..stmt_end).contains(&i))
            .map(|i| (i, stmt_field_at(&f.stmt, i - 20)))
            .collect();
        assert!(
            named.is_empty(),
            "a flipped STATEMENT byte was ACCEPTED at {named:?}. There is no longer any \
             unbound region in the statement (the SiLU table is derived, not carried), so \
             this is a NEW hole and the field name above says where."
        );
    }

    /// Map a byte offset inside a serialized statement to the field it lies in,
    /// by mutating one field at a time and taking the first differing byte as
    /// that field's start. Used by the tamper sweep to NAME what it accepted
    /// instead of printing a number.
    fn stmt_field_at(base: &SoundInferenceStatement, off: usize) -> String {
        let bb = base.to_bytes();
        type P = (&'static str, Box<dyn Fn(&mut SoundInferenceStatement)>);
        let probes: Vec<P> = vec![
            ("pcs_queries", Box::new(|s: &mut SoundInferenceStatement| s.pcs_queries += 1)),
            ("dims", Box::new(|s: &mut SoundInferenceStatement| s.dims.n_vocab_vars += 1)),
            ("rope", Box::new(|s: &mut SoundInferenceStatement| s.rope.q_base += 1)),
            ("x0_root", Box::new(|s: &mut SoundInferenceStatement| s.x0_root[0] ^= 1)),
            ("x0_frac", Box::new(|s: &mut SoundInferenceStatement| s.x0_frac += 1)),
            ("w_unemb_root", Box::new(|s: &mut SoundInferenceStatement| s.w_unemb_root[0] ^= 1)),
            ("logits_value", Box::new(|s: &mut SoundInferenceStatement| s.logits_value[0] ^= 1)),
            ("roots", Box::new(|s: &mut SoundInferenceStatement| s.layers[0].roots.gate[0] ^= 1)),
            ("declared", Box::new(|s: &mut SoundInferenceStatement| s.layers[0].declared.x3 += 1)),
            ("leaves", Box::new(|s: &mut SoundInferenceStatement| s.layers[0].leaves.down += 1)),
            ("mlp_table_inputs", Box::new(|s: &mut SoundInferenceStatement| s.layers[0].mlp_table_inputs[0] += 1)),
            ("mlp_table_outputs", Box::new(|s: &mut SoundInferenceStatement| s.layers[0].mlp_table_outputs[0] += 1)),
            ("silu_format", Box::new(|s: &mut SoundInferenceStatement| s.layers[0].silu_format ^= 1)),
            ("silu_index", Box::new(|s: &mut SoundInferenceStatement| s.layers[0].silu_index.gate_frac += 1)),
        ];
        let mut marks: Vec<(usize, &str)> = Vec::new();
        for (n, f) in &probes {
            let mut m = base.clone();
            f(&mut m);
            let mb = m.to_bytes();
            if let Some(i) = (0..bb.len().min(mb.len())).find(|&i| bb[i] != mb[i]) {
                marks.push((i, n));
            }
        }
        marks.sort();
        let mut cur = "start";
        for (i, n) in &marks {
            if *i <= off {
                cur = n;
            }
        }
        cur.to_string()
    }

    /// **THE UNBOUND REGION IS GONE — the after-state of what the byte sweep
    /// found.**
    ///
    /// The sweep used to report that only 6 of the 256 `silu_table` entries in the
    /// statement were load-bearing; 250 could be changed and the proof still
    /// verified. That was CORRECT behaviour (an unused table entry does not enter
    /// the computation) and it bounded the tamper claim: "flip any byte of the
    /// file and it rejects" was false, with a named exception.
    ///
    /// Since 2026-08-04 the array is not in the statement at all. One byte —
    /// `LayerStatement::silu_format` — names WHICH public nonlinearity, and the
    /// verifier recomputes all 256 entries from the definition
    /// (`resident::mlp::sound::silu_public_table`). So:
    ///
    ///  * the exception is retired: the sweep above now demands that NO statement
    ///    byte be accepted;
    ///  * the selector byte is BOUND, and this gate proves it both ways;
    ///  * the statement shrinks by `SILU_TABLE_LEN * 8 - 1` = 2047 B per layer
    ///    (32 KiB at L=16), measured below.
    ///
    /// The soundness half of the same change — that a table which is not a public
    /// SiLU can no longer be stated at all — lives at
    /// `verifier_boundary::silu_derivation_gate`.
    #[test]
    fn the_silu_table_is_derived_so_the_statement_has_no_unbound_region() {
        let f = fx::serialization_fixture();
        assert!(crate::verifier_boundary::verify_sound_inference(&f.stmt, &f.proof));

        // The selector is load-bearing in BOTH directions.
        let mut m = f.stmt.clone();
        m.layers[0].silu_format ^= 1;
        assert!(
            !crate::verifier_boundary::verify_sound_inference(&m, &f.proof),
            "flipping the nonlinearity selector must reject — the verifier derives the \
             other public table and the gather no longer matches its spec"
        );
        let mut m = f.stmt.clone();
        m.layers[0].silu_format = 200;
        assert!(
            !crate::verifier_boundary::verify_sound_inference(&m, &f.proof),
            "an unknown selector must reject rather than default"
        );

        // And it round-trips on the wire as one byte, not 2 KiB.
        let bytes = f.stmt.to_bytes();
        let back = SoundInferenceStatement::from_bytes(&bytes).expect("decodes");
        assert_eq!(back, f.stmt);
        let per_layer = {
            let mut s0 = f.stmt.clone();
            s0.layers.clear();
            (bytes.len() - s0.to_bytes().len()) / f.stmt.layers.len()
        };
        // The exact arithmetic, so a codec change that quietly re-adds the array
        // shows up as a number rather than as a feeling:
        //   removed  8 B vec length prefix + 256 x 8 B payload = 2056 B
        //   removed  4 B  `LeafFracs::silu` (now derived from the format)
        //   added    1 B  `LayerStatement::silu_format`
        let saved = 8 + crate::resident::mlp::sound::SILU_TABLE_LEN * 8 + 4 - 1;
        assert_eq!(saved, 2059);
        println!(
            "statement: {per_layer} B/layer (was {} B); deriving the SiLU table saved \
             {saved} B/layer = {} KiB at L=16, and removed {} entries of which 250 were \
             bound by nothing",
            per_layer + saved,
            saved * 16 / 1024,
            crate::resident::mlp::sound::SILU_TABLE_LEN
        );
    }

    /// **FINDING #12, EXECUTED.** The prover-declared `reveal_bytes` counters are
    /// read by no verifier — so on the wire they are bytes an adversary may set
    /// freely without changing the verdict.
    ///
    /// Recorded as a gate rather than a sentence because `archive:verifier-boundary`
    /// listed them as a smell inferred from a `grep`. This is the demonstration:
    /// set one to a lie and watch the proof still verify.
    #[test]
    fn the_verifier_unread_metering_counters_are_not_bound() {
        let mut f = fx::serialization_fixture();
        assert!(crate::verifier_boundary::verify_sound_inference(&f.stmt, &f.proof));
        f.proof.layers[0].mlp.reveal_bytes = 0xdead_beef;
        f.proof.layers[0].attn.reveal_bytes = 1;
        f.proof.layers[0].mlp.mlp.lookup.reveal_bytes = usize::MAX;
        f.proof.layers[0].attn.n1_cast.reveal_bytes = 7;
        assert!(
            crate::verifier_boundary::verify_sound_inference(&f.stmt, &f.proof),
            "if this now REJECTS, some verifier started reading a metering counter — \
             good news, but finding #12 and the census's `metering` bucket need updating"
        );
    }

    /// GATE (malformed input): every truncation rejects cleanly.
    ///
    /// The repo has already found a truncation that reached an out-of-bounds
    /// panic. This sweeps EVERY prefix of a real serialized proof.
    #[test]
    fn every_truncation_of_a_real_proof_rejects_cleanly() {
        let f = fx::serialization_fixture();
        let buf = to_file_bytes(&f.stmt, &f.proof);
        for cut in 0..buf.len() {
            assert!(
                from_file_bytes(&buf[..cut]).is_err(),
                "a proof truncated to {cut}/{} bytes must be refused",
                buf.len()
            );
        }
        let mut extra = buf.clone();
        extra.push(0);
        assert_eq!(
            from_file_bytes(&extra).err(),
            Some(WireError::TrailingBytes),
            "a proof with a byte stapled to the end is not the proof it decodes to"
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

    /// MEASUREMENT: the per-part byte census, and the per-element cast cost
    /// settled by the serializer rather than by an accumulator.
    ///
    /// `archive:verifier-boundary` §8: the inference headline (686.25 MiB) charged
    /// 12 B per cast element via `resident::reduce`'s `n * (1 + 8 + size_of::<T>())`
    /// — the D→H transfer width, not the record — while training charged 18 B via
    /// `CAST_PROOF_BYTES_PER_ELEM`. Both ledgers now count the record. Since the
    /// reveal packing the wire charges neither: a sign bit, a minimal varint and
    /// a 3-byte dyadic target, which at every magnitude a real model produces is
    /// between 4 and 8 bytes. This asserts what the BYTES say, as an interval,
    /// because a variable-width encoding has no single constant to assert.
    #[test]
    fn the_cast_reveal_costs_between_four_and_twelve_bytes_per_element_on_the_wire() {
        let f = fx::serialization_fixture();
        let c = census(&f.proof);
        assert_eq!(c.total, proof_to_bytes(&f.proof).len());
        assert!(c.cast_elems > 0, "the fixture reveals casts");
        let per = c.bytes_per_cast_elem();
        // 4 B is the floor (bitmap eighth + one varint byte + 3 B dyadic); 12 B
        // was the UNPACKED record, so reaching it again means the packing is gone.
        assert!(
            (4.0..12.0).contains(&per),
            "measured {per:.3} B per cast element, outside the packed record's \
             range: 4 B is the floor and 12 B was the old fixed-width record"
        );
        println!(
            "PROOF SIZE CENSUS (fixture): total {} B | cast reveal {} B over {} elems \
             ({:.2} B/elem) | lookup perm {} B | ligero {} B",
            c.total, c.cast_reveal, c.cast_elems, per, c.lookup_perm, c.ligero
        );
    }

    /// **THE CONSERVATION GATE, UNDER THE SHARED-α ARM** — `wire::VERSION` 24.
    ///
    /// The gate above runs on the SHIPPING arm, where `wexp_shared` is `None`
    /// and the only new byte is its `Option` tag. That watches the tag and
    /// nothing else: the census branch that splits the layer's table side —
    /// tree to `lookup_perm`, the one multiplicity opening to `ligero` — is
    /// never entered, so a walk that forgot it would still be green. This is the
    /// same fixture with the three arm overrides on, and it asserts the arm
    /// ENGAGED (every layer carries a table side) before it asserts the total,
    /// because a census gate on a proof where the arm silently fell back would
    /// be the vacuous version of itself.
    #[test]
    fn the_census_accounts_for_every_proof_byte_under_the_shared_alpha_arm() {
        let _c = zkml_reduction::committed_wide_exp::CommittedWideExpOverride::on(true);
        let _f = zkml_reduction::committed_wide_exp::WexpFtreeOverride::on(true);
        let _s = zkml_reduction::committed_wide_exp::WexpSharedAlphaOverride::on(true);
        let f = fx::serialization_fixture();
        assert!(
            !f.proof.layers.is_empty()
                && f.proof.layers.iter().all(|l| l.attn.wexp_shared.is_some()),
            "the arm did not engage — every layer must carry exactly one shared table side"
        );
        let c = census(&f.proof);
        assert_eq!(
            c.total,
            proof_to_bytes(&f.proof).len(),
            "the census must total the WIRE under the shared arm too: total {} vs bucketed {}",
            c.total,
            c.bucketed()
        );
        assert_eq!(c.total, c.bucketed(), "every byte lands in exactly one bucket");
        assert!(c.lookup_perm > 0, "the layer's table side is booked to `lookup_perm`");
        println!(
            "PROOF SIZE CENSUS (shared-α): total {} B | lookup_perm {} B | ligero {} B | \
             wide_exp {} B",
            c.total, c.lookup_perm, c.ligero, c.wide_exp
        );
    }

    /// **THE CONSERVATION GATE, UNDER THE FUSED ARM** — `wire::VERSION` 26.
    ///
    /// The two gates above never enter the fused branch: `CommittedWideExpProof`
    /// gained a discriminant byte, a `BatchClaimsProof` pair and two
    /// `LigeroProofExt`s, and lost 29 openings, so a census walk that did not
    /// follow the new field would be green on both of them and wrong on every
    /// private-profile proof the moment the flag is set. Asserts the arm
    /// ENGAGED before it asserts the total, because a census gate on a proof
    /// where the arm silently fell back is the vacuous version of itself.
    #[test]
    fn the_census_accounts_for_every_proof_byte_under_the_fused_arm() {
        let _c = zkml_reduction::committed_wide_exp::CommittedWideExpOverride::on(true);
        let _f = zkml_reduction::committed_wide_exp::WexpFtreeOverride::on(true);
        let _s = zkml_reduction::committed_wide_exp::WexpSharedAlphaOverride::on(true);
        let _u = zkml_reduction::committed_wide_exp::WexpFusedOverride::on(true);
        let f = fx::serialization_fixture();
        let blocks: Vec<_> =
            f.proof.layers.iter().flat_map(|l| l.attn.heads.iter()).flat_map(|h| &h.wide_exp_c).collect();
        assert!(!blocks.is_empty(), "the committed wide-exp arm did not engage");
        assert!(
            blocks.iter().all(|b| b.fused.is_some() && b.col_comms.len() == 1),
            "the FUSED arm did not engage — every committed block must carry one root per arity"
        );
        let c = census(&f.proof);
        assert_eq!(
            c.total,
            proof_to_bytes(&f.proof).len(),
            "the census must total the WIRE under the fused arm too: total {} vs bucketed {}",
            c.total,
            c.bucketed()
        );
        assert_eq!(c.total, c.bucketed(), "every byte lands in exactly one bucket");
        println!(
            "PROOF SIZE CENSUS (fused): total {} B | ligero {} B | wide_exp {} B",
            c.total, c.ligero, c.wide_exp
        );
    }

    /// **THE CONSERVATION GATE, UNDER THE COMMITTED MLP-LOOKUP ARM.**
    ///
    /// None of the three gates above enters `MlpHalfProof::gate_logup`: the arm
    /// is off unless `ZKML_COMMITTED_MLP_LOOKUP` is set, and the ONE
    /// configuration that sets it is a PRIVACY PROFILE — which is precisely the
    /// configuration no census gate ran under. So the walk skipped three
    /// commitment roots (`silu_comm`, `logup.h0_comm`, `logup.h1_comm`), both of
    /// the LogUp's sum-checks and three of its five handed scalars, every gate
    /// stayed green, and `zkml_prove_to_file`'s own conservation assert fired at
    /// the END of a real `private-weights` run — after the `.zkp` was written.
    /// MEASURED there at L=1 seq 2^6 real 1B widths: 32 + 32 + 32 B of roots,
    /// 920 B of `sc_a` and 1224 B of `sc_b` at 19 rounds, 48 B of scalars,
    /// 2288 B in all.
    ///
    /// Asserts the arm ENGAGED before it asserts the total, because a census
    /// gate on a proof where the arm silently fell back is the vacuous version
    /// of itself.
    #[test]
    fn the_census_accounts_for_every_proof_byte_under_the_committed_mlp_lookup_arm() {
        let _l = zkml_reduction::resident::mlp::sound::CommittedMlpLookupOverride::on(2);
        let f = fx::serialization_fixture();
        assert!(
            !f.proof.layers.is_empty()
                && f.proof.layers.iter().all(|l| l.mlp.mlp.gate_logup.is_some()),
            "the committed MLP-lookup arm did not engage — every layer must carry a gate LogUp"
        );
        let c = census(&f.proof);
        assert_eq!(
            c.total,
            proof_to_bytes(&f.proof).len(),
            "the census must total the WIRE under the gate-LogUp arm too: total {} vs bucketed {}",
            c.total,
            c.bucketed()
        );
        assert_eq!(c.total, c.bucketed(), "every byte lands in exactly one bucket");
        println!(
            "PROOF SIZE CENSUS (gate LogUp): total {} B | ligero {} B | lookup_perm {} B | \
             sumcheck {} B",
            c.total, c.ligero, c.lookup_perm, c.sumcheck
        );
    }

    /// **THE CONSERVATION GATE.** Every serialized byte lands in exactly one
    /// bucket.
    ///
    /// Before 2026-08-12 the census had four buckets and no total check: at this
    /// fixture Ligero + cast + lookup + metering came to just over half the
    /// proof, and the other ~48% was attributed to nothing. Every proof-size
    /// percentage this repo quotes divides by `census.total`, so an
    /// unattributed half means none of those percentages could be checked
    /// against each other or summed.
    ///
    /// The gate is `bucketed() == total`, which is the shape that cannot go
    /// vacuous: there is no residual bucket to absorb a byte the walk forgets,
    /// so ADDING a field to any proof type, changing a length prefix, or
    /// dropping a bucket all fail here immediately. The breakdown is printed so
    /// the failure message tells you which bucket moved.
    #[test]
    fn the_census_accounts_for_every_proof_byte() {
        let f = fx::serialization_fixture();
        let c = census(&f.proof);
        assert_eq!(c.total, proof_to_bytes(&f.proof).len(), "the census must total the WIRE");
        let pct = |b: usize| 100.0 * b as f64 / c.total as f64;
        let breakdown = format!(
            "total {} B = ligero {} ({:.2}%) + wide_exp {} ({:.2}%) + requant {} ({:.2}%) \
             + cast_reveal {} ({:.2}%) + sumcheck {} ({:.2}%) + claims {} ({:.2}%) \
             + lookup_perm {} ({:.2}%)",
            c.total,
            c.ligero,
            pct(c.ligero),
            c.wide_exp,
            pct(c.wide_exp),
            c.requant,
            pct(c.requant),
            c.cast_reveal,
            pct(c.cast_reveal),
            c.sumcheck,
            pct(c.sumcheck),
            c.claims,
            pct(c.claims),
            c.lookup_perm,
            pct(c.lookup_perm),
        );
        println!("PROOF SIZE CENSUS: {breakdown}");
        assert_eq!(
            c.unbucketed(),
            0,
            "the census lost {} B of {} B ({:.2}%). Some `ProofWire::put` writes bytes \
             `census` does not walk — add the bucket, do not widen this. {breakdown}",
            c.unbucketed(),
            c.total,
            100.0 * c.unbucketed() as f64 / c.total as f64
        );
        // And no bucket may be silently empty: a zeroed bucket would satisfy
        // conservation while hiding its term inside `claims`.
        for (name, b) in [
            ("ligero", c.ligero),
            ("cast_reveal", c.cast_reveal),
            ("lookup_perm", c.lookup_perm),
            ("sumcheck", c.sumcheck),
            ("requant", c.requant),
            ("wide_exp", c.wide_exp),
            ("claims", c.claims),
        ] {
            assert!(b > 0, "bucket `{name}` is empty — conservation would still hold. {breakdown}");
        }
    }

    /// **THE EXHAUSTIVE TAMPER SWEEP: NOT ONE BYTE OF THE PROOF IS UNBOUND.**
    ///
    /// `a_single_tampered_byte_rejects_and_never_panics` samples 64 offsets. That
    /// is enough to catch a systematically unbound region and not enough to
    /// characterise one: when the reveal packing and the Ligero node
    /// deduplication shrank the proof, the 64 samples moved and one landed — for
    /// the first time — on a byte that could be flipped and still verify.
    ///
    /// It was pre-existing and already documented. 120 of the proof's bytes were
    /// the NESTED `reveal_bytes` metering counters (`archive:verifier-boundary`
    /// finding #12), which no verifier reads;
    /// `ModelSoundProof::reveal_bytes()` sums only the two TOP-level counters per
    /// layer, so even a probe comparing that accumulator could not see the nested
    /// ones move. They are no longer serialized, so the exception is gone rather
    /// than merely bounded, and this gate asserts the unqualified property.
    ///
    /// # EXHAUSTIVE IN RELEASE ONLY — and the reason is not squeamishness
    ///
    /// The sweep costs one full `verify_sound_inference` per proof BYTE, so it
    /// scales as `proof_bytes × verify_cost`, and BOTH factors grew when `T` went
    /// 40 → 241 (a bigger proof to sweep, 241 Merkle paths per opening to check
    /// instead of 40). In the debug profile it became the longest test in the
    /// repo by a wide margin — over two hours, and the last thing every
    /// `cargo test --workspace` waits on, on every branch at once.
    ///
    /// Release runs it exhaustively and is the GATE OF RECORD for the
    /// unqualified property. Debug runs the same body over a strided sample, on
    /// the same precedent and for the same reason as [`crate::train_wire`]'s
    /// `MUTATION_STRIDE`: a prime stride coprime to every field width in the
    /// format walks through every region of the proof instead of landing on one
    /// alignment.
    ///
    /// **Do not read a green debug run as the exhaustive claim.** The history in
    /// this very doc comment is why: a 64-sample sweep is what MISSED the unbound
    /// `reveal_bytes` region, and it only landed on it by accident when the proof
    /// shrank. The strided arm is a smoke test for a systematically unbound
    /// region; it cannot characterise one. Both arms name their mode in the pass
    /// line AND in the failure message, so no log can be quoted for a stronger
    /// claim than the run it came from earned.
    #[test]
    fn not_one_byte_of_a_serialized_proof_can_be_flipped_and_still_verify() {
        let f = fx::serialization_fixture();
        let bytes = proof_to_bytes(&f.proof);

        // Coprime to every field width in the format, so the sampled positions do
        // not land on one alignment. Same constant and same argument as
        // `train_wire::no_two_byte_strings_decode_to_the_same_training_step_proof`.
        const MUTATION_STRIDE: usize = 397;
        let (mode, positions): (&str, Vec<usize>) = if cfg!(debug_assertions) {
            ("STRIDED", (0..bytes.len()).step_by(MUTATION_STRIDE).collect())
        } else {
            ("EXHAUSTIVE", (0..bytes.len()).collect())
        };

        let real = |p: &ModelSoundProof| {
            crate::verifier_boundary::verify_sound_inference(&f.stmt, p)
        };
        let c = flip_sweep(&bytes, &positions, &real);
        println!(
            "{mode} tamper sweep COUNTS: tried {}, decode refused by name {:?}, \
             verify rejected (bool verdict, no name) {}, panics {}, accepted {} \
             (proof is {} bytes, {} positions)",
            c.tried,
            c.decode_refused,
            c.verify_rejected,
            c.panics,
            c.accepted.len(),
            bytes.len(),
            positions.len()
        );
        if let Err(why) = flip_sweep_verdict(&c, positions.len()) {
            panic!("{mode} sweep FAILED: {why}; accepted offsets {:?}", c.accepted);
        }
    }

    /// One flipped bit per position, outcome counted by kind. A panic in decode
    /// or verify is counted, never turned into a pass.
    #[derive(Default, Debug)]
    struct FlipCounts {
        tried: usize,
        decode_refused: std::collections::BTreeMap<String, usize>,
        verify_rejected: usize,
        panics: usize,
        accepted: Vec<usize>,
    }

    fn flip_sweep(
        bytes: &[u8],
        positions: &[usize],
        verify: &(dyn Fn(&ModelSoundProof) -> bool + Sync),
    ) -> FlipCounts {
        use rayon::prelude::*;
        let mut c = positions
            .par_iter()
            .fold(
                || (bytes.to_vec(), FlipCounts::default()),
                |(mut m, mut c), &i| {
                    m[i] ^= 1;
                    c.tried += 1;
                    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        match crate::proof_wire::proof_from_bytes(&m) {
                            Err(e) => Err(format!("{e:?}")),
                            Ok(p2) => Ok(verify(&p2)),
                        }
                    }));
                    m[i] ^= 1;
                    match r {
                        Err(_) => c.panics += 1,
                        Ok(Err(name)) => *c.decode_refused.entry(name).or_insert(0) += 1,
                        Ok(Ok(true)) => c.accepted.push(i),
                        Ok(Ok(false)) => c.verify_rejected += 1,
                    }
                    (m, c)
                },
            )
            .map(|(_, c)| c)
            .reduce(FlipCounts::default, |mut a, b| {
                a.tried += b.tried;
                for (k, v) in b.decode_refused {
                    *a.decode_refused.entry(k).or_insert(0) += v;
                }
                a.verify_rejected += b.verify_rejected;
                a.panics += b.panics;
                a.accepted.extend(b.accepted);
                a
            });
        c.accepted.sort_unstable();
        c
    }

    fn flip_sweep_verdict(c: &FlipCounts, n: usize) -> Result<(), String> {
        let refused: usize = c.decode_refused.values().sum();
        if n == 0 || c.tried != n {
            return Err(format!("tried {} of {} positions", c.tried, n));
        }
        if refused + c.verify_rejected + c.panics + c.accepted.len() != c.tried {
            return Err("outcome kinds do not add up to tried".into());
        }
        if c.panics != 0 {
            return Err(format!("{} panics", c.panics));
        }
        if !c.accepted.is_empty() {
            return Err(format!("{} flipped proofs accepted", c.accepted.len()));
        }
        Ok(())
    }

    /// CONTROL for the sweep above: a verifier that accepts every decodable
    /// proof, and one that panics, must each make the verdict FAIL. If either
    /// control passes, the sweep cannot fail and proves nothing.
    #[test]
    fn the_flip_sweep_fails_on_a_weakened_or_panicking_verifier() {
        let f = fx::serialization_fixture();
        let bytes = proof_to_bytes(&f.proof);
        let positions: Vec<usize> = (0..bytes.len()).step_by(397).take(12).collect();

        let weak = flip_sweep(&bytes, &positions, &|_p: &ModelSoundProof| true);
        println!("CONTROL weak verifier: {weak:?}");
        assert!(!weak.accepted.is_empty(), "control is vacuous: no flip decodes");
        assert!(flip_sweep_verdict(&weak, positions.len()).is_err());

        let boom = flip_sweep(&bytes, &positions, &|_p: &ModelSoundProof| panic!("planted"));
        println!("CONTROL panicking verifier: {boom:?}");
        assert!(boom.panics > 0, "control is vacuous: no flip decodes");
        assert!(flip_sweep_verdict(&boom, positions.len()).is_err());

        // The real verifier on the same positions passes the same verdict.
        let real = |p: &ModelSoundProof| {
            crate::verifier_boundary::verify_sound_inference(&f.stmt, p)
        };
        let ok = flip_sweep(&bytes, &positions, &real);
        assert!(flip_sweep_verdict(&ok, positions.len()).is_ok(), "{ok:?}");
    }

    /// **THE REVEAL LAYER IS PACKED, AND STAYS PACKED.**
    ///
    /// The reveal layer used to spend a full `u64` on every small integer in it:
    /// a wide-exponent digit is 8 BITS wide and cost 8 bytes plus an 8-byte `Vec`
    /// length prefix per element (72.25 B to ship 8), `rem_sign` cost one byte
    /// per bit, and a revealed magnitude that never exceeded 2^29 at any measured
    /// shape cost 8 bytes. Packing the three buckets removed **45.6% of the whole
    /// proof** and changed no soundness property, no verifier obligation and no
    /// Fiat-Shamir byte.
    ///
    /// This gate is what stops that regressing. It is written as bounds on the
    /// per-element cost rather than as golden byte counts, so it survives a
    /// change of fixture but fails immediately if any of the three payloads goes
    /// back to a fixed-width slot.
    #[test]
    fn the_reveal_layer_is_packed_not_padded() {
        let f = fx::serialization_fixture();
        let c = census(&f.proof);
        let pct = |b: usize| 100.0 * b as f64 / c.total as f64;
        println!(
            "PACKED REVEAL LAYER (fixture, total {} B): \
             cast {} B ({:.2}%, {:.2} B/elem, max mag {}) | \
             requant {} B ({:.2}%, max mag {}) | \
             wide_exp {} B ({:.2}%, max delta {}) | \
             reveal layer {:.2}% of proof",
            c.total,
            c.cast_reveal,
            pct(c.cast_reveal),
            c.bytes_per_cast_elem(),
            c.max_cast_mag,
            c.requant,
            pct(c.requant),
            c.max_requant_mag,
            c.wide_exp,
            pct(c.wide_exp),
            c.max_wide_exp_delta,
            pct(c.reveal_layer()),
        );
        // The delta is capped at `2^MAX_DELTA_BITS` BY THE VERIFIER, which is
        // what makes the wide-exp win structural rather than a property of this
        // fixture's data: a varint of a value below 2^62 is at most 9 bytes,
        // against the 8 SEPARATE values (~9 B after packing, 64 B in the FS
        // image) the reveal used to carry per element.
        assert!(
            c.max_wide_exp_delta
                < (1u64 << zkml_reduction::stark::wide_exp_ext::MAX_DELTA_BITS),
            "a revealed wide-exp delta ({}) is at or above the budget the verifier \
             enforces — the reveal and its bound have drifted apart",
            c.max_wide_exp_delta
        );
        // The old fixed record was 12 B/element: bool(1) + u64(8) + dyadic(3).
        // A packed record cannot exceed 1/8 + 10 + 3 and in practice is ~6, so
        // anything at or above 12 means the fixed-width encoding is back.
        let per = c.bytes_per_cast_elem();
        assert!(
            per < 12.0,
            "cast reveal costs {per:.2} B/element — 12 B was the UNPACKED record, \
             so the packing has been reverted or bypassed"
        );
        // Conservation is checked in its own gate; here we only need the reveal
        // layer to still be a real share of the proof, so that a future reading
        // of this percentage is not divided into a bucket that quietly emptied.
        assert!(c.reveal_layer() > 0 && c.reveal_layer() < c.total);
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
    /// `docs/analysis/l16-profile.md` measured the leaf around it,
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
    /// `zkml_reduction::proof_wire` and hard-coded here on purpose: a gate that
    /// imported the constant would follow it if someone raised it past every
    /// size this tests, and stop testing the parallel path without failing.
    #[test]
    fn the_parallel_packers_agree_with_the_serial_ones() {
        use ark_ff::PrimeField;
        const HALF: u64 = (zkml_reduction::proof_wire::GOLDILOCKS_MODULUS - 1) / 2;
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
                        zkml_reduction::proof_wire::GOLDILOCKS_MODULUS - raw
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

    /// **NO COMMITMENT IS OPENED TWICE — and the lever was on the other side.**
    ///
    /// A spike once reported "34 commitments against 1330 openings" and
    /// concluded that batching the openings which SHARE a commitment was worth
    /// ~35% of proof size. The ratio is real, the reading was not: the proof
    /// holds exactly ONE `LigeroProofExt` per commitment, and the four-figure
    /// number counts COLUMN QUERIES inside those openings — `pcs_queries` per
    /// opening, fixed by the soundness parameter.
    ///
    /// **What that correct observation missed, and OPENING BATCHING fixed:** the
    /// 1:1 held because there were too MANY COMMITMENTS, not too few openings.
    /// Attention committed one polynomial per HEAD, `2·n_q + 2·n_kv = 80` of
    /// them per layer at Llama-3.2-1B, each opened once at `n_vars = 17`. Ligero
    /// is `Θ(T·√N)`, so eighty small commitments cost `√32 ≈ 5.7×` what one
    /// commitment over their concatenation costs. The projections are now fused
    /// (`resident::attn::sound::CommittedHeads`) and the eighty openings are four
    /// (`FusedHeadOpening`), which is where the 3.4–3.8× on the Ligero bucket
    /// came from — with the 1:1 this gate pins intact, now at 7 commitments per
    /// layer instead of 83.
    ///
    /// The gate itself is unchanged and still the right one: openings must equal
    /// the statement's root count, and columns must equal
    /// `openings * pcs_queries` exactly.
    #[test]
    fn every_ligero_commitment_is_opened_exactly_once() {
        let f = fx::serialization_fixture();
        let c = census(&f.proof);
        let roots = f.stmt.roots();
        assert!(roots.len() > 1, "fixture went vacuous: a single commitment pins no ratio");
        assert_eq!(
            c.ligero_openings,
            roots.len(),
            "the proof carries {} Ligero openings against {} commitments. If openings now \
             EXCEED commitments, some commitment is opened more than once and a batching \
             argument became worth building — decide first whether the shared openings are \
             at the same evaluation point (a deduplication) or at different ones (an RLC \
             batch, which changes the verifier).",
            c.ligero_openings,
            roots.len()
        );
        assert_eq!(
            c.ligero_cols,
            c.ligero_openings * f.stmt.pcs_queries,
            "columns are `pcs_queries` per opening, by `verify_ext`'s `cols.len() != queries` \
             refusal. A mismatch means that refusal stopped holding."
        );
        println!(
            "{} commitments == {} openings x {} queries = {} columns, {} merkle path nodes \
             ({} B); the Ligero bucket is {} B of {} B",
            roots.len(),
            c.ligero_openings,
            f.stmt.pcs_queries,
            c.ligero_cols,
            c.ligero_path_nodes,
            c.ligero_path_nodes * 32,
            c.ligero,
            c.total
        );
    }

    /// The metering counters are NOT on the wire, and this is what keeps them
    /// off it.
    ///
    /// They used to cost 152 B and, more importantly, they were the whole tamper
    /// surface of the proof region: 120 bytes that could be flipped and still
    /// verify, because no verifier reads them. The argument for encoding them was
    /// that a bit-exact round trip needs every field of the struct as it exists,
    /// and that is backwards — the round trip is over BYTES, and a field nobody
    /// reads is a field whose bytes are unbound.
    ///
    /// They still exist in memory for whatever benchmark computed them; they just
    /// do not cross. A non-zero counter that survives a round trip means someone
    /// put them back, and `not_one_byte_of_a_serialized_proof_can_be_flipped_and_still_verify`
    /// would start failing at 120 offsets a moment later.
    #[test]
    fn the_metering_counters_do_not_cross_the_wire() {
        let mut f = fx::serialization_fixture();
        f.proof.layers[0].mlp.reveal_bytes = 0xdead_beef;
        f.proof.layers[0].mlp.mlp.lookup.reveal_bytes = usize::MAX;
        f.proof.layers[0].attn.n1_cast.reveal_bytes = 7;
        let back = proof_from_bytes(&proof_to_bytes(&f.proof)).expect("decodes");
        assert_eq!(back.layers[0].mlp.reveal_bytes, 0, "LayerMlpProof counter crossed");
        assert_eq!(back.layers[0].mlp.mlp.lookup.reveal_bytes, 0, "LookupReduceProof counter crossed");
        assert_eq!(back.layers[0].attn.n1_cast.reveal_bytes, 0, "CastReduceProof counter crossed");
        // And the proof that dropped them still verifies, so nothing downstream
        // was reading one.
        assert!(crate::verifier_boundary::verify_sound_inference(&f.stmt, &back));
    }

    /// The historical structural accounting (`LigeroProofExt::proof_bytes`) is
    /// pinned against the MEASURED encoding, so the gap is documented and any
    /// future drift is loud.
    ///
    /// # This pin was ONE-SIDED, and eight mutants walked through it
    ///
    /// It used to say only `measured > structural`. MEASURED 2026-08-05, tier 2
    /// of the mutation sweep: **all eight** mutants of
    /// `LigeroProofExt::proof_bytes` survived —
    ///
    /// ```text
    /// hash_pcs.rs:754:9  replace proof_bytes -> usize with 1
    /// hash_pcs.rs:754:32 replace * with /      hash_pcs.rs:754:32 replace * with +
    /// hash_pcs.rs:755:65 replace + with -      hash_pcs.rs:755:75 replace * with +
    /// hash_pcs.rs:755:75 replace * with /      hash_pcs.rs:755:92 replace * with +
    /// hash_pcs.rs:755:92 replace * with /
    /// ```
    ///
    /// — because every one of them makes `structural` SMALLER, and a one-sided
    /// `>` cannot see a shrink. Returning the constant `1` passed. The doc
    /// claimed "any future drift is loud"; drift downward was silent, which is
    /// the whole failure mode of a one-sided bound (`archive:soundness`, and the same
    /// shape as the rsqrt band).
    ///
    /// # The gap is EXACT, so the pin is an equality
    ///
    /// `LigeroProofExt::put` writes, over `wire_parts()`:
    ///
    /// * `put_es(v)`      -> `8 + 16*|v|`        (structural charges `16*|v|`)
    /// * `put_len(|cols|)`-> `8`                 (structural charges nothing)
    /// * per column: `put_usize(idx)` `8` + `put_bs(col)` `8 + 8*|col|`
    ///   + `put_vec(path, arr32)` `8 + 32*|path|`
    ///   (structural charges `8 + 8*|col| + 32*|path|`)
    ///
    /// so the wire pays exactly two top-level 8-byte length prefixes, plus two
    /// more per column (`col`'s and `path`'s):
    ///
    /// ```text
    /// measured == structural + 16 + 16 * cols.len()
    /// ```
    ///
    /// Asserting the identity rather than an inequality kills all eight mutants:
    /// any change to the formula moves `structural` off the derived value.
    #[test]
    fn the_structural_ligero_size_is_pinned_against_the_measured_one() {
        let f = fx::serialization_fixture();
        let structural = f.proof.x0_open.proof_bytes();
        let measured = proof_to_bytes_of(&f.proof.x0_open);
        let (_v, cols) = f.proof.x0_open.wire_parts();
        let n_cols = cols.len();
        assert!(n_cols > 0, "fixture went vacuous: an opening with no columns pins nothing");
        assert!(structural > 0, "fixture went vacuous: a zero structural count pins nothing");

        // TWO-SIDED, and derived rather than observed. `proof_bytes` counts the
        // payload — `v`, the deduplicated node table, and each column's index,
        // values and path indices — and the wire adds the framing around it:
        // three 8-byte length prefixes at the top (`v`, the node table, `cols`),
        // and per column an 8-byte prefix for the values plus a one-byte varint
        // for the path length. The path length is the tree depth, so its varint
        // is one byte for any tree below 2^127 leaves.
        const TOP_LEVEL_PREFIXES: usize = 24;
        const PER_COLUMN_PREFIXES: usize = 9;
        let expected = structural + TOP_LEVEL_PREFIXES + PER_COLUMN_PREFIXES * n_cols;
        assert_eq!(
            measured, expected,
            "the wire size and the structural accounting have DRIFTED. \
             measured {measured} B, structural {structural} B over {n_cols} columns, \
             so the wire should be {expected} B \
             (= structural + {TOP_LEVEL_PREFIXES} + {PER_COLUMN_PREFIXES}*{n_cols} of length prefixes). \
             Either `LigeroProofExt::put` changed its framing or `proof_bytes` changed its formula; \
             both are reported numbers, so fix the one that is wrong rather than widening this."
        );
        println!(
            "x0 Ligero opening: structural {structural} B, measured {measured} B \
             (+{} B of length prefixes over {n_cols} columns, {:.1}%)",
            measured - structural,
            100.0 * (measured - structural) as f64 / structural as f64
        );
    }

    // -----------------------------------------------------------------------
    // RED TEAM ROUND 9 — the tamper surface BEYOND single-bit flips
    // -----------------------------------------------------------------------

    /// Byte offset, inside a whole serialized `ModelSoundProof`, of the node
    /// table's length prefix in the FIRST Ligero opening (`head.w_open`).
    ///
    /// `ModelSoundProof::put` writes `head` first; `SoundHeadProof::put` writes
    /// `unembed`, two extension elements and then `w_open`; `LigeroProofExt::put`
    /// writes `v` and then the table. Everything before the table is fixed-width
    /// or independently measurable, so the offset is arithmetic rather than a
    /// search for a byte pattern.
    fn first_node_table_offset(p: &ModelSoundProof) -> usize {
        const W_E: usize = 8 * crate::goldilocks::EXT_DEGREE;
        const W_TAG: usize = 1; // `put_opt_pw`'s discriminant
        // HAND-SUMMED, and therefore fragile — break #3 shifted it by exactly
        // these two bytes when `SoundHeadProof::put` grew rider 1's two options
        // AT THE FRONT, and the three gates that use this offset spliced into
        // the middle of a Merkle digest instead. The assert is the fix: this
        // arithmetic is only valid for a version-0 head, and now it SAYS so
        // instead of silently indexing 2 B short.
        assert!(
            p.head.rowscale_cert.is_none() && p.head.x_final_batch.is_none(),
            "first_node_table_offset assumes the version-0 head layout (both of \
             rider 1's options absent); a version-1 proof needs their encoded \
             lengths, not a constant"
        );
        let (v, _) = p.head.w_open.wire_parts();
        2 * W_TAG + part_bytes(&p.head.unembed) + 2 * W_E + 8 + W_E * v.len()
    }

    /// **ATTACK (round 9): the Merkle node table is MALLEABLE — a 40-byte edit
    /// that the verifier accepts.**
    ///
    /// `8f89fe0` deduplicated the Merkle path nodes into a per-opening table of
    /// distinct digests with varint back-references, and recorded that "a table
    /// entry nothing references is legal but pointless, and cannot help a
    /// prover". The second half is true — every node still has to hash to the
    /// committed root — but the first half is the whole problem: a table entry
    /// nothing references makes the encoding NON-INJECTIVE. Two byte strings
    /// that differ in 40 bytes decode to one proof, and the decoded proof
    /// verifies.
    ///
    /// That falsifies the injectivity claim `b90ccd8` makes for the packed
    /// codec, and it falsifies "not one byte of a serialized proof can be
    /// flipped and still verify" for any edit larger than one bit — the
    /// exhaustive gate sweeps single-bit flips, and a bit flip cannot add 32
    /// bytes.
    ///
    /// Malleability is not a break of the Ligero argument. It is a break of
    /// every property this repo states over proof BYTES: a proof digest is no
    /// longer a proof identity, so deduplicating, caching or signing a proof by
    /// its hash is unsound, and any future gate of the form "these bytes are
    /// THE proof" is vacuous.
    ///
    /// The fix is in `LigeroProofExt::get`: the encoder emits the distinct nodes
    /// in first-appearance order, so the decoder now refuses a duplicate entry,
    /// an out-of-order index and any entry no path references.
    #[test]
    fn an_unreferenced_merkle_node_table_entry_is_refused() {
        let f = fx::serialization_fixture();
        let bytes = proof_to_bytes(&f.proof);
        let off = first_node_table_offset(&f.proof);
        let nt = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) as usize;
        assert!(nt > 0, "fixture went vacuous: the first opening has no Merkle nodes");

        // Append one node the paths never reference: bump the count, splice 32
        // bytes in after the existing entries. Nothing else moves.
        let mut tampered = bytes.clone();
        tampered[off..off + 8].copy_from_slice(&((nt + 1) as u64).to_le_bytes());
        let ins = off + 8 + 32 * nt;
        tampered.splice(ins..ins, [0xABu8; 32]);
        assert_eq!(tampered.len(), bytes.len() + 32);
        assert_ne!(tampered, bytes);

        match proof_from_bytes(&tampered) {
            Err(WireError::NonCanonical) => {}
            Err(e) => panic!("the padded table must be NonCanonical, got {e:?}"),
            Ok(p2) => {
                let re = proof_to_bytes(&p2);
                panic!(
                    "MALLEABLE: a {}-byte proof and a {}-byte proof decode to the same value \
                     (re-encoding the tampered bytes gives back the original: {}), and the \
                     decoded proof {} through the boundary verifier",
                    bytes.len(),
                    tampered.len(),
                    re == bytes,
                    if crate::verifier_boundary::verify_sound_inference(&f.stmt, &p2) {
                        "VERIFIES"
                    } else {
                        "does not verify"
                    }
                );
            }
        }
    }

    /// **ATTACK (round 9): a DUPLICATE node table entry is a second spelling of
    /// the same path.**
    ///
    /// Same class as the unreferenced entry and not covered by fixing only that
    /// one: a table holding `[a, a]` with the path pointing at index 1 decodes
    /// to exactly the path a table holding `[a]` with index 0 decodes to. The
    /// canonical form the encoder emits has no duplicates, so the decoder must
    /// refuse them.
    #[test]
    fn a_duplicate_node_table_entry_is_refused() {
        let f = fx::serialization_fixture();
        let bytes = proof_to_bytes(&f.proof);
        let off = first_node_table_offset(&f.proof);
        let nt = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) as usize;
        assert!(nt > 0);
        let dup: [u8; 32] = bytes[off + 8..off + 40].try_into().unwrap();

        let mut tampered = bytes.clone();
        tampered[off..off + 8].copy_from_slice(&((nt + 1) as u64).to_le_bytes());
        let ins = off + 8 + 32 * nt;
        tampered.splice(ins..ins, dup);
        assert_eq!(
            proof_from_bytes(&tampered).err(),
            Some(WireError::NonCanonical),
            "a table with the same digest twice is a second spelling of every path through it"
        );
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

    /// **ATTACK (round 9): tampering that is not a single bit flip.**
    ///
    /// `not_one_byte_of_a_serialized_proof_can_be_flipped_and_still_verify`
    /// sweeps `m[i] ^= 1`. Single-bit flips are not the only tampering, so this
    /// sweeps whole-byte SUBSTITUTIONS (`0x00`, `0xFF`, `^0x80`, `+1`) and
    /// two-byte edits over the same fixture. Every one must decode-error or
    /// reject.
    ///
    /// Strided rather than exhaustive because four substitutions over every byte
    /// of a real proof is four full verifies per byte; the stride is prime so it
    /// does not align with any field width in the encoding.
    #[test]
    fn no_multi_byte_substitution_of_a_serialized_proof_verifies() {
        use rayon::prelude::*;
        let f = fx::serialization_fixture();
        let bytes = proof_to_bytes(&f.proof);
        let accepts = |m: &[u8]| -> bool {
            match crate::proof_wire::proof_from_bytes(m) {
                Err(_) => false,
                Ok(p2) => crate::verifier_boundary::verify_sound_inference(&f.stmt, &p2),
            }
        };
        let stride = 61usize;
        let positions: Vec<usize> = (0..bytes.len()).step_by(stride).collect();
        let subs: [(&'static str, fn(u8) -> u8); 4] = [
            ("zero", |b: u8| b ^ b),
            ("ones", |_b: u8| 0xFF),
            ("high-bit", |b: u8| b ^ 0x80),
            ("increment", |b: u8| b.wrapping_add(1)),
        ];
        let (mut accepted, checked) = positions
            .par_iter()
            .fold(
                || (bytes.clone(), Vec::<(usize, &'static str)>::new(), 0usize),
                |(mut m, mut acc, mut n), &i| {
                    for &(name, f2) in &subs {
                        let was = m[i];
                        m[i] = f2(was);
                        if m[i] != was && accepts(&m) {
                            acc.push((i, name));
                        }
                        // Same edit carried onto the next byte too.
                        if i + 1 < m.len() {
                            let was2 = m[i + 1];
                            m[i + 1] = f2(was2);
                            if (m[i] != was || m[i + 1] != was2) && accepts(&m) {
                                acc.push((i, "two-byte"));
                            }
                            m[i + 1] = was2;
                        }
                        m[i] = was;
                    }
                    n += 1;
                    (m, acc, n)
                },
            )
            .map(|(_, acc, n)| (acc, n))
            .reduce(
                || (Vec::new(), 0usize),
                |(mut a, na), (b, nb)| {
                    a.extend(b);
                    (a, na + nb)
                },
            );
        assert_eq!(checked, positions.len(), "every strided substitution offset must be checked");
        accepted.sort_unstable();
        assert!(accepted.is_empty(), "these substitutions are accepted: {accepted:?}");
    }

    /// Gap 3 (D-23N (1)): a file with `mlp.h_op_block = 0` decodes the same in
    /// both readers, the walk takes no probe from it, and every entry refuses it.
    #[test]
    fn a_zero_h_op_block_is_refused_at_every_verifier_entry() {
        use zkml_reduction::proof_wire::{open_proof_file, read_proof_file};
        use zkml_reduction::scale::h_op_block_plausible;
        use zkml_reduction::verifier_boundary::verify_sound_inference_streamed;
        let f = fx::serialization_fixture();
        let b = f.proof.layers[0].mlp.mlp.h_op_block;
        assert!(h_op_block_plausible(b), "control: honest block {b}");
        let honest = scratch("hob_honest.zkp", &to_file_bytes(&f.stmt, &f.proof));
        let (_, hsp) = open_proof_file(&honest).expect("control: the honest file opens");
        assert_eq!(hsp.probes().len(), hsp.len(), "control: the honest walk probes every layer");
        let mut p = proof_from_bytes(&proof_to_bytes(&f.proof)).expect("decodes");
        p.layers[0].mlp.mlp.h_op_block = 0;
        let mut refused = 0usize;
        // (1) library entry, resident layers
        assert!(!crate::verifier_boundary::verify_sound_inference(&f.stmt, &p), "accepted (resident)");
        refused += 1;
        // (2) both readers decode the file; the walk leaves the probes uncollected
        let path = scratch("hob_zero.zkp", &to_file_bytes(&f.stmt, &p));
        let (s1, p1) = read_proof_file(&path).expect("the buffered reader decodes");
        let (s2, sp) = open_proof_file(&path).expect("the streamed reader decodes");
        assert_eq!(s1, s2, "the two readers agree on the statement");
        assert!(sp.probes().is_empty(), "no probe is taken from an implausible block");
        // (3) the verifier binary's path: streamed, with the reader's probes
        let src = LayerSource::Streamed { n: sp.len(), fetch: &|i| sp.layer(i), probes: sp.probes() };
        assert!(!verify_sound_inference_streamed(&s2, &sp.proof, &src), "accepted (streamed)");
        refused += 1;
        // (4) the buffered reader's proof
        assert!(!crate::verifier_boundary::verify_sound_inference(&s1, &p1), "accepted (buffered)");
        refused += 1;
        let layers: Vec<_> = (0..sp.len()).map(|i| sp.layer(i).expect("each layer decodes")).collect();
        let mut p2 = sp.proof;
        p2.layers = layers;
        assert_eq!(proof_to_bytes(&p1), proof_to_bytes(&p2), "both readers decode the same proof");
        assert_eq!(refused, 3, "every entry was reached");
    }

    /// **ATTACK (round 9, RETARGETED): the requant reveal's length.**
    ///
    /// It used to be TWO independent lengths — `rem_sign` and `rem_mag` shipped
    /// under separate prefixes with nothing tying them, so a decoder accepting
    /// `rem_sign.len() != rem_mag.len()` admitted records the encoder can never
    /// produce and bytes no verifier reads. **That mismatch is now
    /// UNREPRESENTABLE**: the recombination reveal is ONE vector under ONE
    /// prefix, and `get_bs_packed` reads its bitmap and its magnitude run at the
    /// same count.
    ///
    /// One length survives, so the attack retargets onto it: append an element
    /// to `z`. The result must not verify — the arity check
    /// (`proof.z.len() != rows·cols`) is what refuses it.
    #[test]
    fn a_requant_reveal_of_the_wrong_length_does_not_verify() {
        let f = fx::serialization_fixture();
        // `ModelSoundProof` is not `Clone`; a round trip through the codec gives
        // an owned copy, and the round trip itself is gated elsewhere.
        let mut p = crate::proof_wire::proof_from_bytes(&proof_to_bytes(&f.proof)).expect("decodes");
        let h = &mut p.layers[0].attn.heads[0].requant;
        assert!(!h.z.is_empty(), "fixture went vacuous: no revealed recombination");
        h.z.push(B::from(0u64));
        let bytes = proof_to_bytes(&p);
        let back = crate::proof_wire::proof_from_bytes(&bytes);
        match back {
            Err(_) => {}
            Ok(p2) => assert!(
                !crate::verifier_boundary::verify_sound_inference(&f.stmt, &p2),
                "a requant reveal longer than the matrix it decomposes must not verify — the \
                 extra element is a byte no verifier reads"
            ),
        }
    }

    /// **RED TEAM ROUND 9 — the SIGN FOLD's two refusals, which had no gate.**
    ///
    /// `b90ccd8` named three devices that keep the packed encoding injective and
    /// said `the_packed_codec_admits_exactly_one_encoding_of_each_value` "drives
    /// the three refusals directly at their boundaries". It drives two: the
    /// minimal varint and the zero bitmap tail. The third — `get_bs_packed`
    /// refusing `mag > p/2` and `(negative, 0)` — is unreachable from that test,
    /// because `get_bs_packed` is private to `zkml_reduction::proof_wire`.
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
        let got = t.challenge_field_element::<B>().into_bigint().0[0];
        println!("FS PIN REVEALED ACTUAL {got}");
        assert_eq!(got, FS_PIN_REVEALED, "`absorb_revealed`'s transcript image moved");

        // 3. `absorb_deltas` — the wide-exp image. Rebaselined by the delta
        //    reveal (WIDE_EXP_REDUCTION.md §3 row A2): one u64 per element
        //    instead of `num_digits`. UNTOUCHED by this break, which is what
        //    says the second one is confined to requant + cast.
        let deltas: Vec<u64> = (0..12u64).map(|i| i * 0x0001_0000_0001).collect();
        let mut t = Transcript::new(b"rt9-fs-pin");
        zkml_reduction::stark::wide_exp_ext::absorb_deltas(&mut t, &deltas);
        let got = t.challenge_field_element::<B>().into_bigint().0[0];
        println!("FS PIN DELTAS ACTUAL {got}");
        assert_eq!(got, FS_PIN_DELTAS, "`absorb_deltas`'s transcript image moved");
    }

    /// Golden challenge for [`the_packing_moved_no_fiat_shamir_byte`] case 2.
    ///
    /// **REBASELINED by the cast-record compaction** (REQUANT_REVEAL_REDUCTION.md
    /// §4.2 row C-A): the record is `value ‖ to_bits()` — 9 B for FP8 — where it
    /// was the 18-byte `sign ‖ target_sign ‖ mag ‖ mantissa ‖ k`. It moved with
    /// the requant recombination reveal, deliberately, as ONE fingerprint break.
    #[cfg(not(feature = "field_k3"))]
    const FS_PIN_REVEALED: u64 = 16036379880592391949;
    // field_k3 frames the transcript: own pin.
    #[cfg(feature = "field_k3")]
    const FS_PIN_REVEALED: u64 = 16602751134569717912;
    /// Golden challenge for [`the_packing_moved_no_fiat_shamir_byte`] case 3.
    #[cfg(not(feature = "field_k3"))]
    const FS_PIN_DELTAS: u64 = 14788285622197852875;
    // field_k3 frames the transcript: own pin.
    #[cfg(feature = "field_k3")]
    const FS_PIN_DELTAS: u64 = 12479331538241037093;
}
