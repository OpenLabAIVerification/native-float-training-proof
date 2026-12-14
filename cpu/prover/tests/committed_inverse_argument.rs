//! Genuine bounded arithmetic argument, explicit lookup and native auth choices.
use ark_ff::One;
use zkml_proto::{
    adamw_native_private_pcs::{FreshCommitment, ProverBackend},
    goldilocks::Goldilocks as B,
    private_training::argument as producer,
};
use zkml_reduction::{
    adamw_logup_gkr::MaskProfile,
    adamw_native_private_pcs::{self as pcs, OpeningMode},
    adamw_pcs_wire::PcsEncoding,
    private_training::{
        argument::{self as shared, LookupProfile, ProfiledProof},
        arithmetic::Circuit,
        inverse_argument, tiny_transformer_layout as model_layout,
        tiny_transformer_package::{
            codec::{ArgumentPacket, ProofCodec, ProofOptions},
            frame_limits,
        },
    },
};
#[test]
#[ignore = "genuine committed-inverse complete arithmetic argument; execute serially"]
fn genuine_profiled_inverse_argument_with_both_native_backends() {
    for mode in [OpeningMode::Paths, OpeningMode::Multiproof] {
        let mut c = Circuit::new();
        let a = c.alloc(B::from(2u64));
        let b = c.alloc(B::from(3u64));
        let y = c.alloc(B::from(6u64));
        c.assert_product(
            vec![(a, B::one())],
            vec![(b, B::one())],
            vec![(y, B::one())],
        );
        c.program.byte_queries.push(y);
        c.check().unwrap();
        let groups = vec![("inputs".into(), vec![a, b]), ("output".into(), vec![y])];
        let astate = FreshCommitment::commit(&[B::from(2u64), B::from(3u64)]).unwrap();
        let ystate = FreshCommitment::commit(&[B::from(6u64)]).unwrap();
        let roots = vec![astate.public_root(), ystate.public_root()];
        let context = b"approved-profiled-inverse-component-v1";
        let profile = LookupProfile::CommittedInverseV1;
        let mut backend = ProverBackend::new(mode);
        let live = producer::prove_profiled_with_backend(
            &c,
            &groups,
            &[&astate, &ystate],
            context,
            &mut |_| {},
            profile,
            &mut backend,
        )
        .unwrap();
        let bundle = backend.finish().unwrap();
        assert_eq!(live.witness.witness.openings_used(), 3);
        assert_eq!(live.witness.operands.openings_used(), 3);
        assert_eq!(astate.openings_used(), 1);
        assert_eq!(ystate.openings_used(), 1);
        let allocations = shared::profiled_allocations(&live.proof, profile).unwrap();
        let opens = shared::profiled_inverse_opening_roots(
            &c.program,
            &groups,
            &roots,
            &live.proof,
            profile,
        )
        .unwrap();
        for (root, exact) in allocations {
            let count = opens
                .iter()
                .flat_map(|(roots, _)| roots.iter())
                .filter(|r| r.commitment.root == root.commitment.root)
                .count();
            assert!(count <= pcs::MAX_NATIVE_OPENINGS);
            if let Some(exact) = exact {
                assert_eq!(count, exact)
            }
        }
        for encoding in [PcsEncoding::LegacyV3, PcsEncoding::CompactV4] {
            let bytes =
                shared::proof_to_bytes_with_lookup_profile(&live.proof, encoding, profile).unwrap();
            let prefix = b"existing-outer-envelope-prefix";
            let mut appended = prefix.to_vec();
            shared::proof_append_with_lookup_profile(&mut appended, &live.proof, encoding, profile)
                .unwrap();
            assert_eq!(&appended[..prefix.len()], prefix);
            assert_eq!(&appended[prefix.len()..], bytes.as_slice());
            let unchanged = appended.len();
            assert!(
                shared::proof_append_with_lookup_profile(
                    &mut appended,
                    &live.proof,
                    encoding,
                    LookupProfile::FractionTree(MaskProfile::PackedV1)
                )
                .is_err()
            );
            assert_eq!(
                appended.len(),
                unchanged,
                "mismatched profile mutated destination"
            );
            drop(appended);
            let decoded =
                shared::proof_from_bytes_with_lookup_profile(&bytes, encoding, profile).unwrap();
            assert_eq!(
                shared::proof_to_bytes_with_lookup_profile(&decoded, encoding, profile).unwrap(),
                bytes
            );
            if let ProfiledProof::CommittedInverse(p) = &decoded {
                use zkml_reduction::adamw::{
                    adamw_committed_inverse_logup as ib, adamw_committed_inverse_wire_logup as iw,
                };
                assert_eq!(
                    iw::legacy_encoded_len(&p.wire_reads).unwrap(),
                    iw::to_bytes(&p.wire_reads, PcsEncoding::LegacyV3).len()
                );
                assert_eq!(
                    iw::legacy_encoded_len(&p.port_reads).unwrap(),
                    iw::to_bytes(&p.port_reads, PcsEncoding::LegacyV3).len()
                );
                for chunk in &p.extra {
                    assert_eq!(
                        iw::legacy_encoded_len(&chunk.wire_reads).unwrap(),
                        iw::to_bytes(&chunk.wire_reads, PcsEncoding::LegacyV3).len()
                    )
                }
                let byte = p.bytes.as_ref().unwrap();
                assert_eq!(
                    ib::legacy_encoded_len(byte).unwrap(),
                    ib::to_bytes(byte, PcsEncoding::LegacyV3).len()
                );
                assert_eq!(
                    inverse_argument::legacy_encoded_len(p).unwrap(),
                    inverse_argument::to_bytes(p, PcsEncoding::LegacyV3).len()
                );
            }
            let mut verify = pcs::VerifierBackend::new(mode, &bundle).unwrap();
            shared::verify_profiled_with_backend(
                &c.program,
                &groups,
                &roots,
                context,
                &decoded,
                profile,
                &mut verify,
            )
            .unwrap();
            verify.finish().unwrap();
            assert!(
                shared::proof_from_bytes_with_lookup_profile(
                    &bytes,
                    encoding,
                    LookupProfile::FractionTree(MaskProfile::PackedV1)
                )
                .is_err()
            );
            let mut trailing = bytes.clone();
            trailing.push(0);
            assert!(
                shared::proof_from_bytes_with_lookup_profile(&trailing, encoding, profile).is_err()
            );
            assert!(
                shared::proof_from_bytes_with_lookup_profile(
                    &bytes[..bytes.len() - 1],
                    encoding,
                    profile
                )
                .is_err()
            );
            let mut verify = pcs::VerifierBackend::new(mode, &bundle).unwrap();
            assert!(
                shared::verify_profiled_with_backend(
                    &c.program,
                    &groups,
                    &roots,
                    b"wrong-context",
                    &decoded,
                    profile,
                    &mut verify
                )
                .is_err()
            );
            let mut bad = c.program.clone();
            bad.mul[0].left = 0;
            let mut verify = pcs::VerifierBackend::new(mode, &bundle).unwrap();
            assert!(
                shared::verify_profiled_with_backend(
                    &bad,
                    &groups,
                    &roots,
                    context,
                    &decoded,
                    profile,
                    &mut verify
                )
                .is_err()
            );
            let mut corrupted = decoded.clone();
            if let ProfiledProof::CommittedInverse(p) = &mut corrupted {
                p.port_reads.query.mask = p.wire_reads.table.inverse.clone()
            };
            let mut verify = pcs::VerifierBackend::new(mode, &bundle).unwrap();
            assert!(
                shared::verify_profiled_with_backend(
                    &c.program,
                    &groups,
                    &roots,
                    context,
                    &corrupted,
                    profile,
                    &mut verify
                )
                .is_err()
            );
        }
        // Reuse the same genuine proof and live state; no second proof run.
        let (data, _live_state) = live.into_parts();
        let packet = ArgumentPacket {
            data,
            native_frontiers: bundle,
        };
        let lengths = groups
            .iter()
            .map(|(_, words)| words.len())
            .collect::<Vec<_>>();
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            let options = ProofOptions::new(codec, MaskProfile::PackedV1)
                .with_lookup_profile(profile)
                .with_native_opening_mode(mode);
            let limit = frame_limits::argument_limit_with_options(
                model_layout::Shape::of(&c.program),
                &lengths,
                options,
            )
            .unwrap();
            let encoded = options.encode_argument(&packet).unwrap();
            assert!(
                encoded.len() <= limit,
                "registered inverse {:?}/{:?} frame {} exceeds public bound {}",
                mode,
                codec,
                encoded.len(),
                limit
            );
            let decoded = options.decode_argument(&encoded).unwrap();
            options
                .verify_argument(&c.program, &groups, &roots, context, &decoded)
                .unwrap();
            assert_eq!(options.encode_argument(&decoded).unwrap(), encoded);
            let other_codec = if codec == ProofCodec::Legacy {
                ProofCodec::Compact
            } else {
                ProofCodec::Legacy
            };
            assert!(
                ProofOptions::new(other_codec, MaskProfile::PackedV1)
                    .with_lookup_profile(profile)
                    .with_native_opening_mode(mode)
                    .decode_argument(&encoded)
                    .is_err()
            );
        }
    }
}
