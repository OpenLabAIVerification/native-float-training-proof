//! Genuine handoff only. Predecessor completion/accounting is deliberately
//! primed under cfg(test); no preceding training computation is proved here.
use super::*;
use crate::private_training::tiny_transformer_package::codec::{ProofCodec, ProofOptions};
use std::{ffi::OsString, fs, path::PathBuf};

struct Fixture {
    expected: Statement,
    plans: [Plan; 2],
    headers: [Header; 2],
}

/// TEST ONLY: synthetic prior-event cursors and endpoint counts. This is not a
/// production constructor, a receipt importer or evidence of prior proofs.
fn prime_predecessor_metadata(f: &Fixture) -> Coordinator<'_> {
    let mut c = Coordinator::new(&f.expected, &f.headers, &f.plans).unwrap();
    for step in &mut c.steps {
        step.next = step.plan.events.len();
        for account in step.census.accounts.values_mut() {
            account.openings = step.plan.expected_openings[account.endpoint.unwrap()];
        }
    }
    c
}

#[test]
#[ignore = "generate registered handoff fixture; set TINY792_REGISTERED_HANDOFF_FIXTURE and explicit TINY792_REGISTERED_HANDOFF_OPTIONS"]
fn genuine_registered_28_root_handoff_accepts_and_rejects_packet_mutations() {
    let directory = PathBuf::from(
        std::env::var_os("TINY792_REGISTERED_HANDOFF_FIXTURE").expect("fixture directory required"),
    );
    // Independently selected verifier configuration; never infer it from proof
    // bytes, root equality, the emitted report or the presence of frontiers.
    let flags = std::env::var("TINY792_REGISTERED_HANDOFF_OPTIONS")
        .expect("explicit verifier options required");
    let mut args = vec![OsString::from("fixture")];
    args.extend(flags.split_ascii_whitespace().map(OsString::from));
    let (_, options) = ProofOptions::parse_cli(&args, 1).unwrap();
    assert!(options.is_registered_variant());
    let report: serde_json::Value =
        serde_json::from_slice(&fs::read(directory.join("REPORT.json")).unwrap()).unwrap();
    options.check_receipt(&report["options"]).unwrap();
    assert_eq!(report["whole_chain_verified"], false);
    assert_eq!(report["handoff_roots"], 28);
    assert_eq!(report["handoff_pairs"], 26982);
    assert!(
        report["source_openings_used"]
            .as_array()
            .unwrap()
            .iter()
            .all(|v| v == 1)
    );
    assert_eq!(report["source_openings_used"].as_array().unwrap().len(), 28);
    let expected =
        Statement::from_bytes(&fs::read(directory.join("expected.chain")).unwrap()).unwrap();
    let kinds = [
        tiny::ExecutionStep::Fresh,
        tiny::ExecutionStep::CarriedSecond,
    ];
    let plans = kinds.map(|kind| {
        let recipe =
            crate::private_training::tiny_transformer_model_graph::recipe_for(kind).unwrap();
        Plan::from_layout_with_options(&layout::plan_with_planner(&recipe, options.packet_planner, options.fp32_lowering).unwrap(), options).unwrap()
    });
    let headers = std::array::from_fn(|step| {
        Header::from_bytes(
            &fs::read(directory.join(format!("header{step}.bin"))).unwrap(),
            &expected.steps[step],
            &plans[step],
        )
        .unwrap()
    });
    let f = Fixture {
        expected,
        plans,
        headers,
    };
    let plan = carry_plan().unwrap();
    let st = carry_statement(&f.headers).unwrap();
    assert_eq!((plan.slots.len(), plan.pairs.len()), (28, 26982));
    for (codec, file) in [
        (ProofCodec::Legacy, "handoff.legacy"),
        (ProofCodec::Compact, "handoff.compact"),
    ] {
        let selected = ProofOptions { codec, ..options };
        let bytes = fs::read(directory.join(file)).unwrap();
        assert!(
            bytes.len()
                <= super::super::frame_limits::join_limit_with_options(&plan, &st, selected)
                    .unwrap()
        );
        let packet = selected.decode_join(&plan, &st, &bytes).unwrap();
        let mut c = prime_predecessor_metadata(&f);
        c.verify_handoff_packet(&packet).unwrap();
        assert!(c.linked && !c.poisoned);
        assert_eq!(
            c.global.len(),
            c.steps
                .iter()
                .map(|s| s.census.digests.len())
                .sum::<usize>()
        );
        assert_eq!(c.verify_handoff_packet(&packet), Err(Error::Order));
        assert!(c.finish_inventory().is_err());
        let mut c = prime_predecessor_metadata(&f);
        c.verify_handoff_packet(&packet).unwrap();
        let accepted = c.finish_inventory().unwrap();
        assert_eq!(
            (accepted.handoff_roots, accepted.handoff_pairs),
            (28, 26982)
        );
        assert_eq!(
            accepted.steps[0].masking_trees + accepted.steps[1].masking_trees,
            56
        );
        let mut bad = packet.clone();
        bad.data.opening.responses[0].queries[0].original[0] +=
            crate::goldilocks::Goldilocks::from(1u64);
        // Canonical encoder and strict decoder accept the tampered object;
        // rejection must come from cryptographic verification/composition.
        let bad = selected
            .decode_join(&plan, &st, &selected.encode_join(&bad).unwrap())
            .unwrap();
        let mut c = prime_predecessor_metadata(&f);
        assert_eq!(c.verify_handoff_packet(&bad), Err(Error::Proof));
        assert!(c.finish_inventory().is_err());
        if options.native_opening_mode == pcs::OpeningMode::Multiproof {
            let mut bad = packet.clone();
            bad.native_frontiers.calls[0][0].mask[0][0] ^= 1;
            let bad = selected
                .decode_join(&plan, &st, &selected.encode_join(&bad).unwrap())
                .unwrap();
            let mut c = prime_predecessor_metadata(&f);
            assert_eq!(c.verify_handoff_packet(&bad), Err(Error::Proof));
            assert!(c.finish_inventory().is_err());
            let mut missing = packet.clone();
            missing.native_frontiers.calls.clear();
            let mut c = prime_predecessor_metadata(&f);
            assert_eq!(c.verify_handoff_packet(&missing), Err(Error::Proof));
            assert!(c.finish_inventory().is_err());
            let mut unused = packet.clone();
            unused
                .native_frontiers
                .calls
                .push(unused.native_frontiers.calls[0].clone());
            let mut c = prime_predecessor_metadata(&f);
            assert_eq!(c.verify_handoff_packet(&unused), Err(Error::Proof));
            assert!(c.finish_inventory().is_err());
        }
        let mut changed = st.clone();
        changed.context[0] ^= 1;
        assert!(selected.verify_join(&plan, &changed, &packet).is_err());
        let mut changed = st.clone();
        changed.roots.swap(0, 1);
        assert!(selected.verify_join(&plan, &changed, &packet).is_err());
        let mut changed_plan = plan.clone();
        changed_plan.pairs[0].right_index = 1;
        assert!(selected.verify_join(&changed_plan, &st, &packet).is_err());
        let mut changed_f = Fixture {
            expected: f.expected.clone(),
            plans: f.plans.clone(),
            headers: f.headers.clone(),
        };
        changed_f.headers[0].helpers[0].commitment.root[0] ^= 1;
        let mut c = prime_predecessor_metadata(&changed_f);
        assert_eq!(c.verify_handoff_packet(&packet), Err(Error::Proof));
        assert!(c.finish_inventory().is_err());
        println!(
            "genuine_registered_handoff_codec={} auth={} roots=28 pairs=26982 preceding_training_events_verified=false",
            codec.label(),
            options.native_label()
        );
    }
}
