//! Value-independent public metadata for assembly tests, not a PCS proof.
//!
//! The trace layout contains only the already approved structural inventory.
//! Every commitment digest below is an explicit synthetic label. The fixture
//! exercises the real registration parser and component factory; it does not
//! establish knowledge of values, pre-training timing, or proof acceptance.
use super::*;

pub(crate) fn synthetic_accepted_training_run() -> AcceptedRun {
    let layout: Value = serde_json::from_str(include_str!(
        "../../../tests/fixtures/deepseek_s8_public_trace_layout.json"
    ))
    .unwrap();
    assert_eq!(
        common::sha(&common::canonical(&layout).unwrap()),
        TRACE_LAYOUT
    );
    let run = "SYNTHETIC-COVERAGE-METADATA-NOT-PCS-PROOF";
    let mut next_root = 1u8;
    let mut make_object = |role: &str, ctx: Value| -> Value {
        let pages = (0..role_words(role).unwrap().div_ceil(PAGE_DATA_WORDS))
            .map(|index| {
                let root = format!("{next_root:02x}").repeat(32);
                next_root = next_root.checked_add(1).unwrap();
                json!({"index":index,"native":{
                    "scheme":"native-hiding-pcs-v1","root":root,
                    "variables":15,"hide":true,"queries":896,"opening_cap":5,
                    "dtype":"u32","shape":[PAGE_WORDS],"logical_words":PAGE_WORDS
                }})
            })
            .collect::<Vec<_>>();
        let mut value = json!({
            "schema":"tiny792-private-hiding-object-v1","role":role,
            "context":ctx,"context_sha256":public_digest(&ctx).unwrap(),
            "word_capacity":role_words(role).unwrap(),"page_data_words":PAGE_DATA_WORDS,
            "pages":pages
        });
        value["aggregate_sha256"] = json!(public_digest(&value).unwrap());
        value
    };
    let protocol = json!({
        "schema":"tiny792-private-registration-protocol-v2","profile_id":common::PROFILE,
        "step_slots":2,"prefix_words":PREFIX_WORDS,"page_data_words":PAGE_DATA_WORDS,
        "native_variables":15,"native_queries":896,"native_opening_cap":5,
        "private_role_words":role_inventory(),"trace_layout":layout,
        "trace_layout_sha256":TRACE_LAYOUT,"proof_order":"after-both-step-records",
        "whole_training_acceptance":false,"end_to_end_zero_knowledge_claim":false,
        "training_policy":required_training_policy()
    });
    let mut registration = json!({
        "schema":"tiny792-private-registration-v1","run_id":run,
        "architecture":architecture(),"architecture_root":ARCHITECTURE_ROOT,
        "protocol":protocol,"objects":{},"roots":{}
    });
    for role in INITIAL_ROLES {
        let object = make_object(role, context(run, role, 0, None, None, None, None, None));
        registration["roots"][role] = object["aggregate_sha256"].clone();
        registration["objects"][role] = object;
    }
    let registration_digest = public_digest(&registration).unwrap();
    let mut incoming = json!({});
    for role in STATE_ROLES {
        incoming[role] = registration["roots"][role].clone();
    }
    let mut previous = registration_digest.clone();
    let mut records = Vec::new();
    for step in 1..=2 {
        let mut outgoing = json!({});
        let mut objects = json!({});
        for role in CHANGING_ROLES {
            let object = make_object(
                role,
                context(
                    run,
                    role,
                    step,
                    Some(&registration_digest),
                    Some(&previous),
                    Some(&incoming),
                    None,
                    None,
                ),
            );
            outgoing[role] = object["aggregate_sha256"].clone();
            objects[role] = object;
        }
        outgoing["lr"] = registration["roots"]["lr"].clone();
        let batch = make_object(
            "batch",
            context(
                run,
                "batch",
                step,
                Some(&registration_digest),
                Some(&previous),
                Some(&incoming),
                None,
                None,
            ),
        );
        let batch_root = batch["aggregate_sha256"].as_str().unwrap();
        let trace = make_object(
            "trace",
            context(
                run,
                "trace",
                step,
                Some(&registration_digest),
                Some(&previous),
                Some(&incoming),
                Some(&outgoing),
                Some(batch_root),
            ),
        );
        let record = json!({
            "schema":"tiny792-private-step-record-v1","run_id":run,"step":step,
            "registration_digest":registration_digest,"previous_digest":previous,
            "incoming_roots":incoming,"outgoing_roots":outgoing,
            "outgoing_objects":objects,"batch":batch,"trace":trace
        });
        incoming = record["outgoing_roots"].clone();
        previous = public_digest(&record).unwrap();
        records.push(record);
    }
    assert_eq!(
        next_root, 44,
        "fixture has exactly43 synthetic physical roots"
    );
    let record_digests = records
        .iter()
        .map(|record| public_digest(record).unwrap())
        .collect::<Vec<_>>();
    let authority = RegistryAuthority::from_independently_approved_digests(
        &registration_digest,
        &record_digests,
    )
    .unwrap();
    let accepted = accepted_run(&authority, &registration, &json!(records)).unwrap();
    assert_eq!(
        accepted.training_policy(),
        Some(&required_training_policy())
    );
    accepted
}
