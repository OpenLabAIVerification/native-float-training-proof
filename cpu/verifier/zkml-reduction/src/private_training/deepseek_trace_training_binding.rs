//! Opt-in required119 stream boundary. EXPECTED is independent notary authority.
//! Only the independent complete Reader verifies the precisely declared relation.
//! All-trace, diagnostic-code, seed-to-W0 and end-to-end ZK claims remain false.
use super::{
    deepseek_trace_binding as common,
    deepseek_trace_state_binding::RegistryAuthority,
    deepseek_trace_training::{self as factory, PreparedTrainingBundle},
};
use common::coordinator::{stream_io, streaming};
use serde_json::{Value, json};
use std::io::Read;
pub const MAX_STREAM_BYTES: u64 = 1 << 41;
pub const MAX_EVENTS: usize = 1 << 20;
// Compact JSON: <=144 bytes/root charge, <=68/aux digest and <=68/reserved
// digest. 2^20 charges + 2^21 auxiliaries + 2^17 headers +8MiB other metadata
// fit below384MiB. These are public census bounds, never a proof byte buffer.
// The fixed public schedule's conservative auxiliary bound is1,656,068.
pub const MAX_RECEIPT_BYTES: usize = 384 << 20;
pub const MAX_AUDIT_ITEMS: usize = 1 << 20;
pub const MAX_AUXILIARY_ITEMS: usize = 1 << 21;
pub const RELATION_SCOPE: &str = "declared-two-step-training-relation";
pub const RELATION_ID: &str = "deepseek-s8-fp32-given-W0-two-step-custom-vjp-v1";
pub fn limits() -> streaming::Limits {
    streaming::Limits {
        max_total_bytes: MAX_STREAM_BYTES,
        max_events: MAX_EVENTS,
    }
}
fn fields(v: &Value, keys: &[&str]) -> Result<(), String> {
    let o = v.as_object().ok_or("training expected object")?;
    if o.len() != keys.len() || !o.keys().all(|k| keys.contains(&k.as_str())) {
        return Err("training expected fields".into());
    }
    Ok(())
}
pub fn spec(expected: &Value) -> Result<PreparedTrainingBundle, String> {
    fields(
        expected,
        &["schema", "authority", "registration", "records", "limits"],
    )?;
    if expected["schema"] != "deepseek-training-bundle-expected-v1"
        || expected["limits"] != json!({"max_total_bytes":MAX_STREAM_BYTES,"max_events":MAX_EVENTS})
    {
        return Err("fixed training expected schema/limits".into());
    }
    let a = &expected["authority"];
    fields(
        a,
        &[
            "registration_digest",
            "record_digests",
            "recipe_root",
            "dataset_root",
        ],
    )?;
    let hs = a["record_digests"]
        .as_array()
        .ok_or("approved record digest pair")?;
    if hs.len() != 2 {
        return Err("approved two record digests".into());
    }
    let text = |v: &Value| -> Result<String, String> {
        let s = v.as_str().ok_or("approved digest string")?;
        common::unhex(s)?;
        Ok(s.to_owned())
    };
    let authority = RegistryAuthority::from_independently_approved_digests(
        text(&a["registration_digest"])?,
        [text(&hs[0])?, text(&hs[1])?],
        text(&a["recipe_root"])?,
        text(&a["dataset_root"])?,
    )?;
    let records = expected["records"]
        .as_array()
        .ok_or("approved record pair")?;
    let policy = &expected["registration"]["objects"]["recipe"]["profile"]["training_bundle"];
    fields(
        policy,
        &[
            "schema",
            "factory",
            "verifier_sha256",
            "max_total_bytes",
            "max_events",
        ],
    )?;
    if policy["schema"] != "deepseek-required-training-stream-policy-v1"
        || policy["factory"] != "deepseek-fixed119-s8-two-step-v1"
        || policy["max_total_bytes"] != MAX_STREAM_BYTES
        || policy["max_events"] != MAX_EVENTS
    {
        return Err("approved required119 training stream policy".into());
    }
    text(&policy["verifier_sha256"])?;
    let result = factory::build(&authority, &expected["registration"], records, limits())?;
    if result.required_components != factory::required_ids()
        || result.required_components.len() != 119
        || result.coverage["required_interfaces_closed"] != true
    {
        return Err("required training numerical interfaces are unresolved".into());
    }
    // Admission includes the full event/byte census, before any original opening.
    streaming::admit(&result.statement, &result.statement.schedule()?, &limits())?;
    Ok(result)
}
fn finish_receipt(
    expected: &Value,
    b: &PreparedTrainingBundle,
    mut value: Value,
    independent: bool,
) -> Result<Value, String> {
    if value["verified"] != true
        || value["scope"] != "bounded-approved-recipe-bundle"
        || (if independent {
            value["actual_stream_bytes_verified"] != true
        } else {
            value["streamed_events_verified"] != true
        })
    {
        return Err("genuine required training stream result required".into());
    }
    for (key, cap) in [
        ("opening_charges", MAX_AUDIT_ITEMS),
        ("auxiliary_digests", MAX_AUXILIARY_ITEMS),
    ] {
        if value[key]
            .as_array()
            .is_none_or(|v| v.is_empty() || v.len() > cap)
        {
            return Err("training audit census cap".into());
        }
    }
    if value["reserved_digests"]
        .as_array()
        .is_none_or(|v| v.is_empty() || v.len() > 1 << 17)
    {
        return Err("training reserved-header census cap".into());
    }
    value["schema"] = json!("deepseek-required-training-stream-receipt-v1");
    value["scope"] = json!(if independent {
        RELATION_SCOPE
    } else {
        "producer-required-two-step-training-stream"
    });
    value["expected_sha256"] = json!(common::sha(&common::canonical(expected)?));
    value["graph_sha256"] = json!(b.statement.original_graph_digest);
    value["plan_sha256"] = json!(b.statement.packet_plan_digest()?);
    value["required_components"] = json!(b.required_components);
    value["required_interfaces_closed"] = json!(true);
    value["bridge_verified"] = json!(true);
    value["streamed_events_verified"] = json!(true);
    value["independent_verification"] = json!(independent);
    value["relation_id"] = json!(RELATION_ID);
    value["declared_training_relation_verified"] = json!(independent);
    value["disclosed_private_source_words"] = json!(false);
    for key in [
        "whole_training_verified",
        "full_step_verified",
        "whole_chain_verified",
    ] {
        value[key] = json!(independent);
    }
    for key in [
        "all_trace_verified",
        "raw_code_and_i64_capture_bridge_verified",
        "seed_to_w0_verified",
        "end_to_end_zero_knowledge_claim",
    ] {
        value[key] = json!(false);
    }
    Ok(value)
}
pub fn producer_receipt(
    expected: &Value,
    b: &PreparedTrainingBundle,
    value: Value,
) -> Result<Value, String> {
    finish_receipt(expected, b, value, false)
}
pub fn verify_reader(expected: &Value, input: impl Read) -> Result<Value, String> {
    let b = spec(expected)?;
    let value = stream_io::verify_reader(&b.statement, input)?;
    finish_receipt(expected, &b, value, true)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn producer_or_metadata_never_becomes_independent_acceptance() {
        assert!(spec(&json!({})).is_err());
        assert!(spec(&json!({"schema":"deepseek-training-bundle-expected-v1","authority":{},"registration":{},"records":[],
            "limits":{"max_total_bytes":512u64<<20,"max_events":64}})).is_err());
        assert_eq!(factory::required_ids().len(), 119);
    }
    #[test]
    fn public_audit_caps_cover_the_fixed_schedule_bound() {
        // Public count/geometry argument only, not an observed whole receipt.
        let response_bound = 172234usize + 8744 * 75;
        assert!(MAX_AUDIT_ITEMS >= response_bound);
        assert!(MAX_AUXILIARY_ITEMS >= 2 * response_bound);
        assert!(
            MAX_RECEIPT_BYTES
                >= MAX_AUDIT_ITEMS * 144 + MAX_AUXILIARY_ITEMS * 68 + (1 << 17) * 68 + (8 << 20)
        );
    }
}
