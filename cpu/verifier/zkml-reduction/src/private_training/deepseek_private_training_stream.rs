//! Acceptance boundary for the pre-registered fixed private126 CPU relation.
//! No API accepts an alleged verifier receipt or a caller's acceptance flag.
//! Complete acceptance can be minted only by the actual-byte Reader and EOF.
use super::{
    deepseek_private_registration::{self as registry, RegistryAuthority},
    deepseek_private_training::{self as factory, PreparedPrivateTrainingBundle},
    deepseek_trace_binding::{
        self as common,
        coordinator::{stream_io, streaming},
    },
};
use serde_json::{Value, json};
use std::io::Read;

pub const EXPECTED_SCHEMA: &str = "tiny792-private126-required-training-expected-v1";
pub const RELATION_ID: &str = "tiny792-private-s8-fp32-given-W0-two-step-custom-vjp-v2";
pub const RELATION_SCOPE: &str = "declared-private-two-step-training-relation";
pub const MAX_STREAM_BYTES: u64 = 1 << 41;
pub const MAX_EVENTS: usize = 1 << 20;
pub const MAX_RECEIPT_BYTES: usize = 384 << 20;
pub const MAX_AUDIT_ITEMS: usize = 1 << 20;
pub const MAX_AUXILIARY_ITEMS: usize = 1 << 21;
pub const MAX_RESERVED_ITEMS: usize = 1 << 17;
pub const MAX_ARITHMETIC_NATIVE_RESPONSES: usize = 75;

pub fn limits() -> streaming::Limits {
    streaming::Limits {
        max_total_bytes: MAX_STREAM_BYTES,
        max_events: MAX_EVENTS,
    }
}
fn text(v: &Value) -> Result<&str, String> {
    let s = v.as_str().ok_or("private training approved digest type")?;
    common::unhex(s)?;
    Ok(s)
}

/// Each valid fixed-option arithmetic packet uses <=3 SSA chunks: 25 kernel
/// responses,30 inverse wire responses,10 port reads,<=4 boundary responses
/// (one port plus optional byte column), and<=6 inverse-byte responses =75.
/// The zero-join response count is rebuilt exactly by streaming admission.
#[derive(Clone, Debug)]
pub struct AuditBounds {
    pub native_responses: usize,
    pub charged_roots: usize,
    pub auxiliary_digests: usize,
    pub reserved_digests: usize,
    pub receipt_bytes: usize,
}
impl AuditBounds {
    pub fn from_preflight(zero_responses: usize, arithmetic_parts: usize) -> Result<Self, String> {
        let options = common::options();
        if super::argument::MAX_CHUNKS != 3
            || options.lookup_profile != super::argument::LookupProfile::CommittedInverseV1
            || options.mask_profile != crate::adamw_logup_gkr::MaskProfile::PackedV1
        {
            return Err("private126 native-response profile changed".into());
        }
        let native_responses = arithmetic_parts
            .checked_mul(MAX_ARITHMETIC_NATIVE_RESPONSES)
            .and_then(|n| n.checked_add(zero_responses))
            .ok_or("private training audit count overflow")?;
        let charged_roots = native_responses;
        let auxiliary_digests = native_responses
            .checked_mul(2)
            .ok_or("private training auxiliary count overflow")?;
        let reserved_digests = arithmetic_parts
            .checked_add(1)
            .ok_or("private training reserved count overflow")?;
        // Compact JSON upper bounds: <=144 bytes/charge, <=68/digest entry,
        // and1MiB for all fixed keys, component IDs and scope/context fields.
        let receipt_bytes = charged_roots
            .checked_mul(144)
            .and_then(|n| {
                auxiliary_digests
                    .checked_add(reserved_digests)
                    .and_then(|d| d.checked_mul(68))
                    .and_then(|d| n.checked_add(d))
            })
            .and_then(|n| n.checked_add(1 << 20))
            .ok_or("private training receipt bound overflow")?;
        if charged_roots > MAX_AUDIT_ITEMS
            || auxiliary_digests > MAX_AUXILIARY_ITEMS
            || reserved_digests > MAX_RESERVED_ITEMS
            || receipt_bytes > MAX_RECEIPT_BYTES
        {
            return Err(format!(
                "private126 audit/receipt admission cap: responses={native_responses} charged_roots={charged_roots} auxiliary_digests={auxiliary_digests} reserved_digests={reserved_digests} receipt_bytes={receipt_bytes}; caps_roots={MAX_AUDIT_ITEMS} auxiliary={MAX_AUXILIARY_ITEMS} reserved={MAX_RESERVED_ITEMS} receipt_bytes={MAX_RECEIPT_BYTES}"
            ));
        }
        Ok(Self {
            native_responses,
            charged_roots,
            auxiliary_digests,
            reserved_digests,
            receipt_bytes,
        })
    }
    pub fn public_json(&self) -> Value {
        json!({"native_response_upper_bound":self.native_responses,"charged_root_upper_bound":self.charged_roots,"auxiliary_digest_upper_bound":self.auxiliary_digests,"reserved_digest_upper_bound":self.reserved_digests,"compact_receipt_byte_upper_bound":self.receipt_bytes})
    }
}

/// EXPECTED comes from the verifier's own independently approved history.
/// It is not learned from an incoming stream or a producer-supplied receipt.
fn approved_history(expected: &Value) -> Result<registry::AcceptedRun, String> {
    registry::exact(
        expected,
        &["schema", "authority", "registration", "records", "limits"],
    )?;
    if expected["schema"] != EXPECTED_SCHEMA
        || expected["limits"] != json!({"max_total_bytes":MAX_STREAM_BYTES,"max_events":MAX_EVENTS})
    {
        return Err("private required training schema/limits".into());
    }
    let a = &expected["authority"];
    registry::exact(a, &["registration_digest", "record_digests"])?;
    let record_pins = a["record_digests"]
        .as_array()
        .ok_or("private required training record digests")?
        .iter()
        .map(|v| text(v).map(str::to_owned))
        .collect::<Result<Vec<_>, _>>()?;
    let authority = RegistryAuthority::from_independently_approved_digests(
        text(&a["registration_digest"])?,
        &record_pins,
    )?;
    let run = registry::accepted_run(&authority, &expected["registration"], &expected["records"])?;
    if run.training_policy() != Some(&registry::required_training_policy())
        || registry::required_training_policy()["relation_id"] != RELATION_ID
    {
        return Err("private required training registration policy".into());
    }
    Ok(run)
}
pub fn spec(expected: &Value) -> Result<PreparedPrivateTrainingBundle, String> {
    let run = approved_history(expected)?;
    let b = factory::build(&run, limits())?;
    if b.required_components != factory::required_ids()
        || b.required_components.len() != 126
        || b.coverage["required_interfaces_closed"] != true
        || b.statement.originals.len() != 43
    {
        return Err("private required training immutable inventory/interfaces".into());
    }
    let p = streaming::admit(&b.statement, &b.statement.schedule()?, &limits())?;
    AuditBounds::from_preflight(p.zero_responses, b.statement.plan.parts.len())?;
    Ok(b)
}

pub fn planning_report(expected: &Value) -> Result<Value, String> {
    let b = spec(expected)?;
    let schedule = b.statement.schedule()?;
    let pre = streaming::admit(&b.statement, &schedule, &limits())?;
    let bounds = AuditBounds::from_preflight(pre.zero_responses, b.statement.plan.parts.len())?;
    Ok(
        json!({"schema":"tiny792-private126-required-training-plan-v1","planning_only":true,"verified":false,"required_components":126,"required_interfaces_closed":true,"original_allocations":b.statement.originals.len(),"cells":b.statement.plan.nodes,"source_words":b.statement.plan.inputs,"original_anchors":b.statement.anchors.len(),"arithmetic_packets":b.statement.plan.parts.len(),"anchor_batches":schedule.anchor_batches.len(),"events":pre.events,"view_expansions":pre.events-schedule.anchor_batches.len()-b.statement.plan.parts.len(),"zero_responses":pre.zero_responses,"scratch_pages":b.statement.graph.nodes.len().div_ceil(16384),"maximum_retained_allocations":streaming::retained_view_bound(&b.statement,&schedule)?,"maximum_frame_byte_upper_bound":pre.maximum_frame_bytes,"total_stream_byte_upper_bound":pre.total_bound,"audit_bounds":bounds.public_json(),"graph_sha256":b.statement.original_graph_digest,"plan_sha256":b.statement.packet_plan_digest()?,"whole_training_verified":false,"declared_training_relation_verified":false,"end_to_end_zero_knowledge_claim":false,"full_chain_run":false}),
    )
}

fn validate_backend_receipt(
    b: &PreparedPrivateTrainingBundle,
    value: &Value,
    reader: bool,
) -> Result<AuditBounds, String> {
    let mut fields = vec![
        "opening_charges",
        "auxiliary_digests",
        "reserved_digests",
        "schema",
        "scope",
        "verified",
        "anchors_verified",
        "arithmetic_packets_verified",
        "events_verified",
        "public_aggregate_byte_bound",
        "all_trace_verified",
        "raw_code_and_i64_capture_bridge_verified",
        "whole_training_verified",
        "full_step_verified",
        "whole_chain_verified",
        "proof_bytes",
        "proof_sha256",
    ];
    fields.push(if reader {
        "actual_stream_bytes_verified"
    } else {
        "streamed_events_verified"
    });
    registry::exact(value, &fields)?;
    let pre = streaming::admit(&b.statement, &b.statement.schedule()?, &limits())?;
    let bounds = AuditBounds::from_preflight(pre.zero_responses, b.statement.plan.parts.len())?;
    if value["schema"] != "deepseek-approved-graph-stream-receipt-v1"
        || value["scope"] != "bounded-approved-recipe-bundle"
        || value["verified"] != true
        || value["anchors_verified"] != b.statement.anchors.len()
        || value["arithmetic_packets_verified"] != b.statement.plan.parts.len()
        || value["events_verified"] != pre.events
        || value["public_aggregate_byte_bound"] != pre.total_bound
        || value[if reader {
            "actual_stream_bytes_verified"
        } else {
            "streamed_events_verified"
        }] != true
    {
        return Err("private required genuine complete backend receipt".into());
    }
    if value["proof_bytes"]
        .as_u64()
        .is_none_or(|n| n < 16 || n > pre.total_bound)
    {
        return Err("private required actual stream byte census".into());
    }
    text(&value["proof_sha256"])?;
    for key in [
        "all_trace_verified",
        "raw_code_and_i64_capture_bridge_verified",
        "whole_training_verified",
        "full_step_verified",
        "whole_chain_verified",
    ] {
        if value[key] != false {
            return Err("private backend scope flags".into());
        }
    }
    for (key, cap) in [
        ("opening_charges", bounds.charged_roots),
        ("auxiliary_digests", bounds.auxiliary_digests),
        ("reserved_digests", bounds.reserved_digests),
    ] {
        if value[key]
            .as_array()
            .is_none_or(|v| v.is_empty() || v.len() > cap)
        {
            return Err("private required complete audit receipt bound".into());
        }
    }
    Ok(bounds)
}
fn annotate(
    expected: &Value,
    b: &PreparedPrivateTrainingBundle,
    mut value: Value,
    reader: bool,
) -> Result<Value, String> {
    let bounds = validate_backend_receipt(b, &value, reader)?;
    value["schema"] = json!("tiny792-private126-required-training-receipt-v1");
    value["scope"] = json!(if reader {
        RELATION_SCOPE
    } else {
        "producer-private-required-two-step-self-check"
    });
    value["expected_sha256"] = json!(common::sha(&common::canonical(expected)?));
    value["graph_sha256"] = json!(b.statement.original_graph_digest);
    value["plan_sha256"] = json!(b.statement.packet_plan_digest()?);
    value["required_components"] = json!(b.required_components);
    value["required_interfaces_closed"] = json!(true);
    value["relation_id"] = json!(RELATION_ID);
    value["factory_policy_sha256"] = json!(common::sha(factory::POLICY));
    value["audit_bounds"] = bounds.public_json();
    value["independent_verification"] = json!(reader);
    value["declared_training_relation_verified"] = json!(reader);
    for k in [
        "whole_training_verified",
        "full_step_verified",
        "whole_chain_verified",
    ] {
        value[k] = json!(reader);
    }
    for k in [
        "all_trace_verified",
        "raw_code_and_i64_capture_bridge_verified",
        "seed_to_w0_verified",
        "end_to_end_zero_knowledge_claim",
    ] {
        value[k] = json!(false);
    }
    // A producer self-check is deliberately not marked verified at this
    // top-level boundary, even though its internal writer checked every event.
    value["verified"] = json!(reader);
    Ok(value)
}

/// No caller flag can promote a writer result into independent verification.
pub fn producer_receipt(
    expected: &Value,
    b: &PreparedPrivateTrainingBundle,
    value: Value,
) -> Result<Value, String> {
    // The producer must still bind the exact expected factory when presenting
    // a self-check receipt; this wrapper never produces training acceptance.
    let run = approved_history(expected)?;
    let registered = &b.statement.binding["registered_binding"];
    if b.required_components != factory::required_ids()
        || registered["registration_digest"] != run.registration_digest()
        || registered["record_digests"] != json!(run.record_digests())
        || registered["registered_training_policy"] != registry::required_training_policy()
    {
        return Err("private producer expected factory".into());
    }
    annotate(expected, b, value, false)
}

/// This is the sole public complete-acceptance entry point. The lower Reader
/// verifies every actual frame, native physical-root audit and physical EOF
/// before it returns a receipt to the private annotation helper.
pub fn verify_reader(expected: &Value, input: impl Read) -> Result<Value, String> {
    let b = spec(expected)?;
    let value = stream_io::verify_reader(&b.statement, input)?;
    annotate(expected, &b, value, true)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn required_expected_is_exact_and_metadata_cannot_be_verification() {
        assert!(spec(&json!({})).is_err());
        let mut e = json!({"schema":EXPECTED_SCHEMA,"authority":{},"registration":{},"records":[],"limits":{"max_total_bytes":MAX_STREAM_BYTES,"max_events":MAX_EVENTS}});
        assert!(spec(&e).is_err());
        e["whole_training_verified"] = json!(true);
        assert!(spec(&e).is_err());
        assert!(verify_reader(&e, &b""[..]).is_err());
    }
    #[test]
    fn declared_caps_are_bound_to_fixed_policy_and_profile() {
        let p = registry::required_training_policy();
        assert_eq!(p["relation_id"], RELATION_ID);
        assert_eq!(p["required_components"], 126);
        assert_eq!(p["max_total_bytes"], MAX_STREAM_BYTES);
        assert_eq!(p["max_events"], MAX_EVENTS);
        assert_eq!(super::super::argument::MAX_CHUNKS, 3);
        assert_eq!(MAX_ARITHMETIC_NATIVE_RESPONSES, 25 + 30 + 10 + 4 + 6);
    }
    #[test]
    fn audit_metadata_bounds_derive_from_calls_and_reject_overflow() {
        let b = AuditBounds::from_preflight(200000, 10000).unwrap();
        assert_eq!(b.charged_roots, 950000);
        assert_eq!(b.auxiliary_digests, 1900000);
        assert_eq!(b.reserved_digests, 10001);
        assert!(b.receipt_bytes <= MAX_RECEIPT_BYTES);
        assert!(AuditBounds::from_preflight(MAX_AUDIT_ITEMS, 1).is_err());
        assert!(AuditBounds::from_preflight(usize::MAX, 1).is_err());
        assert!(AuditBounds::from_preflight(1, usize::MAX).is_err());
    }
}
