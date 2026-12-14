//! Complete known profile field inventory and exact supported numerical rules.
//! Floating metadata uses canonical binary64_metadata_hex wrappers, not host
//! decimal comparison. Public seed values remain bound u32 parameters; W0 is
//! given, and the model seed carries provenance only.
use super::*;
use std::sync::OnceLock;
fn approved() -> &'static Value {
    static V: OnceLock<Value> = OnceLock::new();
    V.get_or_init(|| {
        serde_json::from_str(include_str!("numerical_policy.json"))
            .expect("approved numerical policy JSON")
    })
}
pub(super) fn digest() -> Result<String, String> {
    Ok(binding::sha(&binding::canonical(approved())?))
}
pub(super) fn validate(profile: &Value) -> Result<(), String> {
    let p = approved();
    let actual = profile
        .as_object()
        .ok_or("whole numerical profile object")?;
    let fields = p["profile_fields"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect::<BTreeSet<_>>();
    if actual
        .keys()
        .map(String::as_str)
        .filter(|&k| k != "training_bundle")
        .collect::<BTreeSet<_>>()
        != fields
    {
        return Err("unsupported whole numerical profile field inventory".into());
    }
    if let Some(stream) = actual.get("training_bundle") {
        let object = stream.as_object().ok_or("whole stream policy metadata")?;
        let keys = [
            "schema",
            "factory",
            "verifier_sha256",
            "max_total_bytes",
            "max_events",
        ];
        if object.len() != keys.len()
            || !object.keys().all(|k| keys.contains(&k.as_str()))
            || stream["schema"] != "deepseek-required-training-stream-policy-v1"
            || stream["factory"] != "deepseek-fixed119-s8-two-step-v1"
            || stream["max_total_bytes"] != json!(1u64 << 41)
            || stream["max_events"] != json!(1usize << 20)
        {
            return Err("unsupported optional whole stream policy".into());
        }
        binding::unhex(
            stream["verifier_sha256"]
                .as_str()
                .ok_or("whole stream verifier SHA")?,
        )?;
    }
    for (key, value) in p["fixed_fields"].as_object().unwrap() {
        if actual.get(key) != Some(value) {
            return Err(format!("unsupported whole numerical recipe field: {key}"));
        }
    }
    let mut init = profile["initialization"]
        .as_object()
        .ok_or("whole initialization policy")?
        .clone();
    for key in p["variable_public_u32_initialization_fields"]
        .as_array()
        .unwrap()
    {
        let key = key.as_str().unwrap();
        let value = init.remove(key).ok_or("whole public seed field")?;
        u32::try_from(value.as_u64().ok_or("whole public u32 seed")?)
            .map_err(|_| "whole public u32 seed")?;
    }
    if Value::Object(init) != p["initialization"] {
        return Err("unsupported whole initialization numerical policy".into());
    }
    Ok(())
}
#[cfg(test)]
mod tests {
    use super::*;
    fn profile() -> Value {
        let p = approved();
        let mut out = serde_json::Map::new();
        for key in p["profile_fields"].as_array().unwrap() {
            out.insert(key.as_str().unwrap().into(), Value::Null);
        }
        for (key, value) in p["fixed_fields"].as_object().unwrap() {
            out.insert(key.clone(), value.clone());
        }
        let mut init = p["initialization"].as_object().unwrap().clone();
        init.insert("model_seed".into(), json!(1));
        init.insert("training_seed".into(), json!(2));
        out.insert("initialization".into(), Value::Object(init));
        Value::Object(out)
    }
    #[test]
    fn normalized_supported_rules_and_public_seeds() {
        let mut p = profile();
        validate(&p).unwrap();
        p["initialization"]["training_seed"] = json!(u32::MAX);
        validate(&p).unwrap();
        p["initialization"]["model_seed"] = json!(u64::from(u32::MAX) + 1);
        assert!(validate(&p).is_err());
    }
    #[test]
    fn optional_stream_metadata_is_strict_and_never_an_acceptance_flag() {
        let mut p = profile();
        p["training_bundle"] = json!({"schema":"deepseek-required-training-stream-policy-v1","factory":"deepseek-fixed119-s8-two-step-v1","verifier_sha256":"1".repeat(64),"max_total_bytes":1u64<<41,"max_events":1usize<<20});
        validate(&p).unwrap();
        p["training_bundle"]["full_acceptance"] = json!(true);
        assert!(validate(&p).is_err());
    }
    #[test]
    fn same_id_cannot_change_beta_fp8_or_dot() {
        let p = profile();
        for (key, changed) in [
            ("optimizer", {
                let mut v = p["optimizer"].clone();
                v["beta1"] = json!({"binary64_metadata_hex":"3fe0000000000000"});
                v
            }),
            (
                "projection_formats",
                json!({"forward":"E5M2","input_gradient":"E4M3FN","weight_gradient":"E4M3FN"}),
            ),
            ("dot", {
                let mut v = p["dot"].clone();
                v["per_tile"] = json!("serial FP32 FMA");
                v
            }),
        ] {
            let mut altered = p.clone();
            altered[key] = changed;
            assert!(validate(&altered).is_err());
        }
    }
    #[test]
    fn rope_lossmask_loader_and_unknown_semantics_fail_closed() {
        let p = profile();
        let mut q = p.clone();
        q["architecture"]["rope_theta"] = json!(123);
        assert!(validate(&q).is_err());
        let mut q = p.clone();
        q["data"]["loss_mask"][7] = json!(1);
        assert!(validate(&q).is_err());
        let mut q = p.clone();
        q["data"]["batch_offsets"] = json!([0, 8]);
        assert!(validate(&q).is_err());
        let mut q = p;
        q["loss"] = json!({"reduction":"sum"});
        assert!(validate(&q).is_err());
    }
    #[test]
    fn raw_decimal_metadata_is_not_the_normalized_contract() {
        let mut p = profile();
        p["optimizer"]["beta1"] = json!(0.9);
        assert!(validate(&p).is_err());
    }
}
