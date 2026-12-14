//! Public-output boundary for the bounded two-step CPU construction.
//!
//! Builders receive approved public statements and verifier replies, never a
//! training witness or an optimizer recipe opening. Unknown diagnostic fields
//! are not copied. This is an artifact policy, not a proof of transcript ZK or
//! protection against process memory, timing, crash dumps, or arbitrary callers
//! logging secrets outside this API. The test runner still uses public fixtures.
use super::full_handoff;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use zkml_reduction::adamw_native_private_pcs::Root;
use zkml_reduction::private_training::full_handoff as shared;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Private,
    DeclassifiedBenchmark,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Configuration,
    Approval,
    Receipt,
}

impl Mode {
    /// Missing configuration is private. Declassification requires this exact
    /// explicit setting; typos and non-Unicode environment values fail closed.
    pub fn from_setting(setting: Option<&str>) -> Result<Self, Error> {
        match setting {
            None | Some("private") => Ok(Self::Private),
            Some("declassified-benchmark") => Ok(Self::DeclassifiedBenchmark),
            _ => Err(Error::Configuration),
        }
    }
}

pub fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn hash(bytes: &[u8]) -> String {
    hex(&Sha256::digest(bytes))
}
fn root_value(root: &Root) -> Value {
    json!({"merkle_root":hex(&root.commitment.root),
        "variables":root.variables,"hiding":root.commitment.hide})
}

/// Only independently approved public data is retained here. Scope.context and
/// run identities are PUBLIC: callers must not put private fixture labels in
/// them. The same warning applies to paths chosen by the calling application.
pub struct ApprovedExport {
    scope_hash: String,
    statement_hash: String,
    verifier_hash: String,
    arguments: Vec<Value>,
    joins: Vec<Value>,
    final_roots: [(String, Value); 5],
}

impl ApprovedExport {
    pub fn new(
        expected: &shared::Scope,
        statement: &shared::Statement,
        verifier_sha256: [u8; 32],
    ) -> Result<Self, Error> {
        let plan = full_handoff::plan(expected, statement).map_err(|_| Error::Approval)?;
        let outputs = &statement.optimizer.outputs;
        Ok(Self {
            scope_hash: hash(&shared::scope_to_bytes(expected)),
            statement_hash: hash(&shared::statement_to_bytes(statement)),
            verifier_hash: hex(&verifier_sha256),
            arguments: plan
                .arguments
                .iter()
                .enumerate()
                .map(|(i, d)| {
                    json!({"index":i,"key":d.file,"kind":format!("{:?}", d.kind),
                    "codec":"private_training::argument"})
                })
                .collect(),
            joins: plan
                .joins
                .iter()
                .enumerate()
                .map(|(i, d)| {
                    json!({"index":i,"key":d.file,"kind":format!("{:?}", d.kind),
                    "codec":"private_training::global_word_join"})
                })
                .collect(),
            final_roots: [
                ("first_raw_weights".into(), root_value(&outputs[4])),
                ("final_raw_weights".into(), root_value(&outputs[5])),
                ("final_execution_weights".into(), root_value(&outputs[8])),
                ("final_first_moments".into(), root_value(&outputs[2])),
                ("final_second_moments".into(), root_value(&outputs[3])),
            ],
        })
    }

    pub fn manifest(&self) -> Value {
        json!({"schema":"private-training-public-manifest-v1", "export_mode":"private",
            "approved_scope_file":"approved.scope", "statement_file":"full.statement",
            "approved_scope_sha256":self.scope_hash, "statement_sha256":self.statement_hash,
            "independent_verifier_binary_sha256":self.verifier_hash,
            "argument_count":self.arguments.len(), "join_count":self.joins.len(),
            "arguments":self.arguments, "joins":self.joins,
            "temporary_file_policy":"create_new; delete only after matching independent ACK",
            "complete_proof_bundle_retained":false, "replay_requires_regeneration":true,
            "semantics":"bounded FIELD forward/loss; declared FP32 backward and AdamW",
            "privacy_security":"experimental; whole-chain security obligations remain explicit",
            "stock_gpu_agreement_established":false})
    }

    /// A report about an independent verifier reply, not an extra cryptographic
    /// verifier. All final roots/counts must agree with the approved statement.
    pub fn completion(&self, reply: &Value) -> Result<Value, Error> {
        let mut out = receipt(reply)?;
        if out["event"] != "complete"
            || out["ok"] != true
            || out["argument_count"] != self.arguments.len()
            || out["join_count"] != self.joins.len()
        {
            return Err(Error::Receipt);
        }
        for (name, expected) in &self.final_roots {
            if out[name.as_str()] != *expected {
                return Err(Error::Receipt);
            }
        }
        let object = out.as_object_mut().ok_or(Error::Receipt)?;
        object.insert("schema".into(), "private-training-public-result-v1".into());
        object.insert("export_mode".into(), "private".into());
        object.insert(
            "approved_scope_sha256".into(),
            self.scope_hash.clone().into(),
        );
        object.insert(
            "statement_sha256".into(),
            self.statement_hash.clone().into(),
        );
        object.insert("complete_proof_bundle_retained".into(), false.into());
        object.insert("replay_requires_regeneration".into(), true.into());
        object.insert("stock_gpu_agreement_established".into(), false.into());
        object.insert(
            "privacy_security".into(),
            "experimental; whole-chain security obligations remain explicit".into(),
        );
        Ok(out)
    }
}

fn copy_fields(reply: &Value, keys: &[&str]) -> Result<Value, Error> {
    let object = reply.as_object().ok_or(Error::Receipt)?;
    let mut out = serde_json::Map::new();
    for &key in keys {
        out.insert(key.into(), object.get(key).ok_or(Error::Receipt)?.clone());
    }
    Ok(Value::Object(out))
}

fn unsigned_fields(reply: &Value, keys: &[&str]) -> Result<(), Error> {
    if keys.iter().any(|key| reply[*key].as_u64().is_none()) {
        return Err(Error::Receipt);
    }
    Ok(())
}
fn digest_field(reply: &Value, key: &str) -> Result<(), Error> {
    let value = reply[key].as_str().ok_or(Error::Receipt)?;
    if value.len() != 64
        || !value
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
    {
        return Err(Error::Receipt);
    }
    Ok(())
}

/// Apply an event-specific allowlist to a reply from the public-only verifier.
/// In particular, unknown/nested diagnostics and verification timings are not
/// retained. This function must not be used to sanitize arbitrary secret input:
/// its input is the verifier's public reply to an already public proof packet.
pub fn receipt(reply: &Value) -> Result<Value, Error> {
    let event = reply
        .get("event")
        .and_then(Value::as_str)
        .ok_or(Error::Receipt)?;
    if event == "error" && reply["ok"] == false {
        return Ok(json!({"ok":false,"event":"error","error":"verification-rejected"}));
    }
    if reply["ok"] != true {
        return Err(Error::Receipt);
    }
    match event {
        "ready" => {
            unsigned_fields(reply, &["argument_count", "join_count"])?;
            digest_field(reply, "approved_scope_sha256")?;
            digest_field(reply, "statement_sha256")?;
            copy_fields(
                reply,
                &[
                    "ok",
                    "event",
                    "argument_count",
                    "join_count",
                    "approved_scope_sha256",
                    "statement_sha256",
                ],
            )
        }
        "argument" | "join" => {
            unsigned_fields(reply, &["index", "bytes"])?;
            digest_field(reply, "sha256")?;
            let key = reply["key"].as_str().ok_or(Error::Receipt)?;
            if key.is_empty()
                || key.len() > 128
                || !key
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'.')
            {
                return Err(Error::Receipt);
            }
            copy_fields(reply, &["ok", "event", "index", "key", "sha256", "bytes"])
        }
        "complete" => {
            unsigned_fields(reply, &["argument_count", "join_count"])?;
            for (key, count) in [
                ("training_steps", 2),
                ("optimizer_updates", 2),
                ("parameter_tensors", 11),
                ("updated_raw_parameters", 116),
                ("parameter_update_events", 232),
            ] {
                if reply[key].as_u64() != Some(count) {
                    return Err(Error::Receipt);
                }
            }
            let mut out = copy_fields(
                reply,
                &[
                    "ok",
                    "event",
                    "argument_count",
                    "join_count",
                    "training_steps",
                    "optimizer_updates",
                    "parameter_tensors",
                    "updated_raw_parameters",
                    "parameter_update_events",
                ],
            )?;
            for name in [
                "first_raw_weights",
                "final_raw_weights",
                "final_execution_weights",
                "final_first_moments",
                "final_second_moments",
            ] {
                let root = &reply[name];
                let digest = root["merkle_root"].as_str().ok_or(Error::Receipt)?;
                if digest.len() != 64
                    || !digest
                        .bytes()
                        .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
                    || root["hiding"] != true
                    || root["variables"].as_u64().is_none()
                {
                    return Err(Error::Receipt);
                }
                if !(15..=23).contains(&root["variables"].as_u64().unwrap()) {
                    return Err(Error::Receipt);
                }
                out[name] = copy_fields(root, &["merkle_root", "variables", "hiding"])?;
            }
            Ok(out)
        }
        _ => Err(Error::Receipt),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn declassification_is_explicit_and_configuration_fails_closed() {
        assert_eq!(Mode::from_setting(None), Ok(Mode::Private));
        assert_eq!(Mode::from_setting(Some("private")), Ok(Mode::Private));
        assert_eq!(
            Mode::from_setting(Some("declassified-benchmark")),
            Ok(Mode::DeclassifiedBenchmark)
        );
        for value in [
            "",
            "benchmark",
            "true",
            "PRIVATE",
            "declassified-benchmark ",
        ] {
            assert_eq!(Mode::from_setting(Some(value)), Err(Error::Configuration));
        }
    }

    #[test]
    fn receipt_drops_new_diagnostics_and_timing_instead_of_recursively_copying_them() {
        let reply = json!({"ok":true,"event":"argument","index":0,"key":"step-0.argument",
            "sha256":"a".repeat(64),"bytes":123,"verify_seconds":7.0,
            "future_diagnostic":{"tokens":[1,1,3,1],"recipe_nonce":"secret"}});
        let clean = receipt(&reply).unwrap();
        assert_eq!(clean.as_object().unwrap().len(), 6);
        assert!(clean.get("verify_seconds").is_none());
        assert!(clean.get("future_diagnostic").is_none());
        assert_eq!(clean["sha256"], reply["sha256"]);
    }

    #[test]
    fn rejected_verifier_messages_have_a_constant_public_error() {
        assert_eq!(
            receipt(&json!({"ok":false,"event":"error","error":{"private":"sentinel"}})).unwrap(),
            json!({"ok":false,"event":"error","error":"verification-rejected"})
        );
        assert_eq!(
            receipt(&json!({"ok":true,"event":"future-event"})),
            Err(Error::Receipt)
        );
    }

    #[test]
    fn allowed_scalar_slots_cannot_carry_nested_private_diagnostics() {
        let mut reply = json!({"ok":true,"event":"argument","index":0,"key":"step-0.argument",
            "sha256":"a".repeat(64),"bytes":123});
        for key in ["index", "key", "sha256", "bytes"] {
            let saved = reply[key].clone();
            reply[key] = json!({"private":"sentinel"});
            assert_eq!(receipt(&reply), Err(Error::Receipt));
            reply[key] = saved;
        }
    }
}
