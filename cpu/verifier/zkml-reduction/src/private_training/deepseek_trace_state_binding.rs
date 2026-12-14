//! Verifier-owned raw state/trace bindings for the fixed registered S8 run.
//!
//! This is NOT a registry verifier or a public entry point accepting a prover's
//! proposed registry as authority. The outer registered verifier must supply
//! independently approved registration/record/recipe/dataset digests. Only the
//! checked typed factory below constructs machine statements and selectors.
use super::{
    arithmetic::Circuit,
    deepseek_native_s8::trace,
    deepseek_state_rules::{
        self as rules, Storage,
        machine::{RngSplit, StorageGuards},
    },
    deepseek_trace_binding::{
        self as binding, Origin,
        coordinator::{self, Anchor, Statement, machine::ApprovedMachine, streaming},
        planner::Plan,
    },
    tiny_transformer_layout::Shape,
};
use crate::goldilocks::Goldilocks as B;
use ark_ff::One;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub const POLICY:&[u8]=b"deepseek-original-state-bindings-v1;independent-registry-authority;fixed-layout;raw-u32-no-FP32decode;partitionable-threefry-loss-first-next-second;initial-seed0-u32;all1584initial-moment-positivezeros;publiccounter-LR-loader-batch-copies;all-typed-storage-variants;no-master-init-or-fulltraining-claim\0";
const STATE_NAMES: [&str; 7] = ["masters", "m", "v", "counters", "lr", "rng", "loader"];
const PRIVATE: [&str; 4] = ["masters", "m", "v", "rng"];
const LR: u32 = 0x3a1d4952;

/// Values originate in the independent notary configuration/accepted history,
/// never by hashing an untrusted proposed registry in the proof parser.
pub struct RegistryAuthority {
    registration: String,
    records: [String; 2],
    recipe: String,
    dataset: String,
}
impl RegistryAuthority {
    pub fn from_independently_approved_digests(
        registration: String,
        records: [String; 2],
        recipe: String,
        dataset: String,
    ) -> Result<Self, String> {
        for v in [&registration, &records[0], &records[1], &recipe, &dataset] {
            binding::unhex(v)?;
        }
        Ok(Self {
            registration,
            records,
            recipe,
            dataset,
        })
    }
}
fn typed_digest(v: &Value) -> Result<String, String> {
    let mut h = Sha256::new();
    h.update(b"DEEPSEEK-CPU-CANONICAL-v1\0");
    h.update(binding::canonical(v)?);
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}
fn header_digest(v: &Value) -> Result<String, String> {
    let mut h = Sha256::new();
    h.update(b"DEEPSEEK-TRACE-HEADER-v1\0");
    h.update(binding::canonical(v)?);
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}
fn fields(v: &Value, keys: &[&str], label: &str) -> Result<(), String> {
    let o = v.as_object().ok_or(label)?;
    if o.len() != keys.len() || !o.keys().all(|k| keys.contains(&k.as_str())) {
        return Err(label.into());
    }
    Ok(())
}
fn words(v: &Value, dtype: &str, n: usize) -> Result<Vec<u32>, String> {
    if v["dtype"] != dtype || v["shape"] != json!([n]) {
        return Err("public state word type/shape".into());
    }
    let a = v["words_hex"].as_array().ok_or("public state words")?;
    if a.len() != n {
        return Err("public word count".into());
    }
    a.iter()
        .map(|v| {
            let s = v.as_str().ok_or("public word hex")?;
            if s.len() != 8
                || !s
                    .bytes()
                    .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
            {
                return Err("public raw word encoding".into());
            }
            u32::from_str_radix(s, 16).map_err(|_| "public word".into())
        })
        .collect()
}
fn descriptor(v: &Value, dtype: &str, n: usize) -> Result<(), String> {
    fields(
        v,
        &[
            "scheme",
            "root",
            "variables",
            "hide",
            "queries",
            "opening_cap",
            "dtype",
            "shape",
            "logical_words",
        ],
        "state native descriptor fields",
    )?;
    let root = binding::parse_root(v)?;
    if root.commitment.root == [0; 32] {
        return Err("zero native state root".into());
    }
    if v["scheme"] != "native-hiding-pcs-v1"
        || v["queries"] != 896
        || v["opening_cap"] != 5
        || v["dtype"] != dtype
        || v["shape"] != json!([n])
        || binding::number(&v["logical_words"])? != n
    {
        return Err("state native descriptor geometry/type".into());
    }
    Ok(())
}
fn cursor(dataset: &str, next: usize) -> Value {
    json!({"schema":"deepseek-loader-cursor-s8-v1","dataset_root":dataset,
    "schedule":"fixed-cover-unmasked-ids-two-batches-s8-v1","next_batch":next,"token_offset":([0,23,31][next]),"epoch":0,"exhausted":next==2})
}

pub struct RegisteredStateBindings {
    registration: Value,
    records: [Value; 2],
    layout: Value,
    entries: BTreeMap<String, binding::Entry>,
    seed: u32,
}
impl RegisteredStateBindings {
    pub fn from_expected(
        authority: &RegistryAuthority,
        registration: &Value,
        records: &[Value],
    ) -> Result<Self, String> {
        if records.len() != 2
            || typed_digest(registration)? != authority.registration
            || registration["schema"] != "deepseek-registration-v1"
            || registration["object_count"] != 9
            || registration["roots"]["recipe"] != authority.recipe
            || registration["roots"]["dataset"] != authority.dataset
        {
            return Err("independently approved registration authority".into());
        }
        binding::unhex(registration["run_id"].as_str().ok_or("registered run ID")?)?;
        fields(
            &registration["roots"],
            &[
                "masters", "m", "v", "counters", "lr", "rng", "loader", "dataset", "recipe",
            ],
            "initial root-name inventory",
        )?;
        fields(
            &registration["objects"],
            &["counters", "lr", "loader", "dataset", "recipe"],
            "public initial-object inventory",
        )?;
        fields(
            &registration["private_commitments"],
            &PRIVATE,
            "initial private descriptor inventory",
        )?;
        let recipe = &registration["objects"]["recipe"]["profile"];
        if recipe["profile_id"] != binding::PROFILE
            || recipe["architecture"]["sequence_length"] != 8
            || recipe["architecture"]["parameters"] != 792
            || recipe["architecture"]["steps"] != 2
            || recipe["optimizer"]["moment_storage"] != "FP32"
            || recipe["initialization"]["moments"] != "FP32 positive zero"
            || recipe["initialization"]["master_input_statement"] != "registered-finite-fp32-W0"
            || recipe["initialization"]["model_seed_role"]
                != "provenance-only; not a proved seed-to-W0 predicate"
            || recipe["initial_object_roots"] != 9
            || recipe["new_object_roots_per_step"] != 8
        {
            return Err("fixed fresh FP32/S8 state recipe".into());
        }
        let seed = u32::try_from(
            recipe["initialization"]["training_seed"]
                .as_u64()
                .ok_or("registered u32 training seed")?,
        )
        .map_err(|_| "training seed range")?;
        let protocol = &recipe["trace_protocol"];
        let layout = &protocol["layout"];
        if binding::sha(&binding::canonical(layout)?) != trace::LAYOUT_SHA256
            || layout["plan_sha256"] != trace::PLAN
            || protocol["layout_sha256"] != trace::LAYOUT_SHA256
            || protocol["logical_words"] != 152646
            || protocol["page_count"] != 10
            || protocol["page_data_words"] != binding::PAGE_DATA
            || protocol["capture_mode"] != "same-step-replay-endpoints-equal-v1"
        {
            return Err("fixed state trace layout/census".into());
        }
        let (es, total) = binding::entries(layout)?;
        if es.len() != 1949 || total != 152646 {
            return Err("state trace entry census".into());
        }
        let entries = layout["entries"]
            .as_array()
            .unwrap()
            .iter()
            .zip(es)
            .map(|(v, e)| (v["semantic_id"].as_str().unwrap().to_owned(), e))
            .collect();
        let mut physical = BTreeSet::new();
        for name in PRIVATE {
            let d = &registration["private_commitments"][name];
            descriptor(
                d,
                if name == "rng" { "u32" } else { "f32" },
                if name == "rng" { 2 } else { 792 },
            )?;
            if registration["roots"][name] != d["root"]
                || !physical.insert(d["root"].as_str().unwrap().to_owned())
            {
                return Err("initial private root identity/alias".into());
            }
        }
        let mut before = registration["roots"].clone();
        let mut previous = authority.registration.clone();
        for (step, record) in records.iter().enumerate() {
            if typed_digest(record)? != authority.records[step]
                || record["schema"] != "deepseek-step-record-with-trace-v1"
                || record["new_object_count"] != 8
                || record["step"] != step + 1
                || record["run_id"] != registration["run_id"]
                || record["registration_digest"] != authority.registration
                || record["previous_digest"] != previous
                || record["recipe_root"] != authority.recipe
                || record["dataset_root"] != authority.dataset
            {
                return Err("approved record digest/order/context".into());
            }
            fields(
                &record["incoming_roots"],
                &STATE_NAMES,
                "incoming state root-name inventory",
            )?;
            fields(
                &record["outgoing_roots"],
                &STATE_NAMES,
                "outgoing state root-name inventory",
            )?;
            fields(
                &record["outgoing_private"],
                &PRIVATE,
                "outgoing private descriptor inventory",
            )?;
            fields(
                &record["outgoing_state"],
                &["counters", "lr", "loader"],
                "outgoing public-object inventory",
            )?;
            for name in STATE_NAMES {
                binding::unhex(
                    record["incoming_roots"][name]
                        .as_str()
                        .ok_or("incoming root digest")?,
                )?;
                binding::unhex(
                    record["outgoing_roots"][name]
                        .as_str()
                        .ok_or("outgoing root digest")?,
                )?;
            }
            if record["incoming_roots"]["lr"] != registration["roots"]["lr"]
                || record["outgoing_roots"]["lr"] != registration["roots"]["lr"]
                || record["new_object_names"]
                    != json!([
                        "masters",
                        "m",
                        "v",
                        "counters",
                        "rng",
                        "loader",
                        "batch",
                        "intermediate_trace"
                    ])
            {
                return Err("constant-LR/new-object inventory".into());
            }
            for name in STATE_NAMES {
                if record["incoming_roots"][name] != before[name] {
                    return Err("state root handoff continuity".into());
                }
            }
            for name in PRIVATE {
                let d = &record["outgoing_private"][name];
                descriptor(
                    d,
                    if name == "rng" { "u32" } else { "f32" },
                    if name == "rng" { 2 } else { 792 },
                )?;
                if record["outgoing_roots"][name] != d["root"]
                    || !physical.insert(d["root"].as_str().unwrap().to_owned())
                {
                    return Err("outgoing state root identity/alias".into());
                }
            }
            let before_public = if step == 0 {
                &registration["objects"]
            } else {
                &records[step - 1]["outgoing_state"]
            };
            let after = &record["outgoing_state"];
            let bc = words(&before_public["counters"], "i32", 3)?;
            let ac = words(&after["counters"], "i32", 3)?;
            rules::check_public_counters(
                bc.try_into().unwrap(),
                ac.try_into().unwrap(),
                step as u32,
            )
            .map_err(str::to_owned)?;
            if words(&before_public["lr"], "f32", 1)? != vec![LR]
                || words(&after["lr"], "f32", 1)? != vec![LR]
                || before_public["loader"] != cursor(&authority.dataset, step)
                || after["loader"] != cursor(&authority.dataset, step + 1)
            {
                return Err("registered public LR/loader rule".into());
            }
            let batch = &record["batch"];
            let tokens = batch["tokens"].as_array().ok_or("public batch tokens")?;
            if batch["schema"] != "deepseek-public-batch-s8-v1"
                || batch["index"] != step
                || batch["dataset_root"] != authority.dataset
                || batch["cursor_before"] != cursor(&authority.dataset, step)
                || batch["cursor_after"] != cursor(&authority.dataset, step + 1)
                || tokens.len() != 8
                || tokens.iter().any(|t| t.as_u64().is_none_or(|x| x > 7))
                || tokens[0] != 0
                || batch["loss_mask"] != json!([1, 1, 1, 1, 1, 1, 1, 0])
            {
                return Err("fixed public batch/loader/mask".into());
            }
            let labels = tokens[1..]
                .iter()
                .cloned()
                .chain(std::iter::once(json!(0)))
                .collect::<Vec<_>>();
            if batch["labels"] != json!(labels) {
                return Err("public shifted labels".into());
            }
            let tr = &record["trace_commitment"];
            fields(
                tr,
                &[
                    "schema",
                    "commitment_scheme",
                    "header",
                    "header_sha256",
                    "layout_sha256",
                    "logical_words",
                    "page_data_words",
                    "pages",
                    "aggregate_sha256",
                ],
                "trace aggregate fields",
            )?;
            let header = json!({"schema":"deepseek-intermediate-trace-header-v1","run_id":registration["run_id"],"registration_digest":authority.registration,
                "recipe_root":authority.recipe,"dataset_root":authority.dataset,"step":step+1,"previous_digest":previous,
                "incoming_roots":record["incoming_roots"],"outgoing_roots":record["outgoing_roots"],"batch_root":record["batch_root"],
                "layout_sha256":trace::LAYOUT_SHA256,"logical_words":152646,"page_count":10,"capture_mode":"same-step-replay-endpoints-equal-v1"});
            if tr["schema"] != "deepseek-hiding-intermediate-trace-v1"
                || tr["commitment_scheme"] != "ordered-native-hiding-pcs-pages-v1"
                || tr["header"] != header
                || tr["header_sha256"] != header_digest(&header)?
                || tr["layout_sha256"] != trace::LAYOUT_SHA256
                || tr["logical_words"] != 152646
                || tr["page_data_words"] != binding::PAGE_DATA
            {
                return Err("original trace header/type/context".into());
            }
            let mut aggregate = tr.clone();
            aggregate
                .as_object_mut()
                .ok_or("trace aggregate")?
                .remove("aggregate_sha256");
            if typed_digest(&aggregate)?
                != tr["aggregate_sha256"]
                    .as_str()
                    .ok_or("trace aggregate digest")?
            {
                return Err("typed trace aggregate index".into());
            }
            let pages = tr["pages"].as_array().ok_or("trace pages")?;
            if pages.len() != 10 {
                return Err("trace page count".into());
            }
            for (i, p) in pages.iter().enumerate() {
                let count = binding::PAGE_DATA.min(152646 - i * binding::PAGE_DATA);
                fields(
                    p,
                    &["index", "offset", "count", "native"],
                    "trace page fields",
                )?;
                if p["index"] != i || p["offset"] != i * binding::PAGE_DATA || p["count"] != count {
                    return Err("trace page ordering".into());
                }
                descriptor(&p["native"], "u32", 24 + count)?;
                if !physical.insert(p["native"]["root"].as_str().unwrap().to_owned()) {
                    return Err("state/trace physical root reused".into());
                }
            }
            before = record["outgoing_roots"].clone();
            previous = authority.records[step].clone();
        }
        Ok(Self {
            registration: registration.clone(),
            records: [records[0].clone(), records[1].clone()],
            layout: layout.clone(),
            entries,
            seed,
        })
    }
    fn cell(&self, id: &str, dtype: &str, count: usize, element: usize) -> Result<usize, String> {
        let e = self
            .entries
            .get(id)
            .ok_or("fixed state trace semantic ID")?;
        if e.dtype != dtype || e.count != count || element >= count {
            return Err("fixed state trace type/shape".into());
        }
        Ok(e.offset + element)
    }
    fn context(&self, rule: &str) -> Result<Value, String> {
        Ok(
            json!({"schema":"deepseek-approved-state-binding-v1","policy_sha256":binding::sha(POLICY),"rule":rule,
        "registration_digest":typed_digest(&self.registration)?,"record_digests":[typed_digest(&self.records[0])?,typed_digest(&self.records[1])?],"layout_sha256":trace::LAYOUT_SHA256}),
        )
    }
    pub fn layout(&self) -> &Value {
        &self.layout
    }
    pub fn registration(&self) -> &Value {
        &self.registration
    }
    pub fn records(&self) -> &[Value; 2] {
        &self.records
    }
    /// Fixed semantic coverage metadata, NOT proof acceptance. The whole
    /// factory must also require the named rule statements and their streams.
    /// Storage-only range guards are deliberately excluded from this map.
    pub fn original_source_coverage(&self) -> Result<Value, String> {
        let mut steps = Vec::new();
        for step in 1..=2 {
            let mut source = serde_json::Map::new();
            let mut masters = Vec::new();
            for leaf in 2..14 {
                let sid = format!("root/input{leaf:04}");
                let e = self.entries.get(&sid).ok_or("master source coverage")?;
                masters.push(
                    json!({"semantic_id":sid,"offset":e.offset,"count":e.count,"dtype":e.dtype}),
                );
            }
            source.insert(
                "masters".into(),
                json!({"rule":format!("state.private-copies.step{step}"),"cells":masters}),
            );
            for (role, sid, rule) in [
                ("m", "root/input0014", "private-copies"),
                ("v", "root/input0015", "private-copies"),
                ("counters", "root/input0016", "public"),
                ("publicTokens", "root/input0017", "public"),
                ("publicMask", "root/input0018", "public"),
                ("rng", "root/input0019", "rng"),
                ("lr", "root/input0020", "public"),
            ] {
                let e = self.entries.get(sid).ok_or("state source coverage")?;
                source.insert(role.into(),json!({"rule":format!("state.{rule}.step{step}"),"cells":[{"semantic_id":sid,"offset":e.offset,"count":e.count,"dtype":e.dtype}]}));
            }
            steps.push(json!({"step":step,"sources":source}));
        }
        Ok(
            json!({"schema":"deepseek-approved-state-source-coverage-v1","layout_sha256":trace::LAYOUT_SHA256,"metadata_only":true,"steps":steps}),
        )
    }
    /// These state clauses do not prove finite W0 or seed-derived masters.
    /// The outer whole inventory separately requires all792 finite master
    /// inputs (for example its approved complete master-cast component).
    pub fn required_ids(&self) -> Vec<String> {
        [
            "state.rng.step1",
            "state.rng.step2",
            "state.public.step1",
            "state.public.step2",
            "state.private-copies.step1",
            "state.private-copies.step2",
            "state.storage.step1",
            "state.storage.step2",
            "state.initial-moments-zero",
        ]
        .map(str::to_owned)
        .to_vec()
    }
    /// One fixed rule. The outer approved bundle fixes the REQUIRED complete ID
    /// inventory; requesting one rule never verifies the remaining state rules.
    pub fn statement(&self, id: &str, limits: streaming::Limits) -> Result<Statement, String> {
        let mut o = Origins::new(self);
        let mut anchors = Vec::new();
        let machine: Arc<dyn ApprovedMachine>;
        match id {
            "state.rng.step1" | "state.rng.step2" => {
                let step = usize::from(id.ends_with('2'));
                machine = Arc::new(RngRule {
                    seed: if step == 0 { Some(self.seed) } else { None },
                });
                let incoming = if step == 0 {
                    &self.registration["private_commitments"]["rng"]
                } else {
                    &self.records[0]["outgoing_private"]["rng"]
                };
                let a = o.state(format!("rng-in-step{}", step + 1), incoming)?;
                let b = o.state(
                    format!("rng-out-step{}", step + 1),
                    &self.records[step]["outgoing_private"]["rng"],
                )?;
                for i in 0..2 {
                    anchors.push(Anchor {
                        id: format!("rng-in-{i}"),
                        node: i,
                        origin: a,
                        index: i,
                    });
                    o.trace_anchor(
                        &mut anchors,
                        step,
                        i,
                        "root/input0019",
                        "u32",
                        2,
                        i,
                        "rng-trace-input",
                    )?;
                    o.trace_anchor(
                        &mut anchors,
                        step,
                        i,
                        "root/e0000:random_wrap/out0",
                        "u32",
                        2,
                        i,
                        "rng-wrap",
                    )?;
                }
                for i in 0..4 {
                    for (sid, prefix) in [
                        ("root/e0001:random_split/out0", "rng-split"),
                        ("root/e0002:random_unwrap/out0", "rng-unwrap"),
                    ] {
                        o.trace_anchor(&mut anchors, step, 2 + i, sid, "u32", 4, i, prefix)?;
                    }
                }
                for i in 0..2 {
                    o.trace_anchor(
                        &mut anchors,
                        step,
                        2 + i,
                        "root/e0003:unstack/out0",
                        "u32",
                        2,
                        i,
                        "loss-key",
                    )?;
                    o.trace_anchor(
                        &mut anchors,
                        step,
                        4 + i,
                        "root/e0003:unstack/out1",
                        "u32",
                        2,
                        i,
                        "next-key",
                    )?;
                    anchors.push(Anchor {
                        id: format!("rng-out-{i}"),
                        node: 4 + i,
                        origin: b,
                        index: i,
                    });
                }
            }
            "state.initial-moments-zero" => {
                machine = Arc::new(GuardRule::new(
                    vec![Storage::Raw32; 1584],
                    Some(vec![0; 1584]),
                    id,
                )?);
                for (block, name, sid) in [(0, "m", "root/input0014"), (1, "v", "root/input0015")] {
                    let origin = o.state(
                        format!("initial-{name}"),
                        &self.registration["private_commitments"][name],
                    )?;
                    for i in 0..792 {
                        let node = block * 792 + i;
                        anchors.push(Anchor {
                            id: format!("initial-{name}-{i}"),
                            node,
                            origin,
                            index: i,
                        });
                        o.trace_anchor(
                            &mut anchors,
                            0,
                            node,
                            sid,
                            "f32",
                            792,
                            i,
                            &format!("initial-trace-{name}"),
                        )?;
                    }
                }
            }
            "state.private-copies.step1" | "state.private-copies.step2" => {
                let step = usize::from(id.ends_with('2'));
                machine = Arc::new(GuardRule::new(vec![Storage::Raw32; 4752], None, id)?);
                let incoming = if step == 0 {
                    &self.registration["private_commitments"]
                } else {
                    &self.records[step - 1]["outgoing_private"]
                };
                let outgoing = &self.records[step]["outgoing_private"];
                for (version, descriptors) in [(0, incoming), (1, outgoing)] {
                    for (block, name) in ["masters", "m", "v"].into_iter().enumerate() {
                        let origin = o.state(
                            format!(
                                "{name}-{}-step{}",
                                if version == 0 { "in" } else { "out" },
                                step + 1
                            ),
                            &descriptors[name],
                        )?;
                        for i in 0..792 {
                            anchors.push(Anchor {
                                id: format!("private-{version}-{name}-{i}"),
                                node: (version * 3 + block) * 792 + i,
                                origin,
                                index: i,
                            });
                        }
                    }
                }
                let counts = [64, 64, 64, 64, 128, 128, 128, 8, 8, 8, 64, 64];
                let returned = [
                    "root/e0187:reshape/out0",
                    "root/e0189:reshape/out0",
                    "root/e0191:reshape/out0",
                    "root/e0193:reshape/out0",
                    "root/e0195:reshape/out0",
                    "root/e0197:reshape/out0",
                    "root/e0199:reshape/out0",
                    "root/e0201:reshape/out0",
                    "root/e0203:reshape/out0",
                    "root/e0204:slice/out0",
                    "root/e0206:reshape/out0",
                    "root/e0208:reshape/out0",
                ];
                let mut at = 0;
                for (leaf, &count) in counts.iter().enumerate() {
                    let input = format!("root/input{:04}", leaf + 2);
                    for i in 0..count {
                        o.trace_anchor(
                            &mut anchors,
                            step,
                            at + i,
                            &input,
                            "f32",
                            count,
                            i,
                            "master-model-input",
                        )?;
                        o.trace_anchor(
                            &mut anchors,
                            step,
                            2376 + at + i,
                            returned[leaf],
                            "f32",
                            count,
                            i,
                            "master-model-return",
                        )?;
                    }
                    at += count;
                }
                if at != 792 {
                    return Err("approved private master leaf census".into());
                }
                for (block, sid) in [(1, "root/input0014"), (2, "root/input0015")] {
                    for i in 0..792 {
                        o.trace_anchor(
                            &mut anchors,
                            step,
                            block * 792 + i,
                            sid,
                            "f32",
                            792,
                            i,
                            "moment-input",
                        )?;
                    }
                }
                // These outer callback boundaries are distinct from the
                // optimizer.* host-internal roles authenticated by the
                // optimizer component. Both meet the SAME registered roots.
                for (block, sid) in [
                    (0, "root/e0185:pure_callback/out0"),
                    (1, "root/e0185:pure_callback/out1"),
                    (2, "root/e0185:pure_callback/out2"),
                ] {
                    for i in 0..792 {
                        o.trace_anchor(
                            &mut anchors,
                            step,
                            (3 + block) * 792 + i,
                            sid,
                            "f32",
                            792,
                            i,
                            "optimizer-outer-return",
                        )?;
                    }
                }
            }
            "state.public.step1" | "state.public.step2" => {
                let step = usize::from(id.ends_with('2'));
                let batch = &self.records[step]["batch"];
                let mut expected = Vec::new();
                let mut locations = Vec::new();
                for (sid, dtype, n, values) in [
                    ("root/input0016", "i32", 3, vec![step as u32; 3]),
                    ("root/e0209:add/out0", "i32", 3, vec![step as u32 + 1; 3]),
                    (
                        "root/input0017",
                        "i32",
                        8,
                        batch["tokens"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_u64().unwrap() as u32)
                            .collect(),
                    ),
                    (
                        "root/input0018",
                        "f32",
                        8,
                        vec![
                            0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000, 0x3f800000,
                            0x3f800000, 0,
                        ],
                    ),
                    (
                        "root/e0096:jit/out0",
                        "i32",
                        8,
                        batch["labels"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|x| x.as_u64().unwrap() as u32)
                            .collect(),
                    ),
                    ("root/input0020", "f32", 1, vec![LR]),
                ] {
                    for (i, value) in values.into_iter().enumerate() {
                        locations.push((sid, dtype, n, i));
                        expected.push(value);
                    }
                }
                machine = Arc::new(GuardRule::new(
                    vec![Storage::Raw32; expected.len()],
                    Some(expected),
                    id,
                )?);
                for (node, (sid, dtype, n, i)) in locations.into_iter().enumerate() {
                    o.trace_anchor(&mut anchors, step, node, sid, dtype, n, i, "public-state")?;
                }
            }
            "state.storage.step1" | "state.storage.step2" => {
                let step = usize::from(id.ends_with('2'));
                let mut types = Vec::new();
                for entry in self.layout["entries"].as_array().unwrap() {
                    let e = &self.entries[entry["semantic_id"].as_str().unwrap()];
                    let kind = match e.dtype.as_str() {
                        "f32" | "i32" | "u32" => Storage::Raw32,
                        "bf16" => Storage::Bf16Expanded,
                        "bool" => Storage::Boolean,
                        "u8" => Storage::Byte,
                        _ => return Err("unsupported raw storage type".into()),
                    };
                    for i in 0..e.count {
                        let node = e.offset + i;
                        types.push(kind);
                        o.trace_anchor(
                            &mut anchors,
                            step,
                            node,
                            entry["semantic_id"].as_str().unwrap(),
                            &e.dtype,
                            e.count,
                            i,
                            "storage",
                        )?;
                    }
                }
                machine = Arc::new(GuardRule::new(types, None, id)?);
            }
            _ => return Err("unapproved registered state rule ID".into()),
        }
        Statement::new_machine_streaming(machine, o.origins, anchors, self.context(id)?, limits)
    }
}

struct Origins<'a> {
    b: &'a RegisteredStateBindings,
    origins: Vec<Origin>,
    by_root: BTreeMap<String, usize>,
}
impl<'a> Origins<'a> {
    fn new(b: &'a RegisteredStateBindings) -> Self {
        Self {
            b,
            origins: Vec::new(),
            by_root: BTreeMap::new(),
        }
    }
    fn state(&mut self, label: String, d: &Value) -> Result<usize, String> {
        let root = binding::parse_root(d)?;
        let digest = d["root"].as_str().ok_or("original root")?.to_owned();
        if let Some(&i) = self.by_root.get(&digest) {
            return Ok(i);
        }
        let i = self.origins.len();
        self.origins.push(Origin {
            root,
            prefix: Vec::new(),
            label,
        });
        self.by_root.insert(digest, i);
        Ok(i)
    }
    fn trace_anchor(
        &mut self,
        a: &mut Vec<Anchor>,
        step: usize,
        node: usize,
        sid: &str,
        dtype: &str,
        n: usize,
        element: usize,
        label: &str,
    ) -> Result<(), String> {
        let index = self.b.cell(sid, dtype, n, element)?;
        let page = index / binding::PAGE_DATA;
        let p = &self.b.records[step]["trace_commitment"]["pages"][page];
        let digest = p["native"]["root"].as_str().unwrap();
        let origin = if let Some(&o) = self.by_root.get(digest) {
            o
        } else {
            let i = self.origins.len();
            self.origins.push(Origin {
                root: binding::parse_root(&p["native"])?,
                prefix: binding::prefix(
                    page,
                    page * binding::PAGE_DATA,
                    binding::number(&p["count"])?,
                    152646,
                    self.b.records[step]["trace_commitment"]["header_sha256"]
                        .as_str()
                        .unwrap(),
                    trace::LAYOUT_SHA256,
                )?,
                label: format!("state-trace-step{}-page{page}", step + 1),
            });
            self.by_root.insert(digest.to_owned(), i);
            i
        };
        a.push(Anchor {
            id: format!("{label}:{sid}:{element}"),
            node,
            origin,
            index: 24 + index % binding::PAGE_DATA,
        });
        Ok(())
    }
}

struct RngRule {
    seed: Option<u32>,
}
impl ApprovedMachine for RngRule {
    fn identity(&self) -> Result<Value, String> {
        Ok(
            json!({"schema":"deepseek-registered-rng-rule-v1","policy":binding::sha(POLICY),"core":RngSplit.identity()?,"initial_seed":self.seed}),
        )
    }
    fn plan(&self) -> Result<Plan, String> {
        let mut p = RngSplit.plan()?;
        p.graph_sha256 = binding::sha(&binding::canonical(&self.identity()?)?);
        p.policy_sha256 = binding::sha(POLICY);
        let cells = self.evaluate(&self.public_control_inputs()?)?;
        p.parts[0].estimated = Shape::of(&self.compile_packet(0, &cells)?.0.program);
        Ok(p)
    }
    fn public_control_inputs(&self) -> Result<Vec<u32>, String> {
        Ok(vec![0, self.seed.unwrap_or(0)])
    }
    fn evaluate(&self, input: &[u32]) -> Result<Vec<u32>, String> {
        RngSplit.evaluate(input)
    }
    fn compile_packet(&self, part: usize, cells: &[u32]) -> Result<(Circuit, Vec<usize>), String> {
        let (mut c, ports) = RngSplit.compile_packet(part, cells)?;
        if let Some(seed) = self.seed {
            c.assert_zero(vec![(ports[0], B::one())]);
            c.assert_zero(vec![(ports[1], B::one()), (0, -B::from(seed))]);
        }
        Ok((c, ports))
    }
}
struct GuardRule {
    base: StorageGuards,
    expected: Option<Vec<u32>>,
    id: String,
}
impl GuardRule {
    fn new(types: Vec<Storage>, expected: Option<Vec<u32>>, id: &str) -> Result<Self, String> {
        if expected.as_ref().is_some_and(|v| v.len() != types.len()) {
            return Err("fixed raw guard value census".into());
        }
        Ok(Self {
            base: StorageGuards::new(types)?,
            expected,
            id: id.into(),
        })
    }
}
impl ApprovedMachine for GuardRule {
    fn identity(&self) -> Result<Value, String> {
        Ok(
            json!({"schema":"deepseek-registered-raw-guards-v1","policy":binding::sha(POLICY),"rule":self.id,"core":self.base.identity()?,"public_expected":self.expected}),
        )
    }
    fn plan(&self) -> Result<Plan, String> {
        let mut p = self.base.plan()?;
        p.graph_sha256 = binding::sha(&binding::canonical(&self.identity()?)?);
        p.policy_sha256 = binding::sha(POLICY);
        let values = self.evaluate(&self.public_control_inputs()?)?;
        for (i, part) in p.parts.iter_mut().enumerate() {
            part.estimated = Shape::of(&self.compile_packet(i, &values)?.0.program);
        }
        Ok(p)
    }
    fn public_control_inputs(&self) -> Result<Vec<u32>, String> {
        match &self.expected {
            Some(v) => Ok(v.clone()),
            None => self.base.public_control_inputs(),
        }
    }
    fn evaluate(&self, input: &[u32]) -> Result<Vec<u32>, String> {
        self.base.evaluate(input)
    }
    fn compile_packet(&self, part: usize, cells: &[u32]) -> Result<(Circuit, Vec<usize>), String> {
        let (mut c, ports) = self.base.compile_packet(part, cells)?;
        if let Some(expected) = &self.expected {
            let start = part * StorageGuards::CHUNK;
            let count = (expected.len() - start).min(StorageGuards::CHUNK);
            for i in 0..count {
                c.assert_zero(vec![
                    (ports[i], B::one()),
                    (0, -B::from(expected[start + i])),
                ]);
            }
        }
        Ok((c, ports))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn raw_rng_rule_seed_and_next_words_are_constrained() {
        let r = RngRule {
            seed: Some(20261115),
        };
        let cells = r.evaluate(&[0, 20261115]).unwrap();
        let (c, ports) = r.compile_packet(0, &cells).unwrap();
        c.check().unwrap();
        assert_eq!(ports.len(), 6);
        let bad = r.evaluate(&[1, 20261115]).unwrap();
        assert!(r.compile_packet(0, &bad).unwrap().0.check().is_err());
        let generic = RngRule { seed: None };
        let values = generic.evaluate(&[u32::MAX, 0x7fc00001]).unwrap();
        generic
            .compile_packet(0, &values)
            .unwrap()
            .0
            .check()
            .unwrap();
    }
    #[test]
    fn positive_zero_is_not_negative_zero_and_raw_types_are_kept() {
        let z = GuardRule::new(vec![Storage::Raw32; 2], Some(vec![0, 0]), "zero").unwrap();
        z.compile_packet(0, &z.evaluate(&[0, 0]).unwrap())
            .unwrap()
            .0
            .check()
            .unwrap();
        assert!(
            z.compile_packet(0, &z.evaluate(&[0x80000000, 0]).unwrap())
                .unwrap()
                .0
                .check()
                .is_err()
        );
        for (t, v) in [
            (Storage::Byte, 256),
            (Storage::Boolean, 2),
            (Storage::Bf16Expanded, 0x3f800001),
        ] {
            let r = GuardRule::new(vec![t], None, "raw").unwrap();
            assert!(
                r.compile_packet(0, &r.evaluate(&[v]).unwrap())
                    .unwrap()
                    .0
                    .check()
                    .is_err()
            );
        }
    }
    #[test]
    fn authority_requires_explicit_independent_hashes() {
        assert!(
            RegistryAuthority::from_independently_approved_digests(
                "bad".into(),
                ["aa".repeat(32), "bb".repeat(32)],
                "cc".repeat(32),
                "dd".repeat(32)
            )
            .is_err()
        );
    }
}
