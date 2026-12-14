//! Private numeric state/optimizer assembly check, not PCS authentication.
//! Emits counts and fixed-public Program identities only, never private words,
//! content hashes, paths, source snippets or private registration preimages.
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::Read,
    path::Path,
};
use zkml_reduction::private_training::{
    deepseek_private_registration::{RegistryAuthority, accepted_run},
    deepseek_private_state::bindings::PrivateStateBindings,
    deepseek_trace_binding::{
        self as b,
        coordinator::{Statement, streaming::Limits},
    },
};
fn read(path: &Path, max: usize) -> Result<Value, String> {
    let f = fs::File::open(path).map_err(|_| "private state input open")?;
    let m = f.metadata().map_err(|_| "private state input metadata")?;
    if !m.is_file() || m.len() > max as u64 {
        return Err("private state input cap".into());
    }
    let mut bytes = Vec::new();
    f.take(max as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "private state input read")?;
    if bytes.len() > max {
        return Err("private state input cap".into());
    }
    serde_json::from_slice(&bytes).map_err(|_| "private state input encoding".into())
}
fn check(
    id: &str,
    s: &Statement,
    messages: &BTreeMap<String, Vec<u32>>,
    layout: &Value,
) -> Result<Value, String> {
    let origins = s
        .originals
        .iter()
        .map(|o| {
            let key = b::root_json(&o.root)["root"]
                .as_str()
                .ok_or("public root")?
                .to_owned();
            let row = messages
                .get(&key)
                .ok_or("missing retained private original")?;
            if row.len() != 16384 || row.get(..o.prefix.len()) != Some(o.prefix.as_slice()) {
                return Err("retained private original prefix/cap".into());
            }
            Ok(row)
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut input = vec![None; s.graph.input_len];
    for a in &s.anchors {
        if a.node < input.len() {
            let v = *origins[a.origin]
                .get(a.index)
                .ok_or("private input selector")?;
            if input[a.node].is_some_and(|x| x != v) {
                return Err("original state/private trace join mismatch".into());
            }
            input[a.node] = Some(v);
        }
    }
    let input = input
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or("missing private source anchor")?;
    let cells = s.evaluate_inputs(&input)?;
    for a in &s.anchors {
        if origins[a.origin].get(a.index) != cells.get(a.node) {
            return Err("private state numeric anchor mismatch".into());
        }
    }
    if id == "private-state.initial-moments-zero" && input.iter().any(|&x| x != 0) {
        return Err("private moment positive-zero initialization".into());
    }
    if id == "private-state.initial-masters-finite" && input.iter().any(|&x| (x >> 23) & 255 == 255)
    {
        return Err("private finite W0 domain".into());
    }
    if id.starts_with("private-state.storage.") {
        for e in layout["entries"]
            .as_array()
            .ok_or("private storage layout")?
        {
            let start = b::number(&e["offset"])?;
            let count = b::number(&e["count"])?;
            let dtype = e["dtype"].as_str().ok_or("private storage dtype")?;
            for &v in input
                .get(start..start + count)
                .ok_or("private storage span")?
            {
                let valid = match dtype {
                    "f32" | "u32" | "i32" => true,
                    "bf16" => v & 0xffff == 0,
                    "bool" => v <= 1,
                    "u8" => v <= 255,
                    _ => false,
                };
                if !valid {
                    return Err("private storage raw type mismatch".into());
                }
            }
        }
    }
    let selected = BTreeSet::from([0, s.plan.parts.len() / 2, s.plan.parts.len() - 1]);
    let mut programs = Vec::new();
    for part in selected {
        let (actual, ports) = s.compile_packet(part, &cells)?;
        let (control, cports) = s.compile_packet(part, &s.controls)?;
        actual
            .check()
            .map_err(|_| "private state packet numerical constraints")?;
        control
            .check()
            .map_err(|_| "public state packet controls")?;
        if actual.program != control.program || ports != cports {
            return Err("private-dependent state Program/ports".into());
        }
        programs.push(json!({"part":part,"program_sha256":actual.program.digest().iter().map(|x|format!("{x:02x}")).collect::<String>()}));
    }
    Ok(
        json!({"component":id,"input_words":input.len(),"cells":cells.len(),"anchors":s.anchors.len(),"arithmetic_parts":s.plan.parts.len(),"selected_compiled_programs":programs,"all_original_anchors_match":true,"PCS_authenticated":false}),
    )
}
fn run() -> Result<(), String> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 2 {
        return Err(
            "usage: deepseek_private_state_check APPROVED_EXPECTED.json PRIVATE_ROOT_MESSAGES.json"
                .into(),
        );
    }
    let expected = read(Path::new(&args[0]), 16 << 20)?;
    let a = &expected["authority"];
    let digests = a["record_digests"]
        .as_array()
        .ok_or("independent state record digests")?
        .iter()
        .map(|v| v.as_str().map(str::to_owned).ok_or("record digest".into()))
        .collect::<Result<Vec<String>, String>>()?;
    let authority = RegistryAuthority::from_independently_approved_digests(
        a["registration_digest"]
            .as_str()
            .ok_or("registration digest")?,
        &digests,
    )?;
    let accepted = accepted_run(&authority, &expected["registration"], &expected["records"])?;
    let f = PrivateStateBindings::from_accepted(&accepted)?;
    let private = read(Path::new(&args[1]), 64 << 20)?;
    if private["schema"] != "tiny792-private-root-messages-v1" {
        return Err("private source map schema".into());
    }
    let mut messages = BTreeMap::new();
    let roots = private["roots"].as_object().ok_or("private source map")?;
    if roots.len() > 64 {
        return Err("private original count cap".into());
    }
    for (root, data) in roots {
        b::unhex(root)?;
        let row = data.as_array().ok_or("private source words")?;
        if row.len() != 16384 {
            return Err("private original word cap".into());
        }
        messages.insert(
            root.clone(),
            row.iter()
                .map(|x| {
                    u32::try_from(x.as_u64().ok_or("private u32")?)
                        .map_err(|_| "private u32 range".into())
                })
                .collect::<Result<Vec<u32>, String>>()?,
        );
    }
    let limits = Limits {
        max_total_bytes: 1 << 40,
        max_events: 65536,
    };
    let mut reports = Vec::new();
    for id in f.required_ids() {
        let s = f.statement(&id, limits.clone())?;
        reports.push(check(&id, &s, &messages, accepted.trace_layout())?);
    }
    for step in 0..2 {
        let o = f.optimizer_statement(step, limits.clone())?;
        reports.push(check(
            &format!("private-optimizer.step{}", step + 1),
            &o.statement,
            &messages,
            accepted.trace_layout(),
        )?);
    }
    println!(
        "{}",
        json!({"schema":"tiny792-private-state-numerical-check-v1","components":reports,"numerical_only":true,"full_chain_run":false,"zero_knowledge_established":false})
    );
    Ok(())
}
fn main() {
    if run().is_err() {
        eprintln!("private state check failed");
        std::process::exit(1);
    }
}
