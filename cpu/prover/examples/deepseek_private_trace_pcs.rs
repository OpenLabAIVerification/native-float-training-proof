//! Private-schema-only original commitment owner. No exported pads, replayed
//! allocation, root injection, opening-count reset, or pre-recording proof.
use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    io::{self, BufRead, Read, Write},
};
use zkml_proto::{adamw_native_private_pcs::FreshCommitment, goldilocks::Goldilocks as B};
use zkml_reduction::private_training::{
    deepseek_private_registration as private, deepseek_trace_binding as common,
};
#[path = "deepseek_private_trace_pcs/dataset_producer.rs"]
mod dataset_producer;
#[path = "deepseek_private_trace_pcs/private_output.rs"]
mod private_output;
#[path = "deepseek_private_trace_pcs/state_producer.rs"]
mod state_producer;
#[path = "deepseek_private_trace_pcs/numerical_pilot.rs"]
mod numerical_pilot;
#[path = "deepseek_private_trace_pcs/training_producer.rs"]
mod training_producer;
pub(crate) fn private_output_file(
    directory: &str,
    filename: &str,
) -> Result<std::fs::File, String> {
    private_output::create(directory, filename)
}

fn commit(
    v: &Value,
    states: &mut Vec<FreshCommitment>,
    messages: &mut Vec<Vec<u32>>,
) -> Result<Value, String> {
    private::exact(
        v,
        &[
            "operation",
            "role",
            "context",
            "page_index",
            "page_count",
            "word_capacity",
            "layout_sha256",
            "words",
        ],
    )?;
    if v["operation"] != "commit_private_page" || states.len() >= 64 {
        return Err("private commitment operation or allocation cap".into());
    }
    let role = v["role"].as_str().ok_or("private role")?;
    let count = private::role_words(role)?;
    let index = common::number(&v["page_index"])?;
    let pages = count.div_ceil(private::PAGE_DATA_WORDS);
    if v["page_count"] != pages
        || v["word_capacity"] != count
        || v["layout_sha256"] != private::TRACE_LAYOUT
        || index >= pages
    {
        return Err("private object fixed page geometry".into());
    }
    let ctx = &v["context"];
    private::exact(
        ctx,
        &[
            "schema",
            "run_id",
            "role",
            "step",
            "architecture_root",
            "registration_digest",
            "previous_digest",
            "incoming_roots",
            "outgoing_roots",
            "batch_root",
        ],
    )?;
    let step = common::number(&ctx["step"])?;
    if ctx["schema"] != "tiny792-private-object-context-v1"
        || ctx["role"] != role
        || ctx["architecture_root"] != private::ARCHITECTURE_ROOT
        || step > 2
    {
        return Err("private typed context".into());
    }
    let run = ctx["run_id"].as_str().ok_or("private run identifier")?;
    if run.is_empty()
        || run.len() > 96
        || !run.as_bytes()[0].is_ascii_alphanumeric()
        || !run
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-')
    {
        return Err("private run identifier".into());
    }
    if step == 0 {
        if !private::INITIAL_ROLES.contains(&role)
            || [
                "registration_digest",
                "previous_digest",
                "incoming_roots",
                "outgoing_roots",
                "batch_root",
            ]
            .iter()
            .any(|k| !ctx[*k].is_null())
        {
            return Err("private initial context".into());
        }
    } else {
        if !(private::CHANGING_ROLES.contains(&role) || role == "batch" || role == "trace") {
            return Err("private step context role".into());
        }
        for k in ["registration_digest", "previous_digest"] {
            common::unhex(ctx[k].as_str().ok_or("private step context digest")?)?;
        }
        private::exact(&ctx["incoming_roots"], &private::STATE_ROLES)?;
        for r in private::STATE_ROLES {
            common::unhex(
                ctx["incoming_roots"][r]
                    .as_str()
                    .ok_or("private incoming root")?,
            )?;
        }
        if role == "trace" {
            private::exact(&ctx["outgoing_roots"], &private::STATE_ROLES)?;
            for r in private::STATE_ROLES {
                common::unhex(
                    ctx["outgoing_roots"][r]
                        .as_str()
                        .ok_or("private outgoing root")?,
                )?;
            }
            common::unhex(ctx["batch_root"].as_str().ok_or("private batch root")?)?;
        } else if !ctx["outgoing_roots"].is_null() || !ctx["batch_root"].is_null() {
            return Err("private nontrace context".into());
        }
    }
    let raw = v["words"].as_array().ok_or("private page words")?;
    if raw.len() != private::PAGE_DATA_WORDS {
        return Err("private page padded capacity".into());
    }
    let mut words = private::page_prefix(ctx, role, index)?;
    for (i, w) in raw.iter().enumerate() {
        let x =
            u32::try_from(w.as_u64().ok_or("private raw u32")?).map_err(|_| "private raw u32")?;
        if index * private::PAGE_DATA_WORDS + i >= count && x != 0 {
            return Err("private fixed padding".into());
        }
        words.push(x);
    }
    if words.len() != private::PAGE_WORDS {
        return Err("private page full geometry".into());
    }
    let state = FreshCommitment::commit(&words.iter().map(|&w| B::from(w)).collect::<Vec<_>>())
        .map_err(|_| "private fresh hiding commitment")?;
    let root = state.public_root();
    if state.openings_used() != 0 || root.variables != 15 || !root.commitment.hide {
        return Err("private original fresh invariant".into());
    }
    let digest = root
        .commitment
        .root
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect::<String>();
    let handle = states.len();
    states.push(state);
    messages.push(words);
    Ok(
        json!({"handle":handle,"descriptor":{"scheme":"native-hiding-pcs-v1","root":digest,"variables":15,"hide":true,
        "queries":896,"opening_cap":5,"dtype":"u32","shape":[16384],"logical_words":16384},"openings_used":0}),
    )
}

fn freeze(
    v: &Value,
    states: &[FreshCommitment],
    messages: &[Vec<u32>],
) -> Result<private::AcceptedRun, String> {
    private::exact(v, &["operation", "registration", "records", "receipts"])?;
    let receipts = v["receipts"]
        .as_array()
        .ok_or("private recorder receipts")?;
    let records = v["records"].as_array().ok_or("private records")?;
    if receipts.len() != 3 || records.len() != 2 {
        return Err("private deferred two-step recording gate".into());
    }
    let registration_digest = private::public_digest(&v["registration"])?;
    let record_digests = records
        .iter()
        .map(private::public_digest)
        .collect::<Result<Vec<_>, _>>()?;
    for (i, r) in receipts.iter().enumerate() {
        private::exact(
            r,
            &[
                "schema",
                "kind",
                "run_id",
                "step",
                "registration_digest",
                "artifact_digest",
                "journal_digest",
                "proof_status",
                "whole_training_verified",
                "end_to_end_zero_knowledge_claim",
                "authenticator",
            ],
        )?;
        if r["schema"] != "tiny792-private-recorder-receipt-v1"
            || r["kind"] != if i == 0 { "registration" } else { "step" }
            || r["run_id"] != v["registration"]["run_id"]
            || r["step"] != i
            || r["registration_digest"] != registration_digest
            || r["artifact_digest"].as_str()
                != Some(if i == 0 {
                    registration_digest.as_str()
                } else {
                    record_digests[i - 1].as_str()
                })
            || r["proof_status"] != "not-generated"
            || r["whole_training_verified"] != false
            || r["end_to_end_zero_knowledge_claim"] != false
        {
            return Err("private recorder receipt context".into());
        }
        for k in ["authenticator", "journal_digest"] {
            common::unhex(r[k].as_str().ok_or("private receipt digest")?)?;
        }
    }
    // This is an honest-owner lifecycle gate. The independent verifier obtains
    // its authority pins from its own recorder, not these caller-supplied RPCs.
    let authority = private::RegistryAuthority::from_independently_approved_digests(
        &registration_digest,
        &record_digests,
    )?;
    let run = private::accepted_run(&authority, &v["registration"], &v["records"])?;
    let mut roots = Vec::new();
    roots.push(run.recipe());
    roots.push(run.dataset());
    for snapshot in run.snapshots() {
        for root in snapshot.values() {
            roots.push(root);
        }
    }
    for batch in run.batches() {
        roots.push(batch);
    }
    for trace in run.traces() {
        roots.extend(trace);
    }
    let mut covered = BTreeSet::new();
    for original in roots {
        if !covered.insert(original.root.commitment.root) {
            continue;
        }
        let positions = states
            .iter()
            .enumerate()
            .filter(|(_, s)| s.public_root().commitment.root == original.root.commitment.root)
            .map(|(i, _)| i)
            .collect::<Vec<_>>();
        if positions.len() != 1 {
            return Err("private original owner inventory".into());
        }
        let h = positions[0];
        if states[h].openings_used() != 0
            || messages[h].len() != original.message_words
            || messages[h].get(..private::PREFIX_WORDS) != Some(original.prefix.as_slice())
        {
            return Err("private original prefix or unopened lifecycle".into());
        }
    }
    if covered.len() != states.len() || states.len() != 43 {
        return Err("private fixed complete original census".into());
    }
    Ok(run)
}

fn proof_gate(v: &Value, run: &private::AcceptedRun) -> Result<(), String> {
    private::exact(
        v,
        &["operation", "expected", "originals", "output_directory"],
    )?;
    let expected = &v["expected"];
    let (family, selector) = match v["operation"].as_str() {
        Some("prove_private_state") => ("state", "component"),
        Some("prove_private_dataset") => ("dataset", "check"),
        _ => return Err("private component family".into()),
    };
    private::exact(
        expected,
        &[
            "schema",
            "authority",
            "registration",
            "records",
            "whole_training_verified",
            "end_to_end_zero_knowledge_claim",
            "family",
            selector,
            "limits",
        ],
    )?;
    if expected["schema"] != "tiny792-private-approved-history-v1"
        || expected["family"] != family
        || expected["whole_training_verified"] != false
        || expected["end_to_end_zero_knowledge_claim"] != false
        || expected["limits"] != json!({"max_total_bytes": 8u64 << 30, "max_events": 128})
    {
        return Err("private component expected fixed policy".into());
    }
    let authority = &expected["authority"];
    private::exact(authority, &["registration_digest", "record_digests"])?;
    if authority["registration_digest"] != run.registration_digest()
        || authority["record_digests"] != json!(run.record_digests())
        || private::public_digest(&expected["registration"])? != run.registration_digest()
    {
        return Err("private proof original approved history".into());
    }
    let records = expected["records"]
        .as_array()
        .ok_or("private proof records")?;
    if records.len() != 2 {
        return Err("private proof complete record census".into());
    }
    for (r, d) in records.iter().zip(run.record_digests()) {
        if private::public_digest(r)? != *d {
            return Err("private proof record authority".into());
        }
    }
    Ok(())
}

// The launcher passes only the write end; the independent recorder owns the
// read end and verifier child. It is consumed once and never selected by RPC.
#[cfg(unix)]
fn inherited_training_output() -> Result<Option<std::fs::File>, String> {
    use std::os::{fd::FromRawFd, unix::fs::FileTypeExt};
    unsafe extern "C" { fn fcntl(fd: i32, command: i32, ...) -> i32; }
    let Some(raw) = std::env::var_os("ZKML_PRIVATE_TRAINING_OUTPUT_FD") else { return Ok(None); };
    let fd: i32 = raw.to_str().ok_or("private proof pipe descriptor")?
        .parse().map_err(|_| "private proof pipe descriptor")?;
    // F_GETFD=1 and F_GETFL=3 on the supported Unix hosts. O_ACCMODE=3,
    // O_WRONLY=1; reject closed, read-only and bidirectional descriptors.
    if fd < 3 || unsafe { fcntl(fd, 1) } < 0 || unsafe { fcntl(fd, 3) } & 3 != 1 {
        return Err("private proof pipe descriptor policy".into());
    }
    // SAFETY: live uniquely inherited fd validated above; this is its sole owner.
    let file = unsafe { std::fs::File::from_raw_fd(fd) };
    if !file.metadata().map_err(|_| "private proof pipe metadata")?.file_type().is_fifo() {
        return Err("private proof pipe must be anonymous pipe".into());
    }
    Ok(Some(file))
}
#[cfg(not(unix))]
fn inherited_training_output() -> Result<Option<std::fs::File>, String> {
    Err("private proof pipe requires reviewed Unix transport".into())
}

fn training_gate(v: &Value, run: &private::AcceptedRun) -> Result<(), String> {
    let expected = &v["expected"];
    if expected["authority"]["registration_digest"] != run.registration_digest()
        || expected["authority"]["record_digests"] != json!(run.record_digests())
        || private::public_digest(&expected["registration"])? != run.registration_digest()
    { return Err("private complete original approved registration".into()); }
    let records = expected["records"].as_array().ok_or("private complete records")?;
    if records.len() != 2 { return Err("private complete record count".into()); }
    for (record, digest) in records.iter().zip(run.record_digests()) {
        if private::public_digest(record)? != *digest {
            return Err("private complete original approved records".into());
        }
    }
    Ok(())
}

fn run() -> Result<(), String> {
    if cfg!(any(feature = "cuda", feature = "cuda_kernels")) {
        return Err("private owner CPU-only policy".into());
    }
    if std::env::var_os("ZKML_HIDE_SEEDS").is_some() {
        return Err("seeded private owner forbidden".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build_global()
        .map_err(|_| "private owner four-worker pool")?;
    let (mut states, mut messages) = (Vec::new(), Vec::new());
    let mut approved = None;
    let mut training_output = inherited_training_output()?;
    let mut input = io::stdin().lock();
    let mut output = io::stdout().lock();
    loop {
        let mut bytes = Vec::new();
        let size = input
            .by_ref()
            .take((16 << 20) + 1)
            .read_until(b'\n', &mut bytes)
            .map_err(|_| "private owner transport")?;
        if size == 0 {
            break;
        }
        if size > 16 << 20 || bytes.last() != Some(&b'\n') {
            return Err("private owner bounded framing".into());
        }
        let value: Value = serde_json::from_slice(&bytes).map_err(|_| "private owner JSON")?;
        let result = match value["operation"].as_str() {
            Some("commit_private_page") if approved.is_none() => {
                commit(&value, &mut states, &mut messages)?
            }
            Some("finish_private_recording") if approved.is_none() => {
                approved = Some(freeze(&value, &states, &messages)?);
                json!({"recorded_steps":2,"proof_phase_ready":true,"whole_training_verified":false})
            }
            Some("prove_private_dataset") => {
                proof_gate(
                    &value,
                    approved
                        .as_ref()
                        .ok_or("private proofs require both recorded steps")?,
                )?;
                dataset_producer::dispatch(&value, &states, &messages)?
            }
            Some("prove_private_state") => {
                proof_gate(
                    &value,
                    approved
                        .as_ref()
                        .ok_or("private proofs require both recorded steps")?,
                )?;
                state_producer::dispatch(&value, &states, &messages)?
            }
            Some("prove_private_numerical_pilot") => {
                // Pilot history must be the very history frozen by this live
                // owner. The fixed pilot factory separately validates its
                // selector, statement and original-page geometry.
                training_gate(&value, approved.as_ref()
                    .ok_or("private numerical pilots require both recorded steps")?)?;
                numerical_pilot::dispatch(&value, &states, &messages)?
            }
            Some("prove_private_training") => {
                training_gate(&value, approved.as_ref()
                    .ok_or("private complete proofs require both recorded steps")?)?;
                let pipe = training_output.take().ok_or("private complete proof pipe unavailable")?;
                training_producer::dispatch(&value, &states, &messages, pipe)?
            }
            Some("opening_status") => {
                private::exact(&value, &["operation"])?;
                json!({"retained_allocations":states.len(),"proof_phase_started":approved.is_some(),"opening_counts":states.iter().map(FreshCommitment::openings_used).collect::<Vec<_>>()})
            }
            _ => return Err("private owner unsupported operation or phase".into()),
        };
        serde_json::to_writer(&mut output, &json!({"ok":true,"result":result}))
            .map_err(|_| "private owner public reply")?;
        output
            .write_all(b"\n")
            .and_then(|_| output.flush())
            .map_err(|_| "private owner public reply transport")?;
    }
    if states.iter().any(|s| s.openings_used() > 5) {
        return Err("private owner cumulative opening cap".into());
    }
    Ok(())
}
fn main() {
    if run().is_err() {
        eprintln!("private registration PCS service refused request");
        std::process::exit(1);
    }
}
