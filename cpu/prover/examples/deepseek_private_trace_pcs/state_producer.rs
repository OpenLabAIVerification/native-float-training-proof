//! Bounded genuine proof dispatch over original live registration commitments.
//! The request selects only a compiled-in component ID, never a Graph/Program.
#[path = "../deepseek_trace_binding/streaming_producer.rs"]
mod producer;
use serde_json::{Value, json};
use std::{io::{Read, Seek, SeekFrom}, time::Instant};
use zkml_proto::adamw_native_private_pcs::FreshCommitment;
use zkml_reduction::private_training::{
    deepseek_private_registration::{RegistryAuthority, accepted_run},
    deepseek_private_state::bindings::PrivateStateBindings,
    deepseek_trace_binding::{
        coordinator::{stream_io, streaming::Limits},
        root_json,
    },
};
pub fn dispatch(
    request: &Value,
    states: &[FreshCommitment],
    messages: &[Vec<u32>],
) -> Result<Value, String> {
    if request["operation"] != "prove_private_state" || states.len() != messages.len() {
        return Err("private state proof request".into());
    }
    let expected = &request["expected"];
    let a = &expected["authority"];
    let ds = a["record_digests"]
        .as_array()
        .ok_or("approved record digests")?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or("approved record digest".into())
        })
        .collect::<Result<Vec<String>, String>>()?;
    let authority = RegistryAuthority::from_independently_approved_digests(
        a["registration_digest"]
            .as_str()
            .ok_or("approved registration digest")?,
        &ds,
    )?;
    let accepted = accepted_run(&authority, &expected["registration"], &expected["records"])?;
    let factory = PrivateStateBindings::from_accepted(&accepted)?;
    let id = expected["component"]
        .as_str()
        .ok_or("private state component ID")?;
    // This dispatch deliberately caps pilots; no aggregate full-training mode.
    if ![
        "private-state.initialization",
        "private-state.counters.step1",
        "private-state.counters.step2",
        "private-state.lr.step1",
        "private-state.lr.step2",
        "private-state.rng.step1",
        "private-state.rng.step2",
    ]
    .contains(&id)
    {
        return Err("bounded private state pilot component".into());
    }
    let limits = Limits {
        max_total_bytes: 8 << 30,
        max_events: 128,
    };
    let s = factory.statement(id, limits)?;
    let mut refs = Vec::new();
    let mut rows = Vec::new();
    for original in &s.originals {
        let found = states
            .iter()
            .enumerate()
            .filter(|(_, state)| {
                state.public_root().commitment.root == original.root.commitment.root
            })
            .collect::<Vec<_>>();
        if found.len() != 1 {
            return Err("original private owner inventory".into());
        }
        refs.push(found[0].1);
        rows.push(messages[found[0].0].clone());
    }
    let directory = request["output_directory"]
        .as_str()
        .ok_or("private pilot directory")?;
    let file = super::private_output_file(directory, &format!("{id}.dgstream"))?;
    let mut writer = stream_io::Writer::new(&s, file)?;
    let started = Instant::now();
    producer::produce_stream(&s, &refs, &rows, &mut writer)?;
    let (mut file, mut receipt) = writer.finish()?;
    let proving_and_selfcheck_ns = u64::try_from(started.elapsed().as_nanos())
        .map_err(|_| "private state timing bound")?;
    let checking = Instant::now();
    file.sync_all().map_err(|_| "private state proof fsync")?;
    let proof_bytes = file.metadata().map_err(|_| "private state proof metadata")?.len();
    file.seek(SeekFrom::Start(0)).map_err(|_| "private state proof rewind")?;
    let checked = stream_io::verify_reader(&s, file.try_clone().map_err(|_| "private state proof clone")?)?;
    file.seek(SeekFrom::Start(0)).map_err(|_| "private state negative rewind")?;
    let truncated = file.take(proof_bytes.saturating_sub(1));
    if stream_io::verify_reader(&s, truncated).is_ok() {
        return Err("private state truncated proof accepted".into());
    }
    receipt["schema"] = json!("tiny792-private-state-pilot-receipt-v1");
    receipt["component"] = json!(id);
    receipt["combined_proving_and_selfcheck_ns"] = json!(proving_and_selfcheck_ns);
    receipt["reader_and_truncation_check_ns"] = json!(u64::try_from(checking.elapsed().as_nanos())
        .map_err(|_| "private state checking timing bound")?);
    receipt["proof_bytes"] = json!(proof_bytes);
    receipt["reader_verification"] = checked;
    receipt["truncated_stream_rejected"] = json!(true);
    receipt["original_roots"] = json!(
        s.originals
            .iter()
            .map(|o| root_json(&o.root))
            .collect::<Vec<_>>()
    );
    receipt["whole_training_verified"] = json!(false);
    receipt["zero_knowledge_established"] = json!(false);
    Ok(receipt)
}
