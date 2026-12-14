//! Full private126 or deliberately incomplete prefix, on a separately owned
//! inherited proof pipe. The owner's JSON RPC stdout is never a proof stream.
#[path = "../deepseek_trace_binding/streaming_producer.rs"]
mod producer;
use serde_json::{Value, json};
use std::{
    cell::Cell,
    collections::BTreeSet,
    fs::File,
    io::{self, Write},
    rc::Rc,
    time::Instant,
};
use zkml_proto::adamw_native_private_pcs::FreshCommitment;
use zkml_reduction::private_training::{
    deepseek_private_registration as registry, deepseek_private_training_stream as training,
    deepseek_trace_binding::{
        self as common,
        coordinator::{
            Event,
            stream_io::{self, Sink},
            streaming,
        },
    },
};

struct CountingWriter<W: Write> {
    inner: W,
    bytes: Rc<Cell<u64>>,
}
impl<W: Write> Write for CountingWriter<W> {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(data)?;
        let total = self
            .bytes
            .get()
            .checked_add(n as u64)
            .ok_or_else(|| io::Error::other("private proof transport count overflow"))?;
        self.bytes.set(total);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}
const PREFIX_STOP: &str = "private126 bounded prefix reached requested event boundary";
struct PrefixSink<'a, W: Write> {
    writer: stream_io::Writer<'a, W>,
    limit: usize,
    emitted: usize,
    stopped: bool,
}
impl<W: Write> Sink for PrefixSink<'_, W> {
    fn begin(
        &mut self,
        roots: &[zkml_reduction::adamw_native_private_pcs::Root],
    ) -> Result<(), String> {
        self.writer.begin(roots)
    }
    fn emit(&mut self, event: Event) -> Result<(), String> {
        if self.stopped {
            return Err(PREFIX_STOP.into());
        }
        self.writer.emit(event)?;
        self.emitted += 1;
        if self.emitted == self.limit {
            self.stopped = true;
            return Err(PREFIX_STOP.into());
        }
        Ok(())
    }
}
fn checked_handles(request: &Value, states: &[FreshCommitment]) -> Result<(), String> {
    let hs = request["originals"]
        .as_array()
        .ok_or("private complete original handle map")?;
    if hs.len() != states.len() {
        return Err("private complete original handle census".into());
    }
    let mut handles = BTreeSet::new();
    for h in hs {
        registry::exact(h, &["root", "handle"])?;
        let handle = common::number(&h["handle"])?;
        let root = common::unhex(
            h["root"]
                .as_str()
                .ok_or("private complete original root string")?,
        )?;
        if !handles.insert(handle)
            || states
                .get(handle)
                .is_none_or(|s| s.public_root().commitment.root != root)
        {
            return Err("private complete original handle/root disagreement".into());
        }
    }
    Ok(())
}

/// `output` is a freshly inherited, single-owned pipe File supplied by the
/// trusted owner dispatcher. No pathname, process spawn or stdout write occurs.
/// Null event_limit implements the future full path; Some1..32 is a bounded
/// diagnostic whose Writer is intentionally never finished.
pub fn dispatch(
    request: &Value,
    states: &[FreshCommitment],
    messages: &[Vec<u32>],
    output: File,
) -> Result<Value, String> {
    registry::exact(
        request,
        &["operation", "expected", "originals", "event_limit"],
    )?;
    if request["operation"] != "prove_private_training"
        || states.len() != 43
        || messages.len() != states.len()
    {
        return Err("private complete producer operation/original census".into());
    }
    if states.iter().any(|s| s.openings_used() != 0) {
        return Err("private complete producer requires all original allocations unopened; prefix attempts cannot resume".into());
    }
    checked_handles(request, states)?;
    let event_limit = if request["event_limit"].is_null() {
        None
    } else {
        let n = common::number(&request["event_limit"])?;
        if !(1..=32).contains(&n) {
            return Err("private complete bounded prefix event limit".into());
        }
        Some(n)
    };
    let bundle = training::spec(&request["expected"])?;
    let s = &bundle.statement;
    let schedule = s.schedule()?;
    let pre = streaming::admit(s, &schedule, &training::limits())?;
    if event_limit.is_some_and(|n| n >= pre.events) {
        return Err("private complete prefix must remain incomplete".into());
    }
    let mut originals = Vec::new();
    let mut rows = Vec::new();
    let mut seen = BTreeSet::new();
    for o in &s.originals {
        let found = states
            .iter()
            .enumerate()
            .filter(|(_, state)| state.public_root().commitment.root == o.root.commitment.root)
            .collect::<Vec<_>>();
        if found.len() != 1 {
            return Err("private complete original live owner inventory".into());
        }
        let (index, state) = found[0];
        if !seen.insert(index)
            || messages[index].len() != 16384
            || messages[index].get(..o.prefix.len()) != Some(o.prefix.as_slice())
        {
            return Err("private complete original retained words/prefix".into());
        }
        originals.push(state);
        rows.push(messages[index].clone());
    }
    if originals.len() != 43 || seen.len() != states.len() {
        return Err("private complete exact original owner coverage".into());
    }
    let counter = Rc::new(Cell::new(0));
    let counted = CountingWriter {
        inner: output,
        bytes: counter.clone(),
    };
    let writer = stream_io::Writer::new(s, counted)?;
    let started = Instant::now();
    if let Some(limit) = event_limit {
        let mut sink = PrefixSink {
            writer,
            limit,
            emitted: 0,
            stopped: false,
        };
        let result = producer::produce_stream(s, &originals, &rows, &mut sink);
        let valid = sink.stopped
            && sink.emitted == limit
            && result.as_ref().err().map(String::as_str) == Some(PREFIX_STOP);
        let emitted = sink.emitted;
        // Dropping the unfinished writer closes the sole proof-pipe write end,
        // allowing the independent Reader to observe physical prefix EOF.
        drop(sink);
        if !valid {
            return Err(
                "private complete bounded prefix did not end at approved event boundary".into(),
            );
        }
        return Ok(
            json!({"schema":"tiny792-private126-incomplete-prefix-result-v1","scope":"deliberately-incomplete-private126-prefix-only","emitted_events":emitted,"expected_events":pre.events,"proof_bytes_emitted":counter.get(),"producer_prefix_ns":u64::try_from(started.elapsed().as_nanos()).map_err(|_|"private prefix timing bound")?,"writer_finished":false,"pipe_write_end_closed":true,"originals_unopened_before_attempt":true,"attempt_can_resume_full_proof":false,"verified":false,"independent_verification":false,"declared_training_relation_verified":false,"whole_training_verified":false,"full_chain_run":false,"end_to_end_zero_knowledge_claim":false}),
        );
    }
    let mut writer = writer;
    producer::produce_stream(s, &originals, &rows, &mut writer)?;
    let (output, receipt) = writer.finish()?;
    drop(output); // close the proof pipe before returning the JSON RPC result
    let receipt = training::producer_receipt(&request["expected"], &bundle, receipt)?;
    Ok(
        json!({"schema":"tiny792-private126-producer-self-check-summary-v1","scope":receipt["scope"],"relation_id":receipt["relation_id"],"expected_sha256":receipt["expected_sha256"],"graph_sha256":receipt["graph_sha256"],"plan_sha256":receipt["plan_sha256"],"proof_sha256":receipt["proof_sha256"],"proof_bytes":receipt["proof_bytes"],"producer_rpc_bytes":counter.get(),"producer_ns":u64::try_from(started.elapsed().as_nanos()).map_err(|_|"private complete timing bound")?,"events_self_checked":receipt["events_verified"],"required_components":126,"pipe_write_end_closed":true,"verified":false,"independent_verification":false,"declared_training_relation_verified":false,"whole_training_verified":false,"full_chain_run":false,"end_to_end_zero_knowledge_claim":false}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn counting_transport_counts_only_actual_writes() {
        let c = Rc::new(Cell::new(0));
        let mut w = CountingWriter {
            inner: Vec::new(),
            bytes: c.clone(),
        };
        w.write_all(b"public-synthetic").unwrap();
        w.flush().unwrap();
        assert_eq!(c.get(), 16);
    }
    #[test]
    fn private_prefix_limit_rejects_invalid_metadata_before_any_generation() {
        // No producer, roots or proofs are constructed by this framing check.
        for v in [json!(0), json!(33), json!(false), json!("2")] {
            let n = common::number(&v);
            assert!(n.is_err() || !(1..=32).contains(&n.unwrap()));
        }
    }
}
