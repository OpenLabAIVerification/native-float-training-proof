//! Fixed bounded numerical pilots over ORIGINAL live registration commitments.
//! The outer owner dispatcher must additionally compare expected history with
//! its frozen run. This helper accepts neither a Graph nor a caller Program.
#[path = "../deepseek_trace_binding/streaming_producer.rs"]
mod producer;

use serde_json::{Value, json};
use std::{
    collections::BTreeSet,
    fs::File,
    io::{self, Read, Seek, SeekFrom, Write},
    time::Instant,
};
use zkml_proto::adamw_native_private_pcs::FreshCommitment;
use zkml_reduction::private_training::{
    deepseek_private_numerical_pilot as pilots, deepseek_private_registration as registry,
    deepseek_trace_binding::{
        self as common,
        coordinator::{stream_io, streaming},
    },
};

const MAX_PROOF_BYTES: u64 = 1u64 << 30;
const MAX_EVENTS: usize = 128;

struct CappedFile {
    file: File,
    bytes: u64,
}
impl Write for CappedFile {
    fn write(&mut self, data: &[u8]) -> io::Result<usize> {
        let len = u64::try_from(data.len()).map_err(|_| io::Error::other("pilot byte cap"))?;
        if self
            .bytes
            .checked_add(len)
            .is_none_or(|n| n > MAX_PROOF_BYTES)
        {
            return Err(io::Error::other("pilot byte cap"));
        }
        let written = self.file.write(data)?;
        self.bytes += written as u64;
        Ok(written)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

/// Change exactly the first stream-magic byte, without copying or altering the
/// retained genuine proof. Rejection is a framing test, not a forged-proof test.
struct FlipFirst<R> {
    inner: R,
    flipped: bool,
}
impl<R: Read> Read for FlipFirst<R> {
    fn read(&mut self, output: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(output)?;
        if n > 0 && !self.flipped {
            output[0] ^= 1;
            self.flipped = true;
        }
        Ok(n)
    }
}

fn check_handles(request: &Value, states: &[FreshCommitment]) -> Result<(), String> {
    let handles = request["originals"]
        .as_array()
        .ok_or("pilot original handles")?;
    if states.len() != 43 || handles.len() != states.len() {
        return Err("pilot exact original handle census".into());
    }
    let mut used = BTreeSet::new();
    for item in handles {
        registry::exact(item, &["root", "handle"])?;
        let handle = common::number(&item["handle"])?;
        let root = common::unhex(item["root"].as_str().ok_or("pilot handle root")?)?;
        if !used.insert(handle)
            || states
                .get(handle)
                .is_none_or(|s| s.public_root().commitment.root != root)
        {
            return Err("pilot original handle/root disagreement".into());
        }
    }
    Ok(())
}

pub fn dispatch(
    request: &Value,
    states: &[FreshCommitment],
    messages: &[Vec<u32>],
) -> Result<Value, String> {
    registry::exact(
        request,
        &["operation", "expected", "originals", "output_directory"],
    )?;
    if request["operation"] != "prove_private_numerical_pilot"
        || states.len() != 43
        || messages.len() != states.len()
        || states.iter().any(|s| s.openings_used() > 5)
    {
        return Err("bounded numerical pilot operation/original inventory".into());
    }
    check_handles(request, states)?;
    let pilot = pilots::from_expected(&request["expected"])?;
    let s = &pilot.statement;
    let limits = streaming::Limits {
        max_total_bytes: MAX_PROOF_BYTES,
        max_events: MAX_EVENTS,
    };
    let schedule = s.schedule()?;
    let preflight = streaming::admit(s, &schedule, &limits)?;
    let mut originals = Vec::new();
    let mut rows = Vec::new();
    let mut selected = BTreeSet::new();
    for original in &s.originals {
        let matches = states
            .iter()
            .enumerate()
            .filter(|(_, state)| {
                state.public_root().commitment.root == original.root.commitment.root
            })
            .collect::<Vec<_>>();
        if matches.len() != 1 {
            return Err("pilot original live owner lookup".into());
        }
        let (index, state) = matches[0];
        if !selected.insert(index)
            || state.openings_used() >= 5
            || messages[index].len() != 16384
            || messages[index].get(..original.prefix.len()) != Some(original.prefix.as_slice())
        {
            return Err("pilot original retained prefix or opening budget".into());
        }
        originals.push(state);
        rows.push(messages[index].clone());
    }
    let numerical = pilot.check_original_words(&rows)?;
    if !pilot.modified_output_rejected(&rows)? {
        return Err("pilot changed captured output was not refused numerically".into());
    }
    let before = states
        .iter()
        .map(FreshCommitment::openings_used)
        .collect::<Vec<_>>();
    let name = request["expected"]["pilot"]
        .as_str()
        .ok_or("pilot fixed selector")?;
    let directory = request["output_directory"]
        .as_str()
        .ok_or("pilot output directory")?;
    let file = super::private_output_file(directory, &format!("{name}.dgstream"))?;
    let mut writer = stream_io::Writer::new(s, CappedFile { file, bytes: 0 })?;
    let started = Instant::now();
    producer::produce_stream(s, &originals, &rows, &mut writer)?;
    let (capped, producer_receipt) = writer.finish()?;
    let producer_ns =
        u64::try_from(started.elapsed().as_nanos()).map_err(|_| "pilot timer bound")?;
    let mut file = capped.file;
    file.sync_all().map_err(|_| "pilot proof fsync")?;
    let proof_bytes = file
        .metadata()
        .map_err(|_| "pilot proof file metadata")?
        .len();
    if proof_bytes == 0
        || proof_bytes > MAX_PROOF_BYTES
        || proof_bytes != capped.bytes
        || producer_receipt["proof_bytes"] != proof_bytes
    {
        return Err("pilot proof actual byte cap/count".into());
    }
    let reader_started = Instant::now();
    file.seek(SeekFrom::Start(0))
        .map_err(|_| "pilot proof rewind")?;
    let checked =
        stream_io::verify_reader(s, file.try_clone().map_err(|_| "pilot proof reader clone")?)?;
    if checked["verified"] != true
        || checked["actual_stream_bytes_verified"] != true
        || checked["proof_bytes"] != proof_bytes
        || checked["proof_sha256"] != producer_receipt["proof_sha256"]
        || checked["events_verified"] != preflight.events
        || checked["arithmetic_packets_verified"] != s.plan.parts.len()
        || checked["anchors_verified"] != s.anchors.len()
    {
        return Err("pilot actual Reader complete-inventory disagreement".into());
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|_| "pilot truncated proof rewind")?;
    if stream_io::verify_reader(
        s,
        file.try_clone()
            .map_err(|_| "pilot truncated reader clone")?
            .take(proof_bytes - 1),
    )
    .is_ok()
    {
        return Err("pilot truncated genuine stream accepted".into());
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|_| "pilot changed framing rewind")?;
    let changed = FlipFirst {
        inner: file.try_clone().map_err(|_| "pilot framing reader clone")?,
        flipped: false,
    };
    if stream_io::verify_reader(s, changed).is_ok() {
        return Err("pilot changed magic framing accepted".into());
    }
    let reader_ns = u64::try_from(reader_started.elapsed().as_nanos())
        .map_err(|_| "pilot Reader timer bound")?;
    let after = states
        .iter()
        .map(FreshCommitment::openings_used)
        .collect::<Vec<_>>();
    if after.iter().zip(&before).any(|(a, b)| *a > 5 || a < b) {
        return Err("pilot cumulative original opening cap".into());
    }
    Ok(
        json!({"schema":"tiny792-private-bounded-numerical-pilot-owner-result-v1",
        "pilot":name,"scope":"one-fixed-partial-numerical-relation-against-original-registration-roots",
        "partial_relation_only":true,"partial_relation_verified":true,
        "approved_expected_sha256":common::sha(&common::canonical(&request["expected"])?),
        "metadata":pilot.metadata,"numerical_check":numerical,
        "modified_captured_output_rejected_numerically":true,
        "truncated_genuine_stream_rejected":true,"changed_stream_magic_rejected":true,
        "changed_stream_test_scope":"framing-only;not-a-cryptographic-forgery-experiment",
        "producer_and_selfcheck_ns":producer_ns,"owner_Reader_and_negative_checks_ns":reader_ns,
        "proof_bytes":proof_bytes,"proof_sha256":checked["proof_sha256"],
        "events_verified":preflight.events,"arithmetic_packets_verified":s.plan.parts.len(),
        "anchors_verified":s.anchors.len(),"physical_EOF_verified":true,
        "original_opening_counts_before":before,"original_opening_counts_after":after,
        "whole_training_verified":false,"full_step_verified":false,"whole_chain_verified":false,
        "all_trace_verified":false,"end_to_end_zero_knowledge_claim":false}),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn framing_mutator_changes_only_the_first_nonempty_byte() {
        let mut reader = FlipFirst {
            inner: Cursor::new(vec![10, 20, 30]),
            flipped: false,
        };
        assert_eq!(reader.read(&mut []).unwrap(), 0);
        let mut first = [0; 1];
        assert_eq!(reader.read(&mut first).unwrap(), 1);
        assert_eq!(first, [11]);
        let mut rest = Vec::new();
        reader.read_to_end(&mut rest).unwrap();
        assert_eq!(rest, [20, 30]);
    }
}
