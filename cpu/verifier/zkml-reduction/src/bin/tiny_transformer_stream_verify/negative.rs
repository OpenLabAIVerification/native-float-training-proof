//! Opt-in final-boundary probes using only genuinely verified coordinator forks.
//! No prefix setter, alternative plan, prover state or acceptance shortcut.
use super::{Frame, argument, layout, package};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::{File, OpenOptions},
    io::{self, Read, Write},
    path::Path,
    time::Instant,
};

const FINAL: usize = 233;
const INDEX: usize = 206;
const REQUIRED: [&str; 14] = [
    "missing_final",
    "truncated_frame_header",
    "truncated_payload",
    "wrong_tag",
    "wrong_index",
    "previous_frame_replayed_before_final",
    "duplicate_previous_frame",
    "previous_payload_under_final_label",
    "canonical_context_bitflip",
    "merkle_authenticated_opening_corruption",
    "trailing_byte",
    "extra_complete_frame",
    "truncated_trailing_junk",
    "clean_eof_baseline",
];
fn hex(raw: &[u8]) -> String {
    raw.iter().map(|b| format!("{b:02x}")).collect()
}
fn header(tag: u8, index: usize, size: usize) -> [u8; 17] {
    let mut h = [0; 17];
    h[0] = tag;
    h[1..9].copy_from_slice(&(index as u64).to_le_bytes());
    h[9..].copy_from_slice(&(size as u64).to_le_bytes());
    h
}
/// Hash precisely the consumed bytes, without a second full payload pass.
struct Observed<R> {
    reader: R,
    hash: Sha256,
    count: u64,
}
impl<R> Observed<R> {
    fn new(reader: R) -> Self {
        Self {
            reader,
            hash: Sha256::new(),
            count: 0,
        }
    }
    fn digest(&self) -> String {
        hex(&self.hash.clone().finalize())
    }
}
impl<R: Read> Read for Observed<R> {
    fn read(&mut self, out: &mut [u8]) -> io::Result<usize> {
        let n = self.reader.read(out)?;
        self.hash.update(&out[..n]);
        self.count += n as u64;
        Ok(n)
    }
}
fn unique_offset(payload: &[u8], pattern: &[u8]) -> Option<usize> {
    if pattern.is_empty() || pattern.len() > payload.len() {
        return None;
    }
    let mut found = None;
    let mut cursor = 0;
    while cursor <= payload.len() - pattern.len() {
        let Some(relative) = payload[cursor..].iter().position(|&b| b == pattern[0]) else {
            break;
        };
        let offset = cursor + relative;
        if offset + pattern.len() > payload.len() {
            break;
        }
        if &payload[offset..offset + pattern.len()] == pattern {
            if found.is_some() {
                return None;
            }
            found = Some(offset);
        }
        cursor = offset + 1;
    }
    found
}
struct Targets {
    context: usize,
    authenticated: usize,
    kind: &'static str,
}
fn mutation_targets(payload: &[u8]) -> Result<Targets, String> {
    // Decode one genuine argument once, retaining only tiny public arrays.
    // Drop the large decoded object before any forked verification begins.
    let proof = argument::proof_from_bytes(payload)
        .map_err(|e| format!("negative target decode: {e:?}"))?;
    let context = proof.arithmetic_statement.context.clone();
    let mut paths = Vec::new();
    let mut nonces = Vec::new();
    for opening in proof
        .joins
        .iter()
        .chain(std::iter::once(&proof.arithmetic.constant))
    {
        for response in &opening.responses {
            for q in &response.queries {
                if paths.len() < 32 {
                    if let Some(path) = q.original_path.first() {
                        paths.push(*path);
                    }
                }
                if nonces.len() < 32 {
                    nonces.push(q.mask_nonce.to_vec());
                    nonces.push(q.code_blind_nonce.to_vec());
                }
            }
        }
    }
    drop(proof);
    // PTRNGK01 | trace arity | statement length | statement magic |
    // shape digest | context length | context. Validate the location against
    // the typed codec result, so a context bit changes no canonical framing.
    let c = 8 + 8 + 8 + 8 + 32 + 8;
    if context.is_empty()
        || payload.get(c..c + context.len()) != Some(context.as_slice())
        || payload
            .get(c - 8..c)
            .map(|b| u64::from_le_bytes(b.try_into().unwrap()))
            != Some(context.len() as u64)
    {
        return Err("negative context byte location".into());
    }
    for path in paths {
        if let Some(offset) = unique_offset(payload, &path) {
            return Ok(Targets {
                context: c,
                authenticated: offset,
                kind: "merkle_authentication_path",
            });
        }
    }
    // Sibling digests naturally repeat. A typed leaf nonce is also Merkle-
    // authenticated, and changing its bytes cannot change field canonicality.
    for nonce in nonces {
        if let Some(offset) = unique_offset(payload, &nonce) {
            return Ok(Targets {
                context: c,
                authenticated: offset,
                kind: "merkle_authenticated_opening_nonce",
            });
        }
    }
    Err("no uniquely located Merkle-authenticated path or opening nonce".into())
}
/// Real-proof locator used by the pre-run regression. The byte belongs to an
/// authentication path or leaf nonce, never a field or length encoding.
pub(super) fn authenticated_corruption_offset(payload: &[u8]) -> Result<usize, String> {
    mutation_targets(payload).map(|t| t.authenticated)
}

pub(super) struct Harness {
    evidence: File,
    cases: BTreeMap<&'static str, (usize, bool)>,
    previous: Option<Frame>,
    before_done: bool,
    after_done: bool,
    finished: bool,
    started: Instant,
}
impl Harness {
    pub(super) fn new(path: &Path) -> Result<Self, String> {
        let evidence = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .map_err(|e| e.to_string())?;
        let mut h = Self {
            evidence,
            cases: BTreeMap::new(),
            previous: None,
            before_done: false,
            after_done: false,
            finished: false,
            started: Instant::now(),
        };
        h.write(json!({"negative_tests":"activated","required_case_count":REQUIRED.len(),"required_prefix_before_final":233,"required_prefix_after_all":234,"whole_stream_verified":false}))?;
        Ok(h)
    }
    fn write(&mut self, value: Value) -> Result<(), String> {
        serde_json::to_writer(&mut self.evidence, &value).map_err(|e| e.to_string())?;
        writeln!(self.evidence).map_err(|e| e.to_string())?;
        self.evidence.flush().map_err(|e| e.to_string())
    }
    fn result(
        &mut self,
        case: &'static str,
        prefix: usize,
        rejected: bool,
        error: Option<String>,
        read_hash: String,
        read_bytes: u64,
        seconds: f64,
        detail: Value,
    ) -> Result<(), String> {
        if self.cases.contains_key(case) {
            return Err(format!("negative case repeated: {case}"));
        }
        self.write(json!({"case":case,"verified_prefix":prefix,"expected_rejection":rejected,"outcome":if rejected {"rejected"} else {"clean_eof_baseline_only"},"error":error,"consumed_bytes":read_bytes,"consumed_sha256":read_hash,"seconds":seconds,"detail":detail,"whole_stream_verified":false}))?;
        self.cases.insert(case, (prefix, rejected));
        Ok(())
    }
    fn reject_frame(
        &mut self,
        case: &'static str,
        reader: impl Read,
        expected_error: &str,
        coord: &package::Coordinator<'_>,
        l: &layout::Layout,
        p: &package::Plan,
        detail: Value,
    ) -> Result<(), String> {
        if coord.verified_events() != FINAL {
            return Err("negative probe lacks genuine final prefix".into());
        }
        let mut fork = coord
            .fork_for_negative_test()
            .map_err(|e| format!("negative fork: {e:?}"))?;
        let mut reader = Observed::new(reader);
        let started = Instant::now();
        let error = super::verify_frame(
            &mut reader,
            FINAL,
            package::Event::Arithmetic(INDEX),
            &mut fork,
            l,
            p,
        )
        .err()
        .ok_or_else(|| format!("negative case accepted: {case}"))?;
        if !error.contains(expected_error) || fork.verified_events() != FINAL {
            return Err(format!(
                "negative {case} rejected at unexpected stage: {error}"
            ));
        }
        self.result(
            case,
            FINAL,
            true,
            Some(error),
            reader.digest(),
            reader.count,
            started.elapsed().as_secs_f64(),
            detail,
        )
    }
    fn reject_finish(
        &mut self,
        case: &'static str,
        input: &[u8],
        expected_error: &str,
        coord: &package::Coordinator<'_>,
    ) -> Result<(), String> {
        let prefix = coord.verified_events();
        let fork = coord
            .fork_for_negative_test()
            .map_err(|e| format!("negative fork: {e:?}"))?;
        let mut reader = Observed::new(input);
        let started = Instant::now();
        let error = super::finish_stream(&mut reader, fork)
            .err()
            .ok_or_else(|| format!("negative case accepted: {case}"))?;
        if !error.contains(expected_error) {
            return Err(format!("negative {case} unexpected error: {error}"));
        }
        self.result(
            case,
            prefix,
            true,
            Some(error),
            reader.digest(),
            reader.count,
            started.elapsed().as_secs_f64(),
            json!({"supplied_bytes":input.len()}),
        )
    }
    pub(super) fn before_frame(
        &mut self,
        ordinal: usize,
        event: package::Event,
        frame: &Frame,
        coord: &package::Coordinator<'_>,
        l: &layout::Layout,
        p: &package::Plan,
    ) -> Result<(), String> {
        if self.finished {
            return Err("negative harness already finished".into());
        }
        if ordinal == 232 {
            if coord.verified_events() != 232
                || event != package::Event::Arithmetic(205)
                || frame.tag != 2
                || frame.index != 205
                || self.previous.is_some()
            {
                return Err("negative previous-frame capture boundary".into());
            }
            // The sole large clone. Prefix233 below certifies that this frame
            // subsequently passed the unchanged production verifier at232.
            self.previous = Some(Frame {
                tag: frame.tag,
                index: frame.index,
                payload: frame.payload.clone(),
                hash: frame.hash.clone(),
            });
        }
        if ordinal != FINAL {
            return Ok(());
        }
        if self.before_done
            || p.events.len() != 234
            || coord.verified_events() != 233
            || event != package::Event::Arithmetic(INDEX)
            || frame.tag != 2
            || frame.index != INDEX
        {
            return Err("negative final-frame boundary".into());
        }
        let previous = self
            .previous
            .take()
            .ok_or_else(|| "negative missing verified neighbor".to_string())?;
        let h = header(frame.tag, frame.index, frame.payload.len());
        let ph = header(previous.tag, previous.index, previous.payload.len());
        self.reject_finish("missing_final", &[], "incomplete inventory", coord)?;
        self.reject_frame(
            "truncated_frame_header",
            &h[..8],
            "truncated stream",
            coord,
            l,
            p,
            json!({"base_payload_sha256":frame.hash}),
        )?;
        let short = frame
            .payload
            .len()
            .checked_sub(1)
            .ok_or_else(|| "negative final empty payload".to_string())?;
        self.reject_frame(
            "truncated_payload",
            h.as_slice().chain(&frame.payload[..short]),
            "truncated stream",
            coord,
            l,
            p,
            json!({"base_payload_sha256":frame.hash,"omitted_bytes":1}),
        )?;
        let wrong = header(frame.tag ^ 1, frame.index, frame.payload.len());
        self.reject_frame(
            "wrong_tag",
            wrong.as_slice().chain(frame.payload.as_slice()),
            "event 233 order",
            coord,
            l,
            p,
            json!({"base_payload_sha256":frame.hash}),
        )?;
        let wrong = header(frame.tag, frame.index + 1, frame.payload.len());
        self.reject_frame(
            "wrong_index",
            wrong.as_slice().chain(frame.payload.as_slice()),
            "event 233 order",
            coord,
            l,
            p,
            json!({"base_payload_sha256":frame.hash}),
        )?;
        self.reject_frame(
            "previous_frame_replayed_before_final",
            ph.as_slice()
                .chain(previous.payload.as_slice())
                .chain(h.as_slice())
                .chain(frame.payload.as_slice()),
            "event 233 order",
            coord,
            l,
            p,
            json!({"neighbor_payload_sha256":previous.hash,"final_payload_sha256":frame.hash}),
        )?;
        self.reject_frame(
            "duplicate_previous_frame",
            ph.as_slice().chain(previous.payload.as_slice()),
            "event 233 order",
            coord,
            l,
            p,
            json!({"neighbor_payload_sha256":previous.hash}),
        )?;
        let relabelled = header(frame.tag, frame.index, previous.payload.len());
        self.reject_frame(
            "previous_payload_under_final_label",
            relabelled.as_slice().chain(previous.payload.as_slice()),
            "arithmetic 206:",
            coord,
            l,
            p,
            json!({"neighbor_payload_sha256":previous.hash,"canonical_argument_payload":true}),
        )?;
        drop(previous);
        let targets = mutation_targets(&frame.payload)?;
        for (case, offset, kind) in [
            (
                "canonical_context_bitflip",
                targets.context,
                "canonical_statement_context",
            ),
            (
                "merkle_authenticated_opening_corruption",
                targets.authenticated,
                targets.kind,
            ),
        ] {
            let changed = [frame.payload[offset] ^ 1];
            let reader = h
                .as_slice()
                .chain(&frame.payload[..offset])
                .chain(changed.as_slice())
                .chain(&frame.payload[offset + 1..]);
            self.reject_frame(case,reader,"arithmetic 206: Proof",coord,l,p,json!({"base_payload_sha256":frame.hash,"byte_offset":offset,"xor":1,"target_kind":kind,"canonical_decode_then_structured_verification_required":true}))?;
        }
        if coord.verified_events() != 233 {
            return Err("negative live prefix changed".into());
        }
        self.before_done = true;
        Ok(())
    }
    pub(super) fn after_all(&mut self, coord: &package::Coordinator<'_>) -> Result<(), String> {
        if !self.before_done
            || self.after_done
            || self.previous.is_some()
            || coord.verified_events() != 234
        {
            return Err("negative after-all boundary".into());
        }
        self.reject_finish("trailing_byte", &[1], "trailing stream bytes", coord)?;
        self.reject_finish(
            "extra_complete_frame",
            &header(2, 207, 0),
            "trailing stream bytes",
            coord,
        )?;
        self.reject_finish(
            "truncated_trailing_junk",
            &[2, 0, 0, 0],
            "trailing stream bytes",
            coord,
        )?;
        let fork = coord
            .fork_for_negative_test()
            .map_err(|e| format!("negative fork: {e:?}"))?;
        let mut reader = Observed::new(&[][..]);
        let started = Instant::now();
        let baseline = super::finish_stream(&mut reader, fork)?;
        if baseline["verified_events"] != 234 {
            return Err("negative clean EOF inventory count".into());
        }
        self.result(
            "clean_eof_baseline",
            234,
            false,
            None,
            reader.digest(),
            reader.count,
            started.elapsed().as_secs_f64(),
            json!({"fork_baseline_only":true}),
        )?;
        self.after_done = true;
        Ok(())
    }
    pub(super) fn finish(&mut self) -> Result<(), String> {
        if self.finished
            || !self.before_done
            || !self.after_done
            || self.previous.is_some()
            || self.cases.len() != REQUIRED.len()
            || REQUIRED.iter().any(|label| !self.cases.contains_key(label))
        {
            return Err("negative required cases incomplete".into());
        }
        for (case, (prefix, rejected)) in &self.cases {
            let before = REQUIRED[..10].contains(case);
            if *prefix != if before { 233 } else { 234 }
                || *rejected != (*case != "clean_eof_baseline")
            {
                return Err("negative case boundary or outcome".into());
            }
        }
        self.finished = true;
        self.write(json!({"negative_tests_complete":true,"summary":self.summary(),"elapsed_seconds":self.started.elapsed().as_secs_f64(),"whole_stream_verified":false}))
    }
    pub(super) fn summary(&self) -> Value {
        json!({"all_required_executed":self.finished,"passed_case_count":self.cases.len(),"rejected_case_count":self.cases.values().filter(|(_,r)|*r).count(),"case_labels":self.cases.keys().copied().collect::<Vec<_>>(),"verified_prefix_counts":{"233":self.cases.values().filter(|(p,_)|*p==233).count(),"234":self.cases.values().filter(|(p,_)|*p==234).count()},"genuine_verified_prefix_only":true,"live_coordinator_modified":false,"clean_eof_is_fork_baseline_only":true})
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn locator_checks_uniqueness_even_when_no_further_first_byte_exists() {
        assert_eq!(unique_offset(b"abcd---", b"abcd"), Some(0));
        assert_eq!(unique_offset(b"abcdabcd", b"abcd"), None);
        assert_eq!(unique_offset(b"---abcd", b"abcd"), Some(3));
    }
    #[test]
    fn segmented_mutation_changes_one_byte_without_a_payload_clone() {
        let original = b"abcdefgh";
        let changed = [original[3] ^ 1];
        let mut read = Observed::new(
            (&original[..3])
                .chain(changed.as_slice())
                .chain(&original[4..]),
        );
        let mut out = Vec::new();
        read.read_to_end(&mut out).unwrap();
        assert_eq!(out.iter().zip(original).filter(|(a, b)| a != b).count(), 1);
        assert_eq!(read.count, original.len() as u64);
    }
}
