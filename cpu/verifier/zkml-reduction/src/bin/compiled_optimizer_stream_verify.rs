//! Independent public-only verifier for a streamed compiled CPU optimizer run.
//! The caller must authenticate EXPECTED.statement. Frames contain proof bytes,
//! never private tensor values or prover handles. A success receipt requires
//! every canonical arithmetic packet, snapshot join, page join and inventory.
#[path = "support/resource_metrics.rs"]
mod resource_metrics;
use ark_ff::One;
use sha2::{Digest, Sha256};
use std::{
    error::Error,
    fs::{self, OpenOptions},
    io::{self, BufRead, BufReader, Read, Write},
    path::Path,
    time::Instant,
};
use zkml_reduction::{
    adamw_ssa::{Program, compiled_optimizer as numeric},
    goldilocks::Goldilocks2 as E,
    private_training::{
        argument, compiled_backward, compiled_forward, compiled_initial, compiled_input,
        compiled_layer as layer, compiled_loss, compiled_norm, compiled_optimizer as shared,
        compiled_prefix as prefix, fp8_conversion, global_word_join as join,
    },
};
type AnyError = Box<dyn Error>;
const MAX_LINE: usize = 16 * 1024;
const ARITHMETIC: usize = prefix::STAGES.len() + 1 + shared::BATCH_COUNT;
const TOTAL: usize = ARITHMETIC + 1 + shared::PAGE_COUNT;
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}
fn line(reader: &mut impl BufRead) -> Result<String, AnyError> {
    let mut bytes = Vec::new();
    (&mut *reader)
        .take((MAX_LINE + 1) as u64)
        .read_until(b'\n', &mut bytes)?;
    if bytes.is_empty() || bytes.len() > MAX_LINE || bytes.last() != Some(&b'\n') {
        return Err("missing/oversized stream frame".into());
    }
    Ok(String::from_utf8(bytes)?)
}
fn canonical(
    st: &shared::Statement,
    index: usize,
) -> Result<(Program, Vec<(String, Vec<usize>)>, Vec<u8>), AnyError> {
    let l = &st.layer;
    Ok(match index {
        0 => {
            let (p, g) = compiled_initial::approved().map_err(|e| format!("{e:?}"))?;
            (
                p,
                g,
                compiled_initial::context(l).map_err(|e| format!("{e:?}"))?,
            )
        }
        1 => {
            let c = layer::master_conversion_statement(l).map_err(|e| format!("{e:?}"))?;
            let (p, g) = fp8_conversion::approved(&c.scope).map_err(|e| format!("{e:?}"))?;
            (
                p,
                g,
                fp8_conversion::context(&c).map_err(|e| format!("{e:?}"))?,
            )
        }
        2 => {
            let (p, g) = compiled_input::approved().map_err(|e| format!("{e:?}"))?;
            (
                p,
                g,
                compiled_input::context(l).map_err(|e| format!("{e:?}"))?,
            )
        }
        3 => {
            let (p, g) = compiled_forward::approved().map_err(|e| format!("{e:?}"))?;
            (
                p,
                g,
                compiled_forward::context(l).map_err(|e| format!("{e:?}"))?,
            )
        }
        4 => {
            let (p, g) = compiled_loss::approved().map_err(|e| format!("{e:?}"))?;
            (
                p,
                g,
                compiled_loss::context(l).map_err(|e| format!("{e:?}"))?,
            )
        }
        5 => {
            let (p, g) = compiled_backward::approved().map_err(|e| format!("{e:?}"))?;
            (
                p,
                g,
                compiled_backward::context(l).map_err(|e| format!("{e:?}"))?,
            )
        }
        6 => {
            let (p, g) = compiled_norm::approved().map_err(|e| format!("{e:?}"))?;
            (
                p,
                g,
                shared::norm_context(st).map_err(|e| format!("{e:?}"))?,
            )
        }
        _ => {
            let s = shared::batch_spec(index.checked_sub(7).ok_or("bad arithmetic index")?)
                .map_err(|e| format!("{e:?}"))?;
            let (p, g) = numeric::approved(numeric::BatchSpec {
                first_coordinate: s.first_coordinate,
                count: s.count,
            })
            .map_err(|e| format!("{e:?}"))?;
            (
                p,
                g,
                shared::batch_context(st, s.index).map_err(|e| format!("{e:?}"))?,
            )
        }
    })
}
fn verify_arithmetic(
    st: &shared::Statement,
    index: usize,
    p: &argument::Proof,
) -> Result<(), AnyError> {
    let (program, groups, context) = canonical(st, index)?;
    let targets = shared::expected_packets(st).map_err(|e| format!("{e:?}"))?;
    argument::verify(&program, &groups, &targets[index], &context, p)
        .map_err(|e| format!("arithmetic{index}: {e:?}").into())
}
fn arithmetic_controls(
    st: &shared::Statement,
    index: usize,
    p: &mut argument::Proof,
) -> Result<Vec<String>, AnyError> {
    // The same equations are used by every batch. Real proof substitutions are
    // exercised at both ends of the coverage range and for the global norm.
    if ![0, 5, 6, 7, ARITHMETIC - 1].contains(&index) {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut changed = st.clone();
    changed.layer.run[0] ^= 1;
    if verify_arithmetic(&changed, index, p).is_ok() {
        return Err("changed run accepted".into());
    }
    out.push("changed-run".into());
    let (program, groups, context) = canonical(st, index)?;
    let mut changed = st.clone();
    if index >= 7 {
        let b = index - 7;
        let other = if b == 0 { 1 } else { 0 };
        changed.batches.swap(b, other);
    } else {
        let (a, b) = match index {
            6 => (layer::Role::GradientNormFp32, layer::Role::NextAdamCount),
            5 => (layer::Role::WeightGradientFp32, layer::Role::NextMasterFp32),
            _ => (layer::Role::MasterFp32, layer::Role::NextMasterFp32),
        };
        let old = changed.layer.boundaries[a as usize].root.clone();
        changed.layer.boundaries[a as usize].root =
            changed.layer.boundaries[b as usize].root.clone();
        changed.layer.boundaries[b as usize].root = old;
    }
    if verify_arithmetic(&changed, index, p).is_ok() {
        return Err("genuine substituted root accepted".into());
    }
    out.push("genuine-substituted-root-context".into());
    let targets = shared::expected_packets(&changed).map_err(|e| format!("{e:?}"))?;
    if argument::verify(&program, &groups, &targets[index], &context, p)
        != Err(argument::Error::Join)
    {
        return Err("genuine root substitution did not fail boundary join".into());
    }
    out.push("genuine-substituted-root-direct-join".into());
    if index == 6 {
        let mut changed = st.clone();
        changed.batches.swap(0, 1);
        if verify_arithmetic(&changed, index, p).is_ok() {
            return Err("norm portable to changed optimizer auxiliary roots".into());
        }
        out.push("norm-binds-all-auxiliary-roots".into());
    }
    let saved = p.bytes.take().ok_or("expected byte argument")?;
    if verify_arithmetic(st, index, p).is_ok() {
        return Err("missing byte proof accepted".into());
    }
    p.bytes = Some(saved);
    out.push("missing-private-byte-proof".into());
    let saved = p.arithmetic.linear.masked_values[0];
    p.arithmetic.linear.masked_values[0] += E::one();
    if verify_arithmetic(st, index, p).is_ok() {
        return Err("altered masked arithmetic accepted".into());
    }
    p.arithmetic.linear.masked_values[0] = saved;
    out.push("altered-masked-arithmetic".into());
    if index >= 7 {
        let other = if index == 7 { 8 } else { 7 };
        if verify_arithmetic(st, other, p).is_ok() {
            return Err("batch accepted under another coordinate schedule".into());
        }
        out.push("wrong-coordinate-batch".into());
    }
    verify_arithmetic(st, index, p)?;
    Ok(out)
}
fn join_controls(
    st: &shared::Statement,
    index: usize,
    p: &join::Proof,
) -> Result<Vec<String>, AnyError> {
    let mut changed = st.clone();
    if index == ARITHMETIC {
        let a = layer::Role::NextAdamM as usize;
        let b = layer::Role::NextAdamV as usize;
        let old = changed.layer.boundaries[a].root.clone();
        changed.layer.boundaries[a].root = changed.layer.boundaries[b].root.clone();
        changed.layer.boundaries[b].root = old;
        if shared::verify_snapshot_join(&changed, p).is_ok() {
            return Err("snapshot state-root substitution accepted".into());
        }
        let plan = shared::snapshot_plan().map_err(|e| format!("{e:?}"))?;
        let mut direct = shared::snapshot_statement(st).map_err(|e| format!("{e:?}"))?;
        direct.leaves.swap(5, 6);
        if join::verify(&plan, &direct, p).is_ok() {
            return Err("snapshot direct wrong leaves accepted".into());
        }
        return Ok(vec![
            "snapshot-genuine-moment-root-substitution".into(),
            "snapshot-direct-reordered-leaves".into(),
        ]);
    }
    let page = index - ARITHMETIC - 1;
    let first = page * (shared::PAGE_WIDTH / shared::BATCH_WIDTH);
    changed.batches.swap(first, first + 1);
    if shared::verify_page_join(&changed, page, p).is_ok() {
        return Err("page accepted swapped batches".into());
    }
    let plan = shared::page_plan(page).map_err(|e| format!("{e:?}"))?;
    let mut direct = shared::page_statement(st, page).map_err(|e| format!("{e:?}"))?;
    direct.leaves.swap(0, 1);
    if join::verify(&plan, &direct, p).is_ok() {
        return Err("page direct swapped leaves accepted".into());
    }
    Ok(vec![
        "page-genuine-batch-substitution".into(),
        "page-direct-reordered-leaves".into(),
    ])
}
fn main() -> Result<(), AnyError> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 3 {
        return Err(
            "usage: compiled_optimizer_stream_verify EXPECTED.statement RECEIPTS.jsonl FINAL.json"
                .into(),
        );
    }
    let file = fs::File::open(&args[0])?;
    if file.metadata()?.len() > shared::MAX_STATEMENT_BYTES as u64 {
        return Err("statement size".into());
    }
    let mut bytes = Vec::new();
    file.take(shared::MAX_STATEMENT_BYTES as u64 + 1)
        .read_to_end(&mut bytes)?;
    if bytes.len() > shared::MAX_STATEMENT_BYTES {
        return Err("statement size".into());
    }
    let st = shared::statement_from_bytes(&bytes)?;
    let expected = shared::expected_packets(&st).map_err(|e| format!("{e:?}"))?;
    let mut inventory = shared::inventory(&st).map_err(|e| format!("inventory: {e:?}"))?;
    let mut receipts = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args[1])?;
    if Path::new(&args[2]).exists() {
        return Err("final result must be fresh".into());
    }
    let metrics = resource_metrics::PhaseSampler::new()?;
    let mut input = BufReader::new(io::stdin().lock());
    let mut output = io::stdout().lock();
    writeln!(
        output,
        "{}",
        serde_json::json!({"ready":true,"statement_sha256":hex(&Sha256::digest(&bytes)),"expected_packets":TOTAL})
    )?;
    output.flush()?;
    let timer = Instant::now();
    let mut records = Vec::new();
    for index in 0..TOTAL {
        metrics.begin(&format!("packet-{index:03}:read"));
        let h: serde_json::Value = serde_json::from_str(&line(&mut input)?)?;
        let object = h.as_object().ok_or("frame must be an object")?;
        if object.len() != 3 || h["packet"].as_u64() != Some(index as u64) {
            return Err("wrong packet order/header".into());
        }
        let len = usize::try_from(h["bytes"].as_u64().ok_or("missing byte length")?)?;
        let claimed_sha = h["sha256"].as_str().ok_or("missing public proof digest")?;
        let max = if index < ARITHMETIC {
            argument::MAX_PROOF_BYTES
        } else {
            join::MAX_PROOF_BYTES
        };
        if len == 0 || len > max {
            return Err("proof size".into());
        }
        let read_start = Instant::now();
        let mut payload = vec![0u8; len];
        input.read_exact(&mut payload)?;
        let sha = hex(&Sha256::digest(&payload));
        if sha != claimed_sha {
            return Err("proof digest mismatch".into());
        }
        let read_seconds = read_start.elapsed().as_secs_f64();
        metrics.begin(&format!("packet-{index:03}:decode"));
        let decode_start = Instant::now();
        let (verify_seconds, decode_seconds, controls) = if index < ARITHMETIC {
            let mut proof =
                argument::proof_from_bytes(&payload).map_err(|e| format!("decode: {e:?}"))?;
            drop(payload);
            let decode = decode_start.elapsed().as_secs_f64();
            metrics.begin(&format!("packet-{index:03}:verify"));
            let start = Instant::now();
            verify_arithmetic(&st, index, &proof)?;
            let verified = start.elapsed().as_secs_f64();
            inventory
                .record_packet(&proof, &expected[index])
                .map_err(|_| "global helper/root inventory rejected")?;
            metrics.begin(&format!("packet-{index:03}:rejection-controls"));
            let controls = arithmetic_controls(&st, index, &mut proof)?;
            drop(proof);
            (verified, decode, controls)
        } else {
            let plan = if index == ARITHMETIC {
                shared::snapshot_plan()
            } else {
                shared::page_plan(index - ARITHMETIC - 1)
            }
            .map_err(|e| format!("{e:?}"))?;
            let proof = join::proof_from_bytes(&plan, &payload)
                .map_err(|e| format!("join decode: {e:?}"))?;
            drop(payload);
            let decode = decode_start.elapsed().as_secs_f64();
            metrics.begin(&format!("packet-{index:03}:verify"));
            let start = Instant::now();
            if index == ARITHMETIC {
                shared::verify_snapshot_join(&st, &proof)
            } else {
                shared::verify_page_join(&st, index - ARITHMETIC - 1, &proof)
            }
            .map_err(|e| format!("join: {e:?}"))?;
            let verified = start.elapsed().as_secs_f64();
            metrics.begin(&format!("packet-{index:03}:rejection-controls"));
            let controls = join_controls(&st, index, &proof)?;
            drop(proof);
            (verified, decode, controls)
        };
        metrics.begin(&format!("packet-{index:03}:accepted"));
        let record = serde_json::json!({"packet":index,"accepted":true,"proof_bytes":len,"proof_sha256":sha,
            "seconds_read_and_hash":read_seconds,"seconds_decode_and_release_bytes":decode_seconds,"seconds_verify":verify_seconds,"rejected_controls":controls});
        writeln!(receipts, "{record}")?;
        receipts.flush()?;
        receipts.sync_all()?;
        writeln!(output, "{record}")?;
        output.flush()?;
        records.push(record);
    }
    let finish: serde_json::Value = serde_json::from_str(&line(&mut input)?)?;
    if finish.as_object().is_none_or(|o| o.len() != 1) || finish["finish"] != true {
        return Err("missing final stream command".into());
    }
    inventory
        .finish()
        .map_err(|_| "incomplete global inventory")?;
    let result = serde_json::json!({"schema":"compiled-cpu-prefix-and-clipping-adamw-stream-v1","accepted":true,"arithmetic_packets":ARITHMETIC,
        "snapshot_and_page_joins":1+shared::PAGE_COUNT,"coordinates":512,"batch_width":shared::BATCH_WIDTH,"records":records,
        "statement_sha256":hex(&Sha256::digest(&bytes)),"private_values_read":false,"complete_layer_proved":false,"metadata_proved":false,"proof_bytes_retained":false,
        "total_seconds_including_controls_and_producer_waiting":timer.elapsed().as_secs_f64(),
        "security":"existing conditional native PCS/masking/private LogUp/Fiat-Shamir assumptions; no new aggregate theorem or bits claim"});
    let phases = metrics.finish();
    fs::write(
        Path::new(&args[2]).with_extension("phases.json"),
        serde_json::to_vec_pretty(&phases)?,
    )?;
    fs::write(&args[2], serde_json::to_vec_pretty(&result)?)?;
    writeln!(
        output,
        "{}",
        serde_json::json!({"finished":true,"accepted":true,"packets":TOTAL})
    )?;
    output.flush()?;
    Ok(())
}
