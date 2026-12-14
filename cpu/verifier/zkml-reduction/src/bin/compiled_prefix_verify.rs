//! Independent reduction-only verifier for the six-stage CPU prefix.
//! Expected roots must be authenticated by the auditor; no private fixture or
//! prover allocation is read. This does not accept a complete layer proof.
use ark_ff::One;
use sha2::{Digest, Sha256};
use std::{error::Error, fs::File, io::Read, path::Path, time::Instant};
use zkml_reduction::{
    goldilocks::Goldilocks2 as E,
    private_training::{
        argument, compiled_backward, compiled_forward, compiled_initial, compiled_input,
        compiled_layer as layer, compiled_loss, compiled_prefix as prefix, fp8_conversion,
    },
};
fn read(path: &Path, max: usize) -> Result<Vec<u8>, Box<dyn Error>> {
    let f = File::open(path)?;
    if f.metadata()?.len() > max as u64 {
        return Err("file size limit".into());
    }
    let mut b = Vec::new();
    f.take(max as u64 + 1).read_to_end(&mut b)?;
    if b.len() > max {
        return Err("file size limit".into());
    }
    Ok(b)
}
fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}
fn canonical(
    stage: layer::Stage,
    st: &layer::Statement,
) -> Result<
    (
        zkml_reduction::adamw_ssa::Program,
        Vec<(String, Vec<usize>)>,
        Vec<u8>,
    ),
    Box<dyn Error>,
> {
    let (program, groups, context) = match stage {
        layer::Stage::FreshDomainAndComputeState => {
            let (p, g) = compiled_initial::approved().map_err(|e| format!("{e:?}"))?;
            (
                p,
                g,
                compiled_initial::context(st).map_err(|e| format!("{e:?}"))?,
            )
        }
        layer::Stage::MasterConversion => {
            let expected = layer::master_conversion_statement(st).map_err(|e| format!("{e:?}"))?;
            let (p, g) = fp8_conversion::approved(&expected.scope).map_err(|e| format!("{e:?}"))?;
            (
                p,
                g,
                fp8_conversion::context(&expected).map_err(|e| format!("{e:?}"))?,
            )
        }
        layer::Stage::InputAndSeedQuantization => {
            let (p, g) = compiled_input::approved().map_err(|e| format!("{e:?}"))?;
            (
                p,
                g,
                compiled_input::context(st).map_err(|e| format!("{e:?}"))?,
            )
        }
        layer::Stage::ForwardDot => {
            let (p, g) = compiled_forward::approved().map_err(|e| format!("{e:?}"))?;
            (
                p,
                g,
                compiled_forward::context(st).map_err(|e| format!("{e:?}"))?,
            )
        }
        layer::Stage::SyntheticLoss => {
            let (p, g) = compiled_loss::approved().map_err(|e| format!("{e:?}"))?;
            (
                p,
                g,
                compiled_loss::context(st).map_err(|e| format!("{e:?}"))?,
            )
        }
        layer::Stage::CustomBackward => {
            let (p, g) = compiled_backward::approved().map_err(|e| format!("{e:?}"))?;
            (
                p,
                g,
                compiled_backward::context(st).map_err(|e| format!("{e:?}"))?,
            )
        }
        _ => return Err("unsupported stage".into()),
    };
    Ok((program, groups, context))
}
fn challenge(
    st: &layer::Statement,
    stage: layer::Stage,
    proof: &mut argument::Proof,
) -> Result<Vec<String>, Box<dyn Error>> {
    let mut controls = Vec::new();
    let mut run = st.clone();
    run.run[0] ^= 1;
    if prefix::verify_packet(&run, stage, proof).is_ok() {
        return Err("changed run accepted".into());
    }
    controls.push("changed-run".into());
    let (target, replacement) = match stage {
        layer::Stage::FreshDomainAndComputeState => {
            (layer::Role::InitialAdamM, layer::Role::NextAdamM)
        }
        layer::Stage::MasterConversion => (layer::Role::MasterFp32, layer::Role::NextMasterFp32),
        layer::Stage::InputAndSeedQuantization => {
            (layer::Role::InputBf16, layer::Role::InputGradientBf16)
        }
        layer::Stage::ForwardDot => (layer::Role::OutputBf16, layer::Role::InputGradientBf16),
        layer::Stage::SyntheticLoss => (layer::Role::LossFp32, layer::Role::GradientNormFp32),
        layer::Stage::CustomBackward => (layer::Role::WeightGradientFp32, layer::Role::NextAdamM),
        _ => return Err("unsupported challenge stage".into()),
    };
    let mut changed = st.clone();
    let t = changed.boundaries[target as usize].root.clone();
    changed.boundaries[target as usize].root =
        changed.boundaries[replacement as usize].root.clone();
    changed.boundaries[replacement as usize].root = t;
    if prefix::verify_packet(&changed, stage, proof).is_ok() {
        return Err("genuine substituted endpoint accepted".into());
    }
    controls.push("genuine-substituted-endpoint-context".into());
    let (program, groups, context) = canonical(stage, st)?;
    if argument::verify(
        &program,
        &groups,
        &prefix::roots(&changed, stage).map_err(|e| format!("{e:?}"))?,
        &context,
        proof,
    ) != Err(argument::Error::Join)
    {
        return Err("genuine endpoint substitution did not fail direct boundary join".into());
    }
    controls.push("genuine-substituted-endpoint-direct-join".into());
    if stage == layer::Stage::SyntheticLoss {
        let mut changed = st.clone();
        let a = layer::Role::OutputBf16 as usize;
        let b = layer::Role::InputGradientBf16 as usize;
        let old = changed.boundaries[a].root.clone();
        changed.boundaries[a].root = changed.boundaries[b].root.clone();
        changed.boundaries[b].root = old;
        if prefix::verify_packet(&changed, stage, proof).is_ok() {
            return Err("substituted loss input accepted".into());
        }
        controls.push("genuine-loss-forward-output-context".into());
        if argument::verify(
            &program,
            &groups,
            &prefix::roots(&changed, stage).map_err(|e| format!("{e:?}"))?,
            &context,
            proof,
        ) != Err(argument::Error::Join)
        {
            return Err("substituted loss input did not fail direct join".into());
        }
        controls.push("genuine-loss-forward-output-direct-join".into());
    }
    if matches!(
        stage,
        layer::Stage::ForwardDot | layer::Stage::CustomBackward
    ) {
        let mut ports = vec![
            (
                layer::Role::InputE4m3fn,
                layer::Role::InitialAdamM,
                "input-fp8",
            ),
            (
                layer::Role::WeightE4m3fn,
                layer::Role::MasterFp32,
                "weight-fp8",
            ),
            (
                layer::Role::ComputeScalesBf16,
                layer::Role::InitialScalesFp32,
                "compute-scales",
            ),
        ];
        let part = if stage == layer::Stage::ForwardDot {
            "forward"
        } else {
            "backward"
        };
        if stage == layer::Stage::CustomBackward {
            ports.extend([
                (
                    layer::Role::InputGradientBf16,
                    layer::Role::InputBf16,
                    "input-gradient",
                ),
                (
                    layer::Role::LocalWeightGradientBf16,
                    layer::Role::WeightBf16Expanded,
                    "local-weight-gradient",
                ),
            ]);
        }
        for (target, replacement, label) in ports {
            let mut changed = st.clone();
            let old = changed.boundaries[target as usize].root.clone();
            changed.boundaries[target as usize].root =
                changed.boundaries[replacement as usize].root.clone();
            changed.boundaries[replacement as usize].root = old;
            if prefix::verify_packet(&changed, stage, proof).is_ok() {
                return Err(format!("substituted {part} {label} accepted").into());
            }
            controls.push(format!("genuine-{part}-{label}-context"));
            if argument::verify(
                &program,
                &groups,
                &prefix::roots(&changed, stage).map_err(|e| format!("{e:?}"))?,
                &context,
                proof,
            ) != Err(argument::Error::Join)
            {
                return Err(format!("substituted {part} {label} did not fail direct join").into());
            }
            controls.push(format!("genuine-{part}-{label}-direct-join"));
        }
    }
    if stage != layer::Stage::MasterConversion {
        let mut unrelated = st.clone();
        let a = layer::Role::NextMasterFp32 as usize;
        let b = layer::Role::ReturnedUpdateFp32 as usize;
        let old = unrelated.boundaries[a].root.clone();
        unrelated.boundaries[a].root = unrelated.boundaries[b].root.clone();
        unrelated.boundaries[b].root = old;
        if prefix::verify_packet(&unrelated, stage, proof).is_ok() {
            return Err("changed whole-layer context accepted".into());
        }
        controls.push("changed-nonparticipating-layer-root".into());
    }
    let old = proof.bytes.take().ok_or("expected private byte argument")?;
    if prefix::verify_packet(st, stage, proof).is_ok() {
        return Err("missing byte proof accepted".into());
    }
    proof.bytes = Some(old);
    controls.push("missing-private-byte-proof".into());
    let old = proof.arithmetic.linear.masked_values[0];
    proof.arithmetic.linear.masked_values[0] += E::one();
    if prefix::verify_packet(st, stage, proof).is_ok() {
        return Err("altered arithmetic accepted".into());
    }
    proof.arithmetic.linear.masked_values[0] = old;
    controls.push("altered-masked-arithmetic".into());
    let wrong = if stage == layer::Stage::FreshDomainAndComputeState {
        layer::Stage::InputAndSeedQuantization
    } else {
        layer::Stage::FreshDomainAndComputeState
    };
    if prefix::verify_packet(st, wrong, proof).is_ok() {
        return Err("wrong-stage packet accepted".into());
    }
    controls.push("substituted-stage-packet".into());
    prefix::verify_packet(st, stage, proof)
        .map_err(|e| format!("restored packet rejected: {e:?}"))?;
    Ok(controls)
}
fn main() -> Result<(), Box<dyn Error>> {
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() != 2 && !(args.len() == 4 && args[2] == "--challenge") {
        return Err("usage: compiled_prefix_verify EXPECTED_LAYER.statement PROOF_DIRECTORY [--challenge FRESH_RESULT.json]".into());
    }
    let st = layer::statement_from_bytes(&read(Path::new(&args[0]), layer::MAX_STATEMENT_BYTES)?)?;
    let mut inventory = prefix::inventory(&st).map_err(|e| format!("inventory: {e:?}"))?;
    let mut packets = Vec::new();
    let start = Instant::now();
    for (stage, name) in prefix::STAGES.into_iter().zip(prefix::FILES) {
        let timer = Instant::now();
        let encoded = read(&Path::new(&args[1]).join(name), prefix::MAX_PROOF_BYTES)?;
        let len = encoded.len();
        let sha = hex(&Sha256::digest(&encoded));
        let mut proof = prefix::proof_from_bytes(&encoded).map_err(|e| format!("decode: {e:?}"))?;
        drop(encoded);
        let roots = prefix::roots(&st, stage).map_err(|e| format!("roots: {e:?}"))?;
        inventory
            .record_packet(&proof, &roots)
            .map_err(|_| "composition inventory rejected")?;
        prefix::verify_packet(&st, stage, &proof)
            .map_err(|e| format!("{stage:?} rejected: {e:?}"))?;
        let verification_seconds = timer.elapsed().as_secs_f64();
        let controls = if args.len() == 4 {
            challenge(&st, stage, &mut proof)?
        } else {
            Vec::new()
        };
        packets.push(serde_json::json!({"stage":format!("{stage:?}"),"file":name,"accepted":true,
            "proof_bytes":len,"proof_sha256":sha,"seconds_read_hash_decode_and_verify":verification_seconds,"rejected_controls":controls}));
        drop(proof);
    }
    inventory
        .finish()
        .map_err(|_| "incomplete composition inventory")?;
    if layer::verify_full_layer(&st) != Err(layer::Error::ProofBundleRequired) {
        return Err("whole layer not fail closed".into());
    }
    let result = serde_json::json!({"schema":"compiled-cpu-six-stage-prefix-verification-v5","prefix_accepted":true,
        "packets":packets,"private_values_read":false,"opening_inventory_complete_for_prefix":true,
        "future_endpoint_budgets_reserved_not_verified":true,"planned_full_layer_openings":prefix::planned_openings().map_err(|e|format!("{e:?}"))?.to_vec(),
        "full_layer_proved":false,"optimizer_proof_included":false,"first_unproved_stage":"ClippingAndAdamW","first_unimplemented_stage":null,"unproved_stages":["ClippingAndAdamW","QuantizationStateOverwrite"],"seconds_including_optional_rejection_checks":start.elapsed().as_secs_f64(),
        "proofs_cloned_for_rejection_checks":false,"security":"existing conditional native PCS/masking/LogUp/Fiat-Shamir assumptions; no new aggregate theorem"});
    if args.len() == 4 {
        let path = Path::new(&args[3]);
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)?;
        use std::io::Write;
        f.write_all(&serde_json::to_vec_pretty(&result)?)?;
    }
    println!("{result}");
    Ok(())
}
