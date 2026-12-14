//! One public-control arithmetic body, never an original-root/training proof.
//! No private captures/words are read; the approved history supplies public
//! topology only. The independent child rebuilds its Program from that history.
use serde_json::{Value, json};
use std::{
    fs::OpenOptions,
    io::{Read, Write},
    path::Path,
    process::{Command, Stdio},
    time::Instant,
};
use zkml_proto::{
    adamw_native_private_pcs::FreshCommitment,
    private_training::tiny_transformer_package as producer,
};
use zkml_reduction::private_training::{
    arithmetic::Circuit,
    deepseek_private_registration::{self as registry, AcceptedRun, RegistryAuthority},
    deepseek_private_training,
    deepseek_trace_binding::{
        self as b,
        coordinator::{Statement, streaming::Limits},
    },
    tiny_transformer_layout::Shape,
};

const INPUT_CAP: usize = 4 << 20;
const PROOF_CAP: usize = 512 << 20;
fn ns(start: Instant) -> Result<u64, String> {
    u64::try_from(start.elapsed().as_nanos()).map_err(|_| "public cost timing bound".into())
}
fn digest(bytes: &[u8]) -> String {
    bytes.iter().map(|x| format!("{x:02x}")).collect()
}
fn text<'a>(v: &'a Value, k: &str) -> Result<&'a str, String> {
    v[k].as_str()
        .ok_or_else(|| "public cost expected field".into())
}
fn read_expected(path: &Path) -> Result<Value, String> {
    use std::os::unix::fs::OpenOptionsExt;
    #[cfg(target_os = "macos")]
    const FLAGS: i32 = 0x100 | 4;
    #[cfg(target_os = "linux")]
    const FLAGS: i32 = 0x20000 | 0x800;
    let mut file = OpenOptions::new()
        .read(true)
        .custom_flags(FLAGS)
        .open(path)
        .map_err(|_| "public cost input open")?;
    let m = file.metadata().map_err(|_| "public cost input metadata")?;
    if !m.is_file() || m.len() > INPUT_CAP as u64 {
        return Err("public cost regular input cap".into());
    }
    let mut bytes = Vec::new();
    (&mut file)
        .take(INPUT_CAP as u64 + 1)
        .read_to_end(&mut bytes)
        .map_err(|_| "public cost input read")?;
    if bytes.len() > INPUT_CAP {
        return Err("public cost input cap".into());
    }
    serde_json::from_slice(&bytes).map_err(|_| "public cost input JSON".into())
}
fn accepted(expected: &Value) -> Result<AcceptedRun, String> {
    registry::exact(
        expected,
        &[
            "schema",
            "authority",
            "registration",
            "records",
            "whole_training_verified",
            "end_to_end_zero_knowledge_claim",
        ],
    )?;
    if expected["schema"] != "tiny792-private-approved-history-v1"
        || expected["whole_training_verified"] != false
        || expected["end_to_end_zero_knowledge_claim"] != false
    {
        return Err("public cost approved history schema/scope".into());
    }
    let a = &expected["authority"];
    registry::exact(a, &["registration_digest", "record_digests"])?;
    let pins = a["record_digests"]
        .as_array()
        .ok_or("public cost authority")?
        .iter()
        .map(|v| {
            v.as_str()
                .map(str::to_owned)
                .ok_or_else(|| "public cost record pin".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let authority = RegistryAuthority::from_independently_approved_digests(
        text(a, "registration_digest")?,
        &pins,
    )?;
    registry::accepted_run(&authority, &expected["registration"], &expected["records"])
}
fn selected(expected: &Value, id: &str) -> Result<Statement, String> {
    let run = accepted(expected)?;
    let prepared = deepseek_private_training::components(
        &run,
        Limits {
            max_total_bytes: 1 << 40,
            max_events: 65536,
        },
    )?;
    prepared
        .items
        .into_iter()
        .find(|(name, _)| name == id)
        .map(|(_, s)| s)
        .ok_or_else(|| "public cost component selection".into())
}
fn compile(s: &Statement, part: usize) -> Result<(Circuit, Vec<usize>), String> {
    if part >= s.plan.parts.len() {
        return Err("public cost part selection".into());
    }
    let (c, wires) = s.compile_packet(part, &s.controls)?;
    c.check()
        .map_err(|_| "public control packet is not admitted")?;
    if wires.is_empty() || wires.len() >= 16384 {
        return Err("public cost port cap".into());
    }
    Ok((c, wires))
}
fn metadata(s: &Statement, id: &str, part: usize, c: &Circuit, wires: &[usize]) -> Value {
    let shape = Shape::of(&c.program);
    json!({"component":id,"part":part,"component_arithmetic_parts":s.plan.parts.len(),
        "program_sha256":digest(&c.program.digest()),"public_plan_sha256":s.plan.graph_sha256,
        "shape":{"wires":shape.wires,"linear":shape.linear,"mul":shape.mul,"bytes":shape.bytes,
                 "kernel_chunks":shape.kernel_chunks(),"ports_including_one":wires.len()+1},
        "padding":{"witness_next_power_of_two":shape.wires.next_power_of_two(),
                   "linear_next_power_of_two":shape.linear.max(1).next_power_of_two(),
                   "mul_next_power_of_two":shape.mul.max(1).next_power_of_two(),
                   "byte_query_next_power_of_two":if shape.bytes==0{0}else{shape.bytes.max(2).next_power_of_two()}},
        "public_controls_only":true,"original_root_authentication":false,
        "whole_training_verified":false,"end_to_end_zero_knowledge_claim":false})
}
fn context(s: &Statement, id: &str, part: usize, c: &Circuit) -> Result<Vec<u8>, String> {
    b::canonical(
        &json!({"schema":"tiny792-unattached-public-control-arithmetic-cost-v1",
        "component":id,"part":part,"public_statement_sha256":b::sha(&b::canonical(&s.public_json()?)?),
        "program_sha256":digest(&c.program.digest()),"original_root_authentication":false}),
    )
}
fn groups(wires: &[usize]) -> Vec<(String, Vec<usize>)> {
    vec![(
        "approved-graph-packet-ports".into(),
        std::iter::once(0).chain(wires.iter().copied()).collect(),
    )]
}
fn frame_read(input: &mut impl Read, cap: usize) -> Result<Vec<u8>, String> {
    let mut n = [0u8; 8];
    input
        .read_exact(&mut n)
        .map_err(|_| "public cost child frame")?;
    let n = usize::try_from(u64::from_le_bytes(n)).map_err(|_| "public cost child length")?;
    if n > cap {
        return Err("public cost child frame cap".into());
    }
    let mut b = vec![0; n];
    input
        .read_exact(&mut b)
        .map_err(|_| "public cost child frame read")?;
    Ok(b)
}
fn frame_write(output: &mut impl Write, bytes: &[u8]) -> Result<(), String> {
    output
        .write_all(&(bytes.len() as u64).to_le_bytes())
        .and_then(|_| output.write_all(bytes))
        .map_err(|_| "public cost child transport".into())
}
fn child() -> Result<(), String> {
    let mut input = std::io::stdin().lock();
    let start = Instant::now();
    let header: Value = serde_json::from_slice(&frame_read(&mut input, INPUT_CAP)?)
        .map_err(|_| "public cost child header")?;
    registry::exact(&header, &["expected", "component", "part", "local"])?;
    let id = text(&header, "component")?;
    let part = b::number(&header["part"])?;
    let s = selected(&header["expected"], id)?;
    let (c, wires) = compile(&s, part)?;
    let ctx = context(&s, id, part, &c)?;
    let groups = groups(&wires);
    let local = b::parse_root(&header["local"])?;
    if local.variables != 15 || !local.commitment.hide {
        return Err("public cost child target geometry".into());
    }
    let setup_ns = ns(start)?;
    let read_start = Instant::now();
    let payload = frame_read(&mut input, PROOF_CAP)?;
    let mut tail = [0];
    if input.read(&mut tail).map_err(|_| "public cost child EOF")? != 0 {
        return Err("public cost child extra data".into());
    }
    let read_ns = ns(read_start)?;
    let start = Instant::now();
    let proof = b::options()
        .decode_argument(&payload)
        .map_err(|_| "public cost child decode")?;
    let decode_ns = ns(start)?;
    let start = Instant::now();
    b::options()
        .verify_argument(&c.program, &groups, &[local], &ctx, &proof)
        .map_err(|_| "public cost child verification")?;
    let verify_ns = ns(start)?;
    println!(
        "{}",
        json!({"schema":"tiny792-public-control-cost-child-v1","verified":true,
        "metadata":metadata(&s,id,part,&c,&wires),"setup_ns":setup_ns,"read_ns":read_ns,
        "decode_ns":decode_ns,"verify_ns":verify_ns,"proof_bytes":payload.len(),
        "original_root_authentication":false,"whole_training_verified":false})
    );
    Ok(())
}
fn benchmark(expected: Value, id: &str, part: usize) -> Result<Value, String> {
    let prepare_start = Instant::now();
    let s = selected(&expected, id)?;
    let compile_start = Instant::now();
    let (c, wires) = compile(&s, part)?;
    let compile_ns = ns(compile_start)?;
    let ctx = context(&s, id, part, &c)?;
    let groups = groups(&wires);
    let preparation_ns = ns(prepare_start)?;
    let wall = Instant::now();
    let start = Instant::now();
    let view = groups[0]
        .1
        .iter()
        .map(|&w| c.witness[w])
        .collect::<Vec<_>>();
    let local = FreshCommitment::commit(&view).map_err(|_| "public control target commitment")?;
    let local_commitment_ns = ns(start)?;
    let mut construction_start = None;
    let mut selfcheck_start = None;
    let mut returned = None;
    let prove_start = Instant::now();
    let live = producer::prove_argument_packet_with_options(
        &c,
        &groups,
        &[&local],
        &ctx,
        &mut |stage| match stage {
            "proof-construction" => construction_start = Some(Instant::now()),
            "internal-argument-verification" => selfcheck_start = Some(Instant::now()),
            "argument-return" => returned = Some(Instant::now()),
            _ => (),
        },
        b::options(),
    )
    .map_err(|_| "public control argument construction")?;
    let prove_call_ns = ns(prove_start)?;
    let (a, h, z) = (
        construction_start.ok_or("public cost construction marker")?,
        selfcheck_start.ok_or("public cost selfcheck marker")?,
        returned.ok_or("public cost return marker")?,
    );
    let construction_ns =
        u64::try_from(h.duration_since(a).as_nanos()).map_err(|_| "public cost timing")?;
    let internal_selfcheck_ns =
        u64::try_from(z.duration_since(h).as_nanos()).map_err(|_| "public cost timing")?;
    let wrapper_ns = prove_call_ns
        .checked_sub(construction_ns + internal_selfcheck_ns)
        .ok_or("public cost timing partition")?;
    let start = Instant::now();
    b::options()
        .verify_argument(
            &c.program,
            &groups,
            &[local.public_root()],
            &ctx,
            &live.proof,
        )
        .map_err(|_| "public control additional selfcheck")?;
    let additional_selfcheck_ns = ns(start)?;
    let start = Instant::now();
    let payload = b::options()
        .encode_argument(&live.proof)
        .map_err(|_| "public control argument encoding")?;
    let serialization_ns = ns(start)?;
    if payload.len() > PROOF_CAP {
        return Err("public cost selected proof cap".into());
    }
    let producer_wall_ns = ns(wall)?;
    let accounted = local_commitment_ns
        + construction_ns
        + internal_selfcheck_ns
        + wrapper_ns
        + additional_selfcheck_ns
        + serialization_ns;
    let other_ns = producer_wall_ns
        .checked_sub(accounted)
        .ok_or("public cost exclusive timing ledger")?;
    eprintln!("PUBLIC_COST_PHASE child-start");
    let mut verifier = Command::new(std::env::current_exe().map_err(|_| "public cost executable")?)
        .arg("--verify-child")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .map_err(|_| "public cost child launch")?;
    eprintln!("PUBLIC_COST_CHILD_PID {}", verifier.id());
    let start = Instant::now();
    let mut stdin = verifier.stdin.take().ok_or("public cost child input")?;
    let header = b::canonical(
        &json!({"expected":expected,"component":id,"part":part,"local":b::root_json(&local.public_root())}),
    )?;
    if header.len() > INPUT_CAP {
        return Err("public cost child header cap".into());
    }
    frame_write(&mut stdin, &header)?;
    frame_write(&mut stdin, &payload)?;
    drop(stdin);
    let result = verifier
        .wait_with_output()
        .map_err(|_| "public cost child wait")?;
    let child_wall_ns = ns(start)?;
    if !result.status.success() || result.stdout.len() > 1 << 20 {
        return Err("public cost child rejected".into());
    }
    let child: Value =
        serde_json::from_slice(&result.stdout).map_err(|_| "public cost child receipt")?;
    if child["verified"] != true
        || child["metadata"] != metadata(&s, id, part, &c, &wires)
        || child["proof_bytes"] != payload.len()
    {
        return Err("public cost child mismatch".into());
    }
    Ok(
        json!({"schema":"tiny792-public-control-arithmetic-cost-v1","workers":4,
        "scope":"unattached-public-control-arithmetic-body","metadata":metadata(&s,id,part,&c,&wires),
        "preparation_ns":preparation_ns,"control_compile_and_check_ns":compile_ns,
        "producer_wall_ns":producer_wall_ns,"local_commitment_ns":local_commitment_ns,
        "arithmetic_construction_ns":construction_ns,"argument_selfcheck_ns":internal_selfcheck_ns,
        "prove_wrapper_and_backend_finish_ns":wrapper_ns,"additional_argument_selfcheck_ns":additional_selfcheck_ns,
        "argument_serialization_ns":serialization_ns,"other_ns":other_ns,
        "arithmetic_body_bytes":payload.len(),"child_wall_ns":child_wall_ns,"child":child,
        "fresh_public_target_openings_used":local.openings_used(),"proof_payload_retained":false,
        "omitted_costs":["registered-source-anchors","lazy-view-materialization","native-scratch-port-join","complete-Writer-frame-and-inventory","integrated-retained-memory-baseline"],
        "full_chain_run":false,"whole_training_verified":false,"end_to_end_zero_knowledge_claim":false}),
    )
}
/// Full public schedule geometry only: no Program compilation, commitment,
/// opening, private words or proof. The v2 approved metadata must bind the
/// complete factory policy before this schedule can be constructed.
fn native_shapes(expected: &Value) -> Result<Value, String> {
    use std::collections::BTreeMap;
    let start = Instant::now();
    // The complete-factory recorder file has a different bounded envelope from
    // the component-history file accepted by the body pilot. Normalize only
    // here; do not broaden the arithmetic producer's accepted input schema.
    registry::exact(
        expected,
        &["schema", "authority", "registration", "records", "limits"],
    )?;
    if expected["schema"] != "tiny792-private126-required-training-expected-v1"
        || expected["limits"] != json!({"max_total_bytes":1u64<<41,"max_events":1usize<<20})
    {
        return Err("public native cost complete expected schema/limits".into());
    }
    let history = json!({"schema":"tiny792-private-approved-history-v1",
        "authority":expected["authority"],"registration":expected["registration"],
        "records":expected["records"],"whole_training_verified":false,
        "end_to_end_zero_knowledge_claim":false});
    let run = accepted(&history)?;
    let bundle = deepseek_private_training::build(
        &run,
        Limits {
            max_total_bytes: 1 << 41,
            max_events: 1 << 20,
        },
    )?;
    let s = &bundle.statement;
    let schedule = s.schedule()?;
    if !s.rolling_views()? {
        return Err("public cost requires current rolling profile".into());
    }
    let pre = b::coordinator::streaming::admit(
        s,
        &schedule,
        &Limits {
            max_total_bytes: 1 << 41,
            max_events: 1 << 20,
        },
    )?;
    let mut anchors = BTreeMap::<(usize, usize), usize>::new();
    let mut arithmetic = BTreeMap::<(usize, usize), usize>::new();
    let mut anchor_responses = 0;
    for batch in &schedule.anchor_batches {
        *anchors
            .entry((batch.pools.len(), batch.anchors.len()))
            .or_default() += 1;
        anchor_responses += batch.pools.len();
    }
    let mut arithmetic_responses = 0;
    for (part, pools) in schedule.arithmetic_pools.iter().enumerate() {
        let roots = pools.len() + 1;
        *arithmetic
            .entry((roots, s.plan.parts[part].ports.len() + 1))
            .or_default() += 1;
        arithmetic_responses += roots;
    }
    let view_expansions = schedule
        .consumers
        .iter()
        .map(|&n| n.saturating_sub(1))
        .sum::<usize>();
    let native_nonview_responses = anchor_responses + arithmetic_responses;
    if native_nonview_responses != 60348
        || pre.zero_responses.checked_sub(3 * view_expansions) != Some(native_nonview_responses)
        || pre.events != view_expansions + schedule.anchor_batches.len() + s.plan.parts.len()
    {
        return Err("public native geometry frozen census mismatch".into());
    }
    Ok(json!({"schema":"tiny792-public-current-native-shapes-v1",
        "profile":b::PROFILE,"fixed_plan_sha256":s.packet_plan_digest()?,
        "graph_sha256":s.plan.graph_sha256,"workers":4,"root_variables":15,
        "queries":zkml_reduction::adamw_native_private_pcs::QUERIES,
        "required_components":bundle.required_components.len(),
        "anchor_batches":schedule.anchor_batches.len(),"arithmetic_packets":s.plan.parts.len(),
        "view_expansions":view_expansions,"events":pre.events,"binary_view_native_roots":3,
        "anchor_responses":anchor_responses,"arithmetic_responses":arithmetic_responses,
        "nonview_native_responses":native_nonview_responses,"zero_responses":pre.zero_responses,
        "native_response_crosscheck":true,
        "anchor_histogram":anchors.into_iter().map(|((roots,selectors),events)|
            json!({"native_roots":roots,"selectors":selectors,"events":events})).collect::<Vec<_>>(),
        "arithmetic_join_histogram":arithmetic.into_iter().map(|((roots,ports),events)|
            json!({"native_roots":roots,"ports_including_one":ports,"events":events})).collect::<Vec<_>>(),
        "metadata_preparation_ns":ns(start)?,"private_values_used":false,
        "cryptographic_proof_generated":false,"full_chain_run":false,
        "whole_training_verified":false,"end_to_end_zero_knowledge_claim":false}))
}
fn run() -> Result<(), String> {
    if cfg!(any(feature = "cuda", feature = "cuda_kernels"))
        || std::env::var_os("ZKML_HIDE_SEEDS").is_some()
    {
        return Err("public cost CPU/fresh entropy policy".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build_global()
        .map_err(|_| "public cost four-worker pool")?;
    let args = std::env::args_os().skip(1).collect::<Vec<_>>();
    if args.len() == 1 && args[0] == "--verify-child" {
        return child();
    }
    if args.len() == 2 && args[1] == "--native-shapes" {
        let expected = read_expected(Path::new(&args[0]))?;
        println!("{}", native_shapes(&expected)?);
        return Ok(());
    }
    if args.len() == 2 && args[1] == "--catalog" {
        let expected = read_expected(Path::new(&args[0]))?;
        let run = accepted(&expected)?;
        let x = deepseek_private_training::components(
            &run,
            Limits {
                max_total_bytes: 1 << 40,
                max_events: 65536,
            },
        )?;
        println!(
            "{}",
            json!({"schema":"tiny792-private-cost-public-catalog-v1","census":x.census,
            "public_controls_only":true,"full_chain_run":false,"whole_training_verified":false})
        );
        return Ok(());
    }
    if args.len() != 3 && args.len() != 4 {
        return Err("public cost expected history, component and part required".into());
    }
    let expected = read_expected(Path::new(&args[0]))?;
    let id = args[1].to_str().ok_or("public cost component")?;
    if args.len() == 3 && args[2] == "--shapes" {
        let start = Instant::now();
        let s = selected(&expected, id)?;
        let mut parts = Vec::new();
        for part in 0..s.plan.parts.len() {
            let (c, wires) = compile(&s, part)?;
            parts.push(metadata(&s, id, part, &c, &wires));
        }
        println!(
            "{}",
            json!({"schema":"tiny792-public-control-part-shapes-v1","component":id,"parts":parts,
            "public_control_compile_ns":ns(start)?,"cryptographic_proof_generated":false,
            "full_chain_run":false,"whole_training_verified":false})
        );
        return Ok(());
    }
    let part = args[2]
        .to_str()
        .ok_or("public cost part")?
        .parse::<usize>()
        .map_err(|_| "public cost part")?;
    if args.len() == 4 {
        if args[3] != "--shape" {
            return Err("public cost metadata option".into());
        }
        let s = selected(&expected, id)?;
        let (c, wires) = compile(&s, part)?;
        println!("{}", metadata(&s, id, part, &c, &wires));
        return Ok(());
    }
    println!("{}", benchmark(expected, id, part)?);
    Ok(())
}
fn main() {
    if run().is_err() {
        eprintln!("public-control arithmetic cost pilot rejected");
        std::process::exit(1);
    }
}
