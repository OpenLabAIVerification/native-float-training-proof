//! Public synthetic, complete SMALL normal-stream cost probe. No private file is
//! read and no registered training claim is made. This measures the unchanged
//! native view/anchor/join APIs and Writer, with a separately timed small body.
#[path = "deepseek_trace_binding/views_producer.rs"]
mod view_producer;

use ark_ff::Zero;
use serde_json::{Value, json};
use std::{
    cell::Cell,
    io::{Cursor, Write},
    rc::Rc,
    sync::Arc,
    time::Instant,
};
use view_producer::{Leaf, Pool};
use zkml_proto::{
    adamw_native_private_pcs::{self as native, FreshCommitment},
    private_training::tiny_transformer_package as producer,
};
use zkml_reduction::{
    goldilocks::{Goldilocks as B, Goldilocks2 as E},
    private_training::{
        arithmetic::Circuit,
        deepseek_trace_binding::{
            self as b, Origin,
            coordinator::{
                self as c, Anchor, Event, ROW, Statement,
                machine::ApprovedMachine,
                stream_io::{self, Sink, Writer},
                streaming::Limits,
            },
            planner::Plan,
        },
        fp32_graph::{Graph, Op},
    },
};

const CAP: usize = 512 << 20;
fn ns(t: Instant) -> Result<u64, String> {
    u64::try_from(t.elapsed().as_nanos()).map_err(|_| "public cost timer".into())
}
fn span(a: Instant, z: Instant) -> Result<u64, String> {
    u64::try_from(z.duration_since(a).as_nanos()).map_err(|_| "public cost timer".into())
}
fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

struct PublicMachine {
    graph: Graph,
    plan: Plan,
}
impl ApprovedMachine for PublicMachine {
    fn identity(&self) -> Result<Value, String> {
        Ok(
            json!({"schema":"public-native-cost-toy-v1", "view_policy":"rolling-two-child-v1",
            "graph":self.plan.graph_sha256,"training_claim":false}),
        )
    }
    fn plan(&self) -> Result<Plan, String> {
        Ok(self.plan.clone())
    }
    fn public_control_inputs(&self) -> Result<Vec<u32>, String> {
        Ok((0..self.graph.input_len)
            .map(|i| ((i + 1) as f32).to_bits())
            .collect())
    }
    fn evaluate(&self, input: &[u32]) -> Result<Vec<u32>, String> {
        self.graph
            .eval(input)
            .map_err(|_| "public toy evaluation".into())
    }
    fn compile_packet(&self, part: usize, cells: &[u32]) -> Result<(Circuit, Vec<usize>), String> {
        let compiled = self.plan.compile_part(&self.graph, part, cells)?;
        let wires = compiled
            .input_words
            .iter()
            .chain(&compiled.output_words)
            .map(|w| w.raw)
            .collect();
        Ok((compiled.circuit, wires))
    }
}

struct Output {
    bytes: Vec<u8>,
    count: Rc<Cell<usize>>,
}
impl Write for Output {
    fn write(&mut self, input: &[u8]) -> std::io::Result<usize> {
        let n = self
            .bytes
            .len()
            .checked_add(input.len())
            .filter(|&n| n <= CAP)
            .ok_or_else(|| std::io::Error::other("public stream cap"))?;
        self.bytes.extend_from_slice(input);
        self.count.set(n);
        Ok(input.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

struct Measured<'a> {
    writer: Writer<'a, Output>,
    count: Rc<Cell<usize>>,
    rows: Vec<Value>,
}
impl Measured<'_> {
    fn event(
        &mut self,
        event: Event,
        construction: u64,
        internal: u64,
        construction_detail: Value,
    ) -> Result<u64, String> {
        let (kind, identity) = match &event {
            Event::View { pool, expansion } => (
                "view",
                json!({"pool":pool,"node":expansion.node,
                "native_roots":1+expansion.children.len(),"fanout":expansion.children.len()}),
            ),
            Event::Anchor { batch, proof } => (
                "anchor",
                json!({"batch":batch,
                "native_roots":proof.data.responses.len()}),
            ),
            Event::Arithmetic { part, join, .. } => (
                "arithmetic",
                json!({"part":part,
                "native_roots":join.data.responses.len()}),
            ),
        };
        let before = self.count.get();
        let mut markers = Vec::new();
        let wall = Instant::now();
        self.writer
            .emit_observed(event, &mut |stage| markers.push((stage, Instant::now())))?;
        let emit_ns = ns(wall)?;
        let get = |name| {
            markers
                .iter()
                .find(|(s, _)| *s == name)
                .map(|(_, t)| *t)
                .ok_or_else(|| "public Writer cost marker".to_owned())
        };
        let check = span(get("writer-self-check")?, get("writer-serialization")?)?;
        let serialization = span(get("writer-serialization")?, get("writer-write")?)?;
        let write = span(get("writer-write")?, get("writer-return")?)?;
        let other = emit_ns
            .checked_sub(check + serialization + write)
            .ok_or("public Writer ledger")?;
        self.rows.push(
            json!({"kind":kind,"identity":identity,"construction_ns":construction,
            "argument_selfcheck_ns":internal,"writer_selfcheck_ns":check,
            "writer_serialization_ns":serialization,"writer_write_ns":write,"writer_other_ns":other,
            "exclusive_phase_sum_ns":construction+internal+emit_ns,
            "frame_bytes":self.count.get()-before,"construction_detail":construction_detail}),
        );
        Ok(emit_ns)
    }
}

fn leaves<'a>(
    keys: &[usize],
    pools: &mut [Option<Pool<'a>>],
    out: &mut Measured<'_>,
    tail_ns: &mut u64,
) -> Result<Vec<Leaf<'a>>, String> {
    let mut leaves = Vec::new();
    for &key in keys {
        let start = Instant::now();
        let mut accounted = 0;
        let leaf =
            pools
                .get_mut(key)
                .and_then(Option::as_mut)
                .ok_or("public source pool")?
                .take_with(|expansion| {
                    // Rolling binary traversal creates at most one expansion per take.
                    let construction = ns(start)?;
                    let emit = out.event(Event::View { pool:key, expansion }, construction, 0,
                    json!({"scope":"normal-rolling-view-allocation-functional-and-native-proof"}))?;
                    accounted += construction + emit;
                    Ok(())
                })?;
        *tail_ns += ns(start)?
            .checked_sub(accounted)
            .ok_or("public view ledger")?;
        leaves.push(leaf);
    }
    Ok(leaves)
}

fn produce(
    s: &Statement,
    originals: &[FreshCommitment],
    messages: &[Vec<u32>],
    out: &mut Measured<'_>,
) -> Result<Value, String> {
    let setup = Instant::now();
    let schedule = s.schedule()?;
    let values = s.controls.clone();
    for a in &s.anchors {
        if messages[a.origin].get(a.index) != Some(&values[a.node]) {
            return Err("public source mismatch".into());
        }
    }
    let scratch = values
        .chunks(ROW)
        .map(|row| {
            FreshCommitment::commit(&row.iter().map(|&v| B::from(v)).collect::<Vec<_>>())
                .map_err(|_| "public scratch".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let roots = scratch
        .iter()
        .map(FreshCommitment::public_root)
        .collect::<Vec<_>>();
    let context = s.context(&roots)?;
    let states = originals.iter().chain(&scratch).collect::<Vec<_>>();
    let first_rows = messages
        .iter()
        .map(|v| v.iter().map(|&x| B::from(x)).collect::<Vec<_>>())
        .chain(
            values
                .chunks(ROW)
                .map(|v| v.iter().map(|&x| B::from(x)).collect::<Vec<_>>()),
        )
        .collect::<Vec<_>>();
    let mut pools = states
        .iter()
        .zip(&first_rows)
        .zip(&schedule.consumers)
        .enumerate()
        .map(|(i, ((state, row), &n))| {
            if n == 0 {
                Ok(None)
            } else {
                Pool::new_rolling(&context, i, state, row, n).map(Some)
            }
        })
        .collect::<Result<Vec<_>, String>>()?;
    out.writer.begin(&roots)?;
    let setup_ns = ns(setup)?;
    let mut view_tail_ns = 0;
    for (batch, item) in schedule.anchor_batches.iter().enumerate() {
        let owned = leaves(&item.pools, &mut pools, out, &mut view_tail_ns)?;
        let refs = owned.iter().map(Leaf::state).collect::<Vec<_>>();
        let roots = refs.iter().map(|s| s.public_root()).collect::<Vec<_>>();
        let start = Instant::now();
        let (forms, ctx, mut t) =
            c::anchor_statement_approved(s, &schedule, batch, &item.pools, &roots, &context)?;
        let (claim, proof) =
            native::prove_multiproof(&refs, &forms, &ctx, &mut t).map_err(|_| "public anchor")?;
        if claim != E::zero() {
            return Err("nonzero public anchor".into());
        }
        let construction = ns(start)?;
        out.event(Event::Anchor { batch,proof },construction,0,
            json!({"scope":"normal-anchor-functional-and-native-proof","selectors":item.anchors.len()}))?;
    }
    for (part, keys) in schedule.arithmetic_pools.iter().enumerate() {
        let owned = leaves(keys, &mut pools, out, &mut view_tail_ns)?;
        let refs = owned.iter().map(Leaf::state).collect::<Vec<_>>();
        let roots = refs.iter().map(|s| s.public_root()).collect::<Vec<_>>();
        let start = Instant::now();
        let (compiled, wires) = s.compile_packet(part, &values)?;
        compiled.check().map_err(|_| "public arithmetic witness")?;
        let (control, other) = s.compile_packet(part, &s.controls)?;
        if compiled.program != control.program || wires != other {
            return Err("public Program mismatch".into());
        }
        drop(control);
        let mut ports = vec![0];
        ports.extend(wires);
        let local = FreshCommitment::commit(
            &ports
                .iter()
                .map(|&i| compiled.witness[i])
                .collect::<Vec<_>>(),
        )
        .map_err(|_| "public local target")?;
        let root = local.public_root();
        let groups = vec![("approved-graph-packet-ports".into(), ports)];
        let ctx = c::arithmetic_context(&context, part, &root, &compiled.program)?;
        let before_prove = ns(start)?;
        let mut markers = Vec::new();
        let call = Instant::now();
        let live = producer::prove_argument_packet_with_options(
            &compiled,
            &groups,
            &[&local],
            &ctx,
            &mut |stage| markers.push((stage, Instant::now())),
            b::options(),
        )
        .map_err(|_| "public body")?;
        let call_ns = ns(call)?;
        let get = |name| {
            markers
                .iter()
                .find(|(s, _)| *s == name)
                .map(|(_, t)| *t)
                .ok_or_else(|| "public argument marker".to_owned())
        };
        let body = span(
            get("proof-construction")?,
            get("internal-argument-verification")?,
        )?;
        let internal = span(
            get("internal-argument-verification")?,
            get("argument-return")?,
        )?;
        let wrapper = call_ns
            .checked_sub(body + internal)
            .ok_or("public argument ledger")?;
        let join_start = Instant::now();
        let (joined_roots, forms, jctx, mut t) =
            c::arithmetic_statement_approved(s, &schedule, part, keys, &roots, &root, &context)?;
        let mut joined = refs;
        joined.push(&local);
        let (claim, join) = native::prove_multiproof(&joined, &forms, &jctx, &mut t)
            .map_err(|_| "public port join")?;
        if claim != E::zero() {
            return Err("nonzero public port join".into());
        }
        let join_ns = ns(join_start)?;
        let native_join_bytes =
            zkml_reduction::adamw_native_private_pcs::multiproof::encoded_len(&joined_roots, &join)
                .map_err(|_| "public join length")?;
        out.event(Event::Arithmetic { part,local:root,proof:live.proof.clone(),join },
            before_prove+body+wrapper+join_ns,internal,json!({"scope":"normal-ArithmeticEvent",
                "compile-check-and-local-target_ns":before_prove,"body_construction_ns":body,
                "prove_wrapper_ns":wrapper,"native_join_construction_ns":join_ns,
                "native_join_bytes":native_join_bytes,
                "program_sha256":hex(&compiled.program.digest()),"ports_including_one":groups[0].1.len()}))?;
    }
    for pool in pools.iter().flatten() {
        pool.finish()?;
    }
    Ok(json!({"stream_setup_and_header_ns":setup_ns,"view_leaf_cleanup_ns":view_tail_ns}))
}

fn run() -> Result<(), String> {
    if std::env::var_os("ZKML_PCS_HIDING_SEED").is_some() {
        return Err("public native pilot requires fresh entropy".into());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build_global()
        .map_err(|_| "public four-worker pool")?;
    if zkml_reduction::adamw_native_private_pcs::QUERIES != 896 {
        return Err("public cost profile requires q896".into());
    }
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let origins = args
        .first()
        .map(|s| s.parse::<usize>())
        .transpose()
        .map_err(|_| "public origins")?
        .unwrap_or(1);
    let copies = args
        .get(1)
        .map(|s| s.parse::<usize>())
        .transpose()
        .map_err(|_| "public copies")?
        .unwrap_or(32);
    if args.len() > 2 || !(1..=11).contains(&origins) || !(1..=32).contains(&copies) {
        return Err("usage: public-native-cost [origins 1..11] [copies 1..32]".into());
    }
    let all = Instant::now();
    let preparation = Instant::now();
    let mut graph = Graph::new(origins);
    let outputs = (0..origins)
        .map(|i| graph.operation(Op::Add, i, Some(i), None))
        .collect();
    graph.outputs = outputs;
    let machine = PublicMachine {
        plan: Plan::from_approved_graph(&graph)?,
        graph,
    };
    let input = machine.public_control_inputs()?;
    let values = machine.evaluate(&input)?;
    let messages = (0..origins)
        .map(|i| {
            (0..copies)
                .flat_map(|_| [values[i], values[origins + i]])
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    let commitments = messages
        .iter()
        .map(|row| {
            FreshCommitment::commit(&row.iter().map(|&v| B::from(v)).collect::<Vec<_>>())
                .map_err(|_| "public original target".to_owned())
        })
        .collect::<Result<Vec<_>, _>>()?;
    let originals = commitments
        .iter()
        .enumerate()
        .map(|(i, s)| Origin {
            root: s.public_root(),
            prefix: Vec::new(),
            label: format!("public-toy-{i}"),
        })
        .collect();
    let anchors = (0..origins)
        .flat_map(|origin| {
            (0..copies).flat_map(move |j| {
                [
                    Anchor {
                        id: format!("in-{origin}-{j}"),
                        node: origin,
                        origin,
                        index: 2 * j,
                    },
                    Anchor {
                        id: format!("out-{origin}-{j}"),
                        node: origins + origin,
                        origin,
                        index: 2 * j + 1,
                    },
                ]
            })
        })
        .collect();
    let s = Statement::new_machine_streaming(
        Arc::new(machine),
        originals,
        anchors,
        json!({"scope":"public-synthetic-native-cost-only","whole_training_verified":false}),
        Limits {
            max_total_bytes: 1 << 40,
            max_events: 4096,
        },
    )?;
    let schedule = s.schedule()?;
    let count = Rc::new(Cell::new(0));
    let output = Output {
        bytes: Vec::new(),
        count: count.clone(),
    };
    let writer = Writer::new(&s, output)?;
    let preparation_ns = ns(preparation)?;
    let mut out = Measured {
        writer,
        count,
        rows: Vec::new(),
    };
    let start = Instant::now();
    let setup = produce(&s, &commitments, &messages, &mut out)?;
    let producer_wall_ns = ns(start)?;
    let covered_events_ns = out.rows.iter().try_fold(0u64, |a, row| {
        a.checked_add(
            row["exclusive_phase_sum_ns"]
                .as_u64()
                .ok_or("public event ledger")?,
        )
        .ok_or("public event sum")
    })?;
    let known_setup_ns = setup["stream_setup_and_header_ns"]
        .as_u64()
        .ok_or("public setup ledger")?
        + setup["view_leaf_cleanup_ns"]
            .as_u64()
            .ok_or("public view ledger")?;
    let other_producer_ns = producer_wall_ns
        .checked_sub(covered_events_ns + known_setup_ns)
        .ok_or("public producer ledger")?;
    let finish = Instant::now();
    let rows = out.rows;
    let (output, receipt) = out.writer.finish()?;
    let finish_ns = ns(finish)?;
    let reader = Instant::now();
    let verified = stream_io::verify_reader(&s, Cursor::new(&output.bytes))?;
    let reader_decode_and_verify_ns = ns(reader)?;
    let result = json!({"schema":"tiny792-public-native-stream-cost-v1","scope":"complete-small-public-control-normal-stream",
        "workers":4,"root_variables":15,"queries":zkml_reduction::adamw_native_private_pcs::QUERIES,
        "origins":origins,"copies_per_input_output":copies,"arithmetic_parts":s.plan.parts.len(),
        "anchor_batches":schedule.anchor_batches.len(),"pool_consumers":schedule.consumers,
        "rolling_views":s.rolling_views()?,"preparation_ns":preparation_ns,"producer_wall_ns":producer_wall_ns,
        "setup":setup,"events":rows,"other_producer_ns":other_producer_ns,
        "exclusive_ledger_matches_wall":covered_events_ns+known_setup_ns+other_producer_ns==producer_wall_ns,
        "finish_ns":finish_ns,"reader_decode_and_verify_ns":reader_decode_and_verify_ns,
        "stream_bytes":output.bytes.len(),"producer_receipt":receipt,"reader_receipt":verified,
        "total_process_wall_ns":ns(all)?,"private_values_used":false,"registered_originals_opened":false,
        "whole_training_verified":false,"end_to_end_zero_knowledge_claim":false,"full_chain_run":false,
        "RAM_scope":"root samples externally; temporary small stream retained for Reader only; no integrated baseline",
        "transfer_scope":"native event arity/selector geometry only; toy arithmetic body is not a large model packet rate"});
    println!(
        "{}",
        serde_json::to_string(&result).map_err(|_| "public report")?
    );
    Ok(())
}
fn main() {
    if let Err(error) = run() {
        eprintln!("{error}");
        std::process::exit(1);
    }
}
