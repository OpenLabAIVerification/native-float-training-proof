//! Live original-allocation coordinator. Scratch Graph pages and lazily copied
//! views are always joined back to ORIGINAL sources; no standalone scratch
//! commitment is accepted as registered provenance.
#[path = "views_producer.rs"]
mod view_producer;
use ark_ff::Zero;
use view_producer::{Leaf, Pool};
use zkml_proto::{
    adamw_native_private_pcs::{self as native, FreshCommitment},
    private_training::tiny_transformer_package as producer,
};
use zkml_reduction::private_training::deepseek_trace_binding::coordinator::stream_io::Sink;
use zkml_reduction::{
    goldilocks::{Goldilocks as B, Goldilocks2 as E},
    private_training::deepseek_trace_binding::{
        coordinator::{self as c, Event, ROW, Statement},
        options,
    },
};
fn leaves<'a>(
    keys: &[usize],
    pools: &mut [Option<Pool<'a>>],
    sink: &mut impl Sink,
) -> Result<Vec<Leaf<'a>>, String> {
    let mut out = Vec::new();
    for &p in keys {
        let pool = pools
            .get_mut(p)
            .and_then(Option::as_mut)
            .ok_or("scheduled source pool")?;
        let leaf = pool.take_with(|expansion| sink.emit(Event::View { pool: p, expansion }))?;
        out.push(leaf);
    }
    Ok(out)
}
pub fn produce_stream(
    s: &Statement,
    originals: &[&FreshCommitment],
    messages: &[Vec<u32>],
    sink: &mut impl Sink,
) -> Result<(), String> {
    if !s.is_streaming() {
        return Err("streaming statement required".into());
    }
    let schedule = s.schedule()?; // Public admission BEFORE any fresh allocation/opening.
    if originals.len() != s.originals.len() || messages.len() != originals.len() {
        return Err("original owner inventory".into());
    }
    for ((state, message), o) in originals.iter().zip(messages).zip(&s.originals) {
        if state.public_root().commitment.root != o.root.commitment.root
            || state.public_root().variables != 15
            || message.len() > ROW
            || (!o.prefix.is_empty() && message.get(..o.prefix.len()) != Some(o.prefix.as_slice()))
        {
            return Err("ORIGINAL owner root/message/prefix inventory".into());
        }
    }
    for (i, state) in originals.iter().enumerate() {
        if schedule.consumers[i] > 0 && state.openings_used() >= 5 {
            return Err("original owner remaining opening budget".into());
        }
    }
    let mut inputs = vec![None; s.graph.input_len];
    for a in &s.anchors {
        let v = *messages[a.origin]
            .get(a.index)
            .ok_or("original anchor cell")?;
        if a.node < inputs.len() {
            if inputs[a.node].is_some_and(|x| x != v) {
                return Err("conflicting original input anchors".into());
            }
            inputs[a.node] = Some(v);
        }
    }
    let inputs = inputs
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or("missing original input anchor")?;
    let values = s.evaluate_inputs(&inputs)?;
    // Constructor correspondence is checked before consuming any original opening.
    // Independent verification below still proves every anchor cryptographically.
    for a in &s.anchors {
        if messages[a.origin].get(a.index) != Some(&values[a.node]) {
            return Err("original captured intermediate/output differs from approved Graph".into());
        }
    }
    let scratch = values
        .chunks(ROW)
        .map(|v| {
            FreshCommitment::commit(&v.iter().map(|&x| B::from(x)).collect::<Vec<_>>())
                .map_err(|_| "fresh Graph page")
        })
        .collect::<Result<Vec<_>, _>>()?;
    let roots = scratch
        .iter()
        .map(FreshCommitment::public_root)
        .collect::<Vec<_>>();
    let context = s.context(&roots)?;
    let states = originals
        .iter()
        .copied()
        .chain(scratch.iter())
        .collect::<Vec<_>>();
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
        .map(|(i, ((&state, row), &count))| {
            if count == 0 {
                Ok(None)
            } else {
                (if s.rolling_views()? {
                    Pool::new_rolling(&context, i, state, row, count)
                } else {
                    Pool::new(&context, i, state, row, count)
                })
                .map(Some)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    sink.begin(&roots)?;
    for (batch, b) in schedule.anchor_batches.iter().enumerate() {
        let owned = leaves(&b.pools, &mut pools, sink)?;
        let refs = owned.iter().map(Leaf::state).collect::<Vec<_>>();
        let roots = refs.iter().map(|s| s.public_root()).collect::<Vec<_>>();
        let (forms, ctx, mut t) =
            c::anchor_statement_approved(s, &schedule, batch, &b.pools, &roots, &context)?;
        let (claim, proof) = native::prove_multiproof(&refs, &forms, &ctx, &mut t)
            .map_err(|_| "original Graph anchor proof")?;
        if claim != E::zero() {
            return Err("nonzero original Graph anchor claim".into());
        }
        sink.emit(Event::Anchor { batch, proof })?;
    }
    for (part, keys) in schedule.arithmetic_pools.iter().enumerate() {
        let owned = leaves(keys, &mut pools, sink)?;
        let refs = owned.iter().map(Leaf::state).collect::<Vec<_>>();
        let roots = refs.iter().map(|s| s.public_root()).collect::<Vec<_>>();
        let (compiled, wires) = s.compile_packet(part, &values)?;
        compiled.check().map_err(|_| "packet constraints")?;
        let (control, control_wires) = s.compile_packet(part, &s.controls)?;
        if compiled.program != control.program || wires != control_wires {
            return Err("private-value-dependent approved Program/ports".into());
        }
        drop(control);
        let mut ports = vec![0];
        ports.extend(wires);
        let view = ports
            .iter()
            .map(|&i| compiled.witness[i])
            .collect::<Vec<_>>();
        let local = FreshCommitment::commit(&view).map_err(|_| "fresh Graph packet port view")?;
        let root = local.public_root();
        let groups = vec![("approved-graph-packet-ports".into(), ports)];
        let ctx = c::arithmetic_context(&context, part, &root, &compiled.program)?;
        let live = producer::prove_argument_packet_with_options(
            &compiled,
            &groups,
            &[&local],
            &ctx,
            &mut |stage| eprintln!("TRACE_GRAPH_STAGE {part} {stage}"),
            options(),
        )
        .map_err(|_| "Graph arithmetic production")?;
        let (_, forms, jctx, mut t) =
            c::arithmetic_statement_approved(s, &schedule, part, keys, &roots, &root, &context)?;
        let mut joined = refs;
        joined.push(&local);
        let (claim, join) = native::prove_multiproof(&joined, &forms, &jctx, &mut t)
            .map_err(|_| "Graph scratch-port join")?;
        if claim != E::zero() {
            return Err("nonzero Graph scratch-port claim".into());
        }
        sink.emit(Event::Arithmetic {
            part,
            local: root,
            proof: live.proof.clone(),
            join,
        })?;
    }
    for p in pools.iter().flatten() {
        p.finish()?;
    }
    Ok(())
}
