//! Generic approved-Statement traversal, not a hardcoded training fixture.
//! Only verifier-owned controls compile the public Program. Actual inputs,
//! captures, source words, mask coins and native commitments are never read.
use super::*;
use crate::private_training::deepseek_trace_binding::{
    coordinator::{
        self as c, Event, ROW, Statement,
        stream_io::{Sink, Writer},
    },
    views,
};
use std::io::Write;

fn joint(
    sim: &mut Simulator,
    roots: &[Root],
    forms: &[Functional],
    context: &[u8],
    transcript: &mut Transcript,
) -> Result<pcs::multiproof::Proof, String> {
    let data = sim
        .open(roots, forms, E::zero(), context, transcript)
        .map_err(str::to_owned)?;
    Ok(pcs::multiproof::Proof {
        data,
        frontiers: sim
            .bundle
            .calls
            .last()
            .ok_or("missing simulated native frontiers")?
            .clone(),
    })
}

fn emit<W: Write>(
    sim: &mut Simulator,
    writer: &mut Writer<'_, W>,
    event: Event,
) -> Result<(), String> {
    // The exact normal Writer consumes this event through the exact normal
    // coordinator/Census. Only Merkle hashing is the explicit test oracle.
    oracle_scope::run(&mut sim.pcs.oracle, || writer.emit(event))
}

fn leaves<W: Write>(
    sim: &mut Simulator,
    keys: &[usize],
    pools: &mut [Option<views::Verifier>],
    writer: &mut Writer<'_, W>,
) -> Result<Vec<Root>, String> {
    let mut roots = Vec::new();
    for &key in keys {
        let pool = pools
            .get_mut(key)
            .and_then(Option::as_mut)
            .ok_or("approved scheduled pool")?;
        let path = pool.path(pool.next)?;
        for &node in path.iter().take(path.len() - 1) {
            if pool.plan[node]
                .children
                .iter()
                .all(|&i| pool.roots[i].is_none())
            {
                let children = pool.plan[node]
                    .children
                    .iter()
                    .map(|_| sim.root(15).map_err(str::to_owned))
                    .collect::<Result<Vec<_>, _>>()?;
                let parent = pool.roots[node].as_ref().ok_or("approved view parent")?;
                let (rs, forms, context, mut transcript) =
                    views::statement(&pool.context, key, pool.consumers, node, parent, &children)?;
                let proof = joint(sim, &rs, &forms, &context, &mut transcript)?;
                let expansion = views::Expansion {
                    node,
                    children: children.clone(),
                    proof,
                };
                emit(
                    sim,
                    writer,
                    Event::View {
                        pool: key,
                        expansion,
                    },
                )?;
                for (&slot, root) in pool.plan[node].children.iter().zip(children) {
                    pool.roots[slot] = Some(root);
                }
            }
        }
        roots.push(
            pool.roots[*path.last().ok_or("approved view path")?]
                .clone()
                .ok_or("approved view leaf")?,
        );
        pool.next += 1;
    }
    Ok(roots)
}

/// Covers Graph, Hybrid and ApprovedMachine/bundle Statements through their
/// existing polymorphic compiler and public schedule. Normal admission may
/// rebuild the fixed public controls with ApprovedMachine::evaluate. No private
/// source words or capture evaluator are supplied by this driver.
pub(super) fn simulate<W: Write>(
    sim: &mut Simulator,
    statement: &Statement,
    output: W,
) -> Result<(W, serde_json::Value), String> {
    if sim.mode != pcs::OpeningMode::Multiproof || !statement.is_streaming() || sim.poisoned {
        return Err("current approved streaming simulator profile".into());
    }
    let schedule = statement.schedule()?; // public admission before allocations
    for original in &statement.originals {
        if !sim.physical.contains(&original.root.commitment.root) {
            sim.adopt_unopened(&original.root).map_err(str::to_owned)?;
        }
    }
    let scratch = (0..statement.graph.nodes.len().div_ceil(ROW))
        .map(|_| sim.root(15).map_err(str::to_owned))
        .collect::<Result<Vec<_>, _>>()?;
    let context = statement.context(&scratch)?;
    let rolling = statement.rolling_views()?;
    let mut pools = statement
        .originals
        .iter()
        .map(|o| o.root.clone())
        .chain(scratch.iter().cloned())
        .zip(&schedule.consumers)
        .enumerate()
        .map(|(pool, (root, &count))| {
            if count == 0 {
                return Ok(None);
            }
            (if rolling {
                views::Verifier::new_rolling(&context, pool, root, count)
            } else {
                views::Verifier::new(&context, pool, root, count)
            })
            .map(Some)
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mut writer = Writer::new(statement, output)?;
    writer.begin(&scratch)?;
    for (batch, inventory) in schedule.anchor_batches.iter().enumerate() {
        let rs = leaves(sim, &inventory.pools, &mut pools, &mut writer)?;
        let (forms, ctx, mut transcript) = c::anchor_statement_approved(
            statement,
            &schedule,
            batch,
            &inventory.pools,
            &rs,
            &context,
        )?;
        let proof = joint(sim, &rs, &forms, &ctx, &mut transcript)?;
        emit(sim, &mut writer, Event::Anchor { batch, proof })?;
    }
    for (part, keys) in schedule.arithmetic_pools.iter().enumerate() {
        let mut rs = leaves(sim, keys, &mut pools, &mut writer)?;
        let (compiled, wires) = statement.compile_packet(part, &statement.controls)?;
        let mut ports = vec![0];
        ports.extend(wires);
        let local = sim.root(15).map_err(str::to_owned)?;
        let groups = vec![("approved-graph-packet-ports".to_owned(), ports)];
        let ctx = c::arithmetic_context(&context, part, &local, &compiled.program)?;
        let proof = packet::simulate(
            sim,
            &compiled.program,
            &groups,
            &[local.clone()],
            &ctx,
            crate::private_training::deepseek_trace_binding::options(),
        )
        .map_err(str::to_owned)?;
        let (_, forms, jctx, mut transcript) = c::arithmetic_statement_approved(
            statement, &schedule, part, keys, &rs, &local, &context,
        )?;
        rs.push(local.clone());
        let join = joint(sim, &rs, &forms, &jctx, &mut transcript)?;
        emit(
            sim,
            &mut writer,
            Event::Arithmetic {
                part,
                local,
                proof,
                join,
            },
        )?;
    }
    for pool in pools.iter().flatten() {
        pool.finish()?;
    }
    oracle_scope::run(&mut sim.pcs.oracle, || writer.finish())
}

pub(super) fn verify<R: std::io::Read>(
    sim: &mut Simulator,
    statement: &Statement,
    input: R,
) -> Result<serde_json::Value, String> {
    oracle_scope::run(&mut sim.pcs.oracle, || {
        c::stream_io::verify_reader(statement, input)
    })
}
