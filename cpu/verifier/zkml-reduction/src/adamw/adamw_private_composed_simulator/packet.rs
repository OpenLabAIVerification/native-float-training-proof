//! Full current generic packet: SSA + both indexed lookups + boundary joins
//! + optional inverse-byte lookup. No witness/capture parameter exists.
use super::*;
use crate::{
    adamw_ssa::Program,
    private_training::{
        argument as common, inverse_argument as argument, step_layout as layout,
        tiny_transformer_package::codec::{ArgumentPacket, ProofOptions},
    },
};

fn arithmetic(
    sim: &mut Simulator,
    program: &Program,
    witness: &Root,
    context: &[u8],
    shared: bool,
) -> SimResult<(kernel::Statement, kernel::Proof)> {
    let n = kernel::trace_variables(program).map_err(|_| "SSA program shape")?;
    let statement = kernel::Statement {
        shape_sha256: program.digest(),
        context: context.to_vec(),
        witness: witness.clone(),
        operands: sim.root((n + 3).max(pcs::MIN_VARIABLES))?,
        wires: program.wires,
        operations: program.linear.len() + program.mul.len(),
    };
    let mut transcript = if shared {
        kernel::seed_shared_witness(program, &statement)
    } else {
        kernel::seed(program, &statement)
    }
    .map_err(|_| "SSA statement seed")?;
    let constant = if shared {
        pcs::Proof { responses: vec![] }
    } else {
        sim.open(
            &[witness.clone()],
            &[kernel::constant_form(&statement).map_err(|_| "constant form")?],
            E::one(),
            kernel::CONSTANT_CONTEXT,
            &mut transcript,
        )?
    };
    let linear = algebra::ssa_kernel(
        sim,
        program,
        &statement,
        kernel::Family::Linear,
        &mut transcript,
    )?;
    let mul = algebra::ssa_kernel(
        sim,
        program,
        &statement,
        kernel::Family::Mul,
        &mut transcript,
    )?;
    Ok((
        statement,
        kernel::Proof {
            constant,
            linear,
            mul,
        },
    ))
}

pub(super) fn simulate(
    sim: &mut Simulator,
    program: &Program,
    groups: &[(String, Vec<usize>)],
    targets: &[Root],
    context: &[u8],
    options: ProofOptions,
) -> SimResult<ArgumentPacket> {
    if sim.poisoned
        || targets.len() != groups.len()
        || options.native_opening_mode != sim.mode
        || options.lookup_profile != common::LookupProfile::CommittedInverseV1
    {
        return Err("simulator approved fixed profile/targets");
    }
    options.validate().map_err(|_| "approved packet options")?;
    let chunks = common::program_chunks(program).map_err(|_| "approved program chunks")?;
    let all_groups =
        common::approved_groups(program, groups).map_err(|_| "approved program groups")?;
    let ports_layout =
        layout::plan(program.wires, &all_groups).map_err(|_| "approved port layout")?;
    let ports = sim.root(ports_layout.variables)?;
    let witness = sim.root(
        (program.wires.max(2).next_power_of_two().trailing_zeros() as usize)
            .max(pcs::MIN_VARIABLES),
    )?;
    let first = sim.bundle.calls.len();
    let (statement, proof) = arithmetic(
        sim,
        &chunks[0],
        &witness,
        &common::chunk_context(program, groups, context, 0).map_err(|_| "arithmetic context")?,
        false,
    )?;
    let reads = inverse::wire_proof(
        sim,
        &common::wire_statement(program, &chunks[0], &ports_layout, &statement, &ports)
            .map_err(|_| "wire statement")?,
    )?;
    let mut extra = Vec::new();
    for (i, chunk) in chunks.iter().enumerate().skip(1) {
        let (st, p) = arithmetic(
            sim,
            chunk,
            &witness,
            &common::chunk_context(program, groups, context, i)
                .map_err(|_| "shared arithmetic context")?,
            true,
        )?;
        let wire_reads = inverse::wire_proof(
            sim,
            &common::wire_statement(program, chunk, &ports_layout, &st, &ports)
                .map_err(|_| "shared wire statement")?,
        )?;
        extra.push(argument::ArithmeticChunk {
            statement: st,
            arithmetic: p,
            wire_reads,
        });
    }
    let port_reads = inverse::wire_proof(
        sim,
        &common::port_statement(program, &ports_layout, &statement, &ports)
            .map_err(|_| "port statement")?,
    )?;
    let byte_queries = if program.byte_queries.is_empty() {
        None
    } else {
        let n = program
            .byte_queries
            .len()
            .max(2)
            .next_power_of_two()
            .trailing_zeros() as usize;
        Some(sim.root(n.max(pcs::MIN_VARIABLES))?)
    };
    let target_roots = common::all_targets(targets, byte_queries.as_ref());
    let mut joins = Vec::new();
    for batch in 0..layout::batch_count(&ports_layout).map_err(|_| "port batches")? {
        let mut transcript = Transcript::new(common::BOUNDARY_DOMAIN);
        let (z, k) = layout::bind_and_challenges(
            &ports_layout,
            &ports,
            &target_roots,
            program.digest(),
            context,
            batch,
            &mut transcript,
        )
        .map_err(|_| "boundary challenges")?;
        let (roots, forms) =
            layout::joint_forms(&ports_layout, &ports, &target_roots, batch, &z, k)
                .map_err(|_| "boundary forms")?;
        joins.push(sim.open(
            &roots,
            &forms,
            E::zero(),
            b"private-training-gkr-boundary-equality",
            &mut transcript,
        )?);
    }
    let bytes = if let Some(root) = &byte_queries {
        Some(inverse::byte_proof(
            sim,
            &common::byte_statement(program, &ports_layout, &statement, &ports, root)
                .map_err(|_| "byte statement")?,
        )?)
    } else {
        None
    };
    let data = argument::Proof {
        arithmetic_statement: statement,
        arithmetic: proof,
        wire_reads: reads,
        extra,
        ports,
        port_reads,
        joins,
        byte_queries,
        bytes,
    };
    argument::validate_inventory(&data, targets)
        .map_err(|_| "complete packet physical inventory")?;
    Ok(ArgumentPacket {
        data: common::ProfiledProof::CommittedInverse(data),
        native_frontiers: pcs::OpeningBundle {
            calls: sim.bundle.calls[first..].to_vec(),
        },
    })
}

pub(super) fn verify(
    sim: &mut Simulator,
    program: &Program,
    groups: &[(String, Vec<usize>)],
    targets: &[Root],
    context: &[u8],
    packet: &ArgumentPacket,
    options: ProofOptions,
) -> SimResult<()> {
    let mut backend = pcs::VerifierBackend::in_programmable_merkle_model(
        options.native_opening_mode,
        &packet.native_frontiers,
        &mut sim.pcs.oracle,
    )
    .map_err(|_| "test-only verifier setup")?;
    common::verify_profiled_with_backend(
        program,
        groups,
        targets,
        context,
        &packet.data,
        options.lookup_profile,
        &mut backend,
    )
    .map_err(|_| "production packet verification in ROM model")?;
    backend
        .finish()
        .map_err(|_| "exact native-call bundle consumption")
}
