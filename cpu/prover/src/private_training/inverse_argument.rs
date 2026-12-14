//! Explicit generic arithmetic prover using committed-inverse byte and wire lookups.
use crate::{
    adamw_native_private_pcs::{self as pcs, FreshCommitment},
    adamw_ssa_gkr::{self as kernel, LiveWitness},
    goldilocks::{Goldilocks as B, Goldilocks2 as E},
    transcript::Transcript,
};
use ark_ff::Zero;
use shared::{ArithmeticChunk, Proof};
use zkml_reduction::private_training::{
    argument::{self as original, Error},
    arithmetic::Circuit,
    inverse_argument as shared, step_layout as layout,
};
pub struct LiveProof {
    pub proof: Proof,
    pub witness: LiveWitness,
    pub ports: FreshCommitment,
    pub(super) _extra_operands: Vec<FreshCommitment>,
    pub(super) _byte_queries: Option<FreshCommitment>,
}
fn progress(stage: &str) {
    if std::env::var_os("PRIVATE_GKR_PROGRESS").is_some() {
        eprintln!("PRIVATE_GKR_STAGE {stage}")
    }
}
pub fn prove_with_backend(
    circuit: &Circuit,
    groups: &[(String, Vec<usize>)],
    states: &[&FreshCommitment],
    context: &[u8],
    observer: &mut impl FnMut(&'static str),
    backend: &mut pcs::ProverBackend,
) -> Result<LiveProof, Error> {
    prove_with_backend_and_execution(
        circuit,
        groups,
        states,
        context,
        observer,
        backend,
        crate::adamw_native_private_sumcheck::inverse::InverseProverExecution::Prepared,
    )
}
pub fn prove_with_backend_and_execution(
    circuit: &Circuit,
    groups: &[(String, Vec<usize>)],
    states: &[&FreshCommitment],
    context: &[u8],
    observer: &mut impl FnMut(&'static str),
    backend: &mut pcs::ProverBackend,
    execution: crate::adamw_native_private_sumcheck::inverse::InverseProverExecution,
) -> Result<LiveProof, Error> {
    let backend_start = backend.call_count();
    observer("proof-construction");
    circuit.check().map_err(|_| Error::Program)?;
    if states.len() != groups.len() {
        return Err(Error::Shape);
    }
    let program = &circuit.program;
    let values = &circuit.witness;
    let chunks = original::program_chunks(program)?;
    let all_groups = original::approved_groups(program, groups)?;
    let l = layout::plan(program.wires, &all_groups).map_err(|_| Error::Ports)?;
    let port_values = layout::values(&l, values).map_err(|_| Error::Ports)?;
    let ports = backend
        .commit(&port_values)
        .map_err(|_| Error::Commitment)?;
    progress("primary-arithmetic-kernel");
    let (arithmetic_statement, arithmetic, witness) = kernel::prove_with_backend_and_execution(
        &chunks[0],
        values,
        &original::chunk_context(program, groups, context, 0)?,
        backend,
        execution,
    )
    .map_err(|_| Error::Kernel)?;
    let wire_st = original::wire_statement(
        program,
        &chunks[0],
        &l,
        &arithmetic_statement,
        &ports.public_root(),
    )?;
    let operands = kernel::operand_values(&chunks[0], values).map_err(|_| Error::Wiring)?;
    progress("primary-wire-logup");
    let wire_reads =
        crate::adamw::adamw_committed_inverse_wire_logup::prove_with_backend_and_execution(
            &wire_st,
            values,
            &operands,
            &witness.witness,
            &witness.operands,
            backend,
            execution,
        )
        .map_err(|_| Error::Wiring)?;
    drop(operands);
    let mut extra = Vec::new();
    let mut extra_states = Vec::new();
    for (index, chunk) in chunks.iter().enumerate().skip(1) {
        progress("shared-witness-arithmetic-kernel");
        let (statement, arithmetic, operand_state) =
            kernel::prove_shared_witness_with_backend_and_execution(
                chunk,
                values,
                &original::chunk_context(program, groups, context, index)?,
                &witness.witness,
                backend,
                execution,
            )
            .map_err(|_| Error::Kernel)?;
        let operands = kernel::operand_values(chunk, values).map_err(|_| Error::Wiring)?;
        let wire_st =
            original::wire_statement(program, chunk, &l, &statement, &ports.public_root())?;
        progress("shared-witness-wire-logup");
        let wire_reads =
            crate::adamw::adamw_committed_inverse_wire_logup::prove_with_backend_and_execution(
                &wire_st,
                values,
                &operands,
                &witness.witness,
                &operand_state,
                backend,
                execution,
            )
            .map_err(|_| Error::Wiring)?;
        extra.push(ArithmeticChunk {
            statement,
            arithmetic,
            wire_reads,
        });
        extra_states.push(operand_state);
    }
    progress("boundary-port-logup");
    let port_st =
        original::port_statement(program, &l, &arithmetic_statement, &ports.public_root())?;
    let port_reads =
        crate::adamw::adamw_committed_inverse_wire_logup::prove_with_backend_and_execution(
            &port_st,
            values,
            &port_values,
            &witness.witness,
            &ports,
            backend,
            execution,
        )
        .map_err(|_| Error::Ports)?;
    let byte_state = if program.byte_queries.is_empty() {
        None
    } else {
        let mut bv: Vec<B> = program.byte_queries.iter().map(|&w| values[w]).collect();
        bv.resize(bv.len().max(2).next_power_of_two(), B::zero());
        Some(backend.commit(&bv).map_err(|_| Error::Commitment)?)
    };
    let byte_queries = byte_state.as_ref().map(FreshCommitment::public_root);
    let target_roots = states.iter().map(|s| s.public_root()).collect::<Vec<_>>();
    let all_targets = original::all_targets(&target_roots, byte_queries.as_ref());
    let mut available = vec![&ports];
    available.extend_from_slice(states);
    available.extend(byte_state.iter());
    let mut joins = Vec::new();
    progress("tensor-boundary-joins");
    for batch in 0..layout::batch_count(&l).map_err(|_| Error::Shape)? {
        let mut tr = Transcript::new(original::BOUNDARY_DOMAIN);
        let (z, k) = layout::bind_and_challenges(
            &l,
            &ports.public_root(),
            &all_targets,
            program.digest(),
            context,
            batch,
            &mut tr,
        )
        .map_err(|_| Error::Shape)?;
        let (roots, forms) =
            layout::joint_forms(&l, &ports.public_root(), &all_targets, batch, &z, k)
                .map_err(|_| Error::Shape)?;
        let chosen = roots
            .iter()
            .map(|r| {
                available
                    .iter()
                    .copied()
                    .find(|s| zkml_reduction::adamw_ssa_gkr::same_root(r, &s.public_root()))
                    .ok_or(Error::Join)
            })
            .collect::<Result<Vec<_>, _>>()?;
        let (claim, proof) = backend
            .open(
                &chosen,
                &forms,
                b"private-training-gkr-boundary-equality",
                &mut tr,
            )
            .map_err(|_| Error::Join)?;
        if claim != E::zero() {
            return Err(Error::Join);
        }
        joins.push(proof);
    }
    let bytes = if let Some(state) = &byte_state {
        let st = original::byte_statement(
            program,
            &l,
            &arithmetic_statement,
            &ports.public_root(),
            &state.public_root(),
        )?;
        let mut bv: Vec<B> = program.byte_queries.iter().map(|&w| values[w]).collect();
        bv.resize(st.queries, B::zero());
        Some(
            crate::adamw::adamw_committed_inverse_logup::prove_with_backend_and_execution(
                &st, &bv, state, backend, execution,
            )
            .map_err(|_| Error::Bytes)?,
        )
    } else {
        None
    };
    let proof = Proof {
        arithmetic_statement,
        arithmetic,
        wire_reads,
        extra,
        ports: ports.public_root(),
        port_reads,
        joins,
        byte_queries,
        bytes,
    };
    progress("complete-independent-verifier");
    observer("internal-argument-verification");
    let mut checker = backend
        .verifier_since(backend_start)
        .map_err(|_| Error::Commitment)?;
    shared::verify_with_backend(
        program,
        groups,
        &target_roots,
        context,
        &proof,
        &mut checker,
    )?;
    checker.finish().map_err(|_| Error::Commitment)?;
    observer("argument-return");
    Ok(LiveProof {
        proof,
        witness,
        ports,
        _extra_operands: extra_states,
        _byte_queries: byte_state,
    })
}
