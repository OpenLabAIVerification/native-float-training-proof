//! Current committed-inverse wire and byte protocols, with all PCS calls.
use super::*;
use crate::adamw::{
    adamw_committed_inverse_logup as byte, adamw_committed_inverse_wire_logup as wire,
    adamw_logup_gkr as old,
};

fn empty_wire(sim: &mut Simulator, logical: usize) -> SimResult<wire::RelationProof> {
    Ok(wire::RelationProof {
        inverse: sim.root(old::extension_variables(logical))?,
        mask: sim.root(pcs::MIN_VARIABLES)?,
        mask_sum: E::zero(),
        mask_open: pcs::Proof { responses: vec![] },
        sumcheck: sc::Proof { rounds: vec![] },
        masked_value: E::zero(),
        masked_inverse: E::zero(),
        additive_at: E::zero(),
        terminal_open: pcs::Proof { responses: vec![] },
    })
}
fn wire_relation(
    sim: &mut Simulator,
    st: &wire::Statement,
    p: &mut wire::RelationProof,
    table: bool,
    rho: E,
    alpha: E,
    transcript: &mut Transcript,
) -> SimResult<()> {
    let (nw, nr) = wire::dimensions(st).map_err(|_| "wire dimensions")?;
    let logical = if table { nw } else { nr };
    let source = if table { &st.witness } else { &st.operands };
    let tau = wire::relation_challenges(logical, table, transcript).map_err(|_| "wire tau")?;
    p.mask_sum = E::rand(&mut sim.pcs.rng);
    p.mask_open = sim.open(
        &[p.mask.clone()],
        &[wire::cube_form(logical, p).map_err(|_| "wire cube form")?],
        p.mask_sum,
        wire::MASK_CONTEXT,
        transcript,
    )?;
    let lambda = masking::nonzero_challenge(transcript);
    let (sumcheck, out) = algebra::rounds(
        logical.max(1),
        wire::DEGREE,
        wire::SUMCHECK_CONTEXT,
        lambda * p.mask_sum,
        transcript,
        &mut sim.pcs.rng,
    )?;
    p.sumcheck = sumcheck;
    p.masked_value = E::rand(&mut sim.pcs.rng);
    p.masked_inverse = E::rand(&mut sim.pcs.rng);
    let (ids, rhs) = wire::public_tables(st, table).map_err(|_| "public wire tables")?;
    let id_at =
        wire::public_at(&ids, &out.point[..logical]).map_err(|_| "public wire ID evaluation")?;
    let rhs_at =
        wire::public_at(&rhs, &out.point[..logical]).map_err(|_| "public wire count evaluation")?;
    p.additive_at = (out.value
        - eq_eval(&tau, &out.point)
            * ((alpha - rho * id_at - p.masked_value) * p.masked_inverse - rhs_at))
        * lambda.inverse().ok_or("wire lambda")?;
    wire::absorb_terminal(p, transcript);
    let k = masking::nonzero_challenge(transcript);
    let (roots, forms) =
        wire::terminal_forms(source, logical, p, &out.point, k).map_err(|_| "wire terminals")?;
    p.terminal_open = sim.open(
        &roots,
        &forms,
        wire::terminal_claim(p, k),
        wire::TERMINAL_CONTEXT,
        transcript,
    )?;
    Ok(())
}
pub(super) fn wire_proof(sim: &mut Simulator, st: &wire::Statement) -> SimResult<wire::Proof> {
    let (nw, nr) = wire::dimensions(st).map_err(|_| "wire dimensions")?;
    let mut proof = wire::Proof {
        table_variables: nw,
        query_variables: nr,
        query: empty_wire(sim, nr)?,
        table: empty_wire(sim, nw)?,
        balance_open: pcs::Proof { responses: vec![] },
    };
    let (mut transcript, rho, alpha) = wire::seed(st).map_err(|_| "wire seed")?;
    wire::bind_helpers(st, &proof, &mut transcript).map_err(|_| "wire helper order")?;
    wire_relation(
        sim,
        st,
        &mut proof.query,
        false,
        rho,
        alpha,
        &mut transcript,
    )?;
    wire_relation(sim, st, &mut proof.table, true, rho, alpha, &mut transcript)?;
    let (roots, forms) = wire::balance_forms(&proof).map_err(|_| "wire zero-balance form")?;
    proof.balance_open = sim.open(
        &roots,
        &forms,
        E::zero(),
        wire::BALANCE_CONTEXT,
        &mut transcript,
    )?;
    wire::validate_inventory(st, &proof).map_err(|_| "wire public allocation inventory")?;
    Ok(proof)
}

pub(super) fn byte_proof(sim: &mut Simulator, st: &byte::Statement) -> SimResult<byte::Proof> {
    let logical = byte::logical_variables(st).map_err(|_| "byte dimensions")?;
    let n = byte::variables(st).map_err(|_| "byte dimensions")?;
    let mut proof = byte::Proof {
        multiplicities: sim.root(pcs::MIN_VARIABLES)?,
        inverses: sim.root(old::extension_variables(logical))?,
        mask: sim.root(pcs::MIN_VARIABLES)?,
        mask_sum: E::zero(),
        mask_sum_open: pcs::Proof { responses: vec![] },
        sumcheck: sc::Proof { rounds: vec![] },
        masked_query: E::zero(),
        masked_inverse: E::zero(),
        additive_at: E::zero(),
        terminal_open: pcs::Proof { responses: vec![] },
        balance_open: pcs::Proof { responses: vec![] },
    };
    let (mut transcript, alpha) =
        byte::seed(st, &proof.multiplicities).map_err(|_| "byte alpha")?;
    let tau = byte::inverse_challenges(st, &proof, &mut transcript).map_err(|_| "byte tau")?;
    proof.mask_sum = E::rand(&mut sim.pcs.rng);
    proof.mask_sum_open = sim.open(
        &[proof.mask.clone()],
        &[byte::mask_cube_form(st, &proof).map_err(|_| "byte cube form")?],
        proof.mask_sum,
        byte::MASK_SUM_CONTEXT,
        &mut transcript,
    )?;
    let rho = masking::nonzero_challenge(&mut transcript);
    let (sumcheck, out) = algebra::rounds(
        n,
        byte::DEGREE,
        byte::SUMCHECK_CONTEXT,
        rho * proof.mask_sum,
        &mut transcript,
        &mut sim.pcs.rng,
    )?;
    proof.sumcheck = sumcheck;
    proof.masked_query = E::rand(&mut sim.pcs.rng);
    proof.masked_inverse = E::rand(&mut sim.pcs.rng);
    proof.additive_at = (out.value
        - eq_eval(&tau, &out.point)
            * ((alpha - proof.masked_query) * proof.masked_inverse - E::one()))
        * rho.inverse().ok_or("byte rho")?;
    byte::absorb_terminals(&proof, &mut transcript);
    let k = masking::nonzero_challenge(&mut transcript);
    let (roots, forms) =
        byte::terminal_forms(st, &proof, &out.point, k).map_err(|_| "byte terminal form")?;
    proof.terminal_open = sim.open(
        &roots,
        &forms,
        byte::terminal_claim(&proof, k),
        byte::TERMINAL_CONTEXT,
        &mut transcript,
    )?;
    let (roots, forms) =
        byte::balance_forms(st, &proof, alpha).map_err(|_| "byte zero-balance form")?;
    proof.balance_open = sim.open(
        &roots,
        &forms,
        E::zero(),
        byte::BALANCE_CONTEXT,
        &mut transcript,
    )?;
    byte::validate_inventory(st, &proof).map_err(|_| "byte allocation inventory")?;
    Ok(proof)
}
