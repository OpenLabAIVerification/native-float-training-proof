//! Generic degree-nine sumcheck simulation, using real production SHA feedback.
use super::*;

pub(super) fn rounds(
    variables: usize,
    degree: usize,
    context: &[u8],
    claim: E,
    transcript: &mut Transcript,
    rng: &mut impl ark_std::rand::Rng,
) -> SimResult<(sc::Proof, sc::TerminalClaim)> {
    let parameters = sc::Parameters { variables, degree };
    sc::bind_statement(transcript, parameters, context, claim).map_err(|_| "sumcheck shape")?;
    let half = E::from(2u64).inverse().ok_or("odd characteristic")?;
    let mut expected = claim;
    let mut point = Vec::new();
    let mut rounds = Vec::new();
    for i in 0..variables {
        let mut c = vec![E::zero(); degree + 1];
        for value in &mut c[1..] {
            *value = E::rand(rng);
        }
        c[0] = half * (expected - c[1..].iter().copied().sum::<E>());
        let values = (0..=degree)
            .map(|x| {
                c.iter()
                    .rev()
                    .fold(E::zero(), |v, a| v * E::from(x as u64) + a)
            })
            .collect::<Vec<_>>();
        sc::absorb_round(transcript, parameters, i, &values).map_err(|_| "sumcheck round")?;
        let r = challenge_goldilocks2(transcript);
        expected = sc::interpolate(&values, r).map_err(|_| "sumcheck interpolation")?;
        point.push(r);
        rounds.push(values);
    }
    if masking::z(point[0]).is_zero() {
        return Err("public Boolean-first-coordinate abort");
    }
    Ok((
        sc::Proof { rounds },
        sc::TerminalClaim {
            point,
            value: expected,
        },
    ))
}

pub(super) fn ssa_kernel(
    simulator: &mut Simulator,
    program: &crate::adamw_ssa::Program,
    statement: &kernel::Statement,
    family: kernel::Family,
    transcript: &mut Transcript,
) -> SimResult<kernel::KernelProof> {
    let n = kernel::trace_variables(program).map_err(|_| "SSA public program")?;
    let mut proof = kernel::KernelProof {
        algebra: simulator.root(pcs::MIN_VARIABLES)?,
        additive: simulator.root(pcs::MIN_VARIABLES)?,
        mask_sum: E::zero(),
        mask_sum_open: pcs::Proof { responses: vec![] },
        sumcheck: sc::Proof { rounds: vec![] },
        masked_values: [E::zero(); 4],
        additive_at: E::zero(),
        terminal_open: pcs::Proof { responses: vec![] },
    };
    let tau =
        kernel::challenges(family, &proof, n, transcript).map_err(|_| "SSA root challenge")?;
    proof.mask_sum = E::rand(&mut simulator.pcs.rng);
    let form = masking::coefficient_form(
        &proof.additive,
        &masking::additive_basis(n, kernel::DEGREE, None).map_err(|_| "SSA mask basis")?,
    )
    .map_err(|_| "SSA mask form")?;
    proof.mask_sum_open = simulator.open(
        &[proof.additive.clone()],
        &[form],
        proof.mask_sum,
        kernel::MASK_CONTEXT,
        transcript,
    )?;
    let rho = masking::nonzero_challenge(transcript);
    let (sumcheck, out) = rounds(
        n,
        kernel::DEGREE,
        kernel::KERNEL_CONTEXT,
        rho * proof.mask_sum,
        transcript,
        &mut simulator.pcs.rng,
    )?;
    proof.sumcheck = sumcheck;
    proof.masked_values = std::array::from_fn(|_| E::rand(&mut simulator.pcs.rng));
    proof.additive_at = (out.value
        - eq_eval(&tau, &out.point)
            * kernel::evaluate(
                family,
                &proof.masked_values,
                &kernel::coefficient_values(program, &out.point),
            ))
        * rho.inverse().ok_or("SSA nonzero rho")?;
    kernel::absorb_terminals(transcript, &proof);
    let k = masking::nonzero_challenge(transcript);
    let (roots, forms) = kernel::terminal_forms(statement, family, &proof, &out.point, k)
        .map_err(|_| "SSA terminal form")?;
    proof.terminal_open = simulator.open(
        &roots,
        &forms,
        kernel::terminal_claim(&proof, k),
        kernel::AUTH_CONTEXT,
        transcript,
    )?;
    Ok(proof)
}
