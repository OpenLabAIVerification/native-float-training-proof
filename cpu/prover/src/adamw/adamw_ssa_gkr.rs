//! Native masked prover for typed SSA arithmetic, without an R1CS frontend.
//! The caller composes the verifier-owned operand-read and byte LogUp proofs.
use crate::adamw_native_private_pcs::{self as native, FreshCommitment};
use crate::adamw_native_private_sumcheck::inverse::InverseProverExecution;
use crate::adamw_native_private_sumcheck::{AdditiveMask, OperandMaskCache, prove_folded};
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, eq_weights, lift};
use crate::transcript::Transcript;
use ark_ff::{One, UniformRand, Zero};
use ark_std::rand::SeedableRng;
use shared::masking;
pub use zkml_reduction::adamw::adamw_ssa_gkr::{
    self as shared, Error, Family, KernelProof, Proof, Statement, canonical_reads, operand_values,
};
use zkml_reduction::adamw_gkr_encoding::extension_coefficients as packed;
use zkml_reduction::adamw_native_private_pcs::{self as pcs, Root};
use zkml_reduction::adamw_native_sumcheck::{Parameters, Proof as SumcheckProof};
use zkml_reduction::adamw_ssa::Program;

/// Retained fresh states are consumed by the enclosing read and boundary
/// authentication. Kernel use alone spends witness=1, operands=2 openings.
pub struct LiveWitness {
    pub witness: FreshCommitment,
    pub operands: FreshCommitment,
}
fn entropy() -> Result<ark_std::rand::rngs::StdRng, Error> {
    let mut seed = [0; 32];
    getrandom::getrandom(&mut seed).map_err(|_| Error::Entropy)?;
    Ok(ark_std::rand::rngs::StdRng::from_seed(seed))
}
fn opening_error(e: pcs::Error) -> Error {
    if e == pcs::Error::OpeningBudget {
        Error::OpeningBudget
    } else {
        Error::Opening
    }
}
fn commit_extension(
    values: &[E],
    backend: &native::ProverBackend,
) -> Result<FreshCommitment, Error> {
    let msg = packed::pack(values, 1 << (pcs::MIN_VARIABLES - 1)).map_err(|_| Error::Shape)?;
    backend.commit(&msg).map_err(|_| Error::Commitment)
}
fn fresh_additive(n: usize, rng: &mut impl ark_std::rand::Rng) -> AdditiveMask {
    AdditiveMask {
        constant: E::rand(rng),
        coefficients: (0..n)
            .map(|_| (0..=shared::DEGREE).map(|_| E::rand(rng)).collect())
            .collect(),
    }
}
fn scaled(g: &AdditiveMask, s: E) -> AdditiveMask {
    AdditiveMask {
        constant: g.constant * s,
        coefficients: g
            .coefficients
            .iter()
            .map(|v| v.iter().map(|a| *a * s).collect())
            .collect(),
    }
}
fn coefficient(c: &[E], i: usize, x: E) -> E {
    c[3 * i] + x * (c[3 * i + 1] + x * c[3 * i + 2])
}
fn empty_kernel(algebra: Root, additive: Root) -> KernelProof {
    KernelProof {
        algebra,
        additive,
        mask_sum: E::zero(),
        mask_sum_open: pcs::Proof { responses: vec![] },
        sumcheck: SumcheckProof { rounds: vec![] },
        masked_values: [E::zero(); 4],
        additive_at: E::zero(),
        terminal_open: pcs::Proof { responses: vec![] },
    }
}
fn prove_kernel(
    program: &Program,
    st: &Statement,
    family: Family,
    operands: &[B],
    state: &FreshCommitment,
    t: &mut Transcript,
    backend: &mut native::ProverBackend,
    execution: InverseProverExecution,
) -> Result<KernelProof, Error> {
    let n = shared::trace_variables(program)?;
    let length = 1usize << n;
    if operands.len() != 8 * length || !shared::same_root(&st.operands, &state.public_root()) {
        return Err(Error::Shape);
    }
    let offset = match family {
        Family::Linear => 0,
        Family::Mul => 4 * length,
    };
    let mut inputs: Vec<Vec<E>> = (0..4)
        .map(|i| {
            operands[offset + i * length..offset + (i + 1) * length]
                .iter()
                .copied()
                .map(lift)
                .collect()
        })
        .collect();
    let mut rng = entropy()?;
    let coefficients: Vec<E> = (0..shared::MASK_COEFFICIENTS)
        .map(|_| E::rand(&mut rng))
        .collect();
    let algebra = commit_extension(&coefficients, backend)?;
    let g = fresh_additive(n, &mut rng);
    let gc: Vec<E> = std::iter::once(g.constant)
        .chain(g.coefficients.iter().flatten().copied())
        .collect();
    let additive = commit_extension(&gc, backend)?;
    let mut p = empty_kernel(algebra.public_root(), additive.public_root());
    let tau = shared::challenges(family, &p, n, t)?;
    let mask_form = masking::coefficient_form(
        &p.additive,
        &masking::additive_basis(n, shared::DEGREE, None)?,
    )?;
    let (sum, sum_open) = backend
        .open(&[&additive], &[mask_form], shared::MASK_CONTEXT, t)
        .map_err(opening_error)?;
    if sum != g.boolean_cube_sum().map_err(|_| Error::Sumcheck)? {
        return Err(Error::Terminal);
    }
    p.mask_sum = sum;
    p.mask_sum_open = sum_open;
    let rho = masking::nonzero_challenge(t);
    inputs.extend(shared::coefficients(program, n));
    inputs.push(eq_weights(&tau));
    let parameters = Parameters {
        variables: n,
        degree: shared::DEGREE,
    };
    let scaled_mask = scaled(&g, rho);
    let (sumcheck, out, evaluations): (_, _, [E; 4]) = match execution {
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        InverseProverExecution::Cuda => {
            use crate::adamw_native_private_sumcheck::cuda;
            let (proof, terminal, final_values) = cuda::prove(
                rho * sum,
                parameters,
                shared::KERNEL_CONTEXT,
                t,
                inputs,
                &scaled_mask,
                cuda::Relation::Arithmetic(family),
                &coefficients,
            )
            .map_err(|_| Error::Sumcheck)?;
            (proof, terminal, std::array::from_fn(|i| final_values[i]))
        }
        _ => {
            let tables = inputs[..4].to_vec();
            let mut operand_masks =
                OperandMaskCache::<4>::new(&coefficients).ok_or(Error::Shape)?;
            let (proof, terminal) = prove_folded(
                rho * sum,
                parameters,
                shared::KERNEL_CONTEXT,
                t,
                inputs,
                &scaled_mask,
                |v, x, _| {
                    let offsets = operand_masks.at(x);
                    let masked = std::array::from_fn(|i| v[i] + offsets[i]);
                    v[7] * shared::evaluate(family, &masked, &[v[4], v[5], v[6]])
                },
            )
            .map_err(|_| Error::Sumcheck)?;
            let values = std::array::from_fn(|i| {
                crate::sumcheck_ext::eval_ext_mle(&tables[i], &terminal.point)
            });
            (proof, terminal, values)
        }
    };
    if masking::z(out.point[0]).is_zero() {
        return Err(Error::DegenerateChallenge);
    }
    p.sumcheck = sumcheck;
    for (i, evaluation) in evaluations.into_iter().enumerate() {
        p.masked_values[i] =
            evaluation + masking::z(out.point[0]) * coefficient(&coefficients, i, out.point[0]);
    }
    p.additive_at = g.evaluate(&out.point).map_err(|_| Error::Sumcheck)?;
    shared::absorb_terminals(t, &p);
    let k = masking::nonzero_challenge(t);
    let (roots, forms) = shared::terminal_forms(st, family, &p, &out.point, k)?;
    let states = [state, &algebra, &additive];
    if roots
        .iter()
        .zip(states)
        .any(|(root, state)| !shared::same_root(root, &state.public_root()))
    {
        return Err(Error::Commitment);
    }
    let (claim, opening) = backend
        .open(&states, &forms, shared::AUTH_CONTEXT, t)
        .map_err(opening_error)?;
    if claim != shared::terminal_claim(&p, k) {
        return Err(Error::Terminal);
    }
    p.terminal_open = opening;
    Ok(p)
}
/// Prove arithmetic for the independently approved Program and retain its
/// committed witness/operand states for mandatory read/boundary composition.
/// No plaintext values, ordinary evaluation claims or witness export is sent.
pub fn prove(
    program: &Program,
    values: &[B],
    context: &[u8],
) -> Result<(Statement, Proof, LiveWitness), Error> {
    let mut backend = native::ProverBackend::new(pcs::OpeningMode::Paths);
    let result = prove_with_backend(program, values, context, &mut backend)?;
    backend.finish().map_err(opening_error)?;
    Ok(result)
}
pub fn prove_with_backend(
    program: &Program,
    values: &[B],
    context: &[u8],
    backend: &mut native::ProverBackend,
) -> Result<(Statement, Proof, LiveWitness), Error> {
    prove_with_backend_and_execution(
        program,
        values,
        context,
        backend,
        InverseProverExecution::Prepared,
    )
}

pub(crate) fn prove_with_backend_and_execution(
    program: &Program,
    values: &[B],
    context: &[u8],
    backend: &mut native::ProverBackend,
    execution: InverseProverExecution,
) -> Result<(Statement, Proof, LiveWitness), Error> {
    shared::trace_variables(program)?;
    program.check(values).map_err(|_| Error::Unsatisfied)?;
    let operand_values = shared::operand_values(program, values)?;
    let witness = backend.commit(values).map_err(|_| Error::Commitment)?;
    let operands = backend
        .commit(&operand_values)
        .map_err(|_| Error::Commitment)?;
    let st = Statement {
        shape_sha256: program.digest(),
        context: context.to_vec(),
        witness: witness.public_root(),
        operands: operands.public_root(),
        wires: program.wires,
        operations: program.linear.len() + program.mul.len(),
    };
    let mut t = shared::seed(program, &st)?;
    let (claim, constant) = backend
        .open(
            &[&witness],
            &[shared::constant_form(&st)?],
            shared::CONSTANT_CONTEXT,
            &mut t,
        )
        .map_err(opening_error)?;
    if claim != E::one() {
        return Err(Error::Terminal);
    }
    let linear = prove_kernel(
        program,
        &st,
        Family::Linear,
        &operand_values,
        &operands,
        &mut t,
        backend,
        execution,
    )?;
    let mul = prove_kernel(
        program,
        &st,
        Family::Mul,
        &operand_values,
        &operands,
        &mut t,
        backend,
        execution,
    )?;
    if witness.openings_used() != 1 || operands.openings_used() != 2 {
        return Err(Error::OpeningBudget);
    }
    Ok((
        st,
        Proof {
            constant,
            linear,
            mul,
        },
        LiveWitness { witness, operands },
    ))
}

/// Prove a bounded arithmetic chunk using an already committed common witness.
/// No new witness is committed or opened here. The caller MUST compose the
/// canonical operand-read argument and primary constant-wire authentication;
/// the returned packet deliberately has no constant opening.
pub fn prove_shared_witness(
    program: &Program,
    values: &[B],
    context: &[u8],
    witness: &FreshCommitment,
) -> Result<(Statement, Proof, FreshCommitment), Error> {
    let mut backend = native::ProverBackend::new(pcs::OpeningMode::Paths);
    let result =
        prove_shared_witness_with_backend(program, values, context, witness, &mut backend)?;
    backend.finish().map_err(opening_error)?;
    Ok(result)
}
pub fn prove_shared_witness_with_backend(
    program: &Program,
    values: &[B],
    context: &[u8],
    witness: &FreshCommitment,
    backend: &mut native::ProverBackend,
) -> Result<(Statement, Proof, FreshCommitment), Error> {
    prove_shared_witness_with_backend_and_execution(
        program,
        values,
        context,
        witness,
        backend,
        InverseProverExecution::Prepared,
    )
}

pub(crate) fn prove_shared_witness_with_backend_and_execution(
    program: &Program,
    values: &[B],
    context: &[u8],
    witness: &FreshCommitment,
    backend: &mut native::ProverBackend,
    execution: InverseProverExecution,
) -> Result<(Statement, Proof, FreshCommitment), Error> {
    shared::trace_variables(program)?;
    program.check(values).map_err(|_| Error::Unsatisfied)?;
    let operand_values = shared::operand_values(program, values)?;
    let before = witness.openings_used();
    let operands = backend
        .commit(&operand_values)
        .map_err(|_| Error::Commitment)?;
    let st = Statement {
        shape_sha256: program.digest(),
        context: context.to_vec(),
        witness: witness.public_root(),
        operands: operands.public_root(),
        wires: program.wires,
        operations: program.linear.len() + program.mul.len(),
    };
    let mut t = shared::seed_shared_witness(program, &st)?;
    let linear = prove_kernel(
        program,
        &st,
        Family::Linear,
        &operand_values,
        &operands,
        &mut t,
        backend,
        execution,
    )?;
    let mul = prove_kernel(
        program,
        &st,
        Family::Mul,
        &operand_values,
        &operands,
        &mut t,
        backend,
        execution,
    )?;
    if witness.openings_used() != before || operands.openings_used() != 2 {
        return Err(Error::OpeningBudget);
    }
    Ok((
        st,
        Proof {
            constant: pcs::Proof { responses: vec![] },
            linear,
            mul,
        },
        operands,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use zkml_reduction::adamw_ssa::{LinearGate, MulGate};
    #[test]
    fn host_schedule_uses_actual_operands_and_dummy_one() {
        let program = Program {
            wires: 4,
            linear: vec![
                LinearGate {
                    left: 0,
                    right: 0,
                    out: 1,
                    ca: B::zero(),
                    cb: B::zero(),
                    constant: B::zero(),
                },
                LinearGate {
                    left: 2,
                    right: 0,
                    out: 3,
                    ca: B::from(2u64),
                    cb: B::zero(),
                    constant: B::one(),
                },
            ],
            mul: vec![MulGate {
                left: 0,
                right: 2,
                out: 2,
            }],
            byte_queries: vec![2],
        };
        let witness = [B::one(), B::zero(), B::from(3u64), B::from(7u64)];
        program.check(&witness).unwrap();
        let reads = canonical_reads(&program).unwrap();
        let values = operand_values(&program, &witness).unwrap();
        let n = shared::trace_variables(&program).unwrap();
        assert_eq!(values.len(), 8 << n);
        assert_eq!(values[1], B::from(3u64));
        assert_eq!(values[(2 << n) + 1], B::from(7u64));
        assert_eq!(values[3 << n], B::one());
        assert!(values.iter().zip(reads).all(|(v, i)| *v == witness[i]));
    }
    #[test]
    fn rejects_invalid_program_before_any_commitment() {
        let p = Program::empty(2);
        assert!(matches!(
            prove(&p, &[B::one(), B::zero()], b"test"),
            Err(Error::Shape)
        ));
    }
    #[test]
    #[ignore = "real native masked SSA kernel; run only as the sole proof job"]
    fn real_scalar_kernel_roundtrip_and_altered_claim_rejection() {
        let program = Program {
            wires: 6,
            linear: vec![
                LinearGate {
                    left: 0,
                    right: 0,
                    out: 1,
                    ca: B::zero(),
                    cb: B::zero(),
                    constant: B::zero(),
                },
                LinearGate {
                    left: 2,
                    right: 3,
                    out: 4,
                    ca: B::one(),
                    cb: B::one(),
                    constant: B::zero(),
                },
            ],
            mul: vec![MulGate {
                left: 2,
                right: 3,
                out: 5,
            }],
            byte_queries: vec![],
        };
        let witness = [
            B::one(),
            B::zero(),
            B::from(2u64),
            B::from(3u64),
            B::from(5u64),
            B::from(6u64),
        ];
        let started = std::time::Instant::now();
        let (st, proof, live) =
            prove(&program, &witness, b"scalar-SSA-kernel-real-proof-v1").unwrap();
        let proving_seconds = started.elapsed().as_secs_f64();
        let started = std::time::Instant::now();
        shared::verify(&program, &st, &proof).unwrap();
        let verification_seconds = started.elapsed().as_secs_f64();
        let bytes = shared::to_bytes(&proof);
        let decoded = shared::from_bytes(&program, &bytes).unwrap();
        shared::verify(&program, &st, &decoded).unwrap();
        let st_bytes = shared::statement_to_bytes(&st);
        let decoded_st = shared::statement_from_bytes(&program, &st_bytes).unwrap();
        shared::verify(&program, &decoded_st, &decoded).unwrap();
        let mut altered = st.clone();
        altered.context.push(1);
        assert!(shared::verify(&program, &altered, &proof).is_err());
        let mut altered = proof.clone();
        altered.linear.masked_values[0] += E::one();
        assert!(shared::verify(&program, &st, &altered).is_err());
        let mut altered = proof.clone();
        altered.mul.mask_sum += E::one();
        assert!(shared::verify(&program, &st, &altered).is_err());
        let mut altered = proof.clone();
        altered.linear.sumcheck.rounds[0][0] += E::one();
        assert!(shared::verify(&program, &st, &altered).is_err());
        let mut altered_program = program.clone();
        altered_program.linear[1].ca = B::from(2u64);
        assert!(shared::verify(&altered_program, &st, &proof).is_err());
        assert_eq!(live.witness.openings_used(), 1);
        assert_eq!(live.operands.openings_used(), 2);
        println!(
            "scalar SSA kernel bytes={} prove_seconds={} verify_seconds={} rejections=5 witness_openings=1 operand_openings=2",
            bytes.len(),
            proving_seconds,
            verification_seconds
        );
        if let Ok(path) = std::env::var("ADAMW_SSA_KERNEL_OUT") {
            let path = std::path::Path::new(&path);
            std::fs::create_dir_all(path).unwrap();
            std::fs::write(path.join("kernel.proof"), &bytes).unwrap();
            std::fs::write(path.join("kernel.statement"), &st_bytes).unwrap();
            std::fs::write(path.join("kernel.json"), format!(
                "{{\"scope\":\"typed SSA arithmetic kernel only; read authentication and byte proofs excluded\",\"proof_bytes\":{},\"proving_seconds\":{},\"verification_seconds\":{},\"altered_claim_rejections\":5,\"witness_openings\":1,\"operand_openings\":2}}\n",
                bytes.len(), proving_seconds, verification_seconds)).unwrap();
        }
        // This test checks the arithmetic kernel only: read authentication and
        // byte membership are mandatory separate proofs in the final wrapper.
    }
}
