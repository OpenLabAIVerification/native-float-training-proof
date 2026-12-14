//! Executable public-input-only simulation of ONE isolated SSA outer layer.
//!
//! Inputs are public post-mask-sum-PCS boundary data, including G_sum and the
//! SHA byte prefix. The native PCS calls themselves are NOT simulated here.
//! Opaque root labels are comparison-game labels, not honestly committed roots.
//! Empty PCS fields below are adapters to exported algebra helpers ONLY: no
//! KernelProof is exported, serialized or submitted as an authenticated proof.
//! This is neither a full234-event simulator nor an arbitrary-history theorem.
use ark_ff::{Field, One, PrimeField, UniformRand, Zero};
use ark_std::rand::{SeedableRng, rngs::StdRng};
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{io::Write, path::Path, time::Instant};
use zkml_proto::adamw_native_private_sumcheck::{AdditiveMask, prove_folded};
use zkml_reduction::{
    adamw_gkr_encoding::extension_coefficients as packed,
    adamw_native_private_pcs::{self as pcs, Functional, Root},
    adamw_native_sumcheck as sc,
    adamw_ssa::{LinearGate, MulGate, Program},
    adamw_ssa_gkr::{self as shared, Family, KernelProof, Statement, masking},
    goldilocks::{
        Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2, eq_eval, eq_weights, lift,
    },
    hash_pcs::LigeroCommitment,
    transcript::Transcript,
};

/// Every field is public. No witness, operand table, R/G coefficient, native
/// message, commitment pad or opening nonce can be passed to the simulator.
struct PublicBoundary {
    program: Program,
    family: Family,
    statement: Statement,
    algebra: Root,
    additive: Root,
    tau: Vec<E>,
    rho: E,
    mask_sum: E,
    sha_prefix: Vec<u8>,
}
#[derive(Clone)]
struct LayerView {
    sumcheck: sc::Proof,
    masked_values: [E; 4],
    additive_at: E,
}
#[derive(Debug, PartialEq, Eq)]
enum LayerError {
    Shape,
    ZeroRho,
    BooleanFirstChallenge,
    Sumcheck(sc::Error),
    Terminal,
    Forms,
}
struct Checked {
    point: Vec<E>,
    value: E,
    k: E,
    claim: E,
    forms: Vec<Functional>,
}
fn start(public: &PublicBoundary) -> Transcript {
    // A byte prefix represents the exact public SHA state at this isolated
    // boundary. Our fixtures label it explicitly as PCS-elided test data.
    Transcript::new_from_label(&public.sha_prefix)
}
fn params(public: &PublicBoundary) -> Result<sc::Parameters, LayerError> {
    let n = shared::validate(&public.program, &public.statement).map_err(|_| LayerError::Shape)?;
    if n == 0 || public.tau.len() != n {
        return Err(LayerError::Shape);
    }
    if public.rho.is_zero() {
        return Err(LayerError::ZeroRho);
    }
    Ok(sc::Parameters {
        variables: n,
        degree: shared::DEGREE,
    })
}
fn horner(coefficients: &[E], x: E) -> E {
    coefficients
        .iter()
        .rev()
        .fold(E::zero(), |value, &coefficient| value * x + coefficient)
}

/// Conditional simulator at a public post-PCS boundary. Uniform G_sum is
/// sampled by the boundary generator, or supplied by a separate PCS simulator.
/// Nine uniform coefficients determine each compatible degree9 round. G_at
/// MUST be derived jointly, rather than sampled as another independent field.
fn simulate_outer(
    public: &PublicBoundary,
    rng: &mut impl ark_std::rand::Rng,
) -> Result<LayerView, LayerError> {
    let parameters = params(public)?;
    let mut transcript = start(public);
    let sum = public.rho * public.mask_sum;
    sc::bind_statement(&mut transcript, parameters, shared::KERNEL_CONTEXT, sum)
        .map_err(LayerError::Sumcheck)?;
    let half = E::from(2u64).inverse().unwrap();
    let mut expected = sum;
    let mut rounds = Vec::with_capacity(parameters.variables);
    let mut point = Vec::with_capacity(parameters.variables);
    for round in 0..parameters.variables {
        let mut coefficients = vec![E::zero(); shared::DEGREE + 1];
        for coefficient in &mut coefficients[1..] {
            *coefficient = E::rand(rng);
        }
        coefficients[0] = (expected - coefficients[1..].iter().copied().sum::<E>()) * half;
        let evaluations = (0..=shared::DEGREE)
            .map(|x| horner(&coefficients, E::from(x as u64)))
            .collect::<Vec<_>>();
        assert_eq!(evaluations[0] + evaluations[1], expected);
        sc::absorb_round(&mut transcript, parameters, round, &evaluations)
            .map_err(LayerError::Sumcheck)?;
        let challenge = challenge_goldilocks2(&mut transcript);
        expected = sc::interpolate(&evaluations, challenge).map_err(LayerError::Sumcheck)?;
        point.push(challenge);
        rounds.push(evaluations);
    }
    if masking::z(point[0]).is_zero() {
        return Err(LayerError::BooleanFirstChallenge);
    }
    let masked_values = std::array::from_fn(|_| E::rand(rng));
    let relation = shared::evaluate(
        public.family,
        &masked_values,
        &shared::coefficient_values(&public.program, &point),
    );
    let additive_at =
        (expected - eq_eval(&public.tau, &point) * relation) * public.rho.inverse().unwrap();
    Ok(LayerView {
        sumcheck: sc::Proof { rounds },
        masked_values,
        additive_at,
    })
}
fn terminal_adapter(public: &PublicBoundary, view: &LayerView) -> KernelProof {
    // No native opening is claimed. These fields are not inspected by the
    // exported terminal absorption/functional helpers used below.
    KernelProof {
        algebra: public.algebra.clone(),
        additive: public.additive.clone(),
        mask_sum: public.mask_sum,
        mask_sum_open: pcs::Proof { responses: vec![] },
        sumcheck: view.sumcheck.clone(),
        masked_values: view.masked_values,
        additive_at: view.additive_at,
        terminal_open: pcs::Proof { responses: vec![] },
    }
}
fn verify_outer_algebra(public: &PublicBoundary, view: &LayerView) -> Result<Checked, LayerError> {
    let mut transcript = start(public);
    let out = sc::verify(
        public.rho * public.mask_sum,
        params(public)?,
        shared::KERNEL_CONTEXT,
        &view.sumcheck,
        &mut transcript,
    )
    .map_err(LayerError::Sumcheck)?;
    if masking::z(out.point[0]).is_zero() {
        return Err(LayerError::BooleanFirstChallenge);
    }
    // This is the exact terminal equation in production verify_kernel, using
    // its exported relation/coefficient helpers. PCS checks remain separate.
    if out.value
        != eq_eval(&public.tau, &out.point)
            * shared::evaluate(
                public.family,
                &view.masked_values,
                &shared::coefficient_values(&public.program, &out.point),
            )
            + public.rho * view.additive_at
    {
        return Err(LayerError::Terminal);
    }
    let adapter = terminal_adapter(public, view);
    shared::absorb_terminals(&mut transcript, &adapter);
    let k = masking::nonzero_challenge(&mut transcript);
    let (roots, forms) =
        shared::terminal_forms(&public.statement, public.family, &adapter, &out.point, k)
            .map_err(|_| LayerError::Forms)?;
    assert_eq!(roots.len(), 3);
    assert_eq!(forms.len(), 3);
    assert!(
        roots
            .iter()
            .zip([
                &public.statement.operands,
                &public.algebra,
                &public.additive
            ])
            .all(|(left, right)| shared::same_root(left, right))
    );
    Ok(Checked {
        point: out.point,
        value: out.value,
        k,
        claim: shared::terminal_claim(&adapter, k),
        forms,
    })
}

// Everything below is test/analyst code, NOT part of the public-only simulator.
// In particular the inverse map may read a comparison witness; simulate_outer
// cannot. No recovered coefficients or private words are written to evidence.
fn mle(table: &[E], point: &[E]) -> E {
    assert_eq!(table.len(), 1usize << point.len());
    table
        .iter()
        .zip(eq_weights(point))
        .map(|(&v, w)| v * w)
        .sum()
}
fn tables(public: &PublicBoundary, witness: &[B]) -> [Vec<E>; 4] {
    public.program.check(witness).unwrap();
    let n = public.tau.len();
    let length = 1usize << n;
    let operands = shared::operand_values(&public.program, witness).unwrap();
    let offset = match public.family {
        Family::Linear => 0,
        Family::Mul => 4 * length,
    };
    std::array::from_fn(|i| {
        operands[offset + i * length..offset + (i + 1) * length]
            .iter()
            .copied()
            .map(lift)
            .collect()
    })
}
fn relation_at(public: &PublicBoundary, tables: &[Vec<E>; 4], r: &[E], point: &[E]) -> E {
    let y = std::array::from_fn(|i| {
        mle(&tables[i], point) + masking::z(point[0]) * horner(&r[3 * i..3 * i + 3], point[0])
    });
    eq_eval(&public.tau, point)
        * shared::evaluate(
            public.family,
            &y,
            &shared::coefficient_values(&public.program, point),
        )
}
fn interpolate_coefficients(values: &[E]) -> Vec<E> {
    let mut out = vec![E::zero(); values.len()];
    for (i, &value) in values.iter().enumerate() {
        let mut basis = vec![E::one()];
        let mut denominator = E::one();
        for j in 0..values.len() {
            if i == j {
                continue;
            }
            let x = E::from(j as u64);
            let mut next = vec![E::zero(); basis.len() + 1];
            for (k, &coefficient) in basis.iter().enumerate() {
                next[k] -= x * coefficient;
                next[k + 1] += coefficient;
            }
            basis = next;
            denominator *= E::from(i as u64) - x;
        }
        let scale = value * denominator.inverse().unwrap();
        for (target, coefficient) in out.iter_mut().zip(basis) {
            *target += scale * coefficient;
        }
    }
    out
}
struct Fiber {
    r: Vec<E>,
    g: AdditiveMask,
}
fn recover_coefficient_fiber(
    public: &PublicBoundary,
    view: &LayerView,
    checked: &Checked,
    witness: &[B],
    rng: &mut impl ark_std::rand::Rng,
) -> Fiber {
    let tables = tables(public, witness);
    let n = public.tau.len();
    let x = checked.point[0];
    let z_inverse = masking::z(x).inverse().unwrap();
    let mut r = vec![E::zero(); shared::MASK_COEFFICIENTS];
    for i in 0..4 {
        r[3 * i + 1] = E::rand(rng);
        r[3 * i + 2] = E::rand(rng);
        r[3 * i] = (view.masked_values[i] - mle(&tables[i], &checked.point)) * z_inverse
            - x * r[3 * i + 1]
            - x * x * r[3 * i + 2];
    }
    let mut g_coefficients = vec![vec![E::zero(); shared::DEGREE + 1]; n];
    let mut partial_values = Vec::new();
    for i in 0..n {
        let remaining = n - i - 1;
        let values = (0..=shared::DEGREE)
            .map(|trial| {
                let mut f = E::zero();
                for tail in 0..1usize << remaining {
                    let mut point = checked.point[..i].to_vec();
                    point.push(E::from(trial as u64));
                    point.extend((0..remaining).map(|bit| E::from(((tail >> bit) & 1) as u64)));
                    f += relation_at(public, &tables, &r, &point);
                }
                (view.sumcheck.rounds[i][trial] - f) * public.rho.inverse().unwrap()
            })
            .collect::<Vec<_>>();
        let coefficients = interpolate_coefficients(&values);
        let scale = E::from(1u64 << remaining).inverse().unwrap();
        for k in 1..=shared::DEGREE {
            g_coefficients[i][k] = coefficients[k] * scale;
        }
        partial_values.push(values);
    }
    // Effective dimension is9n+1. Restore the production representation's n
    // redundant per-variable constants uniformly, adjusting the global c.
    let nonconstant_sum = g_coefficients
        .iter()
        .map(|c| c[1..].iter().copied().sum::<E>())
        .sum::<E>();
    let mut constant = (public.mask_sum - E::from(1u64 << (n - 1)) * nonconstant_sum)
        * E::from(1u64 << n).inverse().unwrap();
    for c in &mut g_coefficients {
        c[0] = E::rand(rng);
        constant -= c[0];
    }
    let g = AdditiveMask {
        constant,
        coefficients: g_coefficients,
    };
    assert_eq!(g.boolean_cube_sum().unwrap(), public.mask_sum);
    assert_eq!(g.evaluate(&checked.point).unwrap(), view.additive_at);
    for (i, row) in partial_values.iter().enumerate() {
        for (trial, &value) in row.iter().enumerate() {
            assert_eq!(
                g.partial_sum(&checked.point[..i], E::from(trial as u64), n - i - 1)
                    .unwrap(),
                value
            );
        }
    }
    Fiber { r, g }
}
fn packed_g(g: &AdditiveMask) -> Vec<B> {
    let coefficients = std::iter::once(g.constant)
        .chain(g.coefficients.iter().flatten().copied())
        .collect::<Vec<_>>();
    packed::pack(&coefficients, 1usize << (pcs::MIN_VARIABLES - 1)).unwrap()
}
fn functional_value(message: &[B], form: &Functional) -> E {
    let columns = form.column.len();
    assert_eq!(message.len(), form.row.len() * columns);
    form.row
        .iter()
        .enumerate()
        .map(|(row, &weight)| {
            weight
                * message[row * columns..(row + 1) * columns]
                    .iter()
                    .zip(&form.column)
                    .map(|(&v, &coefficient)| lift(v) * coefficient)
                    .sum::<E>()
        })
        .sum()
}
fn joint_forms_value(
    public: &PublicBoundary,
    checked: &Checked,
    witness: &[B],
    fiber: &Fiber,
) -> E {
    let mut operands = shared::operand_values(&public.program, witness).unwrap();
    operands.resize(1usize << pcs::MIN_VARIABLES, B::zero());
    let r = packed::pack(&fiber.r, 1usize << (pcs::MIN_VARIABLES - 1)).unwrap();
    let g = packed_g(&fiber.g);
    let mask_form = masking::coefficient_form(
        &public.additive,
        &masking::additive_basis(public.tau.len(), shared::DEGREE, None).unwrap(),
    )
    .unwrap();
    assert_eq!(functional_value(&g, &mask_form), public.mask_sum);
    [&operands, &r, &g]
        .into_iter()
        .zip(&checked.forms)
        .map(|(m, f)| functional_value(m, f))
        .sum()
}
fn replay_honest_folded(
    public: &PublicBoundary,
    view: &LayerView,
    checked: &Checked,
    witness: &[B],
    fiber: &Fiber,
) {
    let mut input = tables(public, witness).to_vec();
    input.extend(shared::coefficients(&public.program, public.tau.len()));
    input.push(eq_weights(&public.tau));
    let g = AdditiveMask {
        constant: fiber.g.constant * public.rho,
        coefficients: fiber
            .g
            .coefficients
            .iter()
            .map(|c| c.iter().map(|a| *a * public.rho).collect())
            .collect(),
    };
    let (honest, out) = prove_folded(
        public.rho * public.mask_sum,
        params(public).unwrap(),
        shared::KERNEL_CONTEXT,
        &mut start(public),
        input,
        &g,
        |v, x, _| {
            let masked = std::array::from_fn(|i| {
                v[i] + masking::z(x) * horner(&fiber.r[3 * i..3 * i + 3], x)
            });
            v[7] * shared::evaluate(public.family, &masked, &[v[4], v[5], v[6]])
        },
    )
    .unwrap();
    assert_eq!(honest, view.sumcheck);
    assert_eq!(out.point, checked.point);
    assert_eq!(out.value, checked.value);
    assert_eq!(
        joint_forms_value(public, checked, witness, fiber),
        checked.claim
    );
}

fn opaque_root(index: u64) -> Root {
    let mut hash = Sha256::new();
    hash.update(b"TEST-ONLY-OPAQUE-COMPARISON-LABEL\0");
    hash.update(index.to_le_bytes());
    Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding(hash.finalize().into(), true),
    }
}
fn fixture(
    n: usize,
    family: Family,
    rng: &mut impl ark_std::rand::Rng,
) -> (PublicBoundary, [Vec<B>; 2]) {
    let length = 1usize << n;
    let mut program = Program::empty(6);
    program.linear.push(LinearGate {
        left: 0,
        right: 0,
        out: 1,
        ca: B::zero(),
        cb: B::zero(),
        constant: B::zero(),
    });
    program.linear.extend((1..length).map(|_| LinearGate {
        left: 2,
        right: 3,
        out: 4,
        ca: B::from(2u64),
        cb: B::from(3u64),
        constant: B::from(5u64),
    }));
    program.mul.extend((0..length).map(|_| MulGate {
        left: 2,
        right: 3,
        out: 5,
    }));
    let worlds = std::array::from_fn(|i| {
        let x = B::from(7u64 + 6 * i as u64);
        let y = B::from(11u64 + 6 * i as u64);
        vec![
            B::one(),
            B::zero(),
            x,
            y,
            B::from(2u64) * x + B::from(3u64) * y + B::from(5u64),
            x * y,
        ]
    });
    for witness in &worlds {
        program.check(witness).unwrap();
    }
    let statement = Statement {
        shape_sha256: program.digest(),
        context: b"public-isolated-outer-layer".to_vec(),
        witness: opaque_root(1),
        operands: opaque_root(2),
        wires: program.wires,
        operations: program.linear.len() + program.mul.len(),
    };
    let algebra = opaque_root(3);
    let additive = opaque_root(4);
    let tau = (0..n).map(|_| E::rand(rng)).collect::<Vec<_>>();
    let rho = loop {
        let r = E::rand(rng);
        if !r.is_zero() {
            break r;
        }
    };
    let mask_sum = E::rand(rng);
    let mut sha_prefix = b"TEST-ONLY-PCS-ELIDED-PUBLIC-OUTER-BOUNDARY-v1\0".to_vec();
    sha_prefix.extend(program.digest());
    sha_prefix.push(match family {
        Family::Linear => 0,
        Family::Mul => 1,
    });
    for root in [&statement.witness, &statement.operands, &algebra, &additive] {
        sha_prefix.extend((root.variables as u64).to_le_bytes());
        sha_prefix.push(u8::from(root.commitment.hide));
        sha_prefix.extend(root.commitment.root);
    }
    sha_prefix.extend((n as u64).to_le_bytes());
    for value in tau.iter().chain([&rho, &mask_sum]) {
        for limb in [value.c0, value.c1] {
            sha_prefix.extend(limb.into_bigint().as_ref()[0].to_le_bytes());
        }
    }
    (
        PublicBoundary {
            program,
            family,
            statement,
            algebra,
            additive,
            tau,
            rho,
            mask_sum,
            sha_prefix,
        },
        worlds,
    )
}
fn view_hash(public: &PublicBoundary, view: &LayerView) -> String {
    let mut hash = Sha256::new();
    hash.update(&public.sha_prefix);
    for value in std::iter::once(&public.mask_sum)
        .chain(view.sumcheck.rounds.iter().flatten())
        .chain(view.masked_values.iter())
        .chain(std::iter::once(&view.additive_at))
    {
        for limb in [value.c0, value.c1] {
            hash.update(limb.into_bigint().as_ref()[0].to_le_bytes());
        }
    }
    hash.finalize().iter().map(|b| format!("{b:02x}")).collect()
}
fn evidence(name: &str, value: serde_json::Value) {
    println!("{name}: {value}");
    if let Some(directory) = std::env::var_os("TINY_TRANSFORMER_OUTER_SIM_EVIDENCE_DIR") {
        std::fs::create_dir_all(&directory).unwrap();
        let mut file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(Path::new(&directory).join(format!("{name}.json")))
            .unwrap();
        file.write_all(&serde_json::to_vec_pretty(&value).unwrap())
            .unwrap();
    }
}

#[test]
fn public_only_outer_simulator_has_joint_honest_preimages_in_two_worlds() {
    let started = Instant::now();
    let mut hashes = Vec::new();
    let mut fibers = 0;
    for family in [Family::Linear, Family::Mul] {
        for n in 1..=4 {
            for trial in 0..4u8 {
                let mut rng = StdRng::from_seed([trial + 17 * n as u8; 32]);
                let (public, worlds) = fixture(n, family, &mut rng);
                let view = simulate_outer(&public, &mut rng).unwrap();
                let checked = verify_outer_algebra(&public, &view).unwrap();
                assert_eq!(
                    checked.claim,
                    view.masked_values
                        .iter()
                        .rev()
                        .fold(view.additive_at, |value, y| value * checked.k + y)
                );
                for witness in &worlds {
                    let fiber =
                        recover_coefficient_fiber(&public, &view, &checked, witness, &mut rng);
                    replay_honest_folded(&public, &view, &checked, witness, &fiber);
                    fibers += 1;
                }
                hashes.push(view_hash(&public, &view));
            }
        }
    }
    evidence(
        "OUTER_SIMULATOR_CORRESPONDENCE",
        json!({"scope":"isolated SSA degree9 outer algebra conditional on public post-PCS boundary data and opaque labels","simulator_private_inputs":0,"simulated_views":hashes.len(),"distinct_valid_witness_worlds_per_view":2,"joint_coefficient_fibers_checked":fibers,"production_folded_round_replays":fibers,"same_G_sum_and_G_at":true,"production_sumcheck_verifier":true,"production_terminal_helpers":true,"native_PCS_calls_executed":0,"native_hash_programming":false,"whole234_event_simulator":false,"arbitrary_history_theorem":false,"view_sha256":hashes,"elapsed_seconds":started.elapsed().as_secs_f64()}),
    );
}

#[test]
fn incompatible_rounds_terminals_and_joint_coefficient_messages_are_rejected() {
    let started = Instant::now();
    let mut rng = StdRng::from_seed([91; 32]);
    let (mut public, worlds) = fixture(3, Family::Mul, &mut rng);
    let view = simulate_outer(&public, &mut rng).unwrap();
    let checked = verify_outer_algebra(&public, &view).unwrap();
    let mut bad = view.clone();
    bad.sumcheck.rounds[0][0] += E::one();
    assert!(matches!(
        verify_outer_algebra(&public, &bad),
        Err(LayerError::Sumcheck(sc::Error::RoundConsistency))
    ));
    let mut bad = view.clone();
    bad.additive_at += E::one();
    assert!(matches!(
        verify_outer_algebra(&public, &bad),
        Err(LayerError::Terminal)
    ));
    public.mask_sum += E::one();
    assert!(matches!(
        verify_outer_algebra(&public, &view),
        Err(LayerError::Sumcheck(sc::Error::RoundConsistency))
    ));
    public.mask_sum -= E::one();
    let fiber = recover_coefficient_fiber(&public, &view, &checked, &worlds[0], &mut rng);
    let mut bad_r = Fiber {
        r: fiber.r.clone(),
        g: fiber.g.clone(),
    };
    bad_r.r[0] += E::one();
    assert_ne!(
        joint_forms_value(&public, &checked, &worlds[0], &bad_r),
        checked.claim
    );
    let mut bad_g = Fiber {
        r: fiber.r.clone(),
        g: fiber.g.clone(),
    };
    let half = E::from(2u64).inverse().unwrap();
    let power = if checked.point[0] != half { 1 } else { 2 };
    bad_g.g.coefficients[0][power] += E::one();
    bad_g.g.constant -= half;
    assert_eq!(bad_g.g.boolean_cube_sum().unwrap(), public.mask_sum);
    assert_ne!(bad_g.g.evaluate(&checked.point).unwrap(), view.additive_at);
    assert_ne!(
        joint_forms_value(&public, &checked, &worlds[0], &bad_g),
        checked.claim
    );
    evidence(
        "OUTER_SIMULATOR_NEGATIVES",
        json!({"scope":"isolated outer algebra and same-coefficient functional correspondence, not native PCS verification","expected_rejections":5,"cases":["incompatible degree9 round","independently altered G_at","changed G_sum","altered R coefficient in terminal functional","altered G preserving cube sum but changing terminal functional"],"native_PCS_calls_executed":0,"whole234_event_simulator":false,"elapsed_seconds":started.elapsed().as_secs_f64()}),
    );
}
