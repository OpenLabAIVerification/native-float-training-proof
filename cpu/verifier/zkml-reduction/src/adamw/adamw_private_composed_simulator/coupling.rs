//! Analyst-only inverse coin map. These functions deliberately take synthetic
//! comparison witnesses; NONE is part of the public-input simulator API.
use super::*;
use crate::goldilocks::eq_weights;

#[derive(Clone, Copy)]
enum Kind {
    Linear,
    Mul,
    Byte,
    Wire,
}
impl Kind {
    fn arity(self) -> usize {
        match self {
            Self::Linear | Self::Mul => 4,
            _ => 2,
        }
    }
}
struct World {
    kind: Kind,
    tables: Vec<Vec<E>>,
    ids: Vec<E>,
    rhs: Vec<E>,
    tau: Vec<E>,
    alpha: E,
    rho: E,
}
fn at(table: &[E], x: &[E]) -> E {
    table.iter().zip(eq_weights(x)).map(|(v, w)| *v * w).sum()
}
fn horner(c: &[E], x: E) -> E {
    c.iter().rev().fold(E::zero(), |v, c| v * x + c)
}
fn coeff(values: &[E]) -> Vec<E> {
    // Fixed public Vandermonde elimination, not a witness-dependent branch.
    let n = values.len();
    let mut a = vec![vec![E::zero(); n + 1]; n];
    for i in 0..n {
        let mut p = E::one();
        for j in 0..n {
            a[i][j] = p;
            p *= E::from(i as u64);
        }
        a[i][n] = values[i];
    }
    for i in 0..n {
        let inv = a[i][i].inverse().unwrap();
        for k in i..=n {
            a[i][k] *= inv;
        }
        for j in 0..n {
            if j == i {
                continue;
            }
            let factor = a[j][i];
            for k in i..=n {
                let b = a[i][k];
                a[j][k] -= factor * b;
            }
        }
    }
    (0..n).map(|i| a[i][n]).collect()
}
fn world(kind: Kind, n: usize, seed: u64) -> World {
    let mut rng = StdRng::seed_from_u64(seed);
    let len = 1 << n;
    let a = (0..len)
        .map(|_| lift(B::from(rng.next_u32() as u64 % 128)))
        .collect::<Vec<_>>();
    let b = (0..len)
        .map(|_| lift(B::from(rng.next_u32() as u64 % 128)))
        .collect::<Vec<_>>();
    let ids = (0..len).map(|i| E::from(i as u64)).collect::<Vec<_>>();
    let rhs = (0..len)
        .map(|i| E::from((i % 3) as u64))
        .collect::<Vec<_>>();
    let alpha = E::new(B::one(), B::from((len + 1) as u64));
    let rho = E::new(B::zero(), B::one());
    let tables = match kind {
        Kind::Linear => vec![
            a.clone(),
            b.clone(),
            a.iter()
                .zip(&b)
                .map(|(a, b)| E::from(2u64) * a + E::from(3u64) * b + E::from(4u64))
                .collect(),
            vec![E::one(); len],
        ],
        Kind::Mul => vec![
            a.clone(),
            b.clone(),
            a.iter().zip(&b).map(|(a, b)| *a * b).collect(),
            vec![E::one(); len],
        ],
        Kind::Byte => vec![
            a.clone(),
            a.iter().map(|a| (alpha - a).inverse().unwrap()).collect(),
        ],
        Kind::Wire => vec![
            a.clone(),
            a.iter()
                .zip(&ids)
                .zip(&rhs)
                .map(|((a, id), count)| *count * (alpha - rho * id - a).inverse().unwrap())
                .collect(),
        ],
    };
    let mut public = StdRng::seed_from_u64(0x5055424c49435441 + n as u64);
    World {
        kind,
        tables,
        ids,
        rhs,
        tau: (0..n).map(|_| E::rand(&mut public)).collect(),
        alpha,
        rho,
    }
}
fn relation(world: &World, masks: &[[E; 3]], x: &[E]) -> E {
    let v = world
        .tables
        .iter()
        .zip(masks)
        .map(|(t, c)| at(t, x) + masking::z(x[0]) * horner(c, x[0]))
        .collect::<Vec<_>>();
    let f = match world.kind {
        Kind::Linear => v[2] - E::from(2u64) * v[0] - E::from(3u64) * v[1] - E::from(4u64),
        Kind::Mul => v[2] - v[0] * v[1],
        Kind::Byte => (world.alpha - v[0]) * v[1] - E::one(),
        Kind::Wire => {
            (world.alpha - world.rho * at(&world.ids, x) - v[0]) * v[1] - at(&world.rhs, x)
        }
    };
    eq_eval(&world.tau, x) * f
}
fn future_sum(prefix: &[E], t: E, n: usize, mut evaluate: impl FnMut(&[E]) -> E) -> E {
    let remaining = n - prefix.len() - 1;
    let mut sum = E::zero();
    for bits in 0..1usize << remaining {
        let mut p = prefix.to_vec();
        p.push(t);
        p.extend((0..remaining).map(|i| E::from(((bits >> i) & 1) as u64)));
        sum += evaluate(&p);
    }
    sum
}

#[test]
fn coupling_all_current_masked_families_have_joint_two_world_preimages() {
    let mut checked = 0;
    for (kind_index, kind) in [Kind::Linear, Kind::Mul, Kind::Byte, Kind::Wire]
        .into_iter()
        .enumerate()
    {
        for n in 1..=3 {
            let mut rng =
                StdRng::seed_from_u64(0x434f55504c494e47 + n as u64 + 100 * kind_index as u64);
            let mask_sum = E::rand(&mut rng);
            let scale = E::rand(&mut rng);
            assert!(!scale.is_zero());
            let mut transcript = Transcript::new(b"PUBLIC-SYNTHETIC-COIN-FIBER-TEST");
            let (proof, end) = algebra::rounds(
                n,
                9,
                kernel::KERNEL_CONTEXT,
                scale * mask_sum,
                &mut transcript,
                &mut rng,
            )
            .unwrap();
            let terminal = (0..kind.arity())
                .map(|_| E::rand(&mut rng))
                .collect::<Vec<_>>();
            // Freeze the public simulated view once, then recover honest mask
            // coins in two distinct satisfying semantic worlds.
            for seed in [0x5052495641544531, 0x5052495641544532] {
                let w = world(kind, n, seed);
                let mut residual = StdRng::seed_from_u64(seed ^ 0x434f494e53);
                let mut rows = Vec::new();
                for (j, table) in w.tables.iter().enumerate() {
                    let a1 = E::rand(&mut residual);
                    let a2 = E::rand(&mut residual);
                    let r = end.point[0];
                    let a0 = (terminal[j] - at(table, &end.point))
                        * masking::z(r).inverse().unwrap()
                        - a1 * r
                        - a2 * r * r;
                    rows.push([a0, a1, a2]);
                }
                let mut g = (0..n)
                    .map(|_| {
                        let mut row = vec![E::zero(); 10];
                        row[0] = E::rand(&mut residual);
                        row
                    })
                    .collect::<Vec<_>>();
                let mut prefix = Vec::new();
                let mut verifier = Transcript::new(b"PUBLIC-SYNTHETIC-COIN-FIBER-TEST");
                sc::bind_statement(
                    &mut verifier,
                    sc::Parameters {
                        variables: n,
                        degree: 9,
                    },
                    kernel::KERNEL_CONTEXT,
                    scale * mask_sum,
                )
                .unwrap();
                for i in 0..n {
                    let f = (0..=9)
                        .map(|t| {
                            future_sum(&prefix, E::from(t as u64), n, |x| relation(&w, &rows, x))
                        })
                        .collect::<Vec<_>>();
                    let fc = coeff(&f);
                    let qc = coeff(&proof.rounds[i]);
                    let inverse = (scale * E::from(1u64 << (n - i - 1))).inverse().unwrap();
                    for k in 1..=9 {
                        g[i][k] = (qc[k] - fc[k]) * inverse;
                    }
                    sc::absorb_round(
                        &mut verifier,
                        sc::Parameters {
                            variables: n,
                            degree: 9,
                        },
                        i,
                        &proof.rounds[i],
                    )
                    .unwrap();
                    prefix.push(challenge_goldilocks2(&mut verifier));
                }
                assert_eq!(prefix, end.point);
                let positive = g
                    .iter()
                    .map(|r| r[1..].iter().copied().sum::<E>())
                    .sum::<E>();
                let global = mask_sum * E::from(1u64 << n).inverse().unwrap()
                    - g.iter().map(|r| r[0]).sum::<E>()
                    - positive * E::from(2u64).inverse().unwrap();
                let additive =
                    |x: &[E]| global + g.iter().zip(x).map(|(c, x)| horner(c, *x)).sum::<E>();
                let mut prefix = Vec::new();
                for (i, round) in proof.rounds.iter().enumerate() {
                    for (t, &expected) in round.iter().enumerate() {
                        let actual = future_sum(&prefix, E::from(t as u64), n, |x| {
                            relation(&w, &rows, x) + scale * additive(x)
                        });
                        assert_eq!(actual, expected, "constructive coin map failed");
                    }
                    prefix.push(end.point[i]);
                }
                for (j, t) in w.tables.iter().enumerate() {
                    assert_eq!(
                        at(t, &end.point)
                            + masking::z(end.point[0]) * horner(&rows[j], end.point[0]),
                        terminal[j]
                    );
                }
                assert_eq!(
                    additive(&end.point),
                    (end.value - relation(&w, &rows, &end.point)) * scale.inverse().unwrap()
                );
                checked += 1;
            }
        }
    }
    assert_eq!(checked, 24);
    println!(
        "{}",
        serde_json::json!({"schema":"private-current-mask-coupling-v1","families":4,"arities":[1,2,3],"fixed_views":12,"distinct_satisfying_worlds_per_view":2,"exact_full_round_and_terminal_preimages":24,"statistical_test_claim":false})
    );
}
