//! PCS-only full-tree programmable-Keccak simulation regression.
//!
//! All original columns are evaluations of actual dummy-zero message rows and
//! sampled row pads. D/Z have full coefficient vectors, RS codewords, nonces,
//! leaves and Merkle trees. Only FINAL PARENT inputs are programmed to public
//! labels. The simulator receives no honest message/pad and keeps one oracle
//! and one original-root state across openings. Production SHA, geometry,
//! query count, native verifier and codec are unchanged.
//!
//! This executable comparison model is not an immutable-Keccak proof, a
//! distributional theorem, an SSA/GKR/LogUp or 234-event simulator, a production
//! entropy test, or a 100-bit claim. Deterministic test RNG seeds model ideal
//! simulation coins only. Given-root private-history erasure remains a stated
//! mathematical premise, not an operation performed on a real hash history.
use super::*;
use crate::adamw_pcs_wire;
use crate::hash_pcs::{hash_col, hash_pair, rs_encode_to};

struct FullTree {
    levels: Vec<Vec<Digest>>,
}
impl FullTree {
    fn given(
        leaves: Vec<Digest>,
        label: Digest,
        oracle: &mut Oracle,
    ) -> Result<Self, &'static str> {
        if leaves.len() < 2 || !leaves.len().is_power_of_two() {
            return Err("full-tree shape");
        }
        let mut levels = vec![leaves];
        while levels.last().unwrap().len() > 2 {
            let next = levels
                .last()
                .unwrap()
                .chunks_exact(2)
                .map(|p| oracle.query(pair_input(&p[0], &p[1])))
                .collect();
            levels.push(next);
        }
        let last = levels.last().unwrap();
        // No leaf or lower parent is programmed. Conflicting public prior
        // answers/preimages abort through the same persistent oracle table.
        oracle.program(pair_input(&last[0], &last[1]), label)?;
        levels.push(vec![label]);
        Ok(Self { levels })
    }
    fn path(&self, index: usize) -> Vec<Digest> {
        assert!(index < self.levels[0].len());
        self.levels[..self.levels.len() - 1]
            .iter()
            .enumerate()
            .map(|(level, nodes)| nodes[(index >> level) ^ 1])
            .collect()
    }
    fn root(&self) -> Digest {
        self.levels.last().unwrap()[0]
    }
}

struct Original {
    variables: usize,
    openings: usize,
    coefficients: Vec<Vec<B>>,
    code: Vec<Vec<B>>,
    tree: FullTree,
}
struct Material {
    d: Vec<E>,
    z: Vec<E>,
    d_code: Vec<E>,
    z_code: Vec<E>,
    d_nonce: Vec<[u8; pcs::MASK_NONCE_BYTES]>,
    z_nonce: Vec<[u8; pcs::MASK_NONCE_BYTES]>,
    d_tree: FullTree,
    z_tree: FullTree,
}

/// The only opening inputs are public roots, functionals, aggregate claim,
/// context and the actual running production SHA transcript. The private
/// honest-fixture construction below is deliberately outside this type.
struct FullTreeSimulator {
    oracle: Oracle,
    roots: HashMap<Digest, Original>,
    rng: StdRng,
    last_material: Vec<Material>,
    poisoned: bool,
}
impl FullTreeSimulator {
    fn new(seed: u64) -> Self {
        Self {
            oracle: Oracle::new(seed ^ 0x46554c4c54524545),
            roots: HashMap::new(),
            rng: StdRng::seed_from_u64(seed),
            last_material: Vec::new(),
            poisoned: false,
        }
    }
    fn label(&mut self) -> Digest {
        let mut label = [0; 32];
        self.rng.fill_bytes(&mut label);
        label
    }
    fn original(&mut self, root: &Root) -> Result<(), &'static str> {
        let (rows, columns, encoded, pad) = pcs::geometry(root).map_err(|_| "geometry")?;
        if !self.roots.contains_key(&root.commitment.root) {
            let coefficients = (0..rows)
                .map(|_| {
                    let mut row = vec![B::zero(); columns];
                    row.extend((0..pad).map(|_| B::rand(&mut self.rng)));
                    row
                })
                .collect::<Vec<_>>();
            let code = coefficients
                .iter()
                .map(|row| rs_encode_to(row, encoded))
                .collect::<Vec<_>>();
            let leaves = (0..encoded)
                .map(|i| {
                    let column = code.iter().map(|row| row[i]).collect::<Vec<_>>();
                    self.oracle.query(original_input(&column))
                })
                .collect();
            let tree = FullTree::given(leaves, root.commitment.root, &mut self.oracle)?;
            self.roots.insert(
                root.commitment.root,
                Original {
                    variables: root.variables,
                    openings: 0,
                    coefficients,
                    code,
                    tree,
                },
            );
        }
        let original = self.roots.get_mut(&root.commitment.root).unwrap();
        if original.variables != root.variables || original.openings >= pcs::MAX_NATIVE_OPENINGS {
            return Err("native lifetime budget or geometry");
        }
        original.openings += 1;
        Ok(())
    }
    fn open(
        &mut self,
        roots: &[Root],
        forms: &[Functional],
        claim: E,
        context: &[u8],
        transcript: &mut Transcript,
    ) -> Result<pcs::Proof, &'static str> {
        if self.poisoned {
            return Err("poisoned full-tree simulator");
        }
        self.poisoned = true;
        let result = self.open_inner(roots, forms, claim, context, transcript);
        if result.is_ok() {
            self.poisoned = false;
        }
        result
    }
    fn open_inner(
        &mut self,
        roots: &[Root],
        forms: &[Functional],
        claim: E,
        context: &[u8],
        transcript: &mut Transcript,
    ) -> Result<pcs::Proof, &'static str> {
        pcs::validate(roots, forms, context).map_err(|_| "public shape")?;
        self.last_material.clear();
        // Each occurrence, including a repeated physical root in one joint,
        // spends that same root's existing lifetime budget.
        for root in roots {
            self.original(root)?;
        }
        pcs::bind_statement(roots, forms, claim, context, transcript).map_err(|_| "statement")?;
        let d_labels = roots.iter().map(|_| self.label()).collect::<Vec<_>>();
        let z_labels = roots.iter().map(|_| self.label()).collect::<Vec<_>>();
        let (rho, mixing) = pcs::bind_masks(&d_labels, &z_labels, roots, transcript)
            .map_err(|_| "mask transcript")?;
        let mut responses = roots
            .iter()
            .enumerate()
            .map(|(i, root)| {
                let (_, columns, _, pad) = pcs::geometry(root).unwrap();
                pcs::Response {
                    mask_root: d_labels[i],
                    blended: (0..columns + pad).map(|_| E::rand(&mut self.rng)).collect(),
                    code_blind_root: z_labels[i],
                    code_test: (0..columns + pad).map(|_| E::rand(&mut self.rng)).collect(),
                    queries: Vec::new(),
                }
            })
            .collect::<Vec<_>>();
        let pivot = forms
            .iter()
            .enumerate()
            .find_map(|(i, f)| f.column.iter().position(|v| !v.is_zero()).map(|j| (i, j)))
            .ok_or("zero functional")?;
        let current = forms
            .iter()
            .zip(&responses)
            .map(|(f, r)| {
                f.column
                    .iter()
                    .zip(&r.blended)
                    .map(|(a, b)| *a * b)
                    .sum::<E>()
            })
            .sum::<E>();
        responses[pivot.0].blended[pivot.1] +=
            (rho * claim - current) * forms[pivot.0].column[pivot.1].inverse().unwrap();

        for (i, ((root, form), response)) in roots.iter().zip(forms).zip(&responses).enumerate() {
            let original = &self.roots[&root.commitment.root];
            let (rows, _, encoded, _) = pcs::geometry(root).unwrap();
            let (d, z) = response_polynomials(
                &original.coefficients,
                &form.row,
                rho,
                &mixing[i],
                &response.blended,
                &response.code_test,
            );
            let d_code = rs_encode_ext_to(&d, encoded);
            let z_code = rs_encode_ext_to(&z, encoded);
            assert_eq!(mixing[i].len(), rows + 1);
            let mut d_nonce = vec![[0; pcs::MASK_NONCE_BYTES]; encoded];
            let mut z_nonce = vec![[0; pcs::MASK_NONCE_BYTES]; encoded];
            for nonce in d_nonce.iter_mut().chain(&mut z_nonce) {
                self.rng.fill_bytes(nonce);
            }
            let d_leaves = d_code
                .iter()
                .zip(&d_nonce)
                .map(|(v, n)| {
                    self.oracle
                        .query(pcs::private_mask_leaf_preimage(v, n).to_vec())
                })
                .collect();
            let z_leaves = z_code
                .iter()
                .zip(&z_nonce)
                .map(|(v, n)| {
                    self.oracle
                        .query(pcs::private_mask_leaf_preimage(v, n).to_vec())
                })
                .collect();
            let d_tree = FullTree::given(d_leaves, d_labels[i], &mut self.oracle)?;
            let z_tree = FullTree::given(z_leaves, z_labels[i], &mut self.oracle)?;
            self.last_material.push(Material {
                d,
                z,
                d_code,
                z_code,
                d_nonce,
                z_nonce,
                d_tree,
                z_tree,
            });
        }
        // Every full response is absorbed before ANY native query is drawn.
        pcs::bind_responses(&responses, transcript);
        for (i, (root, response)) in roots.iter().zip(&mut responses).enumerate() {
            let original = &self.roots[&root.commitment.root];
            let material = &self.last_material[i];
            let encoded = original.code[0].len();
            for _ in 0..pcs::QUERIES {
                let index = challenge_index::<B>(transcript, encoded);
                response.queries.push(pcs::Query {
                    index,
                    original: original.code.iter().map(|row| row[index]).collect(),
                    original_path: original.tree.path(index),
                    mask: material.d_code[index],
                    mask_nonce: material.d_nonce[index],
                    mask_path: material.d_tree.path(index),
                    code_blind: material.z_code[index],
                    code_blind_nonce: material.z_nonce[index],
                    code_blind_path: material.z_tree.path(index),
                });
            }
        }
        Ok(pcs::Proof { responses })
    }
}

fn response_polynomials(
    original: &[Vec<B>],
    row: &[E],
    rho: E,
    alpha: &[E],
    v: &[E],
    t: &[E],
) -> (Vec<E>, Vec<E>) {
    assert_eq!(original.len(), row.len());
    assert_eq!(alpha.len(), row.len() + 1);
    let d = (0..v.len())
        .map(|j| {
            v[j] - rho
                * row
                    .iter()
                    .zip(original)
                    .map(|(r, u)| *r * lift(u[j]))
                    .sum::<E>()
        })
        .collect::<Vec<_>>();
    let z = (0..v.len())
        .map(|j| {
            t[j] - alpha[row.len()] * d[j]
                - alpha[..row.len()]
                    .iter()
                    .zip(original)
                    .map(|(a, u)| *a * lift(u[j]))
                    .sum::<E>()
        })
        .collect();
    (d, z)
}

/// An independent honest fixture uses immutable production Keccak and full
/// private nonzero message rows/pads. Only its public digest enters the
/// simulator; the message is returned to the test caller to compute c.
fn honestly_given(seed: u64) -> (Root, Vec<Vec<B>>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut root = Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([0; 32], true),
    };
    let (rows, columns, encoded, pad) = pcs::geometry(&root).unwrap();
    let message = (0..rows)
        .map(|_| (0..columns).map(|_| B::rand(&mut rng)).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let code = message
        .iter()
        .map(|m| {
            let mut row = m.clone();
            row.extend((0..pad).map(|_| B::rand(&mut rng)));
            rs_encode_to(&row, encoded)
        })
        .collect::<Vec<_>>();
    let mut nodes = (0..encoded)
        .map(|i| hash_col(&code.iter().map(|row| row[i]).collect::<Vec<_>>()))
        .collect::<Vec<_>>();
    while nodes.len() > 1 {
        nodes = nodes
            .chunks_exact(2)
            .map(|p| hash_pair(&p[0], &p[1]))
            .collect();
    }
    root.commitment.root = nodes[0];
    (root, message)
}
fn aggregate(forms: &[Functional], messages: &[Vec<Vec<B>>]) -> E {
    forms
        .iter()
        .zip(messages)
        .map(|(f, m)| {
            f.column
                .iter()
                .enumerate()
                .map(|(j, c)| *c * f.row.iter().zip(m).map(|(r, u)| *r * lift(u[j])).sum::<E>())
                .sum::<E>()
        })
        .sum()
}

#[test]
fn full_tree_public_input_only_simulation_reuses_given_roots_and_all_prior_columns() {
    let (a, ma) = honestly_given(0x484f4e45535441);
    let (b, mb) = honestly_given(0x484f4e45535442);
    let roots = [a, b];
    let messages = [ma, mb];
    let mut simulator = FullTreeSimulator::new(0x46554c4c);
    let mut seen = HashMap::<usize, Vec<B>>::new();
    let mut repeated = 0;
    let mut known_not_queried = 0;
    for opening in 0..pcs::MAX_NATIVE_OPENINGS {
        let mut point = vec![E::zero(); pcs::MIN_VARIABLES];
        point[0] = E::from((opening + 2) as u64);
        point[pcs::MIN_VARIABLES - 1] = E::new(B::from(3u64), B::from(5u64));
        let mut forms = roots
            .iter()
            .map(|root| pcs::mle_functional(root, &point).unwrap())
            .collect::<Vec<_>>();
        // A valid per-root zero functional is not a global zero functional.
        if opening == 0 {
            forms[1].row.fill(E::zero());
            forms[1].column.fill(E::zero());
        }
        let claim = aggregate(&forms, &messages);
        let context = [opening as u8];
        let mut pt = Transcript::new(b"full-tree-native-pcs-public-only-v1");
        let proof = simulator
            .open(&roots, &forms, claim, &context, &mut pt)
            .unwrap();
        let bytes = adamw_pcs_wire::joint_to_bytes(&proof);
        let decoded = adamw_pcs_wire::joint_from_bytes(&bytes, roots.len()).unwrap();
        assert_eq!(adamw_pcs_wire::joint_to_bytes(&decoded), bytes);
        let mut vt = Transcript::new(b"full-tree-native-pcs-public-only-v1");
        pcs::verify_in_programmable_merkle_model(
            &roots,
            &forms,
            claim,
            &context,
            &decoded,
            &mut vt,
            &mut simulator.oracle,
        )
        .unwrap();
        assert_eq!(pt.digest(), vt.digest());
        for (i, response) in decoded.responses.iter().enumerate() {
            let material = &simulator.last_material[i];
            assert_eq!(material.d_tree.root(), response.mask_root);
            assert_eq!(material.z_tree.root(), response.code_blind_root);
            assert_eq!(
                material.d_tree.levels[0].len(),
                pcs::geometry(&roots[i]).unwrap().2
            );
        }
        if opening == 0 {
            assert_eq!(simulator.last_material[1].d, decoded.responses[1].blended);
            let mut bad = decoded.clone();
            bad.responses[0].queries[0].original_path[0][0] ^= 1;
            assert_eq!(
                pcs::verify_in_programmable_merkle_model(
                    &roots,
                    &forms,
                    claim,
                    &context,
                    &bad,
                    &mut Transcript::new(b"full-tree-native-pcs-public-only-v1"),
                    &mut simulator.oracle,
                ),
                Err(pcs::Error::Merkle)
            );
            // A programmed-oracle packet is explicitly not a real-Keccak proof.
            assert_eq!(
                pcs::verify(
                    &roots,
                    &forms,
                    claim,
                    &context,
                    &decoded,
                    &mut Transcript::new(b"full-tree-native-pcs-public-only-v1")
                ),
                Err(pcs::Error::Merkle)
            );
        }
        let response = &decoded.responses[0];
        let now = response
            .queries
            .iter()
            .map(|q| q.index)
            .collect::<std::collections::HashSet<_>>();
        let mut replay = Transcript::new(b"full-tree-native-pcs-public-only-v1");
        pcs::bind_statement(&roots, &forms, claim, &context, &mut replay).unwrap();
        let ds = decoded
            .responses
            .iter()
            .map(|r| r.mask_root)
            .collect::<Vec<_>>();
        let zs = decoded
            .responses
            .iter()
            .map(|r| r.code_blind_root)
            .collect::<Vec<_>>();
        let (rho, alpha) = pcs::bind_masks(&ds, &zs, &roots, &mut replay).unwrap();
        let v_code = rs_encode_ext_to(&response.blended, pcs::geometry(&roots[0]).unwrap().2);
        let t_code = rs_encode_ext_to(&response.code_test, v_code.len());
        // A mask leaf may be public from an earlier opening even if this
        // response does not query it. Check the actual full stored codeword.
        for (&index, column) in &seen {
            if !now.contains(&index) {
                let d = v_code[index]
                    - rho
                        * forms[0]
                            .row
                            .iter()
                            .zip(column)
                            .map(|(a, b)| *a * lift(*b))
                            .sum::<E>();
                let z = t_code[index]
                    - alpha[0][column.len()] * d
                    - alpha[0][..column.len()]
                        .iter()
                        .zip(column)
                        .map(|(a, b)| *a * lift(*b))
                        .sum::<E>();
                assert_eq!(d, simulator.last_material[0].d_code[index]);
                assert_eq!(z, simulator.last_material[0].z_code[index]);
                known_not_queried += 1;
            }
        }
        for q in &response.queries {
            if let Some(previous) = seen.insert(q.index, q.original.clone()) {
                assert_eq!(previous, q.original);
                repeated += 1;
            }
        }
    }
    assert!(repeated > 0 && known_not_queried > 0);
    assert_eq!(
        simulator.oracle.programmed,
        2 + 4 * pcs::MAX_NATIVE_OPENINGS
    );
    for root in &roots {
        let original = &simulator.roots[&root.commitment.root];
        let (_, columns, encoded, pad) = pcs::geometry(root).unwrap();
        assert_eq!(original.openings, pcs::MAX_NATIVE_OPENINGS);
        assert_eq!(original.tree.root(), root.commitment.root);
        assert_eq!(original.code[0].len(), encoded);
        assert_eq!(original.coefficients[0].len(), columns + pad);
        assert!(
            original
                .coefficients
                .iter()
                .all(|row| row[..columns].iter().all(B::is_zero))
        );
    }
    let form = pcs::mle_functional(&roots[0], &vec![E::zero(); pcs::MIN_VARIABLES]).unwrap();
    assert_eq!(
        simulator
            .open(
                &roots[..1],
                &[form],
                E::zero(),
                b"sixth",
                &mut Transcript::new(b"full-tree-native-pcs-public-only-v1")
            )
            .err(),
        Some("native lifetime budget or geometry")
    );
    assert!(simulator.poisoned);
    println!(
        "PCS-only full-tree simulation: given_roots=2 openings_per_root=5 original_leaves_per_root={} final_parent_programs={} known_source_offquery_checks={} repeated_columns={} production_codec_and_verifier=true whole_chain=false",
        pcs::geometry(&roots[0]).unwrap().2,
        simulator.oracle.programmed,
        known_not_queried,
        repeated
    );
}

#[test]
fn full_tree_simulator_conflicting_prior_root_preimage_aborts_without_overwrite() {
    let mut simulator = FullTreeSimulator::new(0x434f4e464c494354);
    let input = pair_input(&[71; 32], &[83; 32]);
    let label = simulator.oracle.query(input.clone());
    let root = Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding(label, true),
    };
    let form = pcs::mle_functional(&root, &vec![E::zero(); root.variables]).unwrap();
    assert_eq!(
        simulator
            .open(
                &[root.clone()],
                &[form.clone()],
                E::zero(),
                b"conflict",
                &mut Transcript::new(b"full-tree-conflict-v1")
            )
            .err(),
        Some("programming would create a known output collision")
    );
    assert_eq!(simulator.oracle.query(input), label);
    assert_eq!(simulator.oracle.programmed, 0);
    assert!(simulator.poisoned);
    assert_eq!(
        simulator
            .open(
                &[root],
                &[form],
                E::zero(),
                b"retry",
                &mut Transcript::new(b"full-tree-conflict-v1")
            )
            .err(),
        Some("poisoned full-tree simulator")
    );
}

#[test]
fn full_tree_public_zero_and_cancelled_mask_polynomials_are_exact_branches() {
    let root = Root {
        variables: pcs::MIN_VARIABLES,
        commitment: LigeroCommitment::with_hiding([19; 32], true),
    };
    let (rows, columns, _, pad) = pcs::geometry(&root).unwrap();
    let length = columns + pad;
    let original = vec![vec![B::from(13u64); length]; rows];
    let row = vec![E::from(3u64); rows];
    let rho = E::from(5u64);
    let v = vec![E::from(7u64); length];
    let t = vec![E::from(11u64); length];
    let a_d = E::from(17u64);
    let mut alpha = row.iter().map(|r| a_d * rho * r).collect::<Vec<_>>();
    alpha.push(a_d);
    let (_, z) = response_polynomials(&original, &row, rho, &alpha, &v, &t);
    assert!(
        z.iter()
            .zip(&t)
            .zip(&v)
            .all(|((z, t), v)| *z == *t - a_d * v)
    );
    let (d, _) = response_polynomials(&original, &vec![E::zero(); rows], rho, &alpha, &v, &t);
    assert_eq!(d, v);
    // This is the explicit public cancellation branch, not a claim that a rare
    // cancellation was forced in the unmodified production SHA transcript.
}
