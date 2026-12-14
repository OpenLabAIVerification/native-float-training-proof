//! PCS-only executable privacy games and padding/rank regressions.
//!
//! These test-only models program Keccak and use the production SHA transcript
//! and native PCS verification checks. The simulator receives no private message
//! or hiding pad. A simulated packet is NOT a proof for immutable real Keccak.
//! These tests do not simulate SSA/GKR/LogUp arithmetic and do not establish a
//! complete zero-knowledge or soundness composition theorem for training/AdamW.
use crate::adamw_native_private_pcs::{self as pcs, Functional, Root};
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, lift};
use crate::hash_pcs::{LigeroCommitment, challenge_index, rs_encode_ext_to};
use crate::transcript::Transcript;
use ark_ff::{Field, One, PrimeField, UniformRand, Zero};
use ark_std::rand::{RngCore, SeedableRng, rngs::StdRng};
use std::collections::HashMap;

#[path = "adamw_pcs_full_tree_privacy_tests.rs"]
mod full_tree;

type Digest = [u8; 32];
fn original_input(column: &[B]) -> Vec<u8> {
    column
        .iter()
        .flat_map(|x| x.into_bigint().0[0].to_le_bytes())
        .collect()
}
fn pair_input(a: &Digest, b: &Digest) -> Vec<u8> {
    a.iter().chain(b).copied().collect()
}

/// One global oracle, with read/program history retained across ALL packets.
/// Conflicting prior answers cause an explicit abort, never silent overwriting.
struct Oracle {
    answers: HashMap<Vec<u8>, Digest>,
    preimages: HashMap<Digest, Vec<u8>>,
    rng: StdRng,
    programmed: usize,
    reads: usize,
}
impl Oracle {
    fn new(seed: u64) -> Self {
        Self {
            answers: HashMap::new(),
            preimages: HashMap::new(),
            rng: StdRng::seed_from_u64(seed),
            programmed: 0,
            reads: 0,
        }
    }
    fn random(&mut self) -> Digest {
        let mut x = [0; 32];
        self.rng.fill_bytes(&mut x);
        x
    }
    fn program(&mut self, input: Vec<u8>, answer: Digest) -> Result<(), &'static str> {
        if let Some(old) = self.answers.get(&input) {
            if old != &answer {
                return Err("incompatible prior oracle answer");
            }
            return Ok(());
        }
        if let Some(old_input) = self.preimages.get(&answer) {
            if old_input != &input {
                return Err("programming would create a known output collision");
            }
        }
        self.preimages.insert(answer, input.clone());
        self.answers.insert(input, answer);
        self.programmed += 1;
        Ok(())
    }
    fn query(&mut self, input: Vec<u8>) -> Digest {
        self.reads += 1;
        if let Some(x) = self.answers.get(&input) {
            return *x;
        }
        let x = self.random();
        // Abort on an ordinary collision; its probability is in the bound.
        assert!(
            !self.preimages.contains_key(&x),
            "oracle collision bad event"
        );
        self.preimages.insert(x, input.clone());
        self.answers.insert(input, x);
        x
    }
    fn known_pair(&self, answer: &Digest) -> Result<Option<(Digest, Digest)>, &'static str> {
        match self.preimages.get(answer) {
            None => Ok(None),
            Some(input) if input.len() == 64 => {
                let mut left = [0; 32];
                let mut right = [0; 32];
                left.copy_from_slice(&input[..32]);
                right.copy_from_slice(&input[32..]);
                Ok(Some((left, right)))
            }
            Some(_) => Err("known parent preimage is not a pair"),
        }
    }
}
impl pcs::MerkleOracle for Oracle {
    fn original_leaf(&mut self, c: &[B]) -> Digest {
        self.query(original_input(c))
    }
    fn mask_leaf(&mut self, v: &E, n: &[u8; pcs::MASK_NONCE_BYTES]) -> Digest {
        self.query(pcs::private_mask_leaf_preimage(v, n).to_vec())
    }
    fn pair(&mut self, a: &Digest, b: &Digest) -> Digest {
        self.query(pair_input(a, b))
    }
}

/// Sparse backwards extension of an already fixed public Merkle root. Node
/// labels and paths revealed earlier remain fixed when a new path is requested.
#[derive(Clone)]
struct Frontier {
    depth: usize,
    nodes: HashMap<(usize, usize), Digest>,
}
impl Frontier {
    fn new(root: Digest, depth: usize) -> Self {
        Self {
            depth,
            nodes: HashMap::from([((depth, 0), root)]),
        }
    }
    fn path(
        &mut self,
        index: usize,
        oracle: &mut Oracle,
    ) -> Result<(Digest, Vec<Digest>), &'static str> {
        if index >= 1usize << self.depth {
            return Err("path index");
        }
        let mut node = 0;
        for level in (1..=self.depth).rev() {
            let parent = self.nodes[&(level, node)];
            let lkey = (level - 1, 2 * node);
            let rkey = (level - 1, 2 * node + 1);
            let (left, right) = if let Some((left, right)) = oracle.known_pair(&parent)? {
                if self.nodes.get(&lkey).is_some_and(|v| *v != left)
                    || self.nodes.get(&rkey).is_some_and(|v| *v != right)
                {
                    return Err("frontier conflicts with prior parent preimage");
                }
                self.nodes.insert(lkey, left);
                self.nodes.insert(rkey, right);
                (left, right)
            } else {
                let left = *self.nodes.entry(lkey).or_insert_with(|| oracle.random());
                let right = *self.nodes.entry(rkey).or_insert_with(|| oracle.random());
                (left, right)
            };
            oracle.program(pair_input(&left, &right), parent)?;
            node = 2 * node + ((index >> (level - 1)) & 1);
        }
        let siblings = (0..self.depth)
            .map(|level| self.nodes[&(level, (index >> level) ^ 1)])
            .collect();
        Ok((self.nodes[&(0, index)], siblings))
    }
}
struct OriginalView {
    variables: usize,
    openings: usize,
    frontier: Frontier,
    columns: HashMap<usize, Vec<B>>,
}
struct Simulator {
    oracle: Oracle,
    roots: HashMap<Digest, OriginalView>,
    rng: StdRng,
}
impl Simulator {
    fn new(seed: u64) -> Self {
        Self {
            oracle: Oracle::new(seed ^ 0x4155444954),
            roots: HashMap::new(),
            rng: StdRng::seed_from_u64(seed),
        }
    }
    fn root(&mut self, variables: usize) -> Root {
        let mut root = [0; 32];
        self.rng.fill_bytes(&mut root);
        Root {
            commitment: LigeroCommitment::with_hiding(root, true),
            variables,
        }
    }
    /// Input is PUBLIC roots/forms/aggregate/context/transcript only. Original
    /// messages, RS pads, algebra coefficients and private recipe are absent.
    fn open(
        &mut self,
        roots: &[Root],
        forms: &[Functional],
        claim: E,
        context: &[u8],
        t: &mut Transcript,
    ) -> Result<pcs::Proof, &'static str> {
        pcs::validate(roots, forms, context).map_err(|_| "public shape")?;
        for root in roots {
            let geometry = pcs::geometry(root).map_err(|_| "root geometry")?;
            let entry = self
                .roots
                .entry(root.commitment.root)
                .or_insert_with(|| OriginalView {
                    variables: root.variables,
                    openings: 0,
                    frontier: Frontier::new(
                        root.commitment.root,
                        geometry.2.trailing_zeros() as usize,
                    ),
                    columns: HashMap::new(),
                });
            if entry.variables != root.variables || entry.openings >= pcs::MAX_NATIVE_OPENINGS {
                return Err("native lifetime budget or geometry");
            }
            entry.openings += 1;
        }
        pcs::bind_statement(roots, forms, claim, context, t).map_err(|_| "statement")?;
        // Commit opaque roots FIRST; use the unmodified actual SHA transcript.
        // Only Keccak is programmed, so no SHA-prefix entropy term is needed.
        let mask_roots: Vec<_> = roots
            .iter()
            .map(|_| {
                let mut h = [0; 32];
                self.rng.fill_bytes(&mut h);
                h
            })
            .collect();
        let code_blind_roots: Vec<_> = roots
            .iter()
            .map(|_| {
                let mut h = [0; 32];
                self.rng.fill_bytes(&mut h);
                h
            })
            .collect();
        let (rho, mixing) = pcs::bind_masks(&mask_roots, &code_blind_roots, roots, t)
            .map_err(|_| "mask transcript")?;
        let mut responses: Vec<_> = roots
            .iter()
            .zip(&mask_roots)
            .zip(&code_blind_roots)
            .map(|((root, hash), code_hash)| {
                let (_, columns, _, pad) = pcs::geometry(root).unwrap();
                pcs::Response {
                    mask_root: *hash,
                    blended: (0..columns + pad).map(|_| E::rand(&mut self.rng)).collect(),
                    code_blind_root: *code_hash,
                    code_test: (0..columns + pad).map(|_| E::rand(&mut self.rng)).collect(),
                    queries: vec![],
                }
            })
            .collect();
        let pivot = forms
            .iter()
            .enumerate()
            .find_map(|(i, f)| f.column.iter().position(|a| !a.is_zero()).map(|j| (i, j)))
            .ok_or("zero functional")?;
        let sum: E = forms
            .iter()
            .zip(&responses)
            .map(|(f, v)| {
                f.column
                    .iter()
                    .zip(&v.blended)
                    .map(|(a, b)| *a * b)
                    .sum::<E>()
            })
            .sum();
        responses[pivot.0].blended[pivot.1] +=
            (rho * claim - sum) * forms[pivot.0].column[pivot.1].inverse().unwrap();
        pcs::bind_responses(&responses, t);
        for (root_i, ((root, form), response)) in
            roots.iter().zip(forms).zip(&mut responses).enumerate()
        {
            let (rows, _, encoded, _) = pcs::geometry(root).unwrap();
            let code = rs_encode_ext_to(&response.blended, encoded);
            let code_test = rs_encode_ext_to(&response.code_test, encoded);
            let mut masks = Frontier::new(response.mask_root, encoded.trailing_zeros() as usize);
            let mut code_masks =
                Frontier::new(response.code_blind_root, encoded.trailing_zeros() as usize);
            let mut code_values: HashMap<usize, (E, [u8; pcs::MASK_NONCE_BYTES])> = HashMap::new();
            let mut mask_values: HashMap<usize, (E, [u8; pcs::MASK_NONCE_BYTES])> = HashMap::new();
            let original = self.roots.get_mut(&root.commitment.root).unwrap();
            for _ in 0..pcs::QUERIES {
                let index = challenge_index::<B>(t, encoded);
                let column = original
                    .columns
                    .entry(index)
                    .or_insert_with(|| {
                        (0..rows)
                            .map(|_| B::rand(&mut self.rng))
                            .collect::<Vec<_>>()
                    })
                    .clone();
                let (leaf, original_path) = original.frontier.path(index, &mut self.oracle)?;
                self.oracle.program(original_input(&column), leaf)?;
                let row_value: E = form
                    .row
                    .iter()
                    .zip(&column)
                    .map(|(a, b)| *a * lift(*b))
                    .sum();
                let value = code[index] - rho * row_value;
                let (mask, nonce) = *mask_values.entry(index).or_insert_with(|| {
                    let mut n = [0; pcs::MASK_NONCE_BYTES];
                    self.rng.fill_bytes(&mut n);
                    (value, n)
                });
                if mask != value {
                    return Err("repeated mask inconsistency");
                }
                let (leaf, mask_path) = masks.path(index, &mut self.oracle)?;
                self.oracle.program(
                    pcs::private_mask_leaf_preimage(&mask, &nonce).to_vec(),
                    leaf,
                )?;
                let z_value = code_test[index]
                    - mixing[root_i][rows] * mask
                    - mixing[root_i][..rows]
                        .iter()
                        .zip(&column)
                        .map(|(a, b)| *a * lift(*b))
                        .sum::<E>();
                let (code_blind, code_blind_nonce) =
                    *code_values.entry(index).or_insert_with(|| {
                        let mut n = [0; pcs::MASK_NONCE_BYTES];
                        self.rng.fill_bytes(&mut n);
                        (z_value, n)
                    });
                if code_blind != z_value {
                    return Err("repeated code-blinder inconsistency");
                }
                let (leaf, code_blind_path) = code_masks.path(index, &mut self.oracle)?;
                self.oracle.program(
                    pcs::private_mask_leaf_preimage(&code_blind, &code_blind_nonce).to_vec(),
                    leaf,
                )?;
                response.queries.push(pcs::Query {
                    index,
                    original: column,
                    original_path,
                    mask,
                    mask_nonce: nonce,
                    mask_path,
                    code_blind,
                    code_blind_nonce,
                    code_blind_path,
                });
            }
        }
        Ok(pcs::Proof { responses })
    }
}

#[test]
fn repeated_root_simulation_preserves_all_prior_paths_and_stops_at_budget() {
    let mut sim = Simulator::new(0x524550454154);
    let root = sim.root(pcs::MIN_VARIABLES);
    let mut old: HashMap<usize, Vec<B>> = HashMap::new();
    for i in 0..pcs::MAX_NATIVE_OPENINGS {
        let mut p = vec![E::zero(); root.variables];
        p[0] = E::from((i + 2) as u64);
        let form = pcs::mle_functional(&root, &p).unwrap();
        let context = [i as u8];
        let mut pt = Transcript::new(b"reused-root-privacy-game");
        let mut vt = Transcript::new(b"reused-root-privacy-game");
        let claim = E::from(71u64);
        let proof = sim
            .open(&[root.clone()], &[form.clone()], claim, &context, &mut pt)
            .unwrap();
        pcs::verify_in_programmable_merkle_model(
            &[root.clone()],
            &[form],
            claim,
            &context,
            &proof,
            &mut vt,
            &mut sim.oracle,
        )
        .unwrap();
        assert_eq!(pt.digest(), vt.digest());
        for query in &proof.responses[0].queries {
            if let Some(column) = old.insert(query.index, query.original.clone()) {
                assert_eq!(column, query.original);
            }
        }
    }
    let form = pcs::mle_functional(&root, &vec![E::zero(); root.variables]).unwrap();
    assert_eq!(
        sim.open(
            &[root],
            &[form],
            E::zero(),
            b"sixth",
            &mut Transcript::new(b"reused-root-privacy-game")
        )
        .err(),
        Some("native lifetime budget or geometry")
    );
}

#[test]
fn simulator_never_overwrites_an_existing_oracle_answer() {
    let mut oracle = Oracle::new(1);
    oracle.program(vec![1, 2, 3], [9; 32]).unwrap();
    assert_eq!(
        oracle.program(vec![1, 2, 3], [8; 32]),
        Err("incompatible prior oracle answer")
    );
    assert_eq!(oracle.query(vec![1, 2, 3]), [9; 32]);
    let root = [17; 32];
    let mut tree = Frontier::new(root, 5);
    let (_, path) = tree.path(3, &mut oracle).unwrap();
    let table = oracle.answers.clone();
    for index in [17, 3, 2, 17] {
        tree.path(index, &mut oracle).unwrap();
    }
    for (input, answer) in table {
        assert_eq!(oracle.query(input), answer);
    }
    assert_eq!(tree.path(3, &mut oracle).unwrap().1, path);
}

#[test]
fn mask_leaf_model_uses_exact_production_preimage_bytes() {
    let value = E::new(B::from(7u64), B::from(11u64));
    let nonce = [19; pcs::MASK_NONCE_BYTES];
    use sha3::{Digest, Keccak256};
    // Pin V2 protocol bytes independently of the helper used by the oracle;
    // comparing the hash helper to itself would not detect a domain/limb drift.
    let mut expected = b"OP3-NATIVE-JOINT-MASK-LEAF-v3\0".to_vec();
    expected.extend([7, 0, 0, 0, 0, 0, 0, 0, 11, 0, 0, 0, 0, 0, 0, 0]);
    expected.extend([19; 16]);
    assert_eq!(
        pcs::private_mask_leaf_preimage(&value, &nonce).as_slice(),
        expected
    );
    assert_eq!(
        pcs::hash_private_mask_leaf(&value, &nonce),
        <[u8; 32]>::from(Keccak256::digest(&expected))
    );
}

#[test]
fn deferred_frontier_reuses_prequeried_parent_preimages() {
    let mut oracle = Oracle::new(0x5052494f52);
    let leaf0 = [31; 32];
    let leaf1 = [47; 32];
    let right = [59; 32];
    let left = oracle.query(pair_input(&leaf0, &leaf1));
    let root = oracle.query(pair_input(&left, &right));
    let prior = oracle.answers.clone();
    let mut tree = Frontier::new(root, 2);
    let (leaf, path) = tree.path(0, &mut oracle).unwrap();
    assert_eq!(leaf, leaf0);
    assert_eq!(path, vec![leaf1, right]);
    tree.path(3, &mut oracle).unwrap();
    assert_eq!(
        tree.path(0, &mut oracle).unwrap(),
        (leaf0, vec![leaf1, right])
    );
    for (input, answer) in prior {
        assert_eq!(oracle.query(input), answer);
    }
    assert_eq!(oracle.known_pair(&root).unwrap(), Some((left, right)));
    assert_eq!(oracle.known_pair(&left).unwrap(), Some((leaf0, leaf1)));
}

#[test]
fn deferred_frontier_refuses_conflicting_or_arbitrary_external_roots() {
    let mut oracle = Oracle::new(0x434f4e46);
    let left = [2; 32];
    let right = [3; 32];
    let root = oracle.query(pair_input(&left, &right));
    let mut tree = Frontier::new(root, 1);
    tree.nodes.insert((0, 0), [99; 32]);
    assert_eq!(
        tree.path(0, &mut oracle).err(),
        Some("frontier conflicts with prior parent preimage")
    );
    assert_eq!(oracle.known_pair(&root).unwrap(), Some((left, right)));
    assert_eq!(
        oracle.program(pair_input(&[5; 32], &[6; 32]), root),
        Err("programming would create a known output collision")
    );
    let nonpair_root = oracle.query(vec![1, 2, 3]);
    let mut arbitrary = Frontier::new(nonpair_root, 1);
    assert_eq!(
        arbitrary.path(0, &mut oracle).err(),
        Some("known parent preimage is not a pair")
    );
}

fn privacy_matrix_rank(mut matrix: Vec<Vec<B>>, columns: usize) -> usize {
    assert!(matrix.iter().all(|row| row.len() == columns));
    let mut pivot = 0;
    for column in 0..columns {
        let Some(row) = (pivot..matrix.len()).find(|&r| !matrix[r][column].is_zero()) else {
            continue;
        };
        matrix.swap(pivot, row);
        let inverse = matrix[pivot][column].inverse().unwrap();
        for j in column..columns {
            matrix[pivot][j] *= inverse;
        }
        let normalized = matrix[pivot].clone();
        for r in 0..matrix.len() {
            if r == pivot {
                continue;
            }
            let factor = matrix[r][column];
            for j in column..columns {
                matrix[r][j] -= factor * normalized[j];
            }
        }
        pivot += 1;
        if pivot == matrix.len() {
            break;
        }
    }
    pivot
}
fn privacy_rank_increment(known: &[Vec<B>], new: &[Vec<B>], columns: usize) -> usize {
    let before = privacy_matrix_rank(known.to_vec(), columns);
    let mut all = known.to_vec();
    all.extend_from_slice(new);
    privacy_matrix_rank(all, columns) - before
}
/// ALL independently sampled row pads -> one complete original column.
/// Conditioning on the semantic witness contributes only known shifts.
fn privacy_pad_column(rows: usize, pad: usize, message_columns: usize, x: B) -> Vec<Vec<B>> {
    assert!(!x.is_zero());
    (0..rows)
        .map(|row| {
            let mut equation = vec![B::zero(); rows * pad];
            let mut power = x.pow([message_columns as u64]);
            for j in 0..pad {
                equation[row * pad + j] = power;
                power *= x;
            }
            equation
        })
        .collect()
}

#[test]
fn native_padding_vandermonde_has_full_joint_new_column_rank() {
    use ark_ff::FftField;
    let omega = B::get_root_of_unity(16).unwrap();
    let (rows, pad) = (2, 4);
    let columns = rows * pad;
    let mut prior = privacy_pad_column(rows, pad, 4, omega.pow([1u64]));
    prior.extend(privacy_pad_column(rows, pad, 4, omega.pow([3u64])));
    let new = privacy_pad_column(rows, pad, 4, omega.pow([7u64]));
    assert_eq!(privacy_matrix_rank(prior.clone(), columns), 4);
    assert_eq!(privacy_rank_increment(&prior, &new, columns), rows);
    let repeated = privacy_pad_column(rows, pad, 4, omega.pow([1u64]));
    assert_eq!(privacy_rank_increment(&prior, &repeated, columns), 0);
    let mut one_extra = vec![B::zero(); columns];
    one_extra[pad - 1] = B::one();
    let mut partial = prior.clone();
    partial.push(one_extra);
    assert_eq!(privacy_rank_increment(&partial, &new, columns), rows);
    let root = Root {
        commitment: LigeroCommitment::with_hiding([0; 32], true),
        variables: pcs::MIN_VARIABLES,
    };
    let (native_rows, _, _, native_pad) = pcs::geometry(&root).unwrap();
    assert_eq!(native_rows, 2);
    assert_eq!(native_pad, crate::hash_pcs::K_MAX_OPENINGS * pcs::QUERIES);
    assert_eq!(
        native_pad - pcs::MAX_NATIVE_OPENINGS * pcs::QUERIES,
        pcs::QUERIES
    );
}

#[test]
fn auxiliary_pad_disclosure_can_exhaust_nominal_residual_entropy() {
    use ark_ff::FftField;
    let omega = B::get_root_of_unity(16).unwrap();
    let (rows, pad) = (2, 4);
    let columns = rows * pad;
    let mut prior = privacy_pad_column(rows, pad, 4, omega.pow([1u64]));
    prior.extend(privacy_pad_column(rows, pad, 4, omega.pow([3u64])));
    let new = privacy_pad_column(rows, pad, 4, omega.pow([7u64]));
    assert_eq!(privacy_rank_increment(&prior, &new, columns), rows);
    for row in 0..rows {
        for j in 2..pad {
            let mut exposed = vec![B::zero(); columns];
            exposed[row * pad + j] = B::one();
            prior.push(exposed);
        }
    }
    assert_eq!(privacy_matrix_rank(prior.clone(), columns), columns);
    assert_eq!(privacy_rank_increment(&prior, &new, columns), 0);
}

#[test]
fn per_row_marginal_rank_does_not_imply_joint_leaf_entropy() {
    let (rows, pad) = (2, 4);
    let columns = rows * pad;
    let aux: Vec<Vec<B>> = (0..pad)
        .map(|j| {
            let mut equation = vec![B::zero(); columns];
            equation[j] = B::one();
            equation[pad + j] = -B::one();
            equation
        })
        .collect();
    let new = privacy_pad_column(rows, pad, 4, B::from(7u64));
    assert_eq!(privacy_rank_increment(&aux, &new[..1], columns), 1);
    assert_eq!(privacy_rank_increment(&aux, &new[1..], columns), 1);
    assert_eq!(privacy_rank_increment(&aux, &new, columns), 1);
    assert_ne!(privacy_rank_increment(&aux, &new, columns), rows);
}
