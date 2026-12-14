//! Reused current full-tree PCS simulation model, integrated with arithmetic.
//! Every original message is an internal dummy-zero vector; no honest private
//! message/pad is an input. SHA is real; only unseen Keccak parent preimages
//! are programmed. This module is compiled only under the test-only parent.
use super::*;
use crate::hash_pcs::rs_encode_to;
use std::collections::HashMap;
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
pub(super) struct Oracle {
    answers: HashMap<Vec<u8>, Digest>,
    preimages: HashMap<Digest, Vec<u8>>,
    rng: StdRng,
    programmed: usize,
    reads: usize,
}
impl Oracle {
    fn from_seed(seed: [u8; 32]) -> Self {
        Self {
            answers: HashMap::new(),
            preimages: HashMap::new(),
            rng: StdRng::from_seed(seed),
            programmed: 0,
            reads: 0,
        }
    }
    pub(super) fn new(seed: u64) -> Self {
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
pub(super) struct PcsSimulator {
    pub(super) oracle: Oracle,
    roots: HashMap<Digest, Original>,
    pub(super) rng: StdRng,
    last_material: Vec<Material>,
    poisoned: bool,
}
impl PcsSimulator {
    pub(super) fn from_seeds(oracle_seed: [u8; 32], sampler_seed: [u8; 32]) -> Self {
        Self {
            oracle: Oracle::from_seed(oracle_seed),
            roots: HashMap::new(),
            rng: StdRng::from_seed(sampler_seed),
            last_material: Vec::new(),
            poisoned: false,
        }
    }
    /// Public oracle prefix only. Already opened native roots must resume this
    /// same model; importing unknown private pad/tree state is unsupported.
    pub(super) fn import_public_history(
        &mut self,
        history: &[(Vec<u8>, [u8; 32])],
    ) -> Result<(), &'static str> {
        if !self.roots.is_empty() {
            return Err("oracle-prefix import after native use");
        }
        for (input, answer) in history {
            self.oracle.program(input.clone(), *answer)?;
        }
        Ok(())
    }
    pub(super) fn public_query(&mut self, input: Vec<u8>) -> [u8; 32] {
        self.oracle.query(input)
    }
    pub(super) fn new(seed: u64) -> Self {
        Self {
            oracle: Oracle::new(seed ^ 0x46554c4c54524545),
            roots: HashMap::new(),
            rng: StdRng::seed_from_u64(seed),
            last_material: Vec::new(),
            poisoned: false,
        }
    }
    pub(super) fn label(&mut self) -> Digest {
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
    pub(super) fn open(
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

impl PcsSimulator {
    pub(super) fn openings(&self) -> Vec<usize> {
        self.roots.values().map(|r| r.openings).collect()
    }
    pub(super) fn root_count(&self) -> usize {
        self.roots.len()
    }
    pub(super) fn programmed(&self) -> usize {
        self.oracle.programmed
    }
    pub(super) fn oracle_reads(&self) -> usize {
        self.oracle.reads
    }
}
