//! Experimental native joint linear-functional opening of fresh hiding PCS
//! roots. The RS/Merkle format is Pierre's original format. Only the aggregate
//! linear claim is disclosed; no per-root evaluation is sent.
//!
//! This is a component argument, NOT a complete ZK AdamW construction. Its
//! algebraic masking argument is conditional on native PCS proximity/binding
//! and fresh-root/random-oracle simulation assumptions. In particular, the
//! original per-opening security floor is not an aggregate security theorem.
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2, lift};
use crate::hash_pcs::{
    LigeroCommitment, absorb_opening_ext, challenge_index, hash_col, hiding_is_a_promise_here,
    lc_split, pad_len, rs_encode_ext_to,
};
use crate::transcript::Transcript;
use ark_ff::{One, PrimeField, Zero};
use sha3::{Digest, Keccak256};

// The data-only auditor boundary owns the versioned policy. Arithmetic and
// codeword checks remain here; a policy constant is not a security theorem.
pub use zkml_verifier::private_training::{
    MASK_NONCE_BYTES, MAX_CONTEXT, MAX_NATIVE_OPENINGS, MAX_ROOTS, MAX_VARIABLES, MIN_VARIABLES,
    NATIVE_MIN_SOUNDNESS_BITS, PCS_QUERIES as QUERIES,
};
// A range column may use a different source functional from small optimizer
// endpoints. The same physical witness root may occur more than once; its
// unchanged atomic opening budget charges every occurrence.
const DOMAIN: &[u8] = b"OP3-NATIVE-JOINT-FUNCTIONAL-v3\0";

#[derive(Clone)]
pub struct Root {
    pub commitment: LigeroCommitment,
    pub variables: usize,
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Functional {
    /// Row combination of the original row-major native PCS message.
    pub row: Vec<E>,
    /// Functional on the combined message columns; hiding-pad weights are zero.
    pub column: Vec<E>,
}
#[derive(Clone, Debug)]
pub struct Query {
    pub index: usize,
    pub original: Vec<B>,
    pub original_path: Vec<[u8; 32]>,
    pub mask: E,
    pub mask_nonce: [u8; MASK_NONCE_BYTES],
    pub mask_path: Vec<[u8; 32]>,
    pub code_blind: E,
    pub code_blind_nonce: [u8; MASK_NONCE_BYTES],
    pub code_blind_path: Vec<[u8; 32]>,
}
#[derive(Clone, Debug)]
pub struct Response {
    pub mask_root: [u8; 32],
    pub blended: Vec<E>,
    pub code_blind_root: [u8; 32],
    pub code_test: Vec<E>,
    pub queries: Vec<Query>,
}
#[derive(Clone, Debug)]
pub struct Proof {
    pub responses: Vec<Response>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Context,
    Hiding,
    ZeroFunctional,
    OpeningBudget,
    Claim,
    Queries,
    Merkle,
    Encoding,
    Entropy,
}

/// Only the new mask tree uses salted leaves. Original PCS leaves and roots
/// retain their existing byte format. A nonce is disclosed only with its leaf.
pub fn hash_private_mask_leaf(value: &E, nonce: &[u8; MASK_NONCE_BYTES]) -> [u8; 32] {
    Keccak256::digest(private_mask_leaf_preimage(value, nonce)).into()
}
const MASK_LEAF_DOMAIN: &[u8] = b"OP3-NATIVE-JOINT-MASK-LEAF-v3\0";
pub(crate) fn private_mask_leaf_preimage(
    value: &E,
    nonce: &[u8; MASK_NONCE_BYTES],
) -> [u8; MASK_LEAF_DOMAIN.len() + 32] {
    let mut input = [0; MASK_LEAF_DOMAIN.len() + 32];
    let n = MASK_LEAF_DOMAIN.len();
    input[..n].copy_from_slice(MASK_LEAF_DOMAIN);
    input[n..n + 8].copy_from_slice(&value.c0.into_bigint().as_ref()[0].to_le_bytes());
    input[n + 8..n + 16].copy_from_slice(&value.c1.into_bigint().as_ref()[0].to_le_bytes());
    input[n + 16..].copy_from_slice(nonce);
    input
}

/// Actual geometry, always derived by the verifier from the original rule.
pub fn geometry(root: &Root) -> Result<(usize, usize, usize, usize), Error> {
    if !(MIN_VARIABLES..=MAX_VARIABLES).contains(&root.variables) {
        return Err(Error::Shape);
    }
    if !root.commitment.hide || !hiding_is_a_promise_here(root.variables, QUERIES, true) {
        return Err(Error::Hiding);
    }
    let lc = lc_split(root.variables, QUERIES);
    let columns = 1usize << lc;
    let rows = 1usize << (root.variables - lc);
    if rows < 2 {
        return Err(Error::Hiding);
    }
    let pad = pad_len(root.variables, QUERIES, true);
    let parameters = crate::adamw_native_soundness::CodeParameters::new(columns, pad, QUERIES)
        .ok_or(Error::Hiding)?;
    if parameters.conservative_bits() < NATIVE_MIN_SOUNDNESS_BITS {
        return Err(Error::Hiding);
    }
    Ok((rows, columns, 2 * columns, pad))
}

/// Public separable functional for a multilinear evaluation. Coordinates are
/// LSB first, as in every original PCS opening.
pub fn mle_functional(root: &Root, point: &[E]) -> Result<Functional, Error> {
    geometry(root)?;
    if point.len() != root.variables {
        return Err(Error::Shape);
    }
    let split = lc_split(root.variables, QUERIES);
    Ok(Functional {
        row: crate::goldilocks::eq_weights(&point[split..]),
        column: crate::goldilocks::eq_weights(&point[..split]),
    })
}

/// Ordinary B-message coefficients from the first row of a minimum two-row
/// root. Packed E coefficients use their separate two-row functional.
pub fn coefficient_functional(root: &Root, weights: &[E]) -> Result<Functional, Error> {
    let (rows, columns, _, _) = geometry(root)?;
    if rows != 2 || weights.is_empty() || weights.len() > columns {
        return Err(Error::Shape);
    }
    let mut column = weights.to_vec();
    column.resize(columns, E::zero());
    Ok(Functional {
        row: vec![E::one(), E::zero()],
        column,
    })
}

pub fn validate(roots: &[Root], forms: &[Functional], context: &[u8]) -> Result<(), Error> {
    if roots.is_empty() || roots.len() > MAX_ROOTS || forms.len() != roots.len() {
        return Err(Error::Shape);
    }
    if context.len() > MAX_CONTEXT {
        return Err(Error::Context);
    }
    let mut nonzero = false;
    for (root, form) in roots.iter().zip(forms) {
        let (rows, columns, _, _) = geometry(root)?;
        if form.row.len() != rows || form.column.len() != columns {
            return Err(Error::Shape);
        }
        // The masks are constrained globally across combined column vectors.
        // Even an all-zero row combination is safe, but would waste an opening.
        nonzero |= form.column.iter().any(|x| !x.is_zero());
    }
    if !nonzero {
        return Err(Error::ZeroFunctional);
    }
    Ok(())
}

pub fn bind_statement(
    roots: &[Root],
    forms: &[Functional],
    claim: E,
    context: &[u8],
    t: &mut Transcript,
) -> Result<(), Error> {
    validate(roots, forms, context)?;
    t.absorb_bytes(DOMAIN);
    t.absorb_bytes(&(context.len() as u64).to_le_bytes());
    t.absorb_bytes(context);
    t.absorb_bytes(&(roots.len() as u64).to_le_bytes());
    t.absorb_bytes(&(QUERIES as u64).to_le_bytes());
    t.absorb_bytes(&(MAX_NATIVE_OPENINGS as u64).to_le_bytes());
    t.absorb_ext_slice(&[claim]);
    for (i, (root, form)) in roots.iter().zip(forms).enumerate() {
        let (rows, columns, encoded, pad) = geometry(root)?;
        t.absorb_bytes(&(i as u64).to_le_bytes());
        t.absorb_bytes(&root.commitment.root);
        t.absorb_bytes(&[u8::from(root.commitment.hide)]);
        for n in [root.variables, rows, columns, encoded, pad] {
            t.absorb_bytes(&(n as u64).to_le_bytes());
        }
        t.absorb_ext_slice(&form.row);
        t.absorb_ext_slice(&form.column);
    }
    Ok(())
}

/// All mask commitments precede the ONE shared challenge. Nonzero challenges
/// avoid the degenerate response that does not bind the original messages.
pub fn bind_masks(
    mask_roots: &[[u8; 32]],
    code_blind_roots: &[[u8; 32]],
    roots: &[Root],
    t: &mut Transcript,
) -> Result<(E, Vec<Vec<E>>), Error> {
    if roots.is_empty()
        || roots.len() > MAX_ROOTS
        || mask_roots.len() != roots.len()
        || code_blind_roots.len() != roots.len()
    {
        return Err(Error::Shape);
    }
    t.absorb_bytes(b"functional-mask-roots");
    t.absorb_bytes(&(mask_roots.len() as u64).to_le_bytes());
    for root in mask_roots {
        t.absorb_bytes(root);
    }
    t.absorb_bytes(b"code-blinder-roots");
    t.absorb_bytes(&(code_blind_roots.len() as u64).to_le_bytes());
    for root in code_blind_roots {
        t.absorb_bytes(root);
    }
    let rho = loop {
        let rho = challenge_goldilocks2(t);
        if !rho.is_zero() {
            break rho;
        }
    };
    let mut mixing = Vec::with_capacity(roots.len());
    for (i, root) in roots.iter().enumerate() {
        let rows = geometry(root)?.0;
        t.absorb_bytes(b"independent-full-row-test");
        t.absorb_bytes(&(i as u64).to_le_bytes());
        t.absorb_bytes(&((rows + 1) as u64).to_le_bytes());
        mixing.push((0..rows + 1).map(|_| challenge_goldilocks2(t)).collect());
    }
    Ok((rho, mixing))
}

pub fn bind_responses(responses: &[Response], t: &mut Transcript) {
    // Bind EVERY response before drawing ANY query, including across roots.
    t.absorb_bytes(&(responses.len() as u64).to_le_bytes());
    for (i, response) in responses.iter().enumerate() {
        t.absorb_bytes(&(i as u64).to_le_bytes());
        t.absorb_bytes(&(response.blended.len() as u64).to_le_bytes());
        absorb_opening_ext(t, &response.blended);
        t.absorb_bytes(&(response.code_test.len() as u64).to_le_bytes());
        absorb_opening_ext(t, &response.code_test);
    }
}

pub fn verify(
    roots: &[Root],
    forms: &[Functional],
    claim: E,
    context: &[u8],
    proof: &Proof,
    t: &mut Transcript,
) -> Result<(), Error> {
    #[cfg(test)]
    if let Some(result) = private_composed_simulator::oracle_scope::native(
        roots, forms, claim, context, proof, t,
    ) {
        return result;
    }
    verify_with_oracle(roots, forms, claim, context, proof, t, &mut FixedKeccak)
}

// The public verifier always uses FixedKeccak. The private generic core lets
// crate unit tests exercise the identical checks in a programmable-RO game;
// there is no production API or flag for replacing its cryptographic oracle.
pub(crate) trait MerkleOracle {
    fn original_leaf(&mut self, column: &[B]) -> [u8; 32];
    fn mask_leaf(&mut self, value: &E, nonce: &[u8; MASK_NONCE_BYTES]) -> [u8; 32];
    fn pair(&mut self, left: &[u8; 32], right: &[u8; 32]) -> [u8; 32];
}
struct FixedKeccak;
impl MerkleOracle for FixedKeccak {
    fn original_leaf(&mut self, column: &[B]) -> [u8; 32] {
        hash_col(column)
    }
    fn mask_leaf(&mut self, value: &E, nonce: &[u8; MASK_NONCE_BYTES]) -> [u8; 32] {
        hash_private_mask_leaf(value, nonce)
    }
    fn pair(&mut self, left: &[u8; 32], right: &[u8; 32]) -> [u8; 32] {
        crate::hash_pcs::hash_pair(left, right)
    }
}
fn path_with_oracle(
    mut h: [u8; 32],
    mut index: usize,
    path: &[[u8; 32]],
    root: &[u8; 32],
    oracle: &mut impl MerkleOracle,
) -> bool {
    for sibling in path {
        h = if index & 1 == 0 {
            oracle.pair(&h, sibling)
        } else {
            oracle.pair(sibling, &h)
        };
        index >>= 1;
    }
    h == *root
}
/// Native multiproofs use the same equations/transcript and replace only
/// authentication. This strategy is private; production hashing is never pluggable.
trait QueryAuthentication {
    fn paths_shape_ok(&self, query: &Query, depth: usize) -> bool;
    fn begin_response(&mut self, _root: &Root, _response: &Response) -> Result<(), Error> {
        Ok(())
    }
    fn query(
        &mut self,
        root: &Root,
        response: &Response,
        query: &Query,
        index: usize,
    ) -> Result<(), Error>;
}
struct PathAuthentication<'a, O: MerkleOracle> {
    oracle: &'a mut O,
}
impl<O: MerkleOracle> QueryAuthentication for PathAuthentication<'_, O> {
    fn paths_shape_ok(&self, q: &Query, depth: usize) -> bool {
        q.original_path.len() == depth
            && q.mask_path.len() == depth
            && q.code_blind_path.len() == depth
    }
    fn query(
        &mut self,
        root: &Root,
        response: &Response,
        query: &Query,
        index: usize,
    ) -> Result<(), Error> {
        let original_leaf = self.oracle.original_leaf(&query.original);
        let mask_leaf = self.oracle.mask_leaf(&query.mask, &query.mask_nonce);
        let code_blind_leaf = self
            .oracle
            .mask_leaf(&query.code_blind, &query.code_blind_nonce);
        if !path_with_oracle(
            original_leaf,
            index,
            &query.original_path,
            &root.commitment.root,
            self.oracle,
        ) || !path_with_oracle(
            mask_leaf,
            index,
            &query.mask_path,
            &response.mask_root,
            self.oracle,
        ) || !path_with_oracle(
            code_blind_leaf,
            index,
            &query.code_blind_path,
            &response.code_blind_root,
            self.oracle,
        ) {
            return Err(Error::Merkle);
        }
        Ok(())
    }
}
fn verify_with_oracle(
    roots: &[Root],
    forms: &[Functional],
    claim: E,
    context: &[u8],
    proof: &Proof,
    t: &mut Transcript,
    oracle: &mut impl MerkleOracle,
) -> Result<(), Error> {
    verify_authenticated(
        roots,
        forms,
        claim,
        context,
        proof,
        t,
        &mut PathAuthentication { oracle },
    )
}

#[path = "adamw_native_private_pcs/backend.rs"]
mod backend;
/// Explicit opt-in native positional Merkle multiproofs; defaults remain paths.
#[path = "adamw_native_private_pcs/multiproof.rs"]
pub mod multiproof;
pub use backend::{BundleLimits, OpeningBundle, OpeningMode, VerifierAccelerator, VerifierBackend};

fn verify_authenticated(
    roots: &[Root],
    forms: &[Functional],
    claim: E,
    context: &[u8],
    proof: &Proof,
    t: &mut Transcript,
    authentication: &mut impl QueryAuthentication,
) -> Result<(), Error> {
    validate(roots, forms, context)?;
    if proof.responses.len() != roots.len() {
        return Err(Error::Shape);
    }
    for (root, response) in roots.iter().zip(&proof.responses) {
        let (rows, columns, encoded, pad) = geometry(root)?;
        let depth = encoded.trailing_zeros() as usize;
        if response.blended.len() != columns + pad
            || response.code_test.len() != columns + pad
            || response.queries.len() != QUERIES
        {
            return Err(Error::Shape);
        }
        if response.queries.iter().any(|q| {
            q.index >= encoded
                || q.original.len() != rows
                || !authentication.paths_shape_ok(q, depth)
        }) {
            return Err(Error::Shape);
        }
    }
    bind_statement(roots, forms, claim, context, t)?;
    let masks: Vec<_> = proof.responses.iter().map(|r| r.mask_root).collect();
    let code_blinders: Vec<_> = proof.responses.iter().map(|r| r.code_blind_root).collect();
    let (rho, mixing) = bind_masks(&masks, &code_blinders, roots, t)?;
    let value = forms
        .iter()
        .zip(&proof.responses)
        .fold(E::zero(), |sum, (form, response)| {
            sum + form
                .column
                .iter()
                .zip(&response.blended)
                .fold(E::zero(), |s, (a, b)| s + *a * b)
        });
    if value != rho * claim {
        return Err(Error::Claim);
    }
    bind_responses(&proof.responses, t);
    for (((root, form), response), alpha) in
        roots.iter().zip(forms).zip(&proof.responses).zip(&mixing)
    {
        let (rows, _, encoded, _) = geometry(root)?;
        if alpha.len() != rows + 1 {
            return Err(Error::Shape);
        }
        authentication.begin_response(root, response)?;
        let codeword = rs_encode_ext_to(&response.blended, encoded);
        let code_test = rs_encode_ext_to(&response.code_test, encoded);
        for query in &response.queries {
            let index = challenge_index::<B>(t, encoded);
            if query.index != index {
                return Err(Error::Queries);
            }
            authentication.query(root, response, query, index)?;
            let original = form
                .row
                .iter()
                .zip(&query.original)
                .fold(E::zero(), |s, (a, b)| s + *a * lift(*b));
            if codeword[index] != rho * original + query.mask {
                return Err(Error::Encoding);
            }
            let row_test = alpha[..rows]
                .iter()
                .zip(&query.original)
                .fold(E::zero(), |s, (a, b)| s + *a * lift(*b))
                + alpha[rows] * query.mask
                + query.code_blind;
            if code_test[index] != row_test {
                return Err(Error::Encoding);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
pub(crate) fn verify_in_programmable_merkle_model(
    roots: &[Root],
    forms: &[Functional],
    claim: E,
    context: &[u8],
    proof: &Proof,
    t: &mut Transcript,
    oracle: &mut impl MerkleOracle,
) -> Result<(), Error> {
    verify_with_oracle(roots, forms, claim, context, proof, t, oracle)
}

#[cfg(test)]
mod aggregate_claim_regression_tests {
    use super::*;
    use crate::hash_pcs::{hash_col, hash_pair};

    const LABEL: &[u8] = b"native-aggregate-claim-guard-real-keccak-v1";
    const CONTEXT: &[u8] = b"zero-codeword-has-zero-functional";

    fn constant_tree(mut leaf: [u8; 32], depth: usize) -> ([u8; 32], Vec<[u8; 32]>) {
        let mut path = Vec::with_capacity(depth);
        for _ in 0..depth {
            path.push(leaf);
            leaf = hash_pair(&leaf, &leaf);
        }
        (leaf, path)
    }

    /// The committed message and both masks are identically zero. These are
    /// legal adversarial codewords, not honestly randomized hiding witnesses.
    /// Derive EVERY challenge from the supplied claim, including a false one:
    /// a negative must reach Claim, not merely fail at a changed query index.
    fn zero_codeword_proof_for_claim(claim: E) -> (Vec<Root>, Vec<Functional>, Proof) {
        let placeholder = Root {
            variables: MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding([1; 32], true),
        };
        let (rows, columns, encoded, pad) = geometry(&placeholder).unwrap();
        let depth = encoded.trailing_zeros() as usize;
        let original = vec![B::zero(); rows];
        let (original_root, original_path) = constant_tree(hash_col(&original), depth);
        let mask_nonce = [1; MASK_NONCE_BYTES];
        let code_blind_nonce = [2; MASK_NONCE_BYTES];
        let (mask_root, mask_path) =
            constant_tree(hash_private_mask_leaf(&E::zero(), &mask_nonce), depth);
        let (code_blind_root, code_blind_path) =
            constant_tree(hash_private_mask_leaf(&E::zero(), &code_blind_nonce), depth);
        let roots = vec![Root {
            variables: MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding(original_root, true),
        }];
        let mut row = vec![E::zero(); rows];
        let mut column = vec![E::zero(); columns];
        row[0] = E::one();
        column[0] = E::one();
        let forms = vec![Functional { row, column }];
        let mut transcript = Transcript::new(LABEL);
        bind_statement(&roots, &forms, claim, CONTEXT, &mut transcript).unwrap();
        let (rho, _) =
            bind_masks(&[mask_root], &[code_blind_root], &roots, &mut transcript).unwrap();
        assert!(!rho.is_zero());
        let mut response = Response {
            mask_root,
            blended: vec![E::zero(); columns + pad],
            code_blind_root,
            code_test: vec![E::zero(); columns + pad],
            queries: Vec::with_capacity(QUERIES),
        };
        bind_responses(std::slice::from_ref(&response), &mut transcript);
        for _ in 0..QUERIES {
            let index = challenge_index::<B>(&mut transcript, encoded);
            response.queries.push(Query {
                index,
                original: original.clone(),
                original_path: original_path.clone(),
                mask: E::zero(),
                mask_nonce,
                mask_path: mask_path.clone(),
                code_blind: E::zero(),
                code_blind_nonce,
                code_blind_path: code_blind_path.clone(),
            });
        }
        (
            roots,
            forms,
            Proof {
                responses: vec![response],
            },
        )
    }

    #[test]
    fn native_aggregate_claim_guard_rejects_a_transcript_consistent_false_claim() {
        let (roots, forms, valid) = zero_codeword_proof_for_claim(E::zero());
        assert_eq!(
            verify(
                &roots,
                &forms,
                E::zero(),
                CONTEXT,
                &valid,
                &mut Transcript::new(LABEL)
            ),
            Ok(())
        );
        let (roots, forms, false_claim) = zero_codeword_proof_for_claim(E::one());
        // All Merkle paths, zero-codeword equations and challenge indices were
        // built for claim=1. Deleting the aggregate-claim equality accepts this
        // proof, so this regression independently pins that load-bearing guard.
        assert_eq!(
            verify(
                &roots,
                &forms,
                E::one(),
                CONTEXT,
                &false_claim,
                &mut Transcript::new(LABEL)
            ),
            Err(Error::Claim)
        );
    }
}

#[cfg(test)]
#[path = "adamw_private_composed_simulator/mod.rs"]
mod private_composed_simulator;
