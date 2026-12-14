//! Linked private output-head slice over caller-selected native hiding roots.
//!
//! This coordinator joins indexed tokens, original fixed-profile probability
//! arithmetic, the head's three FIELD matrix contractions and the tied gradient.
//! It does NOT prove the decoder, RMSNorm, scalar log-loss, native GPU floating
//! point equivalence, AdamW, or an unconditional zero-knowledge theorem. All
//! experimental native PCS/masked-sumcheck composition assumptions still apply.
//! The enclosing verifier must supply its EXPECTED public statement. No child
//! statement or plaintext token sequence is accepted from the prover.
use super::head_probability_circuit::Profile;
use super::head_relations::{self as relations, Rule};
use super::indexed_embedding as indexed;
use super::matmul::{self, Matrix};
use super::token_binding_circuit::{LabelRule, Shape};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::hash_pcs::LigeroCommitment;
use crate::wide_exp::WideExpConfig;
use sha2::{Digest, Sha256};
use zkml_verifier::wire::{self, Reader, WireError};

pub const MAX_CONTEXT: usize = 128;
pub const MAX_STATEMENT_BYTES: usize = 2048;
/// Six independently framed, individually bounded components. Decode never
/// allocates based on an unchecked aggregate or child length.
pub const MAX_PROOF_BYTES: usize = indexed::MAX_PROOF_BYTES
    + 2 * relations::MAX_PROOF_BYTES
    + 3 * matmul::MAX_PROOF_BYTES
    + 6 * 8
    + 8;
const STATEMENT_MAGIC: &[u8; 8] = b"PTHDST01";
const PROOF_MAGIC: &[u8; 8] = b"PTHDPR01";

#[derive(Clone)]
pub struct Statement {
    pub shape: Shape,
    pub model_bits: usize,
    /// Approved, fixed configuration; never silently derived from private data.
    pub probability_profile: Profile,
    pub context: Vec<u8>,
    pub tokens: Root,
    pub labels: Root,
    pub embedding: Root,
    pub input: Root,
    pub upstream: Root,
    pub scatter: Root,
    pub probabilities: Root,
    pub logit_gradient: Root,
    pub normalized: Root,
    pub logits: Root,
    pub grad_normalized: Root,
    /// Original producer's physical [features,vocabulary] layout.
    pub head_gradient: Root,
    /// Combined gradient in physical [vocabulary,features] layout.
    pub tied_gradient: Root,
}
#[derive(Clone)]
pub struct Proof {
    pub indexed: indexed::Proof,
    pub probability: relations::Proof,
    pub forward: matmul::Proof,
    pub activation_backward: matmul::Proof,
    pub weight_backward: matmul::Proof,
    pub tied: relations::Proof,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Context,
    Commitment,
    Indexed,
    Probability,
    Forward,
    ActivationBackward,
    WeightBackward,
    Tied,
}

impl Statement {
    pub fn validate(&self) -> Result<(), Error> {
        self.shape.validate().map_err(|_| Error::Shape)?;
        if self.context.len() > MAX_CONTEXT {
            return Err(Error::Context);
        }
        self.probability_profile
            .validate()
            .map_err(|_| Error::Shape)?;
        if self.model_bits == 0
            || self.model_bits > 12
            || self.probability_profile.sequence != self.shape.sequence
            || self.probability_profile.logical_vocab != self.shape.logical_vocab
            || self.probability_profile.storage_vocab
                != self.shape.storage_vocab().map_err(|_| Error::Shape)?
        {
            return Err(Error::Shape);
        }
        indexed_statement(self)?;
        probability_statement(self)?;
        forward_statement(self)?;
        activation_backward_statement(self)?;
        weight_backward_statement(self)?;
        tied_statement(self)?;
        validate_source_opening_budget(self)?;
        Ok(())
    }
}

/// Every operation's context includes a digest of ALL thirteen roots and all
/// numerical, label, layout and run metadata before that operation's queries.
/// Hashing keeps the child contexts below their existing fixed ceilings.
pub fn operation_context(st: &Statement, operation: &[u8]) -> Vec<u8> {
    let mut out = b"PRIVATE-TRAINING-OUTPUT-HEAD-v1\0".to_vec();
    out.extend(Sha256::digest(statement_to_bytes(st)));
    wire::put_bytes(&mut out, operation);
    out
}
pub fn indexed_statement(st: &Statement) -> Result<indexed::Statement, Error> {
    let out = indexed::Statement {
        shape: st.shape,
        model_bits: st.model_bits,
        context: operation_context(st, b"indexed-token-consumers"),
        tokens: st.tokens.clone(),
        labels: st.labels.clone(),
        embedding: st.embedding.clone(),
        input: st.input.clone(),
        upstream: st.upstream.clone(),
        scatter: st.scatter.clone(),
        probabilities: st.probabilities.clone(),
        logit_gradient: st.logit_gradient.clone(),
    };
    out.validate().map_err(|_| Error::Commitment)?;
    Ok(out)
}
pub fn probability_statement(st: &Statement) -> Result<relations::Statement, Error> {
    let out = relations::Statement {
        rule: Rule::Probability(st.probability_profile),
        roots: vec![st.logits.clone(), st.probabilities.clone()],
        context: operation_context(st, b"head-probabilities"),
    };
    out.validate().map_err(|_| Error::Commitment)?;
    Ok(out)
}
fn matrix(root: &Root, transpose: bool) -> Matrix {
    Matrix {
        root: root.clone(),
        transpose,
    }
}
fn ns(st: &Statement) -> Result<usize, Error> {
    st.shape.sequence_bits().map_err(|_| Error::Shape)
}
fn nv(st: &Statement) -> Result<usize, Error> {
    st.shape.vocab_bits().map_err(|_| Error::Shape)
}
/// logits[S,V] = normalized[S,D] * embedding[V,D]^T.
pub fn forward_statement(st: &Statement) -> Result<matmul::Statement, Error> {
    let out = matmul::Statement {
        shape: matmul::Shape {
            log_m: ns(st)?,
            log_k: st.model_bits,
            log_n: nv(st)?,
        },
        a: matrix(&st.normalized, false),
        b: matrix(&st.embedding, true),
        c: matrix(&st.logits, false),
        context: operation_context(st, b"head-forward"),
    };
    out.validate().map_err(|_| Error::Commitment)?;
    Ok(out)
}
/// grad_normalized[S,D] = logit_gradient[S,V] * embedding[V,D].
pub fn activation_backward_statement(st: &Statement) -> Result<matmul::Statement, Error> {
    let out = matmul::Statement {
        shape: matmul::Shape {
            log_m: ns(st)?,
            log_k: nv(st)?,
            log_n: st.model_bits,
        },
        a: matrix(&st.logit_gradient, false),
        b: matrix(&st.embedding, false),
        c: matrix(&st.grad_normalized, false),
        context: operation_context(st, b"head-activation-backward"),
    };
    out.validate().map_err(|_| Error::Commitment)?;
    Ok(out)
}
/// head_gradient[D,V] = normalized[S,D]^T * logit_gradient[S,V].
pub fn weight_backward_statement(st: &Statement) -> Result<matmul::Statement, Error> {
    let out = matmul::Statement {
        shape: matmul::Shape {
            log_m: st.model_bits,
            log_k: ns(st)?,
            log_n: nv(st)?,
        },
        a: matrix(&st.normalized, true),
        b: matrix(&st.logit_gradient, false),
        c: matrix(&st.head_gradient, false),
        context: operation_context(st, b"head-weight-backward"),
    };
    out.validate().map_err(|_| Error::Commitment)?;
    Ok(out)
}
/// tied_gradient[V,D] = scatter[V,D] + head_gradient[D,V]^T.
pub fn tied_statement(st: &Statement) -> Result<relations::Statement, Error> {
    if st.model_bits > 12 {
        return Err(Error::Shape);
    }
    let out = relations::Statement {
        rule: Rule::TiedGradient {
            vocab: st.shape.storage_vocab().map_err(|_| Error::Shape)?,
            features: 1usize << st.model_bits,
        },
        roots: vec![
            st.scatter.clone(),
            st.head_gradient.clone(),
            st.tied_gradient.clone(),
        ],
        context: operation_context(st, b"head-tied-gradient"),
    };
    out.validate().map_err(|_| Error::Commitment)?;
    Ok(out)
}

/// Check the source-root opening demand within this aggregate, including any
/// intentional aliases between semantic tensor roles. Equality is equality of
/// canonical Root bytes (root digest, geometry and hiding flag), not equality of
/// a host pointer or a caller-selected role name. Mask/witness roots are owned
/// by the component proofs and are not source roots in this accounting.
///
/// This is NOT a proof of historical freshness or a global lifetime ledger.
/// Honest prover allocations still retain their original atomic counters; use
/// in earlier/later aggregates and surrounding components must also fit their
/// total lifetime allowance under the native backend's assumptions.
pub fn validate_source_opening_budget(st: &Statement) -> Result<(), Error> {
    let probability_cost = match st.shape.label_rule {
        LabelRule::RowAligned => 2usize,
        LabelRule::ShiftedNextToken => 3usize,
    };
    let costs = [1usize, 1, 3, 1, 1, 2, probability_cost, 3, 2, 2, 1, 2, 1];
    let mut totals: Vec<(Vec<u8>, usize)> = Vec::new();
    for (root, cost) in roots(st).into_iter().zip(costs) {
        let mut key = Vec::new();
        put_root(&mut key, root);
        if let Some((_, used)) = totals.iter_mut().find(|(existing, _)| *existing == key) {
            *used += cost;
            if *used > pcs::MAX_NATIVE_OPENINGS {
                return Err(Error::Commitment);
            }
        } else {
            totals.push((key, cost));
        }
    }
    Ok(())
}

/// With distinct source allocations, native openings consumed by this slice:
/// tokens1 labels1 embedding3 input1 upstream1 scatter2 probabilities2 (row
/// aligned) or3 (shifted), logit_gradient3 normalized2 logits2 grad_normalized1
/// head_gradient2 tied_gradient1. Additional consumers MUST include these costs.
/// Root aliases count repeatedly; no counter is reset by this coordinator.
pub fn verify(st: &Statement, proof: &Proof) -> Result<(), Error> {
    st.validate()?;
    indexed::verify(&indexed_statement(st)?, &proof.indexed).map_err(|_| Error::Indexed)?;
    relations::verify(&probability_statement(st)?, &proof.probability)
        .map_err(|_| Error::Probability)?;
    matmul::verify(&forward_statement(st)?, &proof.forward).map_err(|_| Error::Forward)?;
    matmul::verify(
        &activation_backward_statement(st)?,
        &proof.activation_backward,
    )
    .map_err(|_| Error::ActivationBackward)?;
    matmul::verify(&weight_backward_statement(st)?, &proof.weight_backward)
        .map_err(|_| Error::WeightBackward)?;
    relations::verify(&tied_statement(st)?, &proof.tied).map_err(|_| Error::Tied)?;
    Ok(())
}

fn roots(st: &Statement) -> [&Root; 13] {
    [
        &st.tokens,
        &st.labels,
        &st.embedding,
        &st.input,
        &st.upstream,
        &st.scatter,
        &st.probabilities,
        &st.logit_gradient,
        &st.normalized,
        &st.logits,
        &st.grad_normalized,
        &st.head_gradient,
        &st.tied_gradient,
    ]
}
fn put_root(out: &mut Vec<u8>, root: &Root) {
    wire::put_usize(out, root.variables);
    wire::put_bool(out, root.commitment.hide);
    wire::put_arr32(out, &root.commitment.root);
}
fn get_root(r: &mut Reader<'_>) -> Result<Root, WireError> {
    let variables = r.usize()?;
    let hide = r.bool()?;
    let root = Root {
        variables,
        commitment: LigeroCommitment::with_hiding(r.arr32()?, hide),
    };
    pcs::geometry(&root).map_err(|_| WireError::NonCanonical)?;
    Ok(root)
}
fn get_bytes<'a>(r: &mut Reader<'a>, maximum: usize) -> Result<&'a [u8], WireError> {
    let n = r.read_len()?;
    if n > maximum {
        return Err(WireError::BadLength);
    }
    r.take(n)
}
fn get_u32(r: &mut Reader<'_>) -> Result<u32, WireError> {
    u32::try_from(r.usize()?).map_err(|_| WireError::BadLength)
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = STATEMENT_MAGIC.to_vec();
    wire::put_usize(&mut out, st.shape.sequence);
    wire::put_usize(&mut out, st.shape.logical_vocab);
    out.push(match st.shape.label_rule {
        LabelRule::RowAligned => 0,
        LabelRule::ShiftedNextToken => 1,
    });
    wire::put_usize(&mut out, st.model_bits);
    let p = &st.probability_profile;
    for value in [
        p.sequence,
        p.logical_vocab,
        p.storage_vocab,
        p.config.digit_bits as usize,
        p.config.num_digits as usize,
        p.config.frac_bits as usize,
        p.config.out_frac_bits as usize,
    ] {
        wire::put_usize(&mut out, value);
    }
    wire::put_bytes(&mut out, &st.context);
    for root in roots(st) {
        put_root(&mut out, root);
    }
    out
}
pub fn statement_from_bytes(data: &[u8]) -> Result<Statement, WireError> {
    if data.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != STATEMENT_MAGIC {
        return Err(WireError::BadFraming);
    }
    let sequence = r.usize()?;
    let logical_vocab = r.usize()?;
    let label_rule = match r.u8()? {
        0 => LabelRule::RowAligned,
        1 => LabelRule::ShiftedNextToken,
        _ => return Err(WireError::BadTag),
    };
    let model_bits = r.usize()?;
    let probability_profile = Profile {
        sequence: r.usize()?,
        logical_vocab: r.usize()?,
        storage_vocab: r.usize()?,
        config: WideExpConfig {
            digit_bits: get_u32(&mut r)?,
            num_digits: get_u32(&mut r)?,
            frac_bits: get_u32(&mut r)?,
            out_frac_bits: get_u32(&mut r)?,
        },
    };
    let context = get_bytes(&mut r, MAX_CONTEXT)?.to_vec();
    let st = Statement {
        shape: Shape {
            sequence,
            logical_vocab,
            label_rule,
        },
        model_bits,
        probability_profile,
        context,
        tokens: get_root(&mut r)?,
        labels: get_root(&mut r)?,
        embedding: get_root(&mut r)?,
        input: get_root(&mut r)?,
        upstream: get_root(&mut r)?,
        scatter: get_root(&mut r)?,
        probabilities: get_root(&mut r)?,
        logit_gradient: get_root(&mut r)?,
        normalized: get_root(&mut r)?,
        logits: get_root(&mut r)?,
        grad_normalized: get_root(&mut r)?,
        head_gradient: get_root(&mut r)?,
        tied_gradient: get_root(&mut r)?,
    };
    r.finish()?;
    st.validate().map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}
pub fn proof_to_bytes(p: &Proof) -> Vec<u8> {
    let mut out = PROOF_MAGIC.to_vec();
    wire::put_bytes(&mut out, &indexed::proof_to_bytes(&p.indexed));
    wire::put_bytes(&mut out, &relations::proof_to_bytes(&p.probability));
    wire::put_bytes(&mut out, &matmul::proof_to_bytes(&p.forward));
    wire::put_bytes(&mut out, &matmul::proof_to_bytes(&p.activation_backward));
    wire::put_bytes(&mut out, &matmul::proof_to_bytes(&p.weight_backward));
    wire::put_bytes(&mut out, &relations::proof_to_bytes(&p.tied));
    out
}
pub fn proof_from_bytes(data: &[u8], shifted: bool) -> Result<Proof, WireError> {
    if data.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(data);
    if r.take(8)? != PROOF_MAGIC {
        return Err(WireError::BadFraming);
    }
    let indexed = indexed::proof_from_bytes(get_bytes(&mut r, indexed::MAX_PROOF_BYTES)?, shifted)?;
    let probability =
        relations::proof_from_bytes(get_bytes(&mut r, relations::MAX_PROOF_BYTES)?, 2)?;
    let forward = matmul::proof_from_bytes(get_bytes(&mut r, matmul::MAX_PROOF_BYTES)?)?;
    let activation_backward =
        matmul::proof_from_bytes(get_bytes(&mut r, matmul::MAX_PROOF_BYTES)?)?;
    let weight_backward = matmul::proof_from_bytes(get_bytes(&mut r, matmul::MAX_PROOF_BYTES)?)?;
    let tied = relations::proof_from_bytes(get_bytes(&mut r, relations::MAX_PROOF_BYTES)?, 3)?;
    r.finish()?;
    Ok(Proof {
        indexed,
        probability,
        forward,
        activation_backward,
        weight_backward,
        tied,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn root(tag: u8) -> Root {
        Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding([tag; 32], true),
        }
    }
    fn fixture() -> Statement {
        Statement {
            shape: Shape {
                sequence: 4,
                logical_vocab: 4,
                label_rule: LabelRule::RowAligned,
            },
            model_bits: 2,
            probability_profile: Profile {
                sequence: 4,
                logical_vocab: 4,
                storage_vocab: 4,
                config: WideExpConfig {
                    digit_bits: 8,
                    num_digits: 4,
                    frac_bits: 8,
                    out_frac_bits: 30,
                },
            },
            context: b"approved-program/profile/run/step-1".to_vec(),
            tokens: root(1),
            labels: root(2),
            embedding: root(3),
            input: root(4),
            upstream: root(5),
            scatter: root(6),
            probabilities: root(7),
            logit_gradient: root(8),
            normalized: root(9),
            logits: root(10),
            grad_normalized: root(11),
            head_gradient: root(12),
            tied_gradient: root(13),
        }
    }
    #[test]
    fn head_derivations_join_exact_roots_and_transposed_layouts() {
        let st = fixture();
        st.validate().unwrap();
        let same = super::super::masked_inner_product::same_root;
        let indexed = indexed_statement(&st).unwrap();
        assert!(same(&indexed.embedding, &st.embedding));
        assert!(same(&indexed.logit_gradient, &st.logit_gradient));
        let forward = forward_statement(&st).unwrap();
        assert!(same(&forward.a.root, &st.normalized));
        assert!(same(&forward.b.root, &st.embedding));
        assert!(same(&forward.c.root, &st.logits));
        assert!(!forward.a.transpose && forward.b.transpose && !forward.c.transpose);
        let backward = activation_backward_statement(&st).unwrap();
        assert!(same(&backward.a.root, &st.logit_gradient));
        assert!(same(&backward.b.root, &st.embedding));
        assert!(same(&backward.c.root, &st.grad_normalized));
        assert!(!backward.a.transpose && !backward.b.transpose && !backward.c.transpose);
        let weights = weight_backward_statement(&st).unwrap();
        assert!(same(&weights.a.root, &st.normalized));
        assert!(same(&weights.b.root, &st.logit_gradient));
        assert!(same(&weights.c.root, &st.head_gradient));
        assert!(weights.a.transpose && !weights.b.transpose && !weights.c.transpose);
        let probability = probability_statement(&st).unwrap();
        assert!(same(&probability.roots[0], &st.logits));
        assert!(same(&probability.roots[1], &st.probabilities));
        let tied = tied_statement(&st).unwrap();
        assert!(same(&tied.roots[0], &st.scatter));
        assert!(same(&tied.roots[1], &st.head_gradient));
        assert!(same(&tied.roots[2], &st.tied_gradient));
    }
    #[test]
    fn head_context_binds_all_source_roots_and_disjoint_operations() {
        let st = fixture();
        let original = operation_context(&st, b"head-forward");
        let mut changed = st.clone();
        changed.tokens.commitment.root[0] ^= 1;
        assert_ne!(original, operation_context(&changed, b"head-forward"));
        // Mutate each serialized root in a geometry-valid statement, then
        // require every child operation to receive a different context.
        let bytes = statement_to_bytes(&st);
        let root_bytes = 8 + 1 + 32;
        let root_start = bytes.len() - 13 * root_bytes;
        for which in 0..13 {
            let mut bytes = bytes.clone();
            bytes[root_start + which * root_bytes + 9] ^= 1;
            let changed = statement_from_bytes(&bytes).unwrap();
            for op in [
                b"head-forward".as_slice(),
                b"head-probabilities",
                b"head-activation-backward",
                b"head-weight-backward",
                b"head-tied-gradient",
                b"indexed-token-consumers",
            ] {
                assert_ne!(operation_context(&st, op), operation_context(&changed, op));
            }
        }
        assert_ne!(original, operation_context(&st, b"head-weight-backward"));
        let mut changed = st.clone();
        changed.context.push(0);
        assert_ne!(original, operation_context(&changed, b"head-forward"));
        let mut changed = st.clone();
        changed.shape.label_rule = LabelRule::ShiftedNextToken;
        assert_ne!(original, operation_context(&changed, b"head-forward"));
        let mut changed = st;
        changed.probability_profile.config.frac_bits += 1;
        assert_ne!(original, operation_context(&changed, b"head-forward"));
    }
    #[test]
    fn head_statement_codec_and_profile_checks_fail_closed() {
        let st = fixture();
        let bytes = statement_to_bytes(&st);
        assert_eq!(
            statement_to_bytes(&statement_from_bytes(&bytes).unwrap()),
            bytes
        );
        let mut bad = bytes.clone();
        bad.push(0);
        assert!(statement_from_bytes(&bad).is_err());
        assert!(statement_from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut bad = st.clone();
        bad.probability_profile.logical_vocab = 3;
        assert!(bad.validate().is_err());
        let mut bad = st.clone();
        bad.normalized.commitment.hide = false;
        assert!(bad.validate().is_err());
        let mut bad = st.clone();
        bad.logits.variables += 1;
        assert!(bad.validate().is_err());
        let mut bad = st.clone();
        bad.model_bits = usize::MAX;
        assert!(bad.validate().is_err());
        let mut bad = st;
        bad.context.resize(MAX_CONTEXT + 1, 0);
        assert!(bad.validate().is_err());
        assert!(proof_from_bytes(b"PTHDPR01", false).is_err());
    }
    #[test]
    fn head_source_aliases_respect_combined_five_opening_cap() {
        let st = fixture();
        validate_source_opening_budget(&st).unwrap();
        let mut five = st.clone();
        // Same native allocation in embedding (3) and normalized input (2).
        // Aliases are supported when their aggregate demand remains legal.
        five.normalized = five.embedding.clone();
        validate_source_opening_budget(&five).unwrap();
        five.validate().unwrap();
        let mut six = st.clone();
        // Each role alone fits the cap, but sharing one root requires 3+3.
        six.logit_gradient = six.embedding.clone();
        assert_eq!(validate_source_opening_budget(&six), Err(Error::Commitment));
        assert_eq!(six.validate(), Err(Error::Commitment));
        let mut shifted = st;
        shifted.shape.label_rule = LabelRule::ShiftedNextToken;
        // Row-aligned probability2 + normalized2 + input1 =5; shifted is6.
        shifted.normalized = shifted.probabilities.clone();
        shifted.input = shifted.probabilities.clone();
        assert_eq!(
            validate_source_opening_budget(&shifted),
            Err(Error::Commitment)
        );
        shifted.shape.label_rule = LabelRule::RowAligned;
        validate_source_opening_budget(&shifted).unwrap();
    }

    #[test]
    fn head_swapped_semantic_roles_change_every_child_context() {
        let st = fixture();
        let mut changed = st.clone();
        std::mem::swap(&mut changed.normalized, &mut changed.grad_normalized);
        changed.validate().unwrap();
        assert_ne!(
            indexed_statement(&st).unwrap().context,
            indexed_statement(&changed).unwrap().context
        );
        assert_ne!(
            forward_statement(&st).unwrap().context,
            forward_statement(&changed).unwrap().context
        );
        assert_ne!(
            probability_statement(&st).unwrap().context,
            probability_statement(&changed).unwrap().context
        );
    }
}
