//! Private ordered-token / label binding and compact selector evaluation.
//!
//! The caller supplies the expected public request and roots. A consuming
//! gather/scatter verifier must check the request point is EXACTLY its terminal
//! point, and fix all consumed roots before deriving that point. The standalone
//! point helper is for component fixtures, not a proof of embedding selection.
//!
//! Reuses direct SSA kernels, private indexed LogUp and native PCS joins.
//! Security remains conditional on native PCS, masking and LogUp composition.
//! This module
//! establishes neither dataset provenance nor privacy of surrounding training.
use super::token_binding_circuit::{self as circuit, LabelRule, Shape};
use super::{argument, arithmetic::Circuit};
use crate::adamw_native_private_pcs::{self as pcs, Root};
use crate::goldilocks::{Goldilocks2 as E, challenge_goldilocks2};
use crate::hash_pcs::LigeroCommitment;
use crate::proof_codec::{get_e, put_e};
use crate::transcript::Transcript;
use zkml_verifier::wire::{self, Reader, WireError};

pub const MAX_CONTEXT: usize = 1024;
pub const MAX_STATEMENT_BYTES: usize = 4096;
pub const MAX_PROOF_BYTES: usize = argument::MAX_PROOF_BYTES + 16;
const STATEMENT_MAGIC: &[u8; 8] = b"PTOKST02";
const PROOF_MAGIC: &[u8; 8] = b"PTOKPR02";

/// Public query. The point layout is [vocabulary bits, sequence bits].
/// Consumers, not a prover manifest, authenticate this query and its context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub shape: Shape,
    pub context: Vec<u8>,
    pub point: Vec<E>,
}
#[derive(Clone)]
pub struct Statement {
    pub request: Request,
    pub tokens: Root,
    pub labels: Root,
    /// Two base-field limbs of the PRIVATE selector evaluation, c0 then c1.
    /// This root is committed after the query; no evaluation is published.
    pub selector: Root,
}
pub type Proof = argument::Proof;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Context,
    Commitment,
    Circuit,
    Layout,
    Arithmetic,
    Join,
}
impl Request {
    pub fn validate(&self) -> Result<(), Error> {
        self.shape.validate().map_err(|_| Error::Shape)?;
        if self.context.len() > MAX_CONTEXT {
            return Err(Error::Context);
        }
        let arity = self.shape.vocab_bits().map_err(|_| Error::Shape)?
            + self.shape.sequence_bits().map_err(|_| Error::Shape)?;
        if self.point.len() != arity {
            return Err(Error::Shape);
        }
        Ok(())
    }
}
fn root_ok(root: &Root) -> Result<(), Error> {
    pcs::geometry(root).map_err(|_| Error::Commitment)?;
    if root.variables != pcs::MIN_VARIABLES {
        return Err(Error::Commitment);
    }
    Ok(())
}
fn bind_shape(shape: Shape, t: &mut Transcript) {
    t.absorb_bytes(&(shape.sequence as u64).to_le_bytes());
    t.absorb_bytes(&(shape.logical_vocab as u64).to_le_bytes());
    t.absorb_bytes(&[rule_tag(shape.label_rule)]);
}
fn bind_root(root: &Root, t: &mut Transcript) -> Result<(), Error> {
    root_ok(root)?;
    t.absorb_bytes(&(root.variables as u64).to_le_bytes());
    t.absorb_bytes(&[u8::from(root.commitment.hide)]);
    t.absorb_bytes(&root.commitment.root);
    Ok(())
}
/// Standalone fixture query, sampled only after both ordered-input roots.
/// Real training consumers must supply their own authenticated terminal point.
pub fn standalone_request(
    shape: Shape,
    tokens: &Root,
    labels: &Root,
    context: &[u8],
) -> Result<Request, Error> {
    shape.validate().map_err(|_| Error::Shape)?;
    if context.len() > MAX_CONTEXT {
        return Err(Error::Context);
    }
    let mut t = Transcript::new(b"PRIVATE-TRAINING-TOKEN-STANDALONE-QUERY-v2");
    bind_shape(shape, &mut t);
    t.absorb_bytes(&(context.len() as u64).to_le_bytes());
    t.absorb_bytes(context);
    bind_root(tokens, &mut t)?;
    bind_root(labels, &mut t)?;
    let n = shape.vocab_bits().map_err(|_| Error::Shape)?
        + shape.sequence_bits().map_err(|_| Error::Shape)?;
    Ok(Request {
        shape,
        context: context.to_vec(),
        point: (0..n).map(|_| challenge_goldilocks2(&mut t)).collect(),
    })
}
fn rule_tag(rule: LabelRule) -> u8 {
    match rule {
        LabelRule::RowAligned => 0,
        LabelRule::ShiftedNextToken => 1,
    }
}
fn get_rule(tag: u8) -> Result<LabelRule, WireError> {
    match tag {
        0 => Ok(LabelRule::RowAligned),
        1 => Ok(LabelRule::ShiftedNextToken),
        _ => Err(WireError::BadTag),
    }
}
pub fn roles(c: &circuit::TokenBindingCircuit) -> Vec<(String, Vec<usize>)> {
    vec![
        ("ordered-token-ids".into(), c.token_wires.clone()),
        ("ordered-label-ids".into(), c.label_wires.clone()),
        (
            "private-selector-evaluation".into(),
            c.selector_wires.to_vec(),
        ),
    ]
}
pub fn with_layout(
    c: circuit::TokenBindingCircuit,
) -> Result<(Circuit, Vec<(String, Vec<usize>)>), Error> {
    let approved = roles(&c);
    let arithmetic = Circuit {
        witness: c.witness,
        program: c.program,
    };
    Ok((arithmetic, approved))
}
pub fn context(st: &Statement) -> Result<Vec<u8>, Error> {
    st.request.validate()?;
    for root in [&st.tokens, &st.labels, &st.selector] {
        root_ok(root)?;
    }
    let mut out = b"PRIVATE-TRAINING-COMPACT-TOKEN-BINDING-v2\0".to_vec();
    out.extend(statement_to_bytes(st));
    Ok(out)
}
pub fn targets(st: &Statement) -> Vec<Root> {
    vec![st.tokens.clone(), st.labels.clone(), st.selector.clone()]
}
/// Rebuild the approved relation from public metadata only. No private token
/// values, claimed circuit, source-wire map or witness is accepted from disk.
pub fn verify(st: &Statement, proof: &Proof) -> Result<(), Error> {
    let context = context(st)?;
    let shape = st.request.shape;
    let dummy = circuit::compile(
        shape,
        &st.request.point,
        &vec![0; shape.sequence],
        &vec![0; shape.label_count().map_err(|_| Error::Shape)?],
    )
    .map_err(|_| Error::Circuit)?;
    let (approved, groups) = with_layout(dummy)?;
    argument::verify(&approved.program, &groups, &targets(st), &context, proof)
        .map_err(|_| Error::Arithmetic)
}
fn put_root(out: &mut Vec<u8>, root: &Root) {
    wire::put_usize(out, root.variables);
    wire::put_bool(out, root.commitment.hide);
    wire::put_arr32(out, &root.commitment.root);
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = STATEMENT_MAGIC.to_vec();
    wire::put_usize(&mut out, st.request.shape.sequence);
    wire::put_usize(&mut out, st.request.shape.logical_vocab);
    out.push(rule_tag(st.request.shape.label_rule));
    wire::put_bytes(&mut out, &st.request.context);
    wire::put_len(&mut out, st.request.point.len());
    for &x in &st.request.point {
        put_e(&mut out, x);
    }
    for r in [&st.tokens, &st.labels, &st.selector] {
        put_root(&mut out, r);
    }
    out
}
fn read_bytes<'a>(r: &mut Reader<'a>, limit: usize) -> Result<&'a [u8], WireError> {
    let n = r.read_len()?;
    if n > limit {
        return Err(WireError::BadLength);
    }
    r.take(n)
}
pub fn statement_from_bytes(bytes: &[u8]) -> Result<Statement, WireError> {
    if bytes.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != STATEMENT_MAGIC {
        return Err(WireError::BadFraming);
    }
    let shape = Shape {
        sequence: r.usize()?,
        logical_vocab: r.usize()?,
        label_rule: get_rule(r.u8()?)?,
    };
    shape.validate().map_err(|_| WireError::NonCanonical)?;
    let context = read_bytes(&mut r, MAX_CONTEXT)?.to_vec();
    let n = r.read_len()?;
    let expected = shape.vocab_bits().map_err(|_| WireError::NonCanonical)?
        + shape.sequence_bits().map_err(|_| WireError::NonCanonical)?;
    if n != expected {
        return Err(WireError::BadLength);
    }
    let point = (0..n)
        .map(|_| get_e(&mut r))
        .collect::<Result<Vec<_>, _>>()?;
    let mut roots = Vec::with_capacity(3);
    for _ in 0..3 {
        let variables = r.usize()?;
        let hide = r.bool()?;
        let value = Root {
            variables,
            commitment: LigeroCommitment::with_hiding(r.arr32()?, hide),
        };
        root_ok(&value).map_err(|_| WireError::NonCanonical)?;
        roots.push(value);
    }
    r.finish()?;
    Ok(Statement {
        request: Request {
            shape,
            context,
            point,
        },
        tokens: roots.remove(0),
        labels: roots.remove(0),
        selector: roots.remove(0),
    })
}
pub fn proof_to_bytes(proof: &Proof) -> Vec<u8> {
    let mut out = PROOF_MAGIC.to_vec();
    wire::put_bytes(&mut out, &argument::proof_to_bytes(proof));
    out
}
pub fn proof_from_bytes(bytes: &[u8]) -> Result<Proof, WireError> {
    if bytes.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != PROOF_MAGIC {
        return Err(WireError::BadFraming);
    }
    let proof = argument::proof_from_bytes(read_bytes(&mut r, argument::MAX_PROOF_BYTES)?)?;
    r.finish()?;
    Ok(proof)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::{One, Zero};
    fn root(byte: u8) -> Root {
        Root {
            variables: pcs::MIN_VARIABLES,
            commitment: LigeroCommitment::with_hiding([byte; 32], true),
        }
    }
    #[test]
    fn token_binding_public_statement_codec_is_bounded_and_canonical() {
        let request = standalone_request(
            Shape {
                sequence: 4,
                logical_vocab: 6,
                label_rule: LabelRule::ShiftedNextToken,
            },
            &root(1),
            &root(2),
            b"codec",
        )
        .unwrap();
        let st = Statement {
            request,
            tokens: root(1),
            labels: root(2),
            selector: root(3),
        };
        let bytes = statement_to_bytes(&st);
        let decoded = statement_from_bytes(&bytes).unwrap();
        assert_eq!(decoded.request, st.request);
        assert_eq!(statement_to_bytes(&decoded), bytes);
        let mut legacy = bytes.clone();
        legacy[..8].copy_from_slice(b"PTOKST01");
        assert!(statement_from_bytes(&legacy).is_err());
        for n in [0, 7, bytes.len() - 1] {
            assert!(statement_from_bytes(&bytes[..n]).is_err());
        }
        let mut trailing = bytes.clone();
        trailing.push(0);
        assert!(statement_from_bytes(&trailing).is_err());
        let mut bad = bytes.clone();
        bad[24] = 2;
        assert!(statement_from_bytes(&bad).is_err());
        assert!(proof_from_bytes(b"PTOKPR01\xff\xff\xff\xff\xff\xff\xff\xff").is_err());
    }
    #[test]
    fn token_binding_query_binds_ordered_roots_context_shape_and_label_rule() {
        let shape = Shape {
            sequence: 4,
            logical_vocab: 6,
            label_rule: LabelRule::ShiftedNextToken,
        };
        let a = standalone_request(shape, &root(1), &root(2), b"run-1").unwrap();
        for b in [
            standalone_request(shape, &root(4), &root(2), b"run-1").unwrap(),
            standalone_request(shape, &root(1), &root(4), b"run-1").unwrap(),
            standalone_request(shape, &root(1), &root(2), b"run-2").unwrap(),
            standalone_request(
                Shape {
                    label_rule: LabelRule::RowAligned,
                    ..shape
                },
                &root(1),
                &root(2),
                b"run-1",
            )
            .unwrap(),
        ] {
            assert_ne!(a.point, b.point);
        }
        assert_ne!(a.point[0], E::zero());
        assert_ne!(a.point[0], E::one());
    }
}
