//! Linked private indexed training relations over caller-owned native PCS roots.
//!
//! Proves X[i,k]=E[token[i],k], GE[v,k]=sum_{i:token[i]=v}GX[i,k],
//! and D=scale*(valid_row*P-onehot(labels)), with the same ordered hidden IDs.
//! RowAligned preserves the original CPU CE-gradient convention (scale1).
//! ShiftedNextToken explicitly uses S-1 labels, zero final row and scale1/(S-1).
//! These are exact FIELD relations. This is not scalar-log-loss, private softmax,
//! full-training provenance, stock floating-point equivalence or a new ZK theorem.
//! Native masked sumcheck, LogUp and PCS composition assumptions remain conditional.
use super::indexed_embedding_circuit::{self as circuit, Queries};
use super::masked_inner_product::{self as ip, TensorView};
use super::token_binding_circuit::{LabelRule, Shape};
use super::{argument, arithmetic::Circuit};
use crate::adamw_native_private_pcs::{self as pcs, Functional, Root};
use crate::adamw_pcs_wire as pcs_wire;
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, challenge_goldilocks2, eq_weights};
use crate::hash_pcs::LigeroCommitment;
use crate::proof_codec::{get_e, put_e};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use sha2::{Digest, Sha256};
use zkml_verifier::wire::{self, Reader, WireError};
pub const MAX_CONTEXT: usize = 512;
pub const MAX_STATEMENT_BYTES: usize = 4096;
pub const MAX_PROOF_BYTES: usize =
    argument::MAX_PROOF_BYTES + 3 * pcs_wire::MAX_PACKET_BYTES + 8192;
#[derive(Clone)]
pub struct Statement {
    pub shape: Shape,
    pub model_bits: usize,
    pub context: Vec<u8>,
    pub tokens: Root,
    pub labels: Root,
    pub embedding: Root,
    pub input: Root,
    pub upstream: Root,
    pub scatter: Root,
    pub probabilities: Root,
    pub logit_gradient: Root,
}
#[derive(Clone)]
pub struct Proof {
    pub operand: Root,
    pub folded_upstream: Root,
    pub endpoints: Root,
    pub gather: ip::Proof,
    pub arithmetic: argument::Proof,
    pub consumers: pcs::Proof,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Context,
    Commitment,
    Circuit,
    Layout,
    Gather,
    Arithmetic,
    Boundary,
    Consumer,
    OpeningBudget,
}
#[derive(Clone)]
pub struct Points {
    pub gather_sequence: Vec<E>,
    pub gather_feature: Vec<E>,
    pub scatter_vocab: Vec<E>,
    pub scatter_feature: Vec<E>,
    pub target_vocab: Vec<E>,
    pub target_sequence: Vec<E>,
}
fn geometry(root: &Root, logical: usize) -> Result<(), Error> {
    pcs::geometry(root).map_err(|_| Error::Commitment)?;
    if root.variables != logical.max(pcs::MIN_VARIABLES) {
        return Err(Error::Commitment);
    }
    Ok(())
}
impl Statement {
    pub fn validate(&self) -> Result<(), Error> {
        self.shape.validate().map_err(|_| Error::Shape)?;
        if self.context.len() > MAX_CONTEXT {
            return Err(Error::Context);
        }
        let ns = self.shape.sequence_bits().map_err(|_| Error::Shape)?;
        let nv = self.shape.vocab_bits().map_err(|_| Error::Shape)?;
        if self.model_bits > 12
            || nv + self.model_bits > pcs::MAX_VARIABLES
            || ns + nv > pcs::MAX_VARIABLES
            || ns + self.model_bits > pcs::MAX_VARIABLES
        {
            return Err(Error::Shape);
        }
        for (root, n) in [
            (&self.tokens, ns),
            (&self.labels, ns),
            (&self.embedding, nv + self.model_bits),
            (&self.input, ns + self.model_bits),
            (&self.upstream, ns + self.model_bits),
            (&self.scatter, nv + self.model_bits),
            (&self.probabilities, ns + nv),
            (&self.logit_gradient, ns + nv),
        ] {
            geometry(root, n)?;
        }
        Ok(())
    }
}
fn seed(st: &Statement) -> Result<Transcript, Error> {
    st.validate()?;
    let mut t = Transcript::new(b"PRIVATE-INDEXED-TRAINING-RELATIONS-v2");
    t.absorb_bytes(&statement_to_bytes(st));
    Ok(t)
}
fn random_point(n: usize, t: &mut Transcript) -> Vec<E> {
    (0..n).map(|_| challenge_goldilocks2(t)).collect()
}
pub fn points(st: &Statement) -> Result<Points, Error> {
    let mut t = seed(st)?;
    let ns = st.shape.sequence_bits().map_err(|_| Error::Shape)?;
    let nv = st.shape.vocab_bits().map_err(|_| Error::Shape)?;
    Ok(Points {
        gather_sequence: random_point(ns, &mut t),
        gather_feature: random_point(st.model_bits, &mut t),
        scatter_vocab: random_point(nv, &mut t),
        scatter_feature: random_point(st.model_bits, &mut t),
        target_vocab: random_point(nv, &mut t),
        target_sequence: random_point(ns, &mut t),
    })
}
pub fn context(st: &Statement) -> Result<Vec<u8>, Error> {
    st.validate()?;
    let mut out = b"PRIVATE-INDEXED-TRAINING-CONTEXT-v2\0".to_vec();
    out.extend(Sha256::digest(statement_to_bytes(st)));
    Ok(out)
}
pub fn fixed_form(root: &Root, point: &[E], scale: E) -> Result<Functional, Error> {
    if point.len() > root.variables {
        return Err(Error::Shape);
    }
    let mut point = point.to_vec();
    point.resize(root.variables, E::zero());
    let mut f = pcs::mle_functional(root, &point).map_err(|_| Error::Commitment)?;
    for x in &mut f.column {
        *x *= scale;
    }
    Ok(f)
}
pub fn packed_view(root: &Root, variables: usize) -> Result<TensorView, Error> {
    geometry(root, (variables + 1).max(pcs::MIN_VARIABLES))?;
    let mut mapping = vec![None; variables];
    mapping.resize(root.variables - 1, Some(E::zero()));
    mapping.push(Some(E::new(B::zero(), B::one())));
    Ok(TensorView {
        root: root.clone(),
        mapping,
    })
}
pub fn gather_statement(st: &Statement, operand: &Root) -> Result<ip::Statement, Error> {
    let p = points(st)?;
    let nv = st.shape.vocab_bits().map_err(|_| Error::Shape)?;
    let mut mapping: Vec<_> = p.gather_feature.iter().map(|&v| Some(v)).collect();
    mapping.extend(vec![None; nv]);
    mapping.resize(st.embedding.variables, Some(E::zero()));
    let mut xpoint = p.gather_feature.clone();
    xpoint.extend(&p.gather_sequence);
    let mut c = context(st)?;
    c.extend(b"embedding-gather");
    Ok(ip::Statement {
        variables: nv,
        a: TensorView {
            root: st.embedding.clone(),
            mapping,
        },
        b: packed_view(operand, nv)?,
        c: st.input.clone(),
        c_form: fixed_form(&st.input, &xpoint, E::one())?,
        context: c,
    })
}
fn bind_aux(root: &Root, t: &mut Transcript) -> Result<(), Error> {
    pcs::geometry(root).map_err(|_| Error::Commitment)?;
    t.absorb_bytes(&(root.variables as u64).to_le_bytes());
    t.absorb_bytes(&[u8::from(root.commitment.hide)]);
    t.absorb_bytes(&root.commitment.root);
    Ok(())
}
pub fn query(st: &Statement, gather_point: &[E]) -> Result<Queries, Error> {
    let p = points(st)?;
    let nv = st.shape.vocab_bits().map_err(|_| Error::Shape)?;
    if gather_point.len() != nv {
        return Err(Error::Shape);
    }
    let mut forward = gather_point.to_vec();
    forward.extend(p.gather_sequence);
    let mut target = p.target_vocab;
    target.extend(p.target_sequence);
    Ok(Queries {
        forward,
        scatter_vocab: p.scatter_vocab,
        target,
    })
}
pub fn arithmetic_context(
    st: &Statement,
    operand: &Root,
    q: &Root,
    endpoints: &Root,
    gather_point: &[E],
) -> Result<Vec<u8>, Error> {
    geometry(q, pcs::MIN_VARIABLES)?;
    geometry(endpoints, pcs::MIN_VARIABLES)?;
    let mut out = context(st)?;
    out.extend(b"indexed-endpoints-v2");
    for r in [operand, q, endpoints] {
        out.extend((r.variables as u64).to_le_bytes());
        out.push(u8::from(r.commitment.hide));
        out.extend(r.commitment.root);
    }
    for x in gather_point {
        put_e(&mut out, *x);
    }
    Ok(out)
}
pub fn compile_approved(
    st: &Statement,
    gather_point: &[E],
) -> Result<(Circuit, Vec<(String, Vec<usize>)>), Error> {
    let shape = st.shape;
    let compiled = circuit::compile(
        shape,
        &query(st, gather_point)?,
        &vec![0; shape.sequence],
        &vec![0; shape.label_count().map_err(|_| Error::Shape)?],
        &vec![E::zero(); shape.sequence],
    )
    .map_err(|_| Error::Circuit)?;
    Ok((compiled.circuit, compiled.groups))
}
fn scalar_form(root: &Root, weights: &[E]) -> Result<Functional, Error> {
    pcs::coefficient_functional(root, weights).map_err(|_| Error::Commitment)
}
/// One aggregate ZERO opening authenticates all private consumer links. No
/// individual folded embedding, gradient, probability or selector value is sent.
pub fn consumer_forms(
    st: &Statement,
    proof: &Proof,
    gather_point: &[E],
) -> Result<(Transcript, Vec<Root>, Vec<Functional>), Error> {
    let mut t = seed(st)?;
    t.absorb_bytes(b"private-indexed-consumer-equalities-v2");
    for r in [
        &proof.operand,
        &proof.folded_upstream,
        &proof.endpoints,
        &proof.arithmetic.arithmetic_statement.witness,
    ] {
        bind_aux(r, &mut t)?;
    }
    t.absorb_bytes(&proof.arithmetic.arithmetic_statement.shape_sha256);
    for &v in gather_point {
        t.absorb_ext_slice(&[v]);
    }
    let k = loop {
        let v = challenge_goldilocks2(&mut t);
        if !v.is_zero() {
            break v;
        }
    };
    let k2 = k * k;
    let k3 = k2 * k;
    let ns = st.shape.sequence_bits().map_err(|_| Error::Shape)?;
    let q_sequence = random_point(ns, &mut t);
    let p = points(st)?;
    let mut roots = Vec::new();
    let mut forms = Vec::new();
    // f(r_v) = H(r_v,r_s).
    roots.push(proof.operand.clone());
    forms.push(
        packed_view(&proof.operand, gather_point.len())?
            .functional(gather_point, E::one())
            .map_err(|_| Error::Consumer)?,
    );
    // GE(r_v,r_d) = sum_i eq(r_v,id_i) q_i.
    let mut gp = p.scatter_feature.clone();
    gp.extend(&p.scatter_vocab);
    roots.push(st.scatter.clone());
    forms.push(fixed_form(&st.scatter, &gp, k)?);
    // q(r_s) = GX(r_s,r_d).
    let weights = eq_weights(&q_sequence);
    let u = E::new(B::zero(), B::one());
    let qweights: Vec<_> = weights
        .iter()
        .map(|v| k2 * *v)
        .chain(weights.iter().map(|v| k2 * u * *v))
        .collect();
    roots.push(proof.folded_upstream.clone());
    forms.push(scalar_form(&proof.folded_upstream, &qweights)?);
    let mut xp = p.scatter_feature;
    xp.extend(&q_sequence);
    roots.push(st.upstream.clone());
    forms.push(fixed_form(&st.upstream, &xp, -k2)?);
    // D = scale*(valid_row*P - H_labels). Shifted mean convention is explicit.
    let scale = match st.shape.label_rule {
        LabelRule::RowAligned => E::one(),
        LabelRule::ShiftedNextToken => E::from((st.shape.sequence - 1) as u64)
            .inverse()
            .ok_or(Error::Shape)?,
    };
    let mut hp = p.target_vocab.clone();
    hp.extend(&p.target_sequence);
    roots.push(st.probabilities.clone());
    forms.push(fixed_form(&st.probabilities, &hp, k3 * scale)?);
    if st.shape.label_rule == LabelRule::ShiftedNextToken {
        let row_weight: E = p.target_sequence.iter().copied().product();
        let mut last = p.target_vocab;
        last.extend(vec![E::one(); ns]);
        roots.push(st.probabilities.clone());
        forms.push(fixed_form(
            &st.probabilities,
            &last,
            -k3 * scale * row_weight,
        )?);
    }
    roots.push(st.logit_gradient.clone());
    forms.push(fixed_form(&st.logit_gradient, &hp, -k3)?);
    roots.push(proof.endpoints.clone());
    forms.push(scalar_form(
        &proof.endpoints,
        &[-E::one(), -u, -k, -k * u, -k3 * scale, -k3 * scale * u],
    )?);
    Ok((t, roots, forms))
}
pub fn verify(st: &Statement, proof: &Proof) -> Result<(), Error> {
    let gp = ip::verify(&gather_statement(st, &proof.operand)?, &proof.gather)
        .map_err(|_| Error::Gather)?;
    let ctx = arithmetic_context(
        st,
        &proof.operand,
        &proof.folded_upstream,
        &proof.endpoints,
        &gp,
    )?;
    let (compiled, groups) = compile_approved(st, &gp)?;
    argument::verify(
        &compiled.program,
        &groups,
        &[
            st.tokens.clone(),
            st.labels.clone(),
            proof.folded_upstream.clone(),
            proof.endpoints.clone(),
        ],
        &ctx,
        &proof.arithmetic,
    )
    .map_err(|_| Error::Arithmetic)?;
    let (mut t, roots, forms) = consumer_forms(st, proof, &gp)?;
    pcs::verify(
        &roots,
        &forms,
        E::zero(),
        b"private-indexed-consumers",
        &proof.consumers,
        &mut t,
    )
    .map_err(|_| Error::Consumer)
}
const ST_MAGIC: &[u8; 8] = b"PINDEX02";
const PROOF_MAGIC: &[u8; 8] = b"PINPRF02";
fn put_root(out: &mut Vec<u8>, r: &Root) {
    wire::put_usize(out, r.variables);
    wire::put_bool(out, r.commitment.hide);
    wire::put_arr32(out, &r.commitment.root);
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
fn get_bytes<'a>(r: &mut Reader<'a>, max: usize) -> Result<&'a [u8], WireError> {
    let n = r.read_len()?;
    if n > max {
        return Err(WireError::BadLength);
    }
    r.take(n)
}
pub fn statement_to_bytes(st: &Statement) -> Vec<u8> {
    let mut out = ST_MAGIC.to_vec();
    wire::put_usize(&mut out, st.shape.sequence);
    wire::put_usize(&mut out, st.shape.logical_vocab);
    out.push(match st.shape.label_rule {
        LabelRule::RowAligned => 0,
        LabelRule::ShiftedNextToken => 1,
    });
    wire::put_usize(&mut out, st.model_bits);
    wire::put_bytes(&mut out, &st.context);
    for r in [
        &st.tokens,
        &st.labels,
        &st.embedding,
        &st.input,
        &st.upstream,
        &st.scatter,
        &st.probabilities,
        &st.logit_gradient,
    ] {
        put_root(&mut out, r);
    }
    out
}
pub fn statement_from_bytes(bytes: &[u8]) -> Result<Statement, WireError> {
    if bytes.len() > MAX_STATEMENT_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != ST_MAGIC {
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
    let context = get_bytes(&mut r, MAX_CONTEXT)?.to_vec();
    let st = Statement {
        shape: Shape {
            sequence,
            logical_vocab,
            label_rule,
        },
        model_bits,
        context,
        tokens: get_root(&mut r)?,
        labels: get_root(&mut r)?,
        embedding: get_root(&mut r)?,
        input: get_root(&mut r)?,
        upstream: get_root(&mut r)?,
        scatter: get_root(&mut r)?,
        probabilities: get_root(&mut r)?,
        logit_gradient: get_root(&mut r)?,
    };
    r.finish()?;
    st.validate().map_err(|_| WireError::NonCanonical)?;
    Ok(st)
}
fn put_joint(out: &mut Vec<u8>, p: &pcs::Proof) {
    wire::put_bytes(out, &pcs_wire::joint_to_bytes(p));
}
fn get_joint(r: &mut Reader<'_>, roots: usize) -> Result<pcs::Proof, WireError> {
    pcs_wire::joint_from_bytes(get_bytes(r, pcs_wire::MAX_PACKET_BYTES)?, roots)
}
pub fn proof_to_bytes(p: &Proof) -> Vec<u8> {
    let mut out = PROOF_MAGIC.to_vec();
    for root in [&p.operand, &p.folded_upstream, &p.endpoints] {
        put_root(&mut out, root);
    }
    for root in [&p.gather.algebra, &p.gather.additive] {
        put_root(&mut out, root);
    }
    put_e(&mut out, p.gather.mask_sum);
    put_joint(&mut out, &p.gather.mask_sum_open);
    wire::put_len(&mut out, p.gather.sumcheck.rounds.len());
    for row in &p.gather.sumcheck.rounds {
        wire::put_len(&mut out, row.len());
        for &v in row {
            put_e(&mut out, v);
        }
    }
    for &v in &p.gather.masked {
        put_e(&mut out, v);
    }
    put_e(&mut out, p.gather.mask_at);
    put_joint(&mut out, &p.gather.terminal_open);
    wire::put_bytes(&mut out, &argument::proof_to_bytes(&p.arithmetic));
    put_joint(&mut out, &p.consumers);
    out
}
pub fn proof_from_bytes(bytes: &[u8], shifted: bool) -> Result<Proof, WireError> {
    if bytes.len() > MAX_PROOF_BYTES {
        return Err(WireError::BadLength);
    }
    let mut r = Reader::new(bytes);
    if r.take(8)? != PROOF_MAGIC {
        return Err(WireError::BadFraming);
    }
    let operand = get_root(&mut r)?;
    let folded_upstream = get_root(&mut r)?;
    let endpoints = get_root(&mut r)?;
    let algebra = get_root(&mut r)?;
    let additive = get_root(&mut r)?;
    let mask_sum = get_e(&mut r)?;
    let mask_sum_open = get_joint(&mut r, 1)?;
    let n = r.read_len()?;
    if n > ip::MAX_VARIABLES {
        return Err(WireError::BadLength);
    }
    let mut rounds = Vec::with_capacity(n);
    for _ in 0..n {
        let m = r.read_len()?;
        if m != ip::DEGREE + 1 {
            return Err(WireError::BadLength);
        }
        rounds.push((0..m).map(|_| get_e(&mut r)).collect::<Result<_, _>>()?);
    }
    let masked = [get_e(&mut r)?, get_e(&mut r)?, get_e(&mut r)?];
    let mask_at = get_e(&mut r)?;
    let terminal_open = get_joint(&mut r, 5)?;
    let arithmetic = argument::proof_from_bytes(get_bytes(&mut r, argument::MAX_PROOF_BYTES)?)?;
    let consumers = get_joint(&mut r, if shifted { 8 } else { 7 })?;
    r.finish()?;
    Ok(Proof {
        operand,
        folded_upstream,
        endpoints,
        gather: ip::Proof {
            algebra,
            additive,
            mask_sum,
            mask_sum_open,
            sumcheck: crate::adamw_native_sumcheck::Proof { rounds },
            masked,
            mask_at,
            terminal_open,
        },
        arithmetic,
        consumers,
    })
}
