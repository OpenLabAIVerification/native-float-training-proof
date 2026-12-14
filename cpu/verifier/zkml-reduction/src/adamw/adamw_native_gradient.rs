//! Original backward matmul G=X^T*D, anchored to all three native PCS roots.
//! Plain field operands (scale zero). Public terminal evaluations: this producer
//! is NOT ZK, full forward/loss provenance or stock FP8 training verification.
use crate::adamw_native_private_pcs::{self as pcs, Functional, Root};
use crate::goldilocks::{Goldilocks2 as E, challenge_goldilocks2};
use crate::matmul::EvalClaim;
use crate::stark::train::ext::{BackwardMatmulProofExt, verify_backward_matmul_ext};
use crate::transcript::Transcript;
use ark_ff::Zero;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dims {
    pub sequence: usize,
    pub model: usize,
    pub output: usize,
}
#[derive(Clone)]
pub struct Statement {
    pub dims: Dims,
    pub x: Root,
    pub delta: Root,
    pub gradient: Root,
    pub context: Vec<u8>,
}
#[derive(Clone)]
pub struct Proof {
    pub gradient_value: E,
    pub gradient_open: pcs::Proof,
    pub backward: BackwardMatmulProofExt,
    pub x_open: pcs::Proof,
    pub delta_open: pcs::Proof,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Context,
    Commitment,
    Opening,
    Backward,
    GradientMismatch,
    InputAnchor,
}
impl Dims {
    pub fn validate(self) -> Result<(), Error> {
        let total = self
            .sequence
            .checked_add(self.model)
            .and_then(|n| n.checked_add(self.output))
            .ok_or(Error::Shape)?;
        if self.sequence == 0 || total > 20 {
            return Err(Error::Shape);
        }
        Ok(())
    }
}
pub fn seed(st: &Statement) -> Result<Transcript, Error> {
    st.dims.validate()?;
    if st.context.len() > 4096 {
        return Err(Error::Context);
    }
    let mut t = Transcript::new(b"OP3-NATIVE-BACKWARD-MATMUL-PLAIN-FIELD-v1");
    t.absorb_bytes(b"X:[sequence,model];D:[sequence,output];G:[model,output];s_a=0");
    for n in [
        st.dims.sequence,
        st.dims.model,
        st.dims.output,
        pcs::QUERIES,
    ] {
        t.absorb_bytes(&(n as u64).to_le_bytes());
    }
    t.absorb_bytes(&(st.context.len() as u64).to_le_bytes());
    t.absorb_bytes(&st.context);
    for (root, n) in [
        (&st.x, st.dims.sequence + st.dims.model),
        (&st.delta, st.dims.sequence + st.dims.output),
        (&st.gradient, st.dims.model + st.dims.output),
    ] {
        pcs::geometry(root).map_err(|_| Error::Commitment)?;
        if root.variables != n.max(pcs::MIN_VARIABLES) {
            return Err(Error::Commitment);
        }
        t.absorb_bytes(&(root.variables as u64).to_le_bytes());
        t.absorb_bytes(&[u8::from(root.commitment.hide)]);
        t.absorb_bytes(&root.commitment.root);
    }
    Ok(t)
}
pub fn output_point(st: &Statement, t: &mut Transcript) -> Vec<E> {
    (0..st.dims.model + st.dims.output)
        .map(|_| challenge_goldilocks2(t))
        .collect()
}
pub fn form(root: &Root, point: &[E]) -> Result<Functional, Error> {
    if point.len() > root.variables {
        return Err(Error::Shape);
    }
    let mut p = point.to_vec();
    p.resize(root.variables, E::zero());
    pcs::mle_functional(root, &p).map_err(|_| Error::Opening)
}
pub fn verify(st: &Statement, p: &Proof) -> Result<(), Error> {
    let mut t = seed(st)?;
    let claim = EvalClaim {
        point: output_point(st, &mut t),
        value: p.gradient_value,
    };
    pcs::verify(
        &[st.gradient.clone()],
        &[form(&st.gradient, &claim.point)?],
        claim.value,
        b"projection-gradient",
        &p.gradient_open,
        &mut t,
    )
    .map_err(|_| Error::Opening)?;
    let (x, d) = verify_backward_matmul_ext(
        st.dims.model,
        st.dims.sequence,
        st.dims.output,
        &claim,
        &mut t,
        &p.backward,
    )
    .ok_or(Error::Backward)?;
    pcs::verify(
        &[st.x.clone()],
        &[form(&st.x, &x.point)?],
        x.value,
        b"projection-activation",
        &p.x_open,
        &mut t,
    )
    .map_err(|_| Error::Opening)?;
    pcs::verify(
        &[st.delta.clone()],
        &[form(&st.delta, &d.point)?],
        d.value,
        b"projection-upstream-adjoint",
        &p.delta_open,
        &mut t,
    )
    .map_err(|_| Error::Opening)?;
    Ok(())
}
