//! Native masked inner-product relation over existing hiding tensor roots.
//!
//! This is a new relation using the existing Rust sumcheck and joint-functional
//! Ligero PCS. Its soundness/privacy remain conditional on that backend's
//! binding, proximity, fresh-root and programmable-oracle assumptions. It does
//! not establish privacy of surrounding training or a complete ZK theorem.
//! Public terminal values are fresh algebraically masked values, never the raw
//! tensor evaluations. Masks MUST be fresh for each relation, not reused.
use crate::adamw_gkr_masking::{self as native, z};
use crate::adamw_native_private_pcs::{self as pcs, Functional, Root};
use crate::adamw_native_sumcheck::{self as sc, Parameters};
use crate::goldilocks::Goldilocks2 as E;
use crate::transcript::Transcript;
use ark_ff::{One, Zero};

pub const DEGREE: usize = 9;
pub const MAX_VARIABLES: usize = 20;
pub const MAX_CONTEXT: usize = 1024;
pub const MASK_COEFFICIENTS: usize = 9;
pub const SUMCHECK_CONTEXT: &[u8] = b"PRIVATE-TRAINING-INNER-PRODUCT-SUMCHECK-v1";
pub const MASK_SUM_CONTEXT: &[u8] = b"inner-product-mask-cube-sum";
pub const TERMINAL_CONTEXT: &[u8] = b"inner-product-terminal-auth";

/// A public restriction of an existing tensor. `None` coordinates consume the
/// sumcheck variables in order; `Some(x)` coordinates are fixed. A packed
/// extension-field tensor uses its high selector coordinate fixed to u=(0,1).
/// Zero storage padding coordinates must be explicit fixed zeros.
#[derive(Clone)]
pub struct TensorView {
    pub root: Root,
    pub mapping: Vec<Option<E>>,
}
impl TensorView {
    pub fn validate(&self, variables: usize) -> Result<(), Error> {
        pcs::geometry(&self.root).map_err(|_| Error::Commitment)?;
        if self.mapping.len() != self.root.variables
            || self.mapping.iter().filter(|x| x.is_none()).count() != variables
        {
            return Err(Error::Shape);
        }
        Ok(())
    }
    pub fn point(&self, point: &[E]) -> Result<Vec<E>, Error> {
        self.validate(point.len())?;
        let mut next = point.iter();
        self.mapping
            .iter()
            .map(|coordinate| match coordinate {
                Some(value) => Ok(*value),
                None => next.next().copied().ok_or(Error::Shape),
            })
            .collect()
    }
    pub fn functional(&self, point: &[E], scale: E) -> Result<Functional, Error> {
        let mut f =
            pcs::mle_functional(&self.root, &self.point(point)?).map_err(|_| Error::Opening)?;
        for v in &mut f.column {
            *v *= scale;
        }
        Ok(f)
    }
}
#[derive(Clone)]
pub struct Statement {
    pub variables: usize,
    pub a: TensorView,
    pub b: TensorView,
    /// The private result is the fixed public functional on this root.
    pub c: Root,
    pub c_form: Functional,
    pub context: Vec<u8>,
}
#[derive(Clone)]
pub struct Proof {
    pub algebra: Root,
    pub additive: Root,
    pub mask_sum: E,
    pub mask_sum_open: pcs::Proof,
    pub sumcheck: sc::Proof,
    pub masked: [E; 3],
    pub mask_at: E,
    pub terminal_open: pcs::Proof,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Context,
    Commitment,
    Opening,
    OpeningBudget,
    Sumcheck,
    Terminal,
    DegenerateChallenge,
    Unsatisfied,
    Entropy,
}
impl Statement {
    pub fn validate(&self) -> Result<(), Error> {
        if !(1..=MAX_VARIABLES).contains(&self.variables) {
            return Err(Error::Shape);
        }
        if self.context.len() > MAX_CONTEXT {
            return Err(Error::Context);
        }
        self.a.validate(self.variables)?;
        self.b.validate(self.variables)?;
        pcs::validate(&[self.c.clone()], &[self.c_form.clone()], &[])
            .map_err(|_| Error::Commitment)?;
        Ok(())
    }
}
pub fn same_root(a: &Root, b: &Root) -> bool {
    a.variables == b.variables
        && a.commitment.hide == b.commitment.hide
        && a.commitment.root == b.commitment.root
}
fn absorb_root(root: &Root, t: &mut Transcript) -> Result<(), Error> {
    pcs::geometry(root).map_err(|_| Error::Commitment)?;
    t.absorb_bytes(&(root.variables as u64).to_le_bytes());
    t.absorb_bytes(&[u8::from(root.commitment.hide)]);
    t.absorb_bytes(&root.commitment.root);
    Ok(())
}
fn absorb_view(view: &TensorView, t: &mut Transcript) -> Result<(), Error> {
    absorb_root(&view.root, t)?;
    t.absorb_bytes(&(view.mapping.len() as u64).to_le_bytes());
    for entry in &view.mapping {
        match entry {
            Some(value) => {
                t.absorb_bytes(&[1]);
                t.absorb_ext_slice(&[*value]);
            }
            None => t.absorb_bytes(&[0]),
        }
    }
    Ok(())
}
/// Every semantic root, public restriction and fresh mask root is fixed before
/// the additive-mask challenge and the sumcheck points are derived.
pub fn seed(st: &Statement, algebra: &Root, additive: &Root) -> Result<Transcript, Error> {
    st.validate()?;
    if algebra.variables != pcs::MIN_VARIABLES || additive.variables != pcs::MIN_VARIABLES {
        return Err(Error::Commitment);
    }
    let mut t = Transcript::new(b"PRIVATE-TRAINING-MASKED-INNER-PRODUCT-v1");
    t.absorb_bytes(&(st.variables as u64).to_le_bytes());
    t.absorb_bytes(&(DEGREE as u64).to_le_bytes());
    t.absorb_bytes(&(pcs::QUERIES as u64).to_le_bytes());
    t.absorb_bytes(&(st.context.len() as u64).to_le_bytes());
    t.absorb_bytes(&st.context);
    absorb_view(&st.a, &mut t)?;
    absorb_view(&st.b, &mut t)?;
    absorb_root(&st.c, &mut t)?;
    t.absorb_bytes(&(st.c_form.row.len() as u64).to_le_bytes());
    t.absorb_ext_slice(&st.c_form.row);
    t.absorb_bytes(&(st.c_form.column.len() as u64).to_le_bytes());
    t.absorb_ext_slice(&st.c_form.column);
    absorb_root(algebra, &mut t)?;
    absorb_root(additive, &mut t)?;
    Ok(t)
}
pub fn mask_basis(x: E) -> [E; 3] {
    [E::one(), x, x * x]
}
pub fn masked_value(value: E, coefficients: &[E; 3], x: E) -> E {
    value
        + z(x)
            * coefficients
                .iter()
                .zip(mask_basis(x))
                .map(|(a, b)| *a * b)
                .sum::<E>()
}
pub fn mask_sum_form(st: &Statement, additive: &Root) -> Result<Functional, Error> {
    native::coefficient_form(
        additive,
        &native::additive_basis(st.variables, DEGREE, None).map_err(|_| Error::Shape)?,
    )
    .map_err(|_| Error::Opening)
}
pub fn terminal_forms(
    st: &Statement,
    algebra: &Root,
    additive: &Root,
    point: &[E],
    kappa: E,
) -> Result<(Vec<Root>, Vec<Functional>), Error> {
    if point.len() != st.variables || kappa.is_zero() {
        return Err(Error::Shape);
    }
    let mut c_form = st.c_form.clone();
    for v in &mut c_form.column {
        *v *= kappa * kappa;
    }
    let mut weights = vec![E::zero(); MASK_COEFFICIENTS];
    let mut power = E::one();
    for i in 0..3 {
        for (j, basis) in mask_basis(point[0]).into_iter().enumerate() {
            weights[3 * i + j] = power * z(point[0]) * basis;
        }
        power *= kappa;
    }
    let mut additive_weights =
        native::additive_basis(st.variables, DEGREE, Some(point)).map_err(|_| Error::Shape)?;
    for value in &mut additive_weights {
        *value *= power;
    }
    Ok((
        vec![
            st.a.root.clone(),
            st.b.root.clone(),
            st.c.clone(),
            algebra.clone(),
            additive.clone(),
        ],
        vec![
            st.a.functional(point, E::one())?,
            st.b.functional(point, kappa)?,
            c_form,
            native::coefficient_form(algebra, &weights).map_err(|_| Error::Opening)?,
            native::coefficient_form(additive, &additive_weights).map_err(|_| Error::Opening)?,
        ],
    ))
}
/// Returns the authenticated terminal point for a subsequent private selector
/// binding. The caller must match the enclosing tensor roots and context.
pub fn verify(st: &Statement, proof: &Proof) -> Result<Vec<E>, Error> {
    let mut t = seed(st, &proof.algebra, &proof.additive)?;
    let form = mask_sum_form(st, &proof.additive)?;
    pcs::verify(
        &[proof.additive.clone()],
        &[form],
        proof.mask_sum,
        MASK_SUM_CONTEXT,
        &proof.mask_sum_open,
        &mut t,
    )
    .map_err(|_| Error::Opening)?;
    let rho = native::nonzero_challenge(&mut t);
    let end = sc::verify(
        rho * proof.mask_sum,
        Parameters {
            variables: st.variables,
            degree: DEGREE,
        },
        SUMCHECK_CONTEXT,
        &proof.sumcheck,
        &mut t,
    )
    .map_err(|_| Error::Sumcheck)?;
    if z(end.point[0]).is_zero() {
        return Err(Error::DegenerateChallenge);
    }
    let [a, b, c] = proof.masked;
    let delta: E = end.point.iter().map(|x| E::one() - x).product();
    if end.value != a * b - delta * c + rho * proof.mask_at {
        return Err(Error::Terminal);
    }
    native::absorb_claims(&mut t, b"inner-product-terminal", &[a, b, c, proof.mask_at]);
    let kappa = native::nonzero_challenge(&mut t);
    let (roots, forms) = terminal_forms(st, &proof.algebra, &proof.additive, &end.point, kappa)?;
    pcs::verify(
        &roots,
        &forms,
        a + kappa * b + kappa * kappa * c + kappa * kappa * kappa * proof.mask_at,
        TERMINAL_CONTEXT,
        &proof.terminal_open,
        &mut t,
    )
    .map_err(|_| Error::Opening)?;
    Ok(end.point)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks as B;
    fn e(a: u64, b: u64) -> E {
        E::new(B::from(a), B::from(b))
    }
    fn root(tag: u8) -> Root {
        Root {
            variables: pcs::MIN_VARIABLES,
            commitment: crate::hash_pcs::LigeroCommitment {
                root: [tag; 32],
                hide: true,
            },
        }
    }
    fn fixture() -> (Statement, Root, Root) {
        let mut mapping = vec![Some(E::zero()); pcs::MIN_VARIABLES];
        mapping[0] = None;
        mapping[1] = None;
        mapping[pcs::MIN_VARIABLES - 1] = Some(e(0, 1));
        let c = root(3);
        let c_form = pcs::coefficient_functional(&c, &[E::one(), e(0, 1)]).unwrap();
        (
            Statement {
                variables: 2,
                a: TensorView {
                    root: root(1),
                    mapping: mapping.clone(),
                },
                b: TensorView {
                    root: root(2),
                    mapping,
                },
                c,
                c_form,
                context: b"inner-product-test".to_vec(),
            },
            root(4),
            root(5),
        )
    }
    #[test]
    fn tensor_view_matches_packed_extension_mle() {
        let (st, _, _) = fixture();
        let values = [e(2, 3), e(5, 7), e(11, 13), e(17, 19)];
        let packed = crate::adamw_gkr_encoding::extension_coefficients::pack(
            &values,
            1 << (pcs::MIN_VARIABLES - 1),
        )
        .unwrap();
        let point = [e(23, 29), e(31, 37)];
        let full = st.a.point(&point).unwrap();
        assert_eq!(full.len(), pcs::MIN_VARIABLES);
        assert_eq!(full[pcs::MIN_VARIABLES - 1], e(0, 1));
        assert_eq!(
            crate::sumcheck_ext::eval_base_at_ext(&packed, &full),
            crate::sumcheck_ext::eval_ext_mle(&values, &point),
        );
        let mut wrong = st.a.clone();
        wrong.mapping[0] = Some(E::zero());
        assert!(wrong.validate(2).is_err());
    }
    #[test]
    fn seed_binds_roots_views_result_functional_and_context() {
        // Dummy roots are used only to test the transcript byte binding, never
        // as accepted commitments or as evidence of a genuine PCS proof.
        let (st, algebra, additive) = fixture();
        let challenge = |s: &Statement, a: &Root, g: &Root| {
            crate::goldilocks::challenge_goldilocks2(&mut seed(s, a, g).unwrap())
        };
        let original = challenge(&st, &algebra, &additive);
        let mut changed = st.clone();
        changed.context.push(0);
        assert_ne!(original, challenge(&changed, &algebra, &additive));
        let mut changed = st.clone();
        changed.a.root.commitment.root[0] ^= 1;
        assert_ne!(original, challenge(&changed, &algebra, &additive));
        let mut changed = st.clone();
        changed.b.mapping[3] = Some(E::one());
        assert_ne!(original, challenge(&changed, &algebra, &additive));
        let mut changed = st.clone();
        changed.c_form.column[0] += E::one();
        assert_ne!(original, challenge(&changed, &algebra, &additive));
        assert_ne!(original, challenge(&st, &root(9), &additive));
        assert_ne!(original, challenge(&st, &algebra, &root(10)));
        let mut wrong = st;
        wrong.variables = 0;
        assert!(wrong.validate().is_err());
        wrong.variables = MAX_VARIABLES + 1;
        assert!(wrong.validate().is_err());
    }
    #[test]
    fn full_extension_masks_vanish_on_boolean_cube() {
        let coefficients = [e(2, 3), e(5, 7), e(11, 13)];
        let value = e(17, 19);
        for x in [E::zero(), E::one()] {
            assert_eq!(masked_value(value, &coefficients, x), value);
        }
        let x = e(23, 29);
        let delta = z(x) * (coefficients[0] + x * coefficients[1] + x * x * coefficients[2]);
        assert_eq!(masked_value(value, &coefficients, x), value + delta);
        assert!(!delta.c0.is_zero());
        assert!(!delta.c1.is_zero());
    }
}
