//! Private sparse replacement: one selected scalar changes and every other
//! logical weight stays fixed. Training and AdamW provenance are checked by
//! the enclosing verifier. No per-root evaluation is disclosed here.
use crate::adamw_native_private_pcs::{self as prover_pcs, FreshCommitment};
use crate::goldilocks::{Goldilocks2 as E, challenge_goldilocks2};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
pub use zkml_reduction::adamw_native_private_pcs::Error;
use zkml_reduction::adamw_native_private_pcs::{self as pcs, Functional, Root};
pub const MAX_TENSORS: usize = 8;
const DOMAIN: &[u8] = b"OP3-NATIVE-SPARSE-UPDATE-v1\0";
const UNCHANGED: &[u8] = b"unchanged-weight-tensors";
const SELECTED: &[u8] = b"selected-weight-replacement";
#[derive(Clone)]
pub struct Statement {
    pub before: Vec<Root>,
    pub after: Vec<Root>,
    pub logical_variables: Vec<usize>,
    pub selected_tensor: usize,
    pub index: usize,
    pub local_before: Root,
    pub local_after: Root,
    pub context: Vec<u8>,
}
#[derive(Clone, Debug)]
pub struct Proof {
    /// Empty responses is the only marker for a vacuous unchanged-tensor set.
    pub unchanged: pcs::Proof,
    pub selected: pcs::Proof,
}
fn same_root(a: &Root, b: &Root) -> bool {
    a.variables == b.variables
        && a.commitment.hide == b.commitment.hide
        && a.commitment.root == b.commitment.root
}
fn bind_root(t: &mut Transcript, r: &Root) {
    t.absorb_bytes(&(r.variables as u64).to_le_bytes());
    t.absorb_bytes(&[u8::from(r.commitment.hide)]);
    t.absorb_bytes(&r.commitment.root);
}
fn seed(st: &Statement) -> Result<Transcript, Error> {
    let n = st.before.len();
    if n == 0
        || n > MAX_TENSORS
        || st.after.len() != n
        || st.logical_variables.len() != n
        || st.selected_tensor >= n
        || st.context.len() > pcs::MAX_CONTEXT
    {
        return Err(Error::Shape);
    }
    for i in 0..n {
        let logical = st.logical_variables[i];
        if logical > pcs::MAX_VARIABLES {
            return Err(Error::Shape);
        }
        let physical = logical.max(pcs::MIN_VARIABLES);
        if st.before[i].variables != physical || st.after[i].variables != physical {
            return Err(Error::Shape);
        }
        pcs::geometry(&st.before[i])?;
        pcs::geometry(&st.after[i])?;
    }
    if st.index >= 1usize << st.logical_variables[st.selected_tensor]
        || st.local_before.variables != pcs::MIN_VARIABLES
        || st.local_after.variables != pcs::MIN_VARIABLES
    {
        return Err(Error::Shape);
    }
    pcs::geometry(&st.local_before)?;
    pcs::geometry(&st.local_after)?;
    let mut t = Transcript::new(DOMAIN);
    t.absorb_bytes(&(st.context.len() as u64).to_le_bytes());
    t.absorb_bytes(&st.context);
    for v in [
        n,
        st.selected_tensor,
        st.index,
        pcs::QUERIES,
        pcs::MAX_NATIVE_OPENINGS,
    ] {
        t.absorb_bytes(&(v as u64).to_le_bytes());
    }
    // Every root and shape binds before either argument's random point.
    for i in 0..n {
        t.absorb_bytes(&(i as u64).to_le_bytes());
        t.absorb_bytes(&(st.logical_variables[i] as u64).to_le_bytes());
        bind_root(&mut t, &st.before[i]);
        bind_root(&mut t, &st.after[i]);
    }
    bind_root(&mut t, &st.local_before);
    bind_root(&mut t, &st.local_after);
    Ok(t)
}
fn point(t: &mut Transcript, n: usize) -> Vec<E> {
    (0..n).map(|_| challenge_goldilocks2(t)).collect()
}
fn nonzero(t: &mut Transcript) -> Result<E, Error> {
    for _ in 0..128 {
        let x = challenge_goldilocks2(t);
        if !x.is_zero() {
            return Ok(x);
        }
    }
    Err(Error::Entropy)
}
fn form(root: &Root, p: &[E], scale: E) -> Result<Functional, Error> {
    if p.len() > root.variables {
        return Err(Error::Shape);
    }
    let mut p = p.to_vec();
    p.resize(root.variables, E::zero());
    let mut f = pcs::mle_functional(root, &p)?;
    for w in &mut f.column {
        *w *= scale;
    }
    Ok(f)
}
fn chi_index(z: &[E], index: usize) -> E {
    z.iter().enumerate().fold(E::one(), |acc, (bit, x)| {
        acc * if (index >> bit) & 1 == 1 {
            *x
        } else {
            E::one() - x
        }
    })
}
fn unchanged_forms(
    st: &Statement,
    t: &mut Transcript,
) -> Result<(Vec<usize>, Vec<Root>, Vec<Functional>), Error> {
    t.absorb_bytes(UNCHANGED);
    let indices: Vec<_> = (0..st.before.len())
        .filter(|&i| i != st.selected_tensor)
        .collect();
    let points: Vec<_> = indices
        .iter()
        .map(|&i| point(t, st.logical_variables[i]))
        .collect();
    let k = nonzero(t)?;
    let mut power = E::one();
    let mut roots = vec![];
    let mut forms = vec![];
    for (&i, z) in indices.iter().zip(&points) {
        roots.push(st.after[i].clone());
        roots.push(st.before[i].clone());
        forms.push(form(&st.after[i], z, power)?);
        forms.push(form(&st.before[i], z, -power)?);
        power *= k;
    }
    Ok((indices, roots, forms))
}
fn selected_forms(
    st: &Statement,
    t: &mut Transcript,
) -> Result<(Vec<Root>, Vec<Functional>), Error> {
    t.absorb_bytes(SELECTED);
    let i = st.selected_tensor;
    let z = point(t, st.logical_variables[i]);
    let chi = chi_index(&z, st.index);
    let roots = vec![
        st.after[i].clone(),
        st.before[i].clone(),
        st.local_after.clone(),
        st.local_before.clone(),
    ];
    let forms = vec![
        form(&roots[0], &z, E::one())?,
        form(&roots[1], &z, -E::one())?,
        form(&roots[2], &[], -chi)?,
        form(&roots[3], &[], chi)?,
    ];
    Ok((roots, forms))
}
pub fn verify(st: &Statement, proof: &Proof) -> Result<(), Error> {
    let mut t = seed(st)?;
    let (indices, roots, forms) = unchanged_forms(st, &mut t)?;
    if indices.is_empty() {
        if !proof.unchanged.responses.is_empty() {
            return Err(Error::Shape);
        }
    } else {
        pcs::verify(
            &roots,
            &forms,
            E::zero(),
            UNCHANGED,
            &proof.unchanged,
            &mut t,
        )?;
    }
    let (roots, forms) = selected_forms(st, &mut t)?;
    pcs::verify(&roots, &forms, E::zero(), SELECTED, &proof.selected, &mut t)
}
/// Consumes opening slots on the actual supplied allocations. No recommitment,
/// value export, new backend or reset opening counter is introduced.
pub fn prove(
    st: &Statement,
    before: &[&FreshCommitment],
    after: &[&FreshCommitment],
    local_before: &FreshCommitment,
    local_after: &FreshCommitment,
) -> Result<Proof, Error> {
    let mut t = seed(st)?;
    if before.len() != st.before.len() || after.len() != st.after.len() {
        return Err(Error::Shape);
    }
    for i in 0..before.len() {
        if !same_root(&before[i].public_root(), &st.before[i])
            || !same_root(&after[i].public_root(), &st.after[i])
        {
            return Err(Error::Claim);
        }
    }
    if !same_root(&local_before.public_root(), &st.local_before)
        || !same_root(&local_after.public_root(), &st.local_after)
    {
        return Err(Error::Claim);
    }
    let (indices, _, forms) = unchanged_forms(st, &mut t)?;
    let unchanged = if indices.is_empty() {
        pcs::Proof { responses: vec![] }
    } else {
        let states: Vec<_> = indices
            .iter()
            .flat_map(|&i| [after[i], before[i]])
            .collect();
        let (value, p) = prover_pcs::prove(&states, &forms, UNCHANGED, &mut t)?;
        if !value.is_zero() {
            return Err(Error::Claim);
        }
        p
    };
    let (_, forms) = selected_forms(st, &mut t)?;
    let i = st.selected_tensor;
    let states = [after[i], before[i], local_after, local_before];
    let (value, selected) = prover_pcs::prove(&states, &forms, SELECTED, &mut t)?;
    if !value.is_zero() {
        return Err(Error::Claim);
    }
    Ok(Proof {
        unchanged,
        selected,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::goldilocks::Goldilocks as B;
    fn root(b: u8) -> Root {
        Root {
            variables: pcs::MIN_VARIABLES,
            commitment: zkml_reduction::hash_pcs::LigeroCommitment::with_hiding([b; 32], true),
        }
    }
    #[test]
    fn adamw_native_sparse_shape_and_bit_order() {
        let s = Statement {
            before: vec![root(1), root(2)],
            after: vec![root(3), root(4)],
            logical_variables: vec![2, 2],
            selected_tensor: 1,
            index: 0,
            local_before: root(5),
            local_after: root(6),
            context: b"approved".to_vec(),
        };
        assert!(seed(&s).is_ok());
        let mut bad = s.clone();
        bad.index = 4;
        assert!(seed(&bad).is_err());
        let mut bad = s.clone();
        bad.selected_tensor = 2;
        assert!(seed(&bad).is_err());
        let mut bad = s.clone();
        bad.after.pop();
        assert!(seed(&bad).is_err());
        let mut bad = s.clone();
        bad.logical_variables[0] = pcs::MAX_VARIABLES + 1;
        assert!(seed(&bad).is_err());
        assert_eq!(chi_index(&[E::one(), E::zero()], 1), E::one());
        assert_eq!(chi_index(&[E::one(), E::zero()], 2), E::zero());
        let f = form(&s.local_before, &[], E::one()).unwrap();
        assert_eq!(f.row[0], E::one());
        assert!(f.row[1..].iter().all(Zero::is_zero));
        assert_eq!(f.column[0], E::one());
        assert!(f.column[1..].iter().all(Zero::is_zero));
    }
    #[test]
    #[ignore = "bounded real native PCS sparse proof, explicitly run"]
    fn adamw_native_sparse_rejects_unselected_change_and_noncanonical_empty() {
        let c = |a: &[u64]| {
            FreshCommitment::commit(&a.iter().copied().map(B::from).collect::<Vec<_>>()).unwrap()
        };
        let b = [c(&[1, 2, 3, 4]), c(&[5, 6, 7, 8])];
        let a = [c(&[1, 2, 3, 4]), c(&[5, 19, 7, 8])];
        let lb = c(&[6]);
        let la = c(&[19]);
        let st = Statement {
            before: b.iter().map(FreshCommitment::public_root).collect(),
            after: a.iter().map(FreshCommitment::public_root).collect(),
            logical_variables: vec![2, 2],
            selected_tensor: 1,
            index: 1,
            local_before: lb.public_root(),
            local_after: la.public_root(),
            context: b"replace".to_vec(),
        };
        let proof = prove(&st, &[&b[0], &b[1]], &[&a[0], &a[1]], &lb, &la).unwrap();
        verify(&st, &proof).unwrap();
        let mut bad = st.clone();
        bad.index = 0;
        assert!(verify(&bad, &proof).is_err());
        let mut bad = st.clone();
        bad.after.swap(0, 1);
        assert!(verify(&bad, &proof).is_err());
        let altered = c(&[5, 19, 20, 8]);
        let mut bad = st.clone();
        bad.after[1] = altered.public_root();
        assert_eq!(
            prove(&bad, &[&b[0], &b[1]], &[&a[0], &altered], &lb, &la).err(),
            Some(Error::Claim)
        );
        let st = Statement {
            before: vec![lb.public_root()],
            after: vec![la.public_root()],
            logical_variables: vec![0],
            selected_tensor: 0,
            index: 0,
            local_before: lb.public_root(),
            local_after: la.public_root(),
            context: b"scalar".to_vec(),
        };
        let mut proof = prove(&st, &[&lb], &[&la], &lb, &la).unwrap();
        verify(&st, &proof).unwrap();
        assert!(proof.unchanged.responses.is_empty());
        proof.unchanged = proof.selected.clone();
        assert!(verify(&st, &proof).is_err());
    }
}
