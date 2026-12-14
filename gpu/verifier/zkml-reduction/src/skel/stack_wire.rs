//! Reader of `LayerProof.stacks` at statement version 4 (spec 11.9b (a),
//! v1.4.5 erratum 15). Written from the spec and E1's KAT field order, not
//! from the prover's decoder. A stack is: the root pairs, the layers (each
//! the round messages then `(a0, b0, a1, b1)`), then the un-stack values.
//! Every list carries its length (`u64`); the reader judges no shape. A
//! wrong count is refused by `verify_ft_stacked` at `ProofShape`.

use crate::fasr_next::ft_stack::{StackLayer, StackProof};
use crate::goldilocks::Ext as E;
use crate::proof_wire::get_e;
use zkml_verifier::wire::{Reader, WireError};

pub fn get_stack(r: &mut Reader<'_>) -> Result<StackProof<E>, WireError> {
    let roots = r.vec(|r| {
        let p = get_e(r)?;
        Ok([p, get_e(r)?])
    })?;
    let layers = r.vec(|r| {
        let rounds = r.vec(|r| r.vec(get_e))?;
        let (a0, b0) = (get_e(r)?, get_e(r)?);
        let (a1, b1) = (get_e(r)?, get_e(r)?);
        Ok(StackLayer { rounds, children: [a0, b0, a1, b1] })
    })?;
    let unstack = r.vec(get_e)?;
    Ok(StackProof { roots, layers, unstack })
}

/// The stacked batches of a layer: prologue trees then epilogue trees.
pub fn get_stacks(r: &mut Reader<'_>) -> Result<Vec<StackProof<E>>, WireError> {
    r.vec(get_stack)
}

/// A version-4 layer: the layer fields, then its stacks.
pub fn get_layer_v4(
    r: &mut Reader<'_>,
) -> Result<crate::fasr_next::cast_exact::LayerProof<E>, WireError> {
    let mut p = super::get_layer(r)?;
    p.stacks = get_stacks(r)?;
    Ok(p)
}

/// Writer for tests, from the same spec order.
#[cfg(any(test, feature = "test-support"))]
pub fn put_stacks(w: &mut Vec<u8>, s: &[StackProof<E>]) {
    use crate::proof_wire::put_e;
    use zkml_verifier::wire::put_len;
    put_len(w, s.len());
    for st in s {
        put_len(w, st.roots.len());
        for [p, q] in &st.roots {
            put_e(w, *p);
            put_e(w, *q);
        }
        put_len(w, st.layers.len());
        for l in &st.layers {
            put_len(w, l.rounds.len());
            for m in &l.rounds {
                put_len(w, m.len());
                m.iter().for_each(|x| put_e(w, *x));
            }
            l.children.iter().for_each(|x| put_e(w, *x));
        }
        put_len(w, st.unstack.len());
        st.unstack.iter().for_each(|x| put_e(w, *x));
    }
}

#[cfg(test)]
mod tests;
