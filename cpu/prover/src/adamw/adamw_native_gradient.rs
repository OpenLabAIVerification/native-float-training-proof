//! Original backward kernel with actual caller-owned native roots. This
//! producer reveals evaluation claims; it does not implement training privacy.
use crate::adamw_native_private_pcs::{FreshCommitment, prove as open};
use crate::goldilocks::{Goldilocks as B, Goldilocks2 as E, eq_weights, lift};
use crate::matmul::{EvalClaim, Matrix};
use crate::stark::train::ext::prove_backward_matmul_ext;
use ark_ff::Zero;
use zkml_reduction::adamw_native_gradient::{self as shared, Dims, Error, Proof, Statement};
#[allow(clippy::too_many_arguments)]
pub fn prove(
    xt: &Matrix<B>,
    delta: &Matrix<B>,
    ns: usize,
    nm: usize,
    nv: usize,
    groot: &FreshCommitment,
    xroot: &FreshCommitment,
    droot: &FreshCommitment,
    context: &[u8],
) -> Result<Proof, Error> {
    let dims = Dims {
        sequence: ns,
        model: nm,
        output: nv,
    };
    dims.validate()?;
    if context.len() > 4096 {
        return Err(Error::Context);
    }
    if xt.n_row_vars != nm
        || xt.n_col_vars != ns
        || delta.n_row_vars != ns
        || delta.n_col_vars != nv
        || xt.evals.len() != 1usize << (nm + ns)
        || delta.evals.len() != 1usize << (ns + nv)
    {
        return Err(Error::Shape);
    }
    let st = Statement {
        dims,
        x: xroot.public_root(),
        delta: droot.public_root(),
        gradient: groot.public_root(),
        context: context.to_vec(),
    };
    let mut t = shared::seed(&st)?;
    let point = shared::output_point(&st, &mut t);
    let (value, gradient_open) = open(
        &[groot],
        &[shared::form(&st.gradient, &point)?],
        b"projection-gradient",
        &mut t,
    )
    .map_err(|_| Error::Opening)?;
    let (ro, rm) = point.split_at(nv);
    let mw = eq_weights(rm);
    let ow = eq_weights(ro);
    let mut expected = E::zero();
    for s in 0..1usize << ns {
        let a: E = mw
            .iter()
            .enumerate()
            .map(|(m, w)| *w * lift(xt.get(m, s)))
            .sum();
        let b: E = ow
            .iter()
            .enumerate()
            .map(|(o, w)| *w * lift(delta.get(s, o)))
            .sum();
        expected += a * b;
    }
    if value != expected {
        return Err(Error::GradientMismatch);
    }
    let (x, d, backward) =
        prove_backward_matmul_ext(xt, delta, ns, &EvalClaim { point, value }, &mut t);
    let (xv, x_open) = open(
        &[xroot],
        &[shared::form(&st.x, &x.point)?],
        b"projection-activation",
        &mut t,
    )
    .map_err(|_| Error::Opening)?;
    if xv != x.value {
        return Err(Error::InputAnchor);
    }
    let (dv, delta_open) = open(
        &[droot],
        &[shared::form(&st.delta, &d.point)?],
        b"projection-upstream-adjoint",
        &mut t,
    )
    .map_err(|_| Error::Opening)?;
    if dv != d.value {
        return Err(Error::InputAnchor);
    }
    Ok(Proof {
        gradient_value: value,
        gradient_open,
        backward,
        x_open,
        delta_open,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::One;
    #[test]
    fn adamw_native_gradient_anchors_transpose_and_all_three_endpoints() {
        let x: Vec<_> = [1u64, 2, 3, 5, 7, 11, 13, 17]
            .into_iter()
            .map(B::from)
            .collect();
        let xt = Matrix::new(vec![x[0], x[2], x[4], x[6], x[1], x[3], x[5], x[7]], 1, 2);
        let d: Vec<_> = [19u64, 23, 29, 31, 37, 41, 43, 47]
            .into_iter()
            .map(B::from)
            .collect();
        let delta = Matrix::new(d.clone(), 2, 1);
        let mut g = Vec::new();
        for m in 0..2 {
            for o in 0..2 {
                g.push((0..4).map(|s| x[2 * s + m] * d[2 * s + o]).sum::<B>());
            }
        }
        let xr = FreshCommitment::commit(&x).unwrap();
        let dr = FreshCommitment::commit(&d).unwrap();
        let gr = FreshCommitment::commit(&g).unwrap();
        let p = prove(&xt, &delta, 2, 1, 1, &gr, &xr, &dr, b"original-kernel").unwrap();
        let st = Statement {
            dims: Dims {
                sequence: 2,
                model: 1,
                output: 1,
            },
            x: xr.public_root(),
            delta: dr.public_root(),
            gradient: gr.public_root(),
            context: b"original-kernel".to_vec(),
        };
        assert_eq!(shared::verify(&st, &p), Ok(()));
        let mut changed = st.clone();
        changed.context.push(1);
        assert!(shared::verify(&changed, &p).is_err());
        let mut changed = st.clone();
        changed.x.commitment.root[0] ^= 1;
        assert!(shared::verify(&changed, &p).is_err());
        let mut changed = st.clone();
        changed.delta.commitment.root[0] ^= 1;
        assert!(shared::verify(&changed, &p).is_err());
        let mut changed = p.clone();
        changed.gradient_value += E::one();
        assert!(shared::verify(&st, &changed).is_err());
        let badg = FreshCommitment::commit(&[B::zero(); 4]).unwrap();
        assert_eq!(
            prove(&xt, &delta, 2, 1, 1, &badg, &xr, &dr, b"bad-gradient").err(),
            Some(Error::GradientMismatch)
        );
        let badx = FreshCommitment::commit(&[B::zero(); 8]).unwrap();
        assert_eq!(
            prove(&xt, &delta, 2, 1, 1, &gr, &badx, &dr, b"bad-x").err(),
            Some(Error::InputAnchor)
        );
        let badd = FreshCommitment::commit(&[B::zero(); 8]).unwrap();
        assert_eq!(
            prove(&xt, &delta, 2, 1, 1, &gr, &xr, &badd, b"bad-delta").err(),
            Some(Error::InputAnchor)
        );
    }
}
