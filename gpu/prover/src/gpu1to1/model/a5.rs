//! A5: ungated host model. It shares no code with the pin oracle
//! except the zr transcript helpers (`absorb_eval_claims`,
//! `slot_layout`, `slot_collapse`, `slot_collapsed_point`) and the host
//! sum-check `sumcheck_ext::prove_ext`. The hooks use these bodies as their
//! host resume source. The laptop test compares them with the pin.
//!
//! Every refusal is an `Err` decided before any transcript write, so a hook
//! can return `None` and let the pin body panic with its own message.

use crate::goldilocks::challenge_goldilocks2;
use crate::gpu1to1::core::{B, E};
use crate::matmul::EvalClaim;
use crate::resident::reduce::BatchClaimsProof;
use crate::stark::attn::ext::BatchTwoProofExt;
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use rayon::prelude::*;
use zkml_reduction::stark::attn::ext::{
    absorb_eval_claims, slot_collapse, slot_collapsed_point, slot_layout, SlotLayout,
};

/// Why the model refuses an input (the pin panics on each).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    NoClaims,
    SlotVars,
    FLen,
    Arity,
    SlotBit,
    Layout,
    ExtraLen,
}

/// `x` as `c0 + 0 X`.
pub fn lift_b(x: B) -> E {
    crate::goldilocks::lift(x)
}

/// `eq(z, i)` for every `i`; bit `j` of `i` is `z[j]` (LE), by doubling.
pub fn eq_table(z: &[E]) -> Vec<E> {
    let mut v = Vec::with_capacity(1usize << z.len());
    v.push(E::one());
    for &zj in z {
        let h = v.len();
        let om = E::one() - zj;
        v.resize(2 * h, E::zero());
        let (lo, hi) = v.split_at_mut(h);
        lo.par_iter_mut().zip(hi.par_iter_mut()).for_each(|(a, b)| {
            *b = *a * zj;
            *a *= om;
        });
    }
    v
}

/// `[1, a, a^2, ..]`, `m` entries.
pub fn powers(alpha: E, m: usize) -> Vec<E> {
    let mut out = Vec::with_capacity(m);
    let mut p = E::one();
    for _ in 0..m {
        out.push(p);
        p *= alpha;
    }
    out
}

/// `w[off + i] += c * eq[i]`.
pub fn axpy_at(w: &mut [E], off: usize, c: E, eq: &[E]) {
    w[off..off + eq.len()].par_iter_mut().zip(eq.par_iter()).for_each(|(d, &e)| *d += c * e);
}

/// Exact boolean point: every coordinate is `0` or `1` with `c1 = 0`.
pub fn is_boolean(z: &[E]) -> bool {
    z.iter().all(|c| c.is_zero() || c.is_one())
}

/// Little-endian index of a boolean point.
pub fn bool_index(z: &[E]) -> usize {
    z.iter().enumerate().fold(0, |i, (j, c)| if c.is_one() { i | (1 << j) } else { i })
}

/// The slot of each claim of a slot batch, and the prefix length. Checks the
/// pin asserts of `prove_batch_slots_ext` in the pin order.
pub fn slot_plan(f_len: usize, n_vars: usize, n_slot_vars: usize, claims: &[EvalClaim<E>]) -> Result<Vec<usize>, Why> {
    if claims.is_empty() {
        return Err(Why::NoClaims);
    }
    if n_slot_vars > n_vars {
        return Err(Why::SlotVars);
    }
    if n_vars >= usize::BITS as usize || f_len != 1usize << n_vars {
        return Err(Why::FLen);
    }
    let lo = n_vars - n_slot_vars;
    let mut slots = Vec::with_capacity(claims.len());
    for c in claims {
        if c.point.len() != n_vars {
            return Err(Why::Arity);
        }
        let mut s = 0usize;
        for (j, z) in c.point[lo..].iter().enumerate() {
            if z.is_one() {
                s |= 1 << j;
            } else if !z.is_zero() {
                return Err(Why::SlotBit);
            }
        }
        slots.push(s);
    }
    Ok(slots)
}

/// The slot batch weight: `w[slot * L + i] += alpha^j * eq(prefix_j)[i]`.
pub fn slot_w(n_vars: usize, n_slot_vars: usize, claims: &[EvalClaim<E>], slots: &[usize], alpha: E) -> Vec<E> {
    let lo = n_vars - n_slot_vars;
    let sl = 1usize << lo;
    let mut w = vec![E::zero(); 1usize << n_vars];
    let mut last: Option<(&[E], Vec<E>)> = None;
    for ((c, &s), pw) in claims.iter().zip(slots).zip(powers(alpha, claims.len())) {
        let pre = &c.point[..lo];
        if last.as_ref().map_or(true, |(p, _)| *p != pre) {
            last = Some((pre, eq_table(pre)));
        }
        if let Some((_, eq)) = &last {
            axpy_at(&mut w, s * sl, pw, eq);
        }
    }
    w
}

/// Checks of `batch_claims` and `rlc_eq_resident`, pin order.
pub fn claims_plan(buf_len: usize, n_vars: usize, claims: &[EvalClaim<E>]) -> Result<(), Why> {
    if claims.is_empty() {
        return Err(Why::NoClaims);
    }
    if n_vars >= usize::BITS as usize || buf_len != 1usize << n_vars {
        return Err(Why::FLen);
    }
    if claims.iter().any(|c| c.point.len() != n_vars) {
        return Err(Why::Arity);
    }
    Ok(())
}

/// The boolean claims summed per index: `(index, sum of alpha^j)`, sorted.
pub fn bool_scatter(claims: &[EvalClaim<E>], pw: &[E]) -> Vec<(usize, E)> {
    let mut m = std::collections::BTreeMap::<usize, E>::new();
    for (c, &p) in claims.iter().zip(pw) {
        if is_boolean(&c.point) {
            *m.entry(bool_index(&c.point)).or_insert_with(E::zero) += p;
        }
    }
    m.into_iter().collect()
}

/// The `batch_claims` weight `sum_j alpha^j eq(z_j)`.
pub fn rlc_w(n_vars: usize, claims: &[EvalClaim<E>], alpha: E) -> Vec<E> {
    let pw = powers(alpha, claims.len());
    let mut w = vec![E::zero(); 1usize << n_vars];
    for (i, v) in bool_scatter(claims, &pw) {
        w[i] += v;
    }
    for (c, &p) in claims.iter().zip(&pw) {
        if !is_boolean(&c.point) {
            axpy_at(&mut w, 0, p, &eq_table(&c.point));
        }
    }
    w
}

/// The `(k, s)` holes of a layout, row-major: point `k`, slot `s` unnamed.
pub fn hole_list(layout: &SlotLayout, n_slot_vars: usize) -> Vec<(usize, usize)> {
    let ns = 1usize << n_slot_vars;
    (0..layout.points.len())
        .flat_map(|k| (0..ns).map(move |s| (k, s)))
        .filter(|&(k, s)| layout.known[k * ns + s].is_none())
        .collect()
}

/// `sum_i eq[i] * lift(col[i])`.
pub fn dot_b(eq: &[E], col: &[B]) -> E {
    eq.par_iter().zip(col.par_iter()).map(|(&e, &x)| e * lift_b(x)).reduce(E::zero, |a, b| a + b)
}

/// The hole values (`extra`): a slot with no column is zero.
pub fn holes(eqs: &[Vec<E>], cols: &[&[B]], list: &[(usize, usize)]) -> Vec<E> {
    list.iter().map(|&(k, s)| cols.get(s).map_or(E::zero(), |c| dot_b(&eqs[k], c))).collect()
}

/// `g[i] = sum_s er[s] * lift(cols[s][i])`.
pub fn collapse_g(cols: &[&[B]], er: &[E], len: usize) -> Vec<E> {
    (0..len)
        .into_par_iter()
        .map(|i| cols.iter().zip(er).fold(E::zero(), |a, (c, &e)| a + e * lift_b(c[i])))
        .collect()
}

/// `w[i] = sum_k alpha^k * eqs[k][i]`.
pub fn collapsed_w(eqs: &[Vec<E>], alpha: E, len: usize) -> Vec<E> {
    let mut w = vec![E::zero(); len];
    for (eq, p) in eqs.iter().zip(powers(alpha, eqs.len())) {
        axpy_at(&mut w, 0, p, eq);
    }
    w
}

/// Host twin of `prove_batch_slots_ext`.
pub fn batch_slots(
    f: &[B],
    n_vars: usize,
    n_slot_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Result<(EvalClaim<E>, BatchTwoProofExt), Why> {
    let slots = slot_plan(f.len(), n_vars, n_slot_vars, claims)?;
    absorb_eval_claims(t, claims);
    let alpha = challenge_goldilocks2(t);
    let w = slot_w(n_vars, n_slot_vars, claims, &slots, alpha);
    let fe: Vec<E> = f.par_iter().map(|&x| lift_b(x)).collect();
    let (_s, sumcheck, point, _wf, f_final) = crate::sumcheck_ext::prove_ext(&w, &fe, t);
    Ok((EvalClaim { point, value: f_final }, BatchTwoProofExt { sumcheck, f_final }))
}

/// Host twin of `batch_claims` over the host values of `buf`.
pub fn batch_claims(
    buf: &[B],
    n_vars: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Result<(EvalClaim<E>, BatchClaimsProof), Why> {
    claims_plan(buf.len(), n_vars, claims)?;
    absorb_eval_claims(t, claims);
    let alpha = challenge_goldilocks2(t);
    let w = rlc_w(n_vars, claims, alpha);
    let fe: Vec<E> = buf.par_iter().map(|&x| lift_b(x)).collect();
    let (_s, sumcheck, point, _wf, g_final) = crate::sumcheck_ext::prove_ext(&w, &fe, t);
    Ok((EvalClaim { point, value: g_final }, BatchClaimsProof { sumcheck, f_final: g_final, masked: None }))
}

/// Host twin of `prove_batch_slots_collapsed_ext` (after its shape assert).
#[allow(clippy::type_complexity)]
pub fn batch_slots_collapsed(
    cols: &[&[B]],
    n: usize,
    n_slot_vars: usize,
    nv: usize,
    claims: &[EvalClaim<E>],
    t: &mut Transcript,
) -> Result<(EvalClaim<E>, BatchTwoProofExt, Vec<E>), Why> {
    let layout = slot_layout(n, n_slot_vars, cols.len(), nv, claims).ok_or(Why::Layout)?;
    let len = 1usize << n;
    let eqs: Vec<Vec<E>> = layout.points.iter().map(|z| eq_table(z)).collect();
    let extra = holes(&eqs, cols, &hole_list(&layout, n_slot_vars));
    let (rho, collapsed) = slot_collapse(t, claims, &layout, n_slot_vars, &extra).ok_or(Why::ExtraLen)?;
    let g = collapse_g(cols, &eq_table(&rho), len);
    absorb_eval_claims(t, &collapsed);
    let alpha = challenge_goldilocks2(t);
    let w = collapsed_w(&eqs, alpha, len);
    drop(eqs);
    let (_s, sumcheck, p, _wf, f_final) = crate::sumcheck_ext::prove_ext(&w, &g, t);
    Ok((EvalClaim { point: slot_collapsed_point(&p, &rho, nv), value: f_final }, BatchTwoProofExt { sumcheck, f_final }, extra))
}

#[cfg(test)]
pub(crate) mod cases {
    //! Fixtures for the laptop and the device test (edge classes 1-5, 7.2).
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::rand::{rngs::StdRng, SeedableRng};

    pub fn rng(seed: u64) -> StdRng {
        StdRng::seed_from_u64(seed)
    }

    /// Edge values of class 5: 0, 1, p-1, 2^32, random.
    pub fn base_val(i: usize, r: &mut StdRng) -> B {
        match i % 7 {
            0 => B::zero(),
            1 => B::one(),
            2 => -B::one(),
            3 => B::from(1u64 << 32),
            _ => B::rand(r),
        }
    }

    pub fn ext(r: &mut StdRng, c1_zero: bool) -> E {
        let c0 = B::rand(r);
        crate::goldilocks::ext_from_coords(std::array::from_fn(|i| match i {
            0 => c0,
            _ if c1_zero => B::zero(),
            _ => B::rand(r),
        }))
    }

    pub fn vec_b(len: usize, r: &mut StdRng) -> Vec<B> {
        (0..len).map(|i| base_val(i, r)).collect()
    }

    pub fn bits(s: usize, k: usize) -> Vec<E> {
        (0..k).map(|j| if (s >> j) & 1 == 1 { E::one() } else { E::zero() }).collect()
    }

    /// Slot batch claims on `f`: `(prefix id, slot)` pairs, honest values.
    pub fn slot_claims(f: &[B], n_vars: usize, nsv: usize, lay: &[(usize, usize)], r: &mut StdRng) -> Vec<EvalClaim<E>> {
        let np = lay.iter().map(|x| x.0).max().map_or(0, |m| m + 1);
        let pre: Vec<Vec<E>> =
            (0..np).map(|p| (0..n_vars - nsv).map(|_| ext(r, p % 3 == 2)).collect()).collect();
        lay.iter()
            .map(|&(p, s)| {
                let mut point = pre[p].clone();
                point.extend(bits(s, nsv));
                let value = dot_b(&eq_table(&point), f);
                EvalClaim { point, value }
            })
            .collect()
    }

    pub struct SlotCase {
        pub name: &'static str,
        pub n_vars: usize,
        pub nsv: usize,
        pub lay: Vec<(usize, usize)>,
    }

    /// Edge class 1.
    pub fn slot_cases(big: bool) -> Vec<SlotCase> {
        let c = |name, n_vars, nsv, lay| SlotCase { name, n_vars, nsv, lay };
        let six: Vec<(usize, usize)> = (0..24).map(|j| (j / 4, j % 8)).collect();
        let inter: Vec<(usize, usize)> = (0..8).map(|j| (j % 3, j)).collect();
        let mut v = vec![
            c("nv0", 0, 0, vec![(0, 0)]),
            c("nv1_s0", 1, 0, vec![(0, 0), (1, 0)]),
            c("nv1_s1", 1, 1, vec![(0, 0), (0, 1)]),
            c("nv5_s5_all_bool", 5, 5, vec![(0, 3), (0, 17), (0, 3)]),
            c("nv5_s2_one", 5, 2, vec![(0, 2)]),
            c("nv12_s2_two_equal", 12, 2, vec![(0, 1), (0, 1)]),
            c("nv12_s3_six_prefix", 12, 3, six.clone()),
            c("nv13_s3_interleaved", 13, 3, inter),
            c("nv13_s3_one_slot", 13, 3, vec![(0, 5), (1, 5), (2, 5)]),
            c("nv12_s3_unnamed_slots", 12, 3, vec![(0, 0), (1, 7)]),
            c("v_nv14_s4_last_slot", 14, 4, vec![(0, 15)]),
        ];
        if big {
            v.push(c("nv20_s3_six_prefix", 20, 3, six.clone()));
            v.push(c("nv22_s3_six_prefix", 22, 3, six));
        }
        v
    }

    pub struct ClaimsCase {
        pub name: &'static str,
        pub n_vars: usize,
        /// per claim: `None`: random ext point, `Some(i)`: boolean point `i`
        pub pts: Vec<Option<usize>>,
    }

    /// Edge class 3.
    pub fn claims_cases(big: bool) -> Vec<ClaimsCase> {
        let c = |name, n_vars, pts| ClaimsCase { name, n_vars, pts };
        let mut v = vec![
            c("one", 6, vec![None]),
            c("one_bool", 6, vec![Some(9)]),
            c("all_bool_rep", 6, vec![Some(3), Some(60), Some(3), Some(0), Some(63)]),
            c("none_bool", 7, vec![None, None, None]),
            c("first_bool", 7, vec![Some(5), None, None, Some(5)]),
            c("first_not_bool", 7, vec![None, Some(1), Some(1), None]),
            c("nv0", 0, vec![Some(0), Some(0)]),
            c("nv12_mixed", 12, vec![None, Some(4095), None, Some(17)]),
            c("v_nv9_every_bool", 9, (0..512).map(Some).chain([None]).collect()),
        ];
        if big {
            v.push(c("nv20_mixed", 20, vec![None, Some(77), None]));
        }
        v
    }

    pub fn claims_points(buf: &[B], cs: &ClaimsCase, r: &mut StdRng) -> Vec<EvalClaim<E>> {
        cs.pts
            .iter()
            .enumerate()
            .map(|(j, p)| {
                let point: Vec<E> = match p {
                    Some(i) => bits(*i, cs.n_vars),
                    None => (0..cs.n_vars).map(|_| ext(r, j % 2 == 1)).collect(),
                };
                let value = dot_b(&eq_table(&point), buf);
                EvalClaim { point, value }
            })
            .collect()
    }

    pub struct CollCase {
        pub name: &'static str,
        pub n: usize,
        pub nsv: usize,
        pub pad: usize,
        pub n_cols: usize,
        /// slot sets per point
        pub sets: Vec<Vec<usize>>,
    }

    /// Edge class 4.
    pub fn coll_cases(big: bool) -> Vec<CollCase> {
        let full: Vec<usize> = (0..8).collect();
        let c = |name, n, nsv, pad, n_cols, sets| CollCase { name, n, nsv, pad, n_cols, sets };
        let mut v = vec![
            c("n10_c8_no_holes", 10, 3, 0, 8, vec![full.clone(), full.clone()]),
            c("n10_c8_many_holes", 10, 3, 0, 8, vec![vec![0], vec![7, 1], full.clone(), vec![2, 0, 7]]),
            c("n10_c7_filler", 10, 3, 0, 7, vec![vec![0, 6], (0..7).collect(), vec![3]]),
            c("n10_c8_pad2", 10, 3, 2, 8, vec![vec![5], full.clone()]),
            c("n1_c8", 1, 3, 0, 8, vec![vec![0, 1], vec![4]]),
            c("n0_c3_s2", 0, 2, 1, 3, vec![vec![0], vec![2, 1]]),
            c("v_n9_c1_one_col", 9, 3, 0, 1, vec![vec![0], vec![3, 0]]),
        ];
        if big {
            v.push(c("n16_c8_holes", 16, 3, 0, 8, vec![(0..8).step_by(2).collect(), vec![1], full.clone()]));
            v.push(c("n23_c7_wexp", 23, 3, 0, 7, vec![full.clone(); 7]));
        }
        v
    }

    pub fn coll_fixture(cc: &CollCase, r: &mut StdRng) -> (Vec<Vec<B>>, Vec<EvalClaim<E>>, usize) {
        let nv = cc.n + cc.nsv + cc.pad;
        let cols: Vec<Vec<B>> = (0..cc.n_cols).map(|_| vec_b(1usize << cc.n, r)).collect();
        let mut claims = Vec::new();
        for (k, ss) in cc.sets.iter().enumerate() {
            let z: Vec<E> = (0..cc.n).map(|_| ext(r, k % 3 == 1)).collect();
            for &s in ss {
                let mut point = z.clone();
                point.extend(bits(s, cc.nsv));
                point.resize(nv, E::zero());
                let value = if s < cc.n_cols { dot_b(&eq_table(&z), &cols[s]) } else { E::zero() };
                claims.push(EvalClaim { point, value });
            }
        }
        (cols, claims, nv)
    }
}

#[cfg(test)]
mod tests {
    use super::cases::*;
    use super::*;
    use crate::gpu_pipeline::GpuPipeline;
    use crate::stark::attn::ext::{prove_batch_slots_collapsed_ext, prove_batch_slots_ext};

    fn same2(a: &BatchTwoProofExt, b: &BatchTwoProofExt) -> bool {
        a.sumcheck.round_polys == b.sumcheck.round_polys && a.f_final == b.f_final
    }

    fn silent<R>(f: impl FnOnce() -> R) -> std::thread::Result<R> {
        let h = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        std::panic::set_hook(h);
        r
    }

    #[test]
    fn a5_model_eq_table_is_eq_weights() {
        let r = &mut rng(1);
        for n in [0usize, 1, 2, 5, 11] {
            let z: Vec<E> = (0..n).map(|i| ext(r, i % 2 == 0)).collect();
            assert_eq!(eq_table(&z), zkml_reduction::goldilocks::eq_weights(&z), "n={n}");
        }
    }

    #[test]
    fn a5_model_slot_batch_equals_pin() {
        for (i, cs) in slot_cases(false).iter().enumerate() {
            let r = &mut rng(0xA5_0000 + i as u64);
            let f = vec_b(1 << cs.n_vars, r);
            let claims = slot_claims(&f, cs.n_vars, cs.nsv, &cs.lay, r);
            let mut tp = Transcript::new(b"a5-slot");
            let (cp, pp) = prove_batch_slots_ext(&f, cs.n_vars, cs.nsv, &claims, &mut tp);
            let mut tm = Transcript::new(b"a5-slot");
            let (cm, pm) = batch_slots(&f, cs.n_vars, cs.nsv, &claims, &mut tm).expect(cs.name);
            assert!(same2(&pp, &pm), "{}: proof", cs.name);
            assert_eq!((cp.point, cp.value), (cm.point, cm.value), "{}: claim", cs.name);
            assert_eq!(tp.digest(), tm.digest(), "{}: digest", cs.name);
        }
    }

    #[test]
    fn a5_model_slot_refusals_leave_the_transcript() {
        let r = &mut rng(7);
        let f = vec_b(1 << 5, r);
        let good = slot_claims(&f, 5, 2, &[(0, 1)], r);
        let mut two = good.clone();
        two[0].point[4] = E::from(2u64);
        let mut c1 = good.clone();
        c1[0].point[3] = E::one() + crate::goldilocks::ext_basis(1);
        let mut ar = good.clone();
        ar[0].point.pop();
        for (name, cl, why) in [("two", &two, Why::SlotBit), ("c1", &c1, Why::SlotBit), ("arity", &ar, Why::Arity)] {
            let mut tm = Transcript::new(b"a5-ref");
            let d0 = tm.digest();
            assert_eq!(batch_slots(&f, 5, 2, cl, &mut tm).err(), Some(why), "{name}");
            assert_eq!(d0, tm.digest(), "{name}: digest moved");
            let mut tp = Transcript::new(b"a5-ref");
            assert!(silent(|| prove_batch_slots_ext(&f, 5, 2, cl, &mut tp)).is_err(), "{name}: pin did not panic");
        }
        let mut tm = Transcript::new(b"a5-ref");
        assert_eq!(batch_slots(&f, 5, 2, &[], &mut tm).err(), Some(Why::NoClaims));
        assert_eq!(batch_slots(&f, 4, 5, &good, &mut tm).err(), Some(Why::SlotVars));
        assert_eq!(batch_slots(&f[..16], 5, 2, &good, &mut tm).err(), Some(Why::FLen));
    }

    #[test]
    fn a5_model_batch_claims_equals_pin() {
        for (i, cs) in claims_cases(false).iter().enumerate() {
            let r = &mut rng(0xA5_1000 + i as u64);
            let buf = vec_b(1 << cs.n_vars, r);
            let claims = claims_points(&buf, cs, r);
            let mut p = GpuPipeline::new();
            let dev = p.upload_base(&buf);
            let mut tp = Transcript::new(b"a5-claims");
            let (cp, pp) = crate::resident::reduce::batch_claims(&mut p, &dev, cs.n_vars, &claims, &mut tp);
            let mut tm = Transcript::new(b"a5-claims");
            let (cm, pm) = batch_claims(&buf, cs.n_vars, &claims, &mut tm).expect(cs.name);
            assert_eq!(pp.sumcheck.round_polys, pm.sumcheck.round_polys, "{}: proof", cs.name);
            assert_eq!(pp.f_final, pm.f_final, "{}: final", cs.name);
            assert_eq!((cp.point, cp.value), (cm.point, cm.value), "{}: claim", cs.name);
            assert_eq!(tp.digest(), tm.digest(), "{}: digest", cs.name);
        }
    }

    #[test]
    fn a5_model_collapsed_equals_pin() {
        for (i, cc) in coll_cases(false).iter().enumerate() {
            let r = &mut rng(0xA5_2000 + i as u64);
            let (cols, claims, nv) = coll_fixture(cc, r);
            let refs: Vec<&[B]> = cols.iter().map(|c| c.as_slice()).collect();
            let mut tp = Transcript::new(b"a5-coll");
            let (cp, pp, ep) = prove_batch_slots_collapsed_ext(&refs, cc.n, cc.nsv, nv, &claims, &mut tp);
            let mut tm = Transcript::new(b"a5-coll");
            let (cm, pm, em) = batch_slots_collapsed(&refs, cc.n, cc.nsv, nv, &claims, &mut tm).expect(cc.name);
            assert_eq!(ep, em, "{}: extra", cc.name);
            assert!(same2(&pp, &pm), "{}: proof", cc.name);
            assert_eq!((cp.point, cp.value), (cm.point, cm.value), "{}: claim", cc.name);
            assert_eq!(tp.digest(), tm.digest(), "{}: digest", cc.name);
        }
    }

    #[test]
    fn a5_model_collapsed_refused_layout() {
        let r = &mut rng(9);
        let cc = &coll_cases(false)[1];
        let (cols, mut claims, nv) = coll_fixture(cc, r);
        claims[0].point[cc.n] = E::from(3u64);
        let refs: Vec<&[B]> = cols.iter().map(|c| c.as_slice()).collect();
        let mut tm = Transcript::new(b"a5-coll");
        let d0 = tm.digest();
        assert_eq!(batch_slots_collapsed(&refs, cc.n, cc.nsv, nv, &claims, &mut tm).err(), Some(Why::Layout));
        assert_eq!(d0, tm.digest());
        let mut tp = Transcript::new(b"a5-coll");
        assert!(silent(|| prove_batch_slots_collapsed_ext(&refs, cc.n, cc.nsv, nv, &claims, &mut tp)).is_err());
    }
}
