//! A6: ungated host model. Plain `u64` arithmetic mod p on canonical limbs for
//! the operands and the sum-check rounds; only the transcript calls
//! (`absorb_ext`, `challenge_goldilocks2`, the row-scale absorbs) are the
//! pin's. The laptop test compares each twin with the pin.

use crate::gpu1to1::model::a2c::{add, mul, P};
use crate::transcript::Transcript;

/// The build's extension, `EXT_D` canonical limbs: GF(p^2) = Fp[X]/(X^2 - 7),
/// or GF(p^3) = Fp[X]/(X^3 - 7) under field_k3.
pub type Ext = crate::gpu1to1::core::S;

const NR: u64 = 7;
const D: usize = crate::gpu1to1::core::EXT_D;
/// The zero element.
pub const ZERO: Ext = [0; D];

#[inline]
pub fn sub(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { (a as u128 + P as u128 - b as u128) as u64 }
}
#[inline]
pub fn eadd(a: Ext, b: Ext) -> Ext {
    std::array::from_fn(|i| add(a[i], b[i]))
}
#[inline]
pub fn esub(a: Ext, b: Ext) -> Ext {
    std::array::from_fn(|i| sub(a[i], b[i]))
}
/// Schoolbook product mod `X^D - 7`.
#[inline]
pub fn emul(a: Ext, b: Ext) -> Ext {
    let mut o = ZERO;
    for i in 0..D {
        for j in 0..D {
            let t = mul(a[i], b[j]);
            if i + j < D { o[i + j] = add(o[i + j], t) } else { o[i + j - D] = add(o[i + j - D], mul(NR, t)) }
        }
    }
    o
}
#[inline]
pub fn lift(x: u64) -> Ext {
    let mut o = ZERO;
    o[0] = x;
    o
}

/// `eq(z, i)` for every index `i`, bit `k` of `i` against `z[k]`.
pub fn eq_model(z: &[Ext]) -> Vec<Ext> {
    let mut v = vec![lift(1); 1usize << z.len()];
    let mut len = 1usize;
    for &zi in z {
        let om = esub(lift(1), zi);
        for i in (0..len).rev() {
            let e = v[i];
            v[len + i] = emul(e, zi);
            v[i] = emul(e, om);
        }
        len *= 2;
    }
    v
}

/// Row-major `m` (`rows x cols`). `collapse_rows`:
/// `out[c] = sum_r eq[r] m[r][c]`; else `out[r] = sum_c eq[c] m[r][c]`.
pub fn restrict_model(m: &[u64], eq: &[Ext], rows: usize, cols: usize, collapse_rows: bool) -> Vec<Ext> {
    if collapse_rows {
        (0..cols)
            .map(|c| (0..rows).fold(ZERO, |acc, r| eadd(acc, emul(eq[r], lift(m[r * cols + c])))))
            .collect()
    } else {
        (0..rows)
            .map(|r| (0..cols).fold(ZERO, |acc, c| eadd(acc, emul(eq[c], lift(m[r * cols + c])))))
            .collect()
    }
}

fn to_e(x: Ext) -> crate::goldilocks::Ext {
    crate::gpu1to1::core::e_of_limbs(&x)
}
fn from_e(x: crate::goldilocks::Ext) -> Ext {
    crate::gpu1to1::core::e_limbs(&x)
}

/// One degree-2 sum-check transcript of `sum f g`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Sc2Model {
    pub sum: Ext,
    pub round_polys: Vec<[Ext; 3]>,
    pub point: Vec<Ext>,
    pub f_final: Ext,
    pub g_final: Ext,
}

/// The degree-2 product sum-check (evaluations at 0, 1, 2 per round, LSB
/// pairs first). `n = 0` gives `f[0] g[0]` and no rounds.
pub fn sc2_model(f: &[Ext], g: &[Ext], t: &mut Transcript) -> Option<Sc2Model> {
    if f.len() != g.len() || !f.len().is_power_of_two() {
        return None;
    }
    let n = f.len().trailing_zeros() as usize;
    let (mut fe, mut ge) = (f.to_vec(), g.to_vec());
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    let mut sum = emul(f[0], g[0]);
    for round in 0..n {
        let half = fe.len() / 2;
        let mut s = [ZERO; 3];
        for k in 0..half {
            let (f0, f1, g0, g1) = (fe[2 * k], fe[2 * k + 1], ge[2 * k], ge[2 * k + 1]);
            s[0] = eadd(s[0], emul(f0, g0));
            s[1] = eadd(s[1], emul(f1, g1));
            let f2 = esub(eadd(f1, f1), f0);
            let g2 = esub(eadd(g1, g1), g0);
            s[2] = eadd(s[2], emul(f2, g2));
        }
        if round == 0 {
            sum = eadd(s[0], s[1]);
        }
        zkml_reduction::sumcheck_form_b::absorb_round3(t, &[to_e(s[0]), to_e(s[1]), to_e(s[2])]);
        let r = from_e(crate::goldilocks::challenge_goldilocks2(t));
        round_polys.push(s);
        point.push(r);
        let fold = |e: &[Ext]| -> Vec<Ext> {
            (0..e.len() / 2).map(|k| eadd(e[2 * k], emul(r, esub(e[2 * k + 1], e[2 * k])))).collect()
        };
        fe = fold(&fe);
        ge = fold(&ge);
    }
    Some(Sc2Model { sum, round_polys, point, f_final: fe[0], g_final: ge[0] })
}

/// `matmul_reduce_top`: `f = restrict(a, eq(r_i), rows)`, `g = restrict(b,
/// eq(r_j), cols)`, one sum-check. Returns it and the 2 claim points.
#[allow(clippy::type_complexity)]
pub fn matmul_top_model(
    a: &[u64],
    b: &[u64],
    n_a_row_vars: usize,
    n_k_vars: usize,
    n_b_col_vars: usize,
    point: &[Ext],
    t: &mut Transcript,
) -> Option<(Sc2Model, Vec<Ext>, Vec<Ext>)> {
    let (rows, k, cols) = (1usize << n_a_row_vars, 1usize << n_k_vars, 1usize << n_b_col_vars);
    if a.len() != rows * k || b.len() != k * cols || point.len() != n_b_col_vars + n_a_row_vars {
        return None;
    }
    let (r_j, r_i) = point.split_at(n_b_col_vars);
    let f = restrict_model(a, &eq_model(r_i), rows, k, true);
    let g = restrict_model(b, &eq_model(r_j), k, cols, false);
    let sc = sc2_model(&f, &g, t)?;
    let a_pt: Vec<Ext> = sc.point.iter().chain(r_i).copied().collect();
    let b_pt: Vec<Ext> = r_j.iter().chain(&sc.point).copied().collect();
    Some((sc, a_pt, b_pt))
}

/// `matmul_reduce_bt`: both restricts collapse rows, `f = restrict(grad_out,
/// eq(r_i))`, `g = restrict(w, eq(r_k))`, one sum-check over the `V` axis.
#[allow(clippy::type_complexity)]
pub fn matmul_bt_model(
    grad_out: &[u64],
    w: &[u64],
    n_s_vars: usize,
    n_v_vars: usize,
    n_w_row_vars: usize,
    point: &[Ext],
    t: &mut Transcript,
) -> Option<(Sc2Model, Vec<Ext>, Vec<Ext>)> {
    let (s, v, dm) = (1usize << n_s_vars, 1usize << n_v_vars, 1usize << n_w_row_vars);
    if grad_out.len() != s * v || w.len() != dm * v || point.len() != n_w_row_vars + n_s_vars {
        return None;
    }
    let (r_k, r_i) = point.split_at(n_w_row_vars);
    let f = restrict_model(grad_out, &eq_model(r_i), s, v, true);
    let g = restrict_model(w, &eq_model(r_k), dm, v, true);
    let sc = sc2_model(&f, &g, t)?;
    let go_pt: Vec<Ext> = sc.point.iter().chain(r_i).copied().collect();
    let w_pt: Vec<Ext> = sc.point.iter().chain(r_k).copied().collect();
    Some((sc, go_pt, w_pt))
}

/// The public rope weights `w[i] = eq[i] c[i] + eq[i^1] s[i^1]`.
pub fn rope_w_model(point: &[Ext], c: &[u64], s: &[u64]) -> Vec<Ext> {
    let eq = eq_model(point);
    (0..eq.len()).map(|i| eadd(emul(eq[i], lift(c[i])), emul(eq[i ^ 1], lift(s[i ^ 1])))).collect()
}

/// `prove_gen_rope_chained_ext`: one sum-check of `w` against the lifted `x`.
pub fn rope_model(x: &[u64], c: &[u64], s: &[u64], point: &[Ext], t: &mut Transcript) -> Option<Sc2Model> {
    if c.len() != x.len() || s.len() != x.len() || 1usize << point.len() != x.len() {
        return None;
    }
    let w = rope_w_model(point, c, s);
    let xf: Vec<Ext> = x.iter().map(|&v| lift(v)).collect();
    sc2_model(&w, &xf, t)
}

/// `rowscale_reduce_arm` after its absorb: `u[r] = eq(r_r)[r] scale[r]`,
/// `xr = restrict(x, eq(r_c), cols)`, one sum-check. The caller absorbs first.
pub fn rowscale_model(
    x: &[u64],
    scale: &[u64],
    n_row_vars: usize,
    n_col_vars: usize,
    point: &[Ext],
    t: &mut Transcript,
) -> Option<(Sc2Model, Vec<Ext>)> {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    if x.len() != rows * cols || scale.len() != rows || point.len() != n_row_vars + n_col_vars {
        return None;
    }
    let (r_c, r_r) = point.split_at(n_col_vars);
    let u: Vec<Ext> = eq_model(r_r).iter().zip(scale).map(|(&e, &s)| emul(e, lift(s))).collect();
    let xr = restrict_model(x, &eq_model(r_c), rows, cols, false);
    let sc = sc2_model(&u, &xr, t)?;
    let x_pt: Vec<Ext> = r_c.iter().chain(&sc.point).copied().collect();
    Some((sc, x_pt))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gpu1to1::model::a2c::testkit::Rng;
    use crate::goldilocks::{Goldilocks as B, Ext as E};
    use crate::gpu_pipeline::GpuPipeline;
    use crate::matmul::{EvalClaim, Matrix};

    fn b(x: u64) -> B {
        crate::spec_gl::from_u64(x)
    }
    fn special(r: &mut Rng, i: usize) -> u64 {
        match i % 6 {
            0 => 0,
            1 => 1,
            2 => P - 1,
            3 => 1 << 32,
            _ => r.field(),
        }
    }
    fn rand_ext(r: &mut Rng, wide: bool) -> Ext {
        let c0 = r.field();
        std::array::from_fn(|i| match i {
            0 => c0,
            _ if wide => r.field(),
            _ => 0,
        })
    }
    fn dot(f: &[E], g: &[E]) -> E {
        f.iter().zip(g).fold(E::from(0u64), |acc, (&x, &y)| acc + x * y)
    }
    /// The honest claim `sum_j f[j] g[j]` of a two-factor reduction, by the pin.
    fn honest(m: &[B], eq_m: &[E], rows: usize, cols: usize, collapse: bool, g: &[E]) -> E {
        dot(&crate::sumcheck_ext::restrict_base_by_ext(m, eq_m, rows, cols, collapse), g)
    }
    /// The honest N claim of a rowscale reduction at `[r_c || r_r]`.
    fn rowscale_claim(x: &[u64], sb: &[B], rows: usize, cols: usize, pe: &[E]) -> E {
        let (r_c, r_r) = pe.split_at(cols.trailing_zeros() as usize);
        let eq_r = crate::goldilocks::eq_weights(r_r);
        let u: Vec<E> = eq_r.iter().zip(sb).map(|(&e, &s)| e * crate::goldilocks::lift(s)).collect();
        let xb: Vec<B> = x.iter().map(|&v| b(v)).collect();
        honest(&xb, &crate::goldilocks::eq_weights(r_c), rows, cols, false, &u)
    }
    fn sc_eq(tag: &str, m: &Sc2Model, sum: E, rps: &[[E; 3]], point: &[E], ff: E, gf: E) {
        assert_eq!(m.sum, from_e(sum), "{tag}: sum");
        assert_eq!(m.round_polys.len(), rps.len(), "{tag}: rounds");
        for (k, (a, p)) in m.round_polys.iter().zip(rps).enumerate() {
            assert_eq!(*a, [from_e(p[0]), from_e(p[1]), from_e(p[2])], "{tag}: round {k}");
        }
        assert_eq!(m.point, point.iter().map(|&x| from_e(x)).collect::<Vec<_>>(), "{tag}: point");
        assert_eq!(m.f_final, from_e(ff), "{tag}: f_final");
        assert_eq!(m.g_final, from_e(gf), "{tag}: g_final");
    }

    #[test]
    fn eq_and_restrict_models_equal_the_pin() {
        let mut r = Rng(11);
        for nv in 0..6usize {
            let z: Vec<Ext> = (0..nv).map(|_| rand_ext(&mut r, true)).collect();
            let pin = crate::goldilocks::eq_weights(&z.iter().map(|&x| to_e(x)).collect::<Vec<_>>());
            assert_eq!(eq_model(&z), pin.into_iter().map(from_e).collect::<Vec<_>>(), "eq nv={nv}");
        }
        for (rv, cv) in [(0usize, 0usize), (0, 3), (3, 0), (2, 5), (4, 1)] {
            let (rows, cols) = (1 << rv, 1 << cv);
            let m: Vec<u64> = (0..rows * cols).map(|i| special(&mut r, i)).collect();
            let mb: Vec<B> = m.iter().map(|&x| b(x)).collect();
            for collapse in [true, false] {
                let len = if collapse { rows } else { cols };
                let eq: Vec<Ext> = (0..len).map(|_| rand_ext(&mut r, true)).collect();
                let eqe: Vec<E> = eq.iter().map(|&x| to_e(x)).collect();
                let pin = crate::sumcheck_ext::restrict_base_by_ext(&mb, &eqe, rows, cols, collapse);
                assert_eq!(
                    restrict_model(&m, &eq, rows, cols, collapse),
                    pin.into_iter().map(from_e).collect::<Vec<_>>(),
                    "restrict {rv}x{cv} collapse={collapse}"
                );
            }
        }
    }

    #[test]
    fn sc2_model_equals_the_pin_prove_ext() {
        let mut r = Rng(12);
        for nv in [0usize, 1, 2, 5, 9] {
            for wide in [false, true] {
                let f: Vec<Ext> = (0..1usize << nv).map(|_| rand_ext(&mut r, wide)).collect();
                let g: Vec<Ext> = (0..1usize << nv).map(|i| if i % 5 == 0 { std::array::from_fn(|k| if k == 0 { P - 1 } else { 0 }) } else { rand_ext(&mut r, true) }).collect();
                let (fe, ge): (Vec<E>, Vec<E>) = (f.iter().map(|&x| to_e(x)).collect(), g.iter().map(|&x| to_e(x)).collect());
                let mut tp = Transcript::new(b"a6-sc2");
                let (sum, pf, pt, ff, gf) = crate::sumcheck_ext::prove_ext(&fe, &ge, &mut tp);
                let mut tm = Transcript::new(b"a6-sc2");
                let m = sc2_model(&f, &g, &mut tm).expect("model");
                sc_eq(&format!("nv={nv} wide={wide}"), &m, sum, &pf.round_polys, &pt, ff, gf);
                assert_eq!(tm.digest(), tp.digest(), "nv={nv}: digest after");
            }
        }
    }

    #[test]
    fn matmul_top_model_equals_the_pin() {
        let mut r = Rng(13);
        let mut n_cases = 0;
        for (ra, k, cb) in [(0usize, 0usize, 0usize), (1, 0, 1), (0, 1, 0), (1, 1, 1), (2, 3, 1), (3, 2, 4), (4, 4, 0)] {
            let a: Vec<u64> = (0..(1usize << (ra + k))).map(|i| special(&mut r, i)).collect();
            let bm: Vec<u64> = (0..(1usize << (k + cb))).map(|i| special(&mut r, i + 3)).collect();
            let point: Vec<Ext> = (0..cb + ra).map(|_| rand_ext(&mut r, true)).collect();
            let mut p = GpuPipeline::new();
            let ad = p.upload_base(&a.iter().map(|&x| b(x)).collect::<Vec<_>>());
            let bd = p.upload_base(&bm.iter().map(|&x| b(x)).collect::<Vec<_>>());
            let pe: Vec<E> = point.iter().map(|&x| to_e(x)).collect();
            let mut tp = Transcript::new(b"a6-mm");
            let (v, ac, bc, pf) = crate::resident::reduce::matmul_reduce_top(&mut p, &ad, &bd, ra, k, cb, &pe, &mut tp);
            let mut tm = Transcript::new(b"a6-mm");
            let (m, apt, bpt) = matmul_top_model(&a, &bm, ra, k, cb, &point, &mut tm).expect("model");
            let tag = format!("{ra}x{k}x{cb}");
            sc_eq(&tag, &m, v, &pf.sumcheck.round_polys, &ac.point[..k], pf.a_final, pf.b_final);
            assert_eq!(apt, ac.point.iter().map(|&x| from_e(x)).collect::<Vec<_>>(), "{tag}: a point");
            assert_eq!(bpt, bc.point.iter().map(|&x| from_e(x)).collect::<Vec<_>>(), "{tag}: b point");
            assert_eq!((m.f_final, m.g_final), (from_e(ac.value), from_e(bc.value)), "{tag}: claims");
            assert_eq!(tm.digest(), tp.digest(), "{tag}: digest after");
            n_cases += 1;
        }
        eprintln!("[A6-GK-MODEL] matmul cases={n_cases}");
    }

    #[test]
    fn rope_model_equals_the_pin() {
        let mut r = Rng(14);
        let mut n_cases = 0;
        for (rv, cv) in [(0usize, 1usize), (3, 4), (7, 7), (1, 13)] {
            let n = 1usize << (rv + cv);
            let x: Vec<u64> = (0..n).map(|i| special(&mut r, i)).collect();
            let c: Vec<u64> = (0..n).map(|i| special(&mut r, i + 1)).collect();
            let s: Vec<u64> = (0..n).map(|i| special(&mut r, i + 2)).collect();
            let point: Vec<Ext> = (0..rv + cv).map(|_| rand_ext(&mut r, true)).collect();
            let mx = Matrix { evals: x.iter().map(|&v| b(v)).collect(), n_row_vars: rv, n_col_vars: cv };
            let (cb, sb): (Vec<B>, Vec<B>) = (c.iter().map(|&v| b(v)).collect(), s.iter().map(|&v| b(v)).collect());
            let pe: Vec<E> = point.iter().map(|&x| to_e(x)).collect();
            let w_pin = zkml_reduction::stark::attn::ext::gen_rope_weights(&pe, &cb, &sb);
            let xl: Vec<E> = mx.evals.iter().map(|&v| crate::goldilocks::lift(v)).collect();
            let value = dot(&w_pin, &xl);
            assert_eq!(rope_w_model(&point, &c, &s), w_pin.into_iter().map(from_e).collect::<Vec<_>>(), "w {rv}x{cv}");
            let y = EvalClaim { point: pe.clone(), value };
            let mut tp = Transcript::new(b"a6-rope");
            let (xc, pf) = crate::stark::attn::ext::prove_gen_rope_chained_ext(&mx, &cb, &sb, &y, &mut tp);
            let mut tm = Transcript::new(b"a6-rope");
            let m = rope_model(&x, &c, &s, &point, &mut tm).expect("model");
            assert_eq!(m.sum, from_e(value), "{rv}x{cv}: model sum is the Y claim");
            assert_eq!(m.point, xc.point.iter().map(|&v| from_e(v)).collect::<Vec<_>>(), "{rv}x{cv}: point");
            assert_eq!(m.g_final, from_e(pf.x_final), "{rv}x{cv}: x_final");
            assert_eq!(m.g_final, from_e(xc.value), "{rv}x{cv}: claim");
            for (k, p) in pf.sumcheck.round_polys.iter().enumerate() {
                assert_eq!(m.round_polys[k], [from_e(p[0]), from_e(p[1]), from_e(p[2])], "{rv}x{cv}: round {k}");
            }
            assert_eq!(tm.digest(), tp.digest(), "{rv}x{cv}: digest after");
            n_cases += 1;
        }
        eprintln!("[A6-GK-MODEL] rope cases={n_cases}");
    }

    #[test]
    fn rowscale_model_equals_the_pin_without_link() {
        let mut r = Rng(15);
        let mut n_cases = 0;
        for (rv, cv) in [(0usize, 0usize), (0, 6), (7, 0), (7, 6), (3, 2)] {
            let (rows, cols) = (1usize << rv, 1usize << cv);
            let x: Vec<u64> = (0..rows * cols).map(|i| special(&mut r, i)).collect();
            let scale: Vec<u64> = (0..rows).map(|i| special(&mut r, i + 4)).collect();
            let point: Vec<Ext> = (0..rv + cv).map(|_| rand_ext(&mut r, true)).collect();
            let mut p = GpuPipeline::new();
            let xd = p.upload_base(&x.iter().map(|&v| b(v)).collect::<Vec<_>>());
            let sb: Vec<B> = scale.iter().map(|&v| b(v)).collect();
            let pe: Vec<E> = point.iter().map(|&v| to_e(v)).collect();
            let value = rowscale_claim(&x, &sb, rows, cols, &pe);
            let claim = EvalClaim { point: pe, value };
            let mut tp = Transcript::new(b"a6-rs");
            let (xc, pf) = crate::resident::reduce::rowscale_reduce_arm(&mut p, &xd, &sb, None, rv, cv, &claim, &mut tp);
            let mut tm = Transcript::new(b"a6-rs");
            zkml_reduction::resident::reduce::absorb_row_scales(&mut tm, &sb);
            let (m, xpt) = rowscale_model(&x, &scale, rv, cv, &point, &mut tm).expect("model");
            let tag = format!("{rv}x{cv}");
            assert_eq!(m.sum, from_e(claim.value), "{tag}: model sum is the N claim");
            assert_eq!(xpt, xc.point.iter().map(|&v| from_e(v)).collect::<Vec<_>>(), "{tag}: x point");
            assert_eq!((m.f_final, m.g_final), (from_e(pf.u_final), from_e(pf.x_final)), "{tag}: finals");
            assert_eq!(m.g_final, from_e(xc.value), "{tag}: claim");
            for (k, p) in pf.sumcheck.round_polys.iter().enumerate() {
                assert_eq!(m.round_polys[k], [from_e(p[0]), from_e(p[1]), from_e(p[2])], "{tag}: round {k}");
            }
            assert_eq!(tm.digest(), tp.digest(), "{tag}: digest after");
            n_cases += 1;
        }
        eprintln!("[A6-GK-MODEL] rowscale cases={n_cases}");
    }

    #[test]
    fn matmul_bt_model_equals_the_pin() {
        let mut r = Rng(16);
        let mut n_cases = 0;
        for (sv, vv, dv) in [(0usize, 0usize, 0usize), (1, 0, 2), (0, 3, 0), (2, 2, 3), (3, 4, 1)] {
            let go: Vec<u64> = (0..(1usize << (sv + vv))).map(|i| special(&mut r, i)).collect();
            let w: Vec<u64> = (0..(1usize << (dv + vv))).map(|i| special(&mut r, i + 2)).collect();
            let point: Vec<Ext> = (0..dv + sv).map(|_| rand_ext(&mut r, true)).collect();
            let (gob, wb): (Vec<B>, Vec<B>) = (go.iter().map(|&x| b(x)).collect(), w.iter().map(|&x| b(x)).collect());
            let pe: Vec<E> = point.iter().map(|&x| to_e(x)).collect();
            let (r_k, r_i) = pe.split_at(dv);
            let (s, v, dm) = (1usize << sv, 1usize << vv, 1usize << dv);
            let g_w = crate::sumcheck_ext::restrict_base_by_ext(&wb, &crate::goldilocks::eq_weights(r_k), dm, v, true);
            let value = honest(&gob, &crate::goldilocks::eq_weights(r_i), s, v, true, &g_w);
            let mut p = GpuPipeline::new();
            let god = p.upload_base(&gob);
            let wd = p.upload_base(&wb);
            let claim = EvalClaim { point: pe.clone(), value };
            let mut tp = Transcript::new(b"a6-bt");
            let (gc, wc, pf) = crate::resident::reduce::matmul_reduce_bt(&mut p, &god, &wd, sv, vv, dv, &claim, &mut tp);
            let mut tm = Transcript::new(b"a6-bt");
            let (m, gpt, wpt) = matmul_bt_model(&go, &w, sv, vv, dv, &point, &mut tm).expect("model");
            let tag = format!("bt {sv}x{vv}x{dv}");
            assert_eq!(m.sum, from_e(value), "{tag}: model sum is the grad_in claim");
            assert_eq!(gpt, gc.point.iter().map(|&x| from_e(x)).collect::<Vec<_>>(), "{tag}: grad_out point");
            assert_eq!(wpt, wc.point.iter().map(|&x| from_e(x)).collect::<Vec<_>>(), "{tag}: w point");
            assert_eq!((m.f_final, m.g_final), (from_e(pf.grad_out_final), from_e(pf.w_final)), "{tag}: finals");
            for (k, q) in pf.sumcheck.round_polys.iter().enumerate() {
                assert_eq!(m.round_polys[k], [from_e(q[0]), from_e(q[1]), from_e(q[2])], "{tag}: round {k}");
            }
            assert_eq!(tm.digest(), tp.digest(), "{tag}: digest after");
            n_cases += 1;
        }
        eprintln!("[A6-GK-MODEL] matmul_bt cases={n_cases}");
    }

    /// The committed arm: root absorb in place of the scales, and the
    /// `push_u_final` claim equal to the pin's.
    #[test]
    fn rowscale_model_equals_the_pin_with_link() {
        use crate::hash_pcs::{LigeroPcs, MultilinearPcs};
        use zkml_reduction::committed_rowscale as crs;
        let mut r = Rng(17);
        let mut n_cases = 0;
        for (rv, cv) in [(6usize, 0usize), (6, 3)] {
            let (rows, cols) = (1usize << rv, 1usize << cv);
            let x: Vec<u64> = (0..rows * cols).map(|i| special(&mut r, i)).collect();
            let scale: Vec<u64> = (0..rows).map(|i| special(&mut r, i + 4)).collect();
            let point: Vec<Ext> = (0..rv + cv).map(|_| rand_ext(&mut r, true)).collect();
            let nv = rv + crs::n_slot_vars(1);
            let col: Vec<B> = (0..1usize << nv).map(|i| B::from(2 * (i as u64 % 3072) + 1)).collect();
            let pcs = LigeroPcs::shipped();
            let (_st, c) = MultilinearPcs::<B>::commit(&pcs, &col, nv);
            let fracs = vec![0u32; crs::n_slots(1)];
            let sink_p: std::cell::RefCell<Vec<EvalClaim<E>>> = std::cell::RefCell::new(Vec::new());
            let sink_m: std::cell::RefCell<Vec<EvalClaim<E>>> = std::cell::RefCell::new(Vec::new());
            macro_rules! mk {
                ($sink:expr) => {
                    crs::RowScaleRef {
                        c: &c, fracs: &fracs, n_row_vars: rv, n_slot_vars: crs::n_slot_vars(1), n_pad_vars: 0,
                        slot: crs::SLOT_FINAL, sink: $sink,
                    }
                };
            }
            let mut p = GpuPipeline::new();
            let xd = p.upload_base(&x.iter().map(|&v| b(v)).collect::<Vec<_>>());
            let sb: Vec<B> = scale.iter().map(|&v| b(v)).collect();
            let pe: Vec<E> = point.iter().map(|&v| to_e(v)).collect();
            let value = rowscale_claim(&x, &sb, rows, cols, &pe);
            let claim = EvalClaim { point: pe, value };
            let mut tp = Transcript::new(b"a6-rsl");
            let (xc, pf) = crate::resident::reduce::rowscale_reduce_arm(&mut p, &xd, &sb, Some(mk!(&sink_p)), rv, cv, &claim, &mut tp);
            let mut tm = Transcript::new(b"a6-rsl");
            crs::absorb_row_scale_root(&mut tm, rows, &c);
            let (m, xpt) = rowscale_model(&x, &scale, rv, cv, &point, &mut tm).expect("model");
            let (r_c, r_r) = point.split_at(cv);
            let _ = r_c;
            let rr: Vec<E> = r_r.iter().map(|&v| to_e(v)).collect();
            let rp: Vec<E> = m.point.iter().map(|&v| to_e(v)).collect();
            mk!(&sink_m).push_u_final(&rr, &rp, to_e(m.f_final)).expect("fused point");
            let tag = format!("link {rv}x{cv}");
            assert_eq!(m.sum, from_e(claim.value), "{tag}: model sum is the N claim");
            assert_eq!(xpt, xc.point.iter().map(|&v| from_e(v)).collect::<Vec<_>>(), "{tag}: x point");
            assert_eq!((m.f_final, m.g_final), (from_e(pf.u_final), from_e(pf.x_final)), "{tag}: finals");
            assert_eq!(tm.digest(), tp.digest(), "{tag}: digest after");
            let (a, bb) = (sink_p.borrow(), sink_m.borrow());
            assert_eq!(a.len(), 1, "{tag}: pin raised one claim");
            assert_eq!(bb.len(), 1, "{tag}: model raised one claim");
            assert_eq!(format!("{:?}{:?}", a[0].point, a[0].value), format!("{:?}{:?}", bb[0].point, bb[0].value), "{tag}: link claim");
            n_cases += 1;
        }
        eprintln!("[A6-GK-MODEL] rowscale link cases={n_cases}");
    }
}
