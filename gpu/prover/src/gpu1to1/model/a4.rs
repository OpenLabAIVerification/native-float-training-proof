//! A4: ungated host model. It shares no code with the pin oracle;
//! the laptop test compares the two.
//!
//! The plans below are what the device hook packs into its kernel params, so
//! the model checks the packing as well as the arithmetic.

use crate::committed_requant::{arg_layout, argument_supported, ArgLayout, ReqParams};
use crate::committed_requant::{G_M, G_Q, G_T};
use crate::gpu1to1::core::{DevErr, DevResult, B, E};
use zkml_reduction::committed_cast_lean::Slot;

/// Goldilocks modulus.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
/// Device bounds of the param struct (`cuda/1to1/a4_witness.cu`).
pub const MAX_COLS: usize = 32;
pub const MAX_LIMBS: usize = 8;
pub const MAX_SLOTS: usize = 32;

/// One limb group: first column and limb widths, low limb first.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Group {
    pub base: usize,
    pub ws: Vec<u32>,
}

/// The witness and row layout of one parameter set, read from `arg_layout`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WitPlan {
    pub q_bits: u32,
    pub d_max_bits: u32,
    pub n_cols: usize,
    pub z_col: usize,
    pub sgn_q_col: usize,
    pub sgn_r_col: usize,
    pub tie_col: usize,
    pub q_col: usize,
    pub pt_col: usize,
    pub wt_col: usize,
    /// `q`, `m=|r|`, `t=D-2|r|`, in that order.
    pub g: [Group; 3],
}

fn group(lay: &ArgLayout, label: &str) -> DevResult<Group> {
    let (_, base, ws) = lay
        .base
        .groups
        .iter()
        .find(|(l, _, _)| *l == label)
        .ok_or(DevErr::Shape("a4: limb group missing"))?;
    Ok(Group { base: *base, ws: ws.clone() })
}

impl WitPlan {
    /// `Err(Shape)` when the argument refuses `p` or the layout passes the
    /// device bounds.
    pub fn new(p: &ReqParams) -> DevResult<WitPlan> {
        if !argument_supported(p) {
            return Err(DevErr::Shape("a4: argument refuses p"));
        }
        WitPlan::from_lay(&arg_layout(p), p.q_bits(), p.d_max_bits)
    }

    /// The row source needs only the columns: `q_bits`, `d_max_bits` may be 0.
    pub fn from_lay(lay: &ArgLayout, q_bits: u32, d_max_bits: u32) -> DevResult<WitPlan> {
        let sgn_r_col = lay.base.sgn_col.ok_or(DevErr::Shape("a4: no sgn_r"))?;
        let tie_col = lay.base.tie_inv_col.ok_or(DevErr::Shape("a4: no tie_inv"))?;
        let n_groups = lay.base.groups.len();
        let g = [group(lay, G_Q)?, group(lay, G_M)?, group(lay, G_T)?];
        if n_groups != 3 || lay.n_cols > MAX_COLS || g.iter().any(|x| x.ws.len() > MAX_LIMBS || x.ws.is_empty()) {
            return Err(DevErr::Shape("a4: layout over the device bounds"));
        }
        Ok(WitPlan {
            q_bits,
            d_max_bits,
            n_cols: lay.n_cols,
            z_col: lay.base.z_col,
            sgn_q_col: lay.base.sgn_q_col,
            sgn_r_col,
            tie_col,
            q_col: lay.q_col,
            pt_col: lay.pt_col,
            wt_col: lay.wt_col,
            g,
        })
    }
}

fn mulmod(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

/// `a^(p-2)`, and 0 for 0.
pub fn inv_or_zero(a: u64) -> u64 {
    let a = a % P;
    if a == 0 {
        return 0;
    }
    let (mut b, mut e, mut r) = (a, P - 2, 1u64);
    while e > 0 {
        if e & 1 == 1 {
            r = mulmod(r, b);
        }
        b = mulmod(b, b);
        e >>= 1;
    }
    r
}

/// Signed integer to the field, for `|v| < p`.
fn enc(v: i128) -> u64 {
    let m = (v.unsigned_abs() % P as u128) as u64;
    if v >= 0 || m == 0 { m } else { P - m }
}

/// Division with ties toward zero, `d > 0`.
pub fn div_ties_to_zero(n: i128, d: i128) -> i128 {
    let (q, r) = (n / d, n % d);
    if 2 * r > d {
        q + 1
    } else if 2 * r < -d {
        q - 1
    } else {
        q
    }
}

/// One element: the `n_cols` column values, or `None` on a refusal.
pub fn model_witness_elem(pl: &WitPlan, zi: i128, dd: u128) -> Option<Vec<u64>> {
    if dd == 0 || dd > (1u128 << pl.d_max_bits) {
        return None;
    }
    let half = ((P - 1) / 2) as u128;
    if zi.unsigned_abs() > half {
        return None;
    }
    let d = dd as i128;
    let q = div_ties_to_zero(zi, d);
    let r = zi - q * d;
    let qa = q.unsigned_abs();
    if qa >= 1u128 << pl.q_bits {
        return None;
    }
    let m = r.unsigned_abs();
    let t = d - 2 * r.abs();
    if t < 0 {
        return None;
    }
    let t = t as u128;
    let mut out = vec![0u64; pl.n_cols];
    out[pl.z_col] = enc(zi);
    for (gi, v) in [qa, m, t].into_iter().enumerate() {
        let g = &pl.g[gi];
        let mut rest = v;
        for (j, &w) in g.ws.iter().enumerate() {
            out[g.base + j] = (rest & ((1u128 << w) - 1)) as u64;
            rest >>= w;
        }
        if rest != 0 {
            return None;
        }
    }
    let ti = inv_or_zero((t % P as u128) as u64);
    out[pl.sgn_q_col] = (q < 0) as u64;
    out[pl.sgn_r_col] = (r < 0) as u64;
    out[pl.tie_col] = ti;
    out[pl.q_col] = enc(q);
    let pt = mulmod((t % P as u128) as u64, ti);
    out[pl.pt_col] = pt;
    out[pl.wt_col] = mulmod((1 + P - pt) % P, (qa % P as u128) as u64);
    Some(out)
}

/// The whole witness: `n_cols` columns of `z.len()`, or `None` on any refusal.
pub fn model_witness(p: &ReqParams, z: &[i128], d: &[u128], cpr: usize) -> Option<Vec<Vec<B>>> {
    let pl = WitPlan::new(p).ok()?;
    if cpr == 0 || z.len() != d.len().checked_mul(cpr)? {
        return None;
    }
    let mut cols = vec![Vec::with_capacity(z.len()); pl.n_cols];
    for (i, &zi) in z.iter().enumerate() {
        let e = model_witness_elem(&pl, zi, d[i / cpr])?;
        for (c, v) in e.into_iter().enumerate() {
            cols[c].push(B::from(v));
        }
    }
    Some(cols)
}

/// Per lookup slot: the column it reads (`None` for a pad) and its width tag.
pub fn look_plan(sl: &[Slot], widths: &[u32]) -> DevResult<Vec<(Option<usize>, u64)>> {
    let tag = |b: u32| -> DevResult<u64> {
        let k = widths.iter().position(|&x| x == b).ok_or(DevErr::Shape("a4: width not registered"))?;
        Ok(k as u64 + 1)
    };
    sl.iter()
        .map(|s| match *s {
            Slot::Range(c, b) => Ok((Some(c), tag(b)?)),
            Slot::Pad(b) => Ok((None, tag(b)?)),
            Slot::Fold => Err(DevErr::Shape("a4: Slot::Fold in the requant")),
        })
        .collect()
}

/// `slots * n` values `col + mu*tag`, slot-major.
pub fn model_lookup(plan: &[(Option<usize>, u64)], cols: &[Vec<B>], mu: E) -> Vec<E> {
    let n = cols[0].len();
    let mut w = Vec::with_capacity(plan.len() * n);
    for &(c, tag) in plan {
        let mt = mu * crate::goldilocks::lift(B::from(tag));
        for i in 0..n {
            let v = match c {
                Some(c) => crate::goldilocks::lift(cols[c][i]) + mt,
                None => mt,
            };
            w.push(v);
        }
    }
    w
}

fn ext(b: B) -> E {
    crate::goldilocks::lift(b)
}

fn recompose(g: &Group, cv: &[B]) -> E {
    let mut acc = B::from(0u64);
    let mut sh = 0u32;
    for (j, &w) in g.ws.iter().enumerate() {
        acc += B::from(1u64 << sh) * cv[g.base + j];
        sh += w;
    }
    ext(acc)
}

/// The 8 `(f, g)` pairs of one element; `cv` is the column values at it.
pub fn model_row(pl: &WitPlan, cv: &[B], nu: &[E; 10], d_at: B) -> [[E; 2]; 8] {
    let one = crate::goldilocks::lift(B::from(1u64));
    let two = crate::goldilocks::lift(B::from(2u64));
    let (mq, m, t) = (recompose(&pl.g[0], cv), recompose(&pl.g[1], cv), recompose(&pl.g[2], cv));
    let sq = ext(cv[pl.sgn_q_col]);
    let sr = ext(cv[pl.sgn_r_col]);
    let ti = ext(cv[pl.tie_col]);
    let iz = one - ext(cv[pl.pt_col]);
    let z = crate::goldilocks::lift(B::from(0u64));
    [
        [ext(cv[pl.q_col]), z - nu[1] * ext(d_at)],
        [sr, two * nu[1] * m + nu[4] * (sr - one)],
        [sq, two * nu[2] * mq + nu[3] * (sq - one)],
        [t, z - nu[6] * ti],
        [iz, nu[7] * t - nu[8] * mq],
        [ext(cv[pl.wt_col]), nu[9] * (sq - sr)],
        [z, z],
        [z, z],
    ]
}

/// Row `i` of the stacked zero-check: `(eq_tau[i], pairs)`.
pub fn model_zc_at(
    pl: &WitPlan,
    cols: &[Vec<B>],
    n_col_vars: usize,
    d_int: &[u128],
    nu: &[E; 10],
    eq_tau: &[E],
    i: usize,
) -> (E, [[E; 2]; 8]) {
    let cv: Vec<B> = cols.iter().map(|c| c[i]).collect();
    let d_at = B::from(d_int[i >> n_col_vars] as u64);
    (eq_tau[i], model_row(pl, &cv, nu, d_at))
}

/// The live zero-check slots with no mutation: 6 constraint stars, 2 pads.
pub const LIVE: [bool; 8] = [true, true, true, true, true, true, false, false];

/// `live` as the bit mask the round-0 kernels take.
pub fn live_mask(live: &[bool; 8]) -> u32 {
    live.iter().enumerate().fold(0u32, |m, (j, &l)| if l { m | (1 << j) } else { m })
}

/// The multilinear of `c` at `point`, `point[0]` on index bit 0 (low first).
pub fn model_col_eval(c: &[B], point: &[E]) -> E {
    let one = crate::goldilocks::lift(B::from(1u64));
    let mut acc = crate::goldilocks::lift(B::from(0u64));
    for (i, &v) in c.iter().enumerate() {
        let mut w = ext(v);
        for (j, &r) in point.iter().enumerate() {
            w *= if (i >> j) & 1 == 1 { r } else { one - r };
        }
        acc += w;
    }
    acc
}

/// Edge and random cases shared by the laptop test and the device test.
pub mod cases {
    use super::*;
    use crate::committed_requant::attn_params;

    /// splitmix64: a fixed stream, no RNG crate.
    pub struct Rng(pub u64);
    impl Rng {
        pub fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut x = self.0;
            x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            x ^ (x >> 31)
        }
        pub fn below(&mut self, n: u128) -> u128 {
            let v = ((self.next() as u128) << 64) | self.next() as u128;
            if n == 0 { 0 } else { v % n }
        }
        pub fn b(&mut self) -> B {
            B::from(self.next())
        }
        pub fn e(&mut self) -> E {
            crate::goldilocks::ext_from_coords(std::array::from_fn(|_| self.b()))
        }
    }

    /// Parameter sets: DEPLOYED, the `attn_params` of the gate shapes, and the
    /// `d_max_bits` and `range_bits` extremes the argument admits.
    pub fn params() -> Vec<ReqParams> {
        use crate::committed_requant::DEPLOYED;
        let mut v = vec![DEPLOYED];
        // (27, 27) is the 1x128x1 gate shape.
        for (of, dmb) in [(27u32, 27u32), (27, 32), (18, 27), (18, 32), (20, 30), (10, 20), (18, 1), (18, 61), (37, 40)] {
            if let Some(p) = attn_params(of, 1u128 << dmb) {
                v.push(p);
            }
        }
        for rb in [10u32, 20] {
            let mut p = DEPLOYED;
            p.range_bits = rb;
            v.push(p);
        }
        v.retain(argument_supported);
        v.dedup();
        v
    }

    /// An honest block: `rows` denominators, `cpr` columns, `z = q*d + r`.
    pub fn honest(p: &ReqParams, rng: &mut Rng, rows: usize, cpr: usize) -> (Vec<i128>, Vec<u128>) {
        let dmax = 1u128 << p.d_max_bits;
        let qcap = 1u128 << p.q_bits();
        let d: Vec<u128> = (0..rows)
            .map(|k| match k % 4 {
                0 => dmax,
                1 => 1,
                _ => 1 + rng.below(dmax),
            })
            .collect();
        let mut z = Vec::with_capacity(rows * cpr);
        for &dd in &d {
            for j in 0..cpr {
                let qm = match j % 5 {
                    0 => qcap - 1,
                    1 => 0,
                    _ => rng.below(qcap),
                } as i128;
                let q = if rng.next() & 1 == 1 { -qm } else { qm };
                let di = dd as i128;
                let r = match j % 3 {
                    0 => di / 2 * if rng.next() & 1 == 1 { -1 } else { 1 },
                    _ => rng.below(dd / 2 + 1) as i128 * if rng.next() & 1 == 1 { -1 } else { 1 },
                };
                z.push(q * di + r);
            }
        }
        (z, d)
    }

    /// Single-element edge `z` values, with `d` and the expected outcome
    /// left to the oracle.
    pub fn edge_z(p: &ReqParams) -> Vec<(i128, u128)> {
        let half = ((P - 1) / 2) as i128;
        let dmax = 1u128 << p.d_max_bits;
        let qcap = 1i128 << p.q_bits();
        let mut v = Vec::new();
        for &d in &[1u128, 2, 3, dmax, dmax + 1, 0] {
            let di = d as i128;
            for &z in &[
                0i128,
                1,
                -1,
                half,
                -half,
                half + 1,
                -(half + 1),
                // d inside the i128 limits: the pin's `q * d` and `q.abs()` overflow there
                i128::MIN + di,
                i128::MAX - di,
                (qcap - 1) * di,
                -(qcap - 1) * di,
                qcap * di,
                -qcap * di,
                di / 2,
                -(di / 2),
                di / 2 + 1,
                5 * di + di / 2,
                -5 * di - di / 2,
            ] {
                v.push((z, d));
            }
        }
        v
    }
}

#[cfg(test)]
mod tests {
    use super::cases::*;
    use super::*;
    use crate::committed_requant::{active_slots, build_witness, build_witness_rows, lookup_witness, zc_rows};
    use zkml_reduction::committed_cast_lean::eq_weights_ext;

    fn oracle_cols(p: &ReqParams, z: &[i128], d: &[u128], cpr: usize) -> Option<Vec<Vec<B>>> {
        build_witness(p, z, d, cpr).map(|w| w.cols)
    }

    #[test]
    fn a4_model_witness_honest_matches_oracle() {
        let mut rng = Rng(1);
        let mut n_some = 0;
        for p in params() {
            for &(rows, cpr) in &[(1usize, 1usize), (4, 8), (16, 16), (3, 32)] {
                let (z, d) = honest(&p, &mut rng, rows, cpr);
                let o = oracle_cols(&p, &z, &d, cpr);
                assert_eq!(model_witness(&p, &z, &d, cpr), o, "p={p:?} rows={rows} cpr={cpr}");
                assert_eq!(build_witness_rows(&p, &z, &d, cpr, 2).map(|w| w.cols), o);
                n_some += o.is_some() as usize;
            }
        }
        assert!(n_some >= 20, "honest blocks refused: {n_some}");
    }

    #[test]
    fn a4_model_witness_edges_match_oracle() {
        let (mut n_some, mut n_none) = (0, 0);
        for p in params() {
            for (z, d) in edge_z(&p) {
                let o = oracle_cols(&p, &[z], &[d], 1);
                assert_eq!(model_witness(&p, &[z], &[d], 1), o, "p={p:?} z={z} d={d}");
                if o.is_some() { n_some += 1 } else { n_none += 1 }
            }
            // shape refusals
            assert_eq!(model_witness(&p, &[1, 2], &[3], 1), None);
            assert_eq!(oracle_cols(&p, &[1, 2], &[3], 1), None);
            assert_eq!(model_witness(&p, &[], &[3], 0), oracle_cols(&p, &[], &[3], 0));
        }
        assert!(n_some > 50 && n_none > 50, "edge mix {n_some} {n_none}");
    }

    #[test]
    fn a4_model_witness_refused_params_match_oracle() {
        use crate::committed_requant::{QCap, RemForm, DEPLOYED};
        for p in [
            ReqParams { qcap: QCap::Loose, ..DEPLOYED },
            ReqParams { rem: RemForm::TwoSided, ..DEPLOYED },
            ReqParams { range_bits: 9, ..DEPLOYED },
            ReqParams { d_max_bits: 62, ..DEPLOYED },
        ] {
            assert_eq!(oracle_cols(&p, &[1], &[3], 1), None);
            assert_eq!(model_witness(&p, &[1], &[3], 1), None);
            assert!(WitPlan::new(&p).is_err());
        }
    }

    #[test]
    fn a4_model_layouts_print() {
        for p in params() {
            let pl = WitPlan::new(&p).unwrap();
            let (sl, w) = active_slots(&p);
            eprintln!("p={p:?} q_bits={} n_cols={} g={:?} slots={} widths={w:?}", pl.q_bits, pl.n_cols, pl.g, sl.len());
        }
    }

    #[test]
    fn a4_model_lookup_matches_oracle() {
        let mut rng = Rng(2);
        for p in params() {
            let pl = WitPlan::new(&p).unwrap();
            let (sl, widths) = active_slots(&p);
            let plan = look_plan(&sl, &widths).unwrap();
            let n = 64;
            let (z, d) = honest(&p, &mut rng, 8, 8);
            let honest_cols = build_witness(&p, &z, &d, 8).unwrap().cols;
            let dishonest: Vec<Vec<B>> = (0..pl.n_cols)
                .map(|c| {
                    (0..n)
                        .map(|i| match (i + c) % 5 {
                            0 => B::from(P - 1),
                            1 => B::from(1u64 << 63),
                            2 => B::from(1u64 << 32),
                            _ => rng.b(),
                        })
                        .collect()
                })
                .collect();
            for mu in [rng.e(), crate::goldilocks::lift(rng.b()), crate::goldilocks::lift(B::from(0u64))] {
                assert_eq!(model_lookup(&plan, &honest_cols, mu), lookup_witness(&p, &honest_cols, mu));
                assert_eq!(model_lookup(&plan, &dishonest, mu), lookup_witness(&p, &dishonest, mu));
            }
        }
        assert!(look_plan(&[Slot::Fold], &[1]).is_err());
    }

    #[test]
    fn a4_model_row_matches_oracle() {
        let mut rng = Rng(3);
        for p in params() {
            let pl = WitPlan::new(&p).unwrap();
            let lay = arg_layout(&p);
            let ncv = 3;
            let rows = 4;
            let n = rows << ncv;
            let (z, d) = honest(&p, &mut rng, rows, 1 << ncv);
            let honest_cols = build_witness(&p, &z, &d, 1 << ncv).unwrap().cols;
            let dishonest: Vec<Vec<B>> = (0..pl.n_cols).map(|_| (0..n).map(|_| rng.b()).collect()).collect();
            let d_bad: Vec<u128> = vec![u128::MAX, 0, P as u128, (P as u128) + 5];
            let tau: Vec<E> = (0..5).map(|_| rng.e()).collect();
            let eq_tau = eq_weights_ext(&tau);
            let mut nu: [E; 10] = std::array::from_fn(|_| rng.e());
            for round in 0..2 {
                if round == 1 {
                    nu[0] = crate::goldilocks::lift(B::from(0u64));
                }
                for (cols, dd) in [(&honest_cols, &d), (&dishonest, &d_bad), (&dishonest, &d)] {
                    let (live, at) = zc_rows(&lay, cols, ncv, dd, &nu, &tau);
                    assert_eq!(live, LIVE);
                    for i in 0..n {
                        assert_eq!(model_zc_at(&pl, cols, ncv, dd, &nu, &eq_tau, i), at(i), "i={i}");
                    }
                }
            }
        }
        assert_eq!(live_mask(&LIVE), 0x3f);
    }

    #[test]
    fn a4_model_col_eval_matches_oracle() {
        use crate::sumcheck_ext::eval_base_at_ext;
        let mut rng = Rng(13);
        for k in 1..=18usize {
            let n = 1usize << k;
            let c: Vec<B> = (0..n).map(|i| if i % 7 == 0 { B::from(P - 1) } else { rng.b() }).collect();
            let pt: Vec<E> = (0..k).map(|_| rng.e()).collect();
            assert_eq!(model_col_eval(&c, &pt), eval_base_at_ext(&c, &pt), "k={k}");
        }
    }
}
