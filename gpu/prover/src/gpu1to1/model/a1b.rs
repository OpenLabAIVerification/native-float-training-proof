//! A1B: ungated host model. It shares no code with the pin oracle:
//! its own canonical `u64` field arithmetic, its own rules.
//! The laptop test below compares it with the pin.
//!
//! - `mult_direct`: the histogram of `cwexp.mult_agg` by DIRECT positions,
//!   behind a screen that proves the table has no duplicate value.
//! - `fold_points`: `sum_i eq(z, i) f[i]`, the plain sum (no lo/hi split).
//! - `col_message`, `sm_message`: the two fused messages at committed width.

/// The Goldilocks prime.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
/// GF(p^2) = Fp[X]/(X^2 - 7) as canonical limbs `[c0, c1]`.
pub type X2 = [u64; 2];

pub fn fadd(a: u64, b: u64) -> u64 {
    ((a as u128 + b as u128) % P as u128) as u64
}
pub fn fsub(a: u64, b: u64) -> u64 {
    ((a as u128 + P as u128 - b as u128) % P as u128) as u64
}
pub fn fmul(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}
pub fn fpow(mut a: u64, mut e: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 {
        if e & 1 == 1 {
            r = fmul(r, a);
        }
        a = fmul(a, a);
        e >>= 1;
    }
    r
}
/// `a^(p-2)`; 0 for 0.
pub fn finv(a: u64) -> u64 {
    fpow(a, P - 2)
}
pub fn xadd(a: X2, b: X2) -> X2 {
    [fadd(a[0], b[0]), fadd(a[1], b[1])]
}
pub fn xmul(a: X2, b: X2) -> X2 {
    [fadd(fmul(a[0], b[0]), fmul(7, fmul(a[1], b[1]))), fadd(fmul(a[0], b[1]), fmul(a[1], b[0]))]
}

/// Why the direct rule gives up. Every `Err` sends the twin to the pin block.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// `lambda.c1 == 0`: pair rows can collide.
    LambdaC1Zero,
    /// The table length is not `2^live_bits + 2^hib`, or is over `2^32`.
    TableShape,
    /// Row `v` is not of the pair form `(v + l0 s, l1 s)`.
    PairForm(usize),
    /// Pair row `v` has `c1 == mu.c1`: it can equal a range row.
    Screen(usize),
    /// Range row `u` is not `(u + mu.c0, mu.c1)`.
    RangeForm(usize),
    /// A side's three columns differ in length.
    SideShape(usize),
    /// Leaf `i` of side `s` is not at its direct position.
    Leaf { side: usize, i: usize },
}

/// One lookup side: `lo`, `t0`, `hi` as canonical limbs, all of length `n`.
/// Leaf `i < n` is `lo[i] + lambda * t0[i]`; leaf `n + i` is `hi[i] + mu`.
#[derive(Clone, Copy)]
pub struct Side<'a> {
    pub lo: &'a [u64],
    pub t0: &'a [u64],
    pub hi: &'a [u64],
}

/// The screen: `Ok(nh)` when the table is duplicate free by form.
///
/// Pair rows `(v + l0 s_v, l1 s_v)` with `l1 != 0` differ for distinct `v`
/// (equal `c1` gives equal `s`, then equal `c0` gives equal `v`); range rows
/// `(u + m0, m1)` differ for distinct `u`; no pair row has `c1 == m1`, so no
/// pair row equals a range row.
pub fn screen(table: &[X2], live_bits: u32, lambda: X2, mu: X2) -> Result<usize, Why> {
    if lambda[1] == 0 {
        return Err(Why::LambdaC1Zero);
    }
    if live_bits >= 32 {
        return Err(Why::TableShape);
    }
    let nl = 1usize << live_bits;
    if table.len() < nl || table.len() > (1usize << 32) {
        return Err(Why::TableShape);
    }
    let nh = table.len() - nl;
    if !nh.is_power_of_two() {
        return Err(Why::TableShape);
    }
    let w = finv(lambda[1]);
    for (v, row) in table[..nl].iter().enumerate() {
        let s = fmul(row[1], w);
        if row[0] != fadd(v as u64, fmul(lambda[0], s)) {
            return Err(Why::PairForm(v));
        }
        if row[1] == mu[1] {
            return Err(Why::Screen(v));
        }
    }
    for (u, row) in table[nl..].iter().enumerate() {
        if *row != [fadd(u as u64, mu[0]), mu[1]] {
            return Err(Why::RangeForm(u));
        }
    }
    Ok(nh)
}

/// `cwexp.mult_agg` by direct positions. `Ok(m)` is the count of every leaf
/// of every side at its table position; any failed check is an `Err`.
pub fn mult_direct(table: &[X2], live_bits: u32, sides: &[Side<'_>], lambda: X2, mu: X2) -> Result<Vec<u64>, Why> {
    let nh = screen(table, live_bits, lambda, mu)?;
    let nl = 1usize << live_bits;
    let mut m = vec![0u64; table.len()];
    for (s, sd) in sides.iter().enumerate() {
        let n = sd.lo.len();
        if sd.t0.len() != n || sd.hi.len() != n {
            return Err(Why::SideShape(s));
        }
        for i in 0..n {
            let leaf = xadd([sd.lo[i], 0], [fmul(lambda[0], sd.t0[i]), fmul(lambda[1], sd.t0[i])]);
            let pos = sd.lo[i] as usize;
            if sd.lo[i] >= nl as u64 || table[pos] != leaf {
                return Err(Why::Leaf { side: s, i });
            }
            m[pos] += 1;
        }
        for i in 0..n {
            let leaf = xadd([sd.hi[i], 0], mu);
            if sd.hi[i] >= nh as u64 {
                return Err(Why::Leaf { side: s, i: n + i });
            }
            let pos = nl + sd.hi[i] as usize;
            if table[pos] != leaf {
                return Err(Why::Leaf { side: s, i: n + i });
            }
            m[pos] += 1;
        }
    }
    Ok(m)
}

/// `eq(z, i) = prod_j (bit_j(i) ? z_j : 1 - z_j)`, bit 0 = `z[0]`.
pub fn eq_at(z: &[X2], i: usize) -> X2 {
    let mut acc: X2 = [1, 0];
    for (j, &zj) in z.iter().enumerate() {
        let f = if (i >> j) & 1 == 1 { zj } else { [fsub(1, zj[0]), fsub(0, zj[1])] };
        acc = xmul(acc, f);
    }
    acc
}

/// The MLE of `col` at each point, by the plain sum. `None` when `col` is not
/// a power of two long or a point has the wrong length.
pub fn fold_points(col: &[u64], pts: &[Vec<X2>]) -> Option<Vec<X2>> {
    if !col.len().is_power_of_two() {
        return None;
    }
    let n = col.len().trailing_zeros() as usize;
    let mut out = Vec::with_capacity(pts.len());
    for z in pts {
        if z.len() != n {
            return None;
        }
        let mut acc: X2 = [0, 0];
        for (i, &f) in col.iter().enumerate() {
            let e = eq_at(z, i);
            acc = xadd(acc, [fmul(e[0], f), fmul(e[1], f)]);
        }
        out.push(acc);
    }
    Some(out)
}

/// The fused element-arity message at its committed length `2^cnv`: the
/// columns slot-major, then zeros (a longer concat is cut, as the resize).
pub fn col_message(cols: &[Vec<u64>], cnv: usize) -> Vec<u64> {
    let len = 1usize << cnv;
    let mut out = vec![0u64; len];
    let mut at = 0usize;
    for c in cols {
        for &x in c {
            if at < len {
                out[at] = x;
            }
            at += 1;
        }
    }
    out
}

/// The fused row-arity message: 4 slots of `2^sm_nv`, slot `s` = `sm[s]` then
/// zeros. `None` where the pin would index out of range.
pub fn sm_message(sm: &[Vec<u64>], sm_nv: usize) -> Option<Vec<u64>> {
    let rows = 1usize << sm_nv;
    if sm.len() > 4 || sm.iter().any(|c| c.len() > rows) {
        return None;
    }
    let mut out = vec![0u64; 4 * rows];
    for (s, c) in sm.iter().enumerate() {
        out[s * rows..s * rows + c.len()].copy_from_slice(c);
    }
    Some(out)
}

// The model's extension arithmetic is GF(p^2) only (`X2`).
#[cfg(all(test, not(feature = "field_k3")))]
pub(crate) mod tests {
    use super::*;
    use crate::committed_wide_exp::{
        fused_col_message, fused_sm_message, merged_table, TabExp, C_HI, C_LO, C_T0, SM_HI, SM_LO, SM_T0,
    };
    use crate::goldilocks::{Goldilocks as B, Ext as E};
    use crate::spec_gl::{from_u64, to_u64};
    use zkml_reduction::committed_cast_logup::ExtTableIndex;

    pub(crate) fn xs(seed: u64) -> impl FnMut() -> u64 {
        let mut st = seed | 1;
        move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        }
    }
    pub(crate) fn rand_e(r: &mut impl FnMut() -> u64) -> E {
        crate::test_ext::ext_draw(|| from_u64(r() % P))
    }
    pub(crate) fn x2(e: E) -> X2 {
        [to_u64(e.c0), to_u64(e.c1)]
    }
    pub(crate) fn lim(v: &[B]) -> Vec<u64> {
        v.iter().map(|&b| to_u64(b)).collect()
    }
    fn bs(v: &[u64]) -> Vec<B> {
        v.iter().map(|&x| from_u64(x)).collect()
    }

    /// A synthetic table: `live_bits`, `t` (any values), `hib`.
    pub(crate) struct Tab {
        pub tab: TabExp,
        pub hib: u32,
    }
    pub(crate) fn tab(live_bits: u32, hib: u32, seed: u64) -> Tab {
        let mut r = xs(seed);
        let t = (0..1u64 << live_bits).map(|_| r() % (1 << 20)).collect();
        let cfg = crate::committed_wide_exp::tests::CFG;
        Tab { tab: TabExp { cfg, live_bits, t }, hib }
    }

    /// One side as base columns: honest leaves at `lo[i]`, `hi[i]`.
    pub(crate) fn honest_side(tb: &Tab, lo: &[u64], hi: &[u64]) -> [Vec<B>; 3] {
        let t0: Vec<u64> = lo.iter().map(|&l| tb.tab.t[l as usize] % P).collect();
        [bs(lo), bs(&t0), bs(hi)]
    }

    /// The pin block: `ExtTableIndex` + `multiplicities_into_at` per side.
    pub(crate) fn pin_mult(table: &[E], sides: &[[Vec<B>; 3]], lambda: E, mu: E) -> Option<Vec<u64>> {
        let idx = ExtTableIndex::new(table);
        let mut m = vec![0u64; table.len()];
        for [lo, t0, hi] in sides {
            idx.multiplicities_into_at(2 * lo.len(), crate::logup_ftree::folded_leaf(lo, t0, hi, lambda, mu), &mut m)?;
        }
        Some(m)
    }

    pub(crate) fn model_mult(
        table: &[E],
        live_bits: u32,
        sides: &[[Vec<B>; 3]],
        lambda: E,
        mu: E,
    ) -> Result<Vec<u64>, Why> {
        let t2: Vec<X2> = table.iter().map(|&e| x2(e)).collect();
        let lim3: Vec<[Vec<u64>; 3]> = sides.iter().map(|[a, b, c]| [lim(a), lim(b), lim(c)]).collect();
        let sd: Vec<Side<'_>> = lim3.iter().map(|[lo, t0, hi]| Side { lo, t0, hi }).collect();
        mult_direct(&t2, live_bits, &sd, x2(lambda), x2(mu))
    }

    /// A histogram case: table, sides, challenges and whether it must be `Ok`.
    pub(crate) struct MultCase {
        pub name: &'static str,
        pub live_bits: u32,
        pub table: Vec<E>,
        pub sides: Vec<[Vec<B>; 3]>,
        pub lambda: E,
        pub mu: E,
        pub must_ok: bool,
    }

    fn honest_case(name: &'static str, tb: &Tab, sides: Vec<[Vec<B>; 3]>, seed: u64) -> MultCase {
        let mut r = xs(seed);
        let (lambda, mu) = (rand_e(&mut r), rand_e(&mut r));
        let table = merged_table(&tb.tab, tb.hib, lambda, mu);
        MultCase { name, live_bits: tb.tab.live_bits, table, sides, lambda, mu, must_ok: true }
    }

    fn rand_side(tb: &Tab, n: usize, r: &mut impl FnMut() -> u64) -> [Vec<B>; 3] {
        let nl = 1u64 << tb.tab.live_bits;
        let nh = 1u64 << tb.hib;
        let lo: Vec<u64> = (0..n).map(|_| r() % nl).collect();
        let hi: Vec<u64> = (0..n).map(|_| r() % nh).collect();
        honest_side(tb, &lo, &hi)
    }

    /// The histogram edge set. `big` adds the deployed
    /// `live_bits = 25` table once.
    pub(crate) fn mult_cases(big: bool) -> Vec<MultCase> {
        let mut v = Vec::new();
        let tb = tab(6, 3, 11);
        let mut r = xs(0xA1B);
        let (nl, nh) = (64u64, 8u64);
        v.push(honest_case("one block random", &tb, vec![rand_side(&tb, 16, &mut r)], 1));
        v.push(honest_case(
            "two blocks of different n",
            &tb,
            vec![rand_side(&tb, 32, &mut r), rand_side(&tb, 4, &mut r), rand_side(&tb, 8, &mut r), rand_side(&tb, 2, &mut r)],
            2,
        ));
        v.push(honest_case("all keys equal", &tb, vec![honest_side(&tb, &[5; 64], &[3; 64]); 3], 3));
        let lo_e: Vec<u64> = (0..nl).collect();
        let hi_e: Vec<u64> = (0..nl).map(|i| i % nh).collect();
        v.push(honest_case("every pair bucket once", &tb, vec![honest_side(&tb, &lo_e, &hi_e)], 4));
        let tq = tab(3, 3, 12);
        let all: Vec<u64> = (0..8).collect();
        v.push(honest_case("every bucket hit once", &tq, vec![honest_side(&tq, &all, &all)], 5));
        v.push(honest_case(
            "edge positions 0, nl-1, nl, len-1",
            &tb,
            vec![honest_side(&tb, &[0, nl - 1, 0, nl - 1], &[0, nh - 1, nh - 1, 0])],
            6,
        ));
        v.push(honest_case("hib 0", &tab(4, 0, 13), vec![honest_side(&tab(4, 0, 13), &[1, 2, 15], &[0, 0, 0])], 7));
        let tl = tab(12, 5, 14);
        v.push(honest_case(
            "max count per bucket, largest test shape",
            &tl,
            vec![honest_side(&tl, &vec![4095; 1 << 14], &vec![31; 1 << 14]); 4],
            8,
        ));
        v.push(honest_case(
            "many leaves on one position among random",
            &tl,
            vec![
                {
                    let mut lo: Vec<u64> = (0..1 << 12).map(|_| r() % 4096).collect();
                    lo.extend(std::iter::repeat(7).take(1 << 12));
                    let hi: Vec<u64> = (0..1 << 13).map(|_| r() % 32).collect();
                    honest_side(&tl, &lo, &hi)
                },
                rand_side(&tl, 1 << 10, &mut r),
            ],
            9,
        ));
        // Duplicate t values are not duplicate table rows (l1 != 0).
        let mut td = tab(5, 2, 15);
        for x in td.tab.t.iter_mut() {
            *x %= 3;
        }
        v.push(honest_case("t with repeated values", &td, vec![rand_side(&td, 64, &mut r)], 10));

        // Refused cases: the twin must fall back (model Err).
        let mut c = honest_case("lambda.c1 = 0", &tb, vec![rand_side(&tb, 8, &mut r)], 20);
        c.lambda = E::new(c.lambda.c0, B::from(0u64));
        c.table = merged_table(&tb.tab, tb.hib, c.lambda, c.mu);
        c.must_ok = false;
        v.push(c);

        let mut c = honest_case("planted mu.c1 = lambda.c1 * t[v]", &tb, vec![rand_side(&tb, 8, &mut r)], 21);
        c.mu = E::new(c.mu.c0, c.lambda.c1 * B::from(tb.tab.t[9]));
        c.table = merged_table(&tb.tab, tb.hib, c.lambda, c.mu);
        c.must_ok = false;
        v.push(c);

        let mut c = honest_case("duplicate value in the table", &tb, vec![honest_side(&tb, &[3, 4, 5], &[0, 1, 2])], 22);
        c.table[40] = c.table[4];
        c.must_ok = false;
        v.push(c);

        let mut c = honest_case("pair row not of pair form", &tb, vec![honest_side(&tb, &[3], &[0])], 23);
        c.table[3].c0 += B::from(1u64);
        c.must_ok = false;
        v.push(c);

        let mut c = honest_case("range row altered", &tb, vec![honest_side(&tb, &[3], &[0])], 24);
        c.table[nl as usize + 1] = c.table[nl as usize + 2];
        c.must_ok = false;
        v.push(c);

        let mut s = honest_side(&tb, &[1, 2, 3, 4], &[0, 1, 2, 3]);
        s[0][2] = B::from(nl);
        let mut c = honest_case("lo >= 2^live_bits", &tb, vec![s], 25);
        c.must_ok = false;
        v.push(c);

        let mut s = honest_side(&tb, &[1, 2, 3, 4], &[0, 1, 2, 3]);
        s[0][1] = from_u64(P - 1);
        let mut c = honest_case("lo = p - 1", &tb, vec![s], 26);
        c.must_ok = false;
        v.push(c);

        let mut s = honest_side(&tb, &[1, 2, 3, 4], &[0, 1, 2, 3]);
        s[1][3] += B::from(1u64);
        let mut c = honest_case("t0 != t[lo]", &tb, vec![s], 27);
        c.must_ok = false;
        v.push(c);

        let mut s = honest_side(&tb, &[1, 2, 3, 4], &[0, 1, 2, 3]);
        s[2][0] = B::from(nh);
        let mut c = honest_case("hi >= 2^hib", &tb, vec![s], 28);
        c.must_ok = false;
        v.push(c);

        // An element leaf equal to a RANGE row: the pin counts it there, the
        // direct rule does not, so it must refuse.
        let mut c = honest_case("element leaf on a range row", &tb, vec![honest_side(&tb, &[1, 2], &[0, 1])], 29);
        let t0 = c.mu.c1 * ark_ff::Field::inverse(&c.lambda.c1).unwrap();
        let lo = B::from(5u64) + c.mu.c0 - c.lambda.c0 * t0;
        c.sides[0][0][1] = lo;
        c.sides[0][1][1] = t0;
        c.must_ok = false;
        v.push(c);

        let mut s = honest_side(&tb, &[1, 2, 3], &[0, 1, 2]);
        s[2].pop();
        let mut c = honest_case("side columns of unequal length", &tb, vec![s], 30);
        c.must_ok = false;
        v.push(c);

        if big {
            let tg = tab(25, 19, 31);
            let side = rand_side(&tg, 1 << 18, &mut r);
            v.push(honest_case("deployed live_bits 25", &tg, vec![side.clone(), side], 32));
        }
        v
    }

    /// The agreement rule of the model test for one case.
    pub(crate) fn check_mult_case(c: &MultCase) -> Result<(), String> {
        let model = model_mult(&c.table, c.live_bits, &c.sides, c.lambda, c.mu);
        if c.must_ok && model.is_err() {
            return Err(format!("{}: model refused an honest case: {:?}", c.name, model));
        }
        if !c.must_ok && model.is_ok() {
            return Err(format!("{}: model accepted a refused case", c.name));
        }
        // A case with an unequal side makes the pin index out of range.
        if c.sides.iter().any(|[a, b, h]| a.len() != b.len() || a.len() != h.len()) {
            return Ok(());
        }
        let pin = pin_mult(&c.table, &c.sides, c.lambda, c.mu);
        if let Ok(m) = &model {
            if pin.as_ref() != Some(m) {
                return Err(format!("{}: model Ok but pin differs", c.name));
            }
        }
        Ok(())
    }

    #[test]
    fn a1b_model_mult_matches_the_pin_block() {
        let cases = mult_cases(true);
        assert!(cases.len() >= 20);
        for c in &cases {
            check_mult_case(c).unwrap();
        }
    }

    /// With `lambda.c1 = 0` the pin table can hold a duplicate, and then the
    /// pin's last-wins index differs from the direct rule: the refusal is
    /// load-bearing.
    #[test]
    fn a1b_model_refusals_are_where_the_pin_differs() {
        let mut tb = tab(6, 3, 11);
        tb.tab.t[0] = 1;
        tb.tab.t[1] = 0;
        let mut r = xs(77);
        let mu = rand_e(&mut r);
        let lambda = crate::goldilocks::lift(B::from(1u64));
        let table = merged_table(&tb.tab, tb.hib, lambda, mu);
        assert_eq!(table[0], table[1], "rows 0 and 1 must collide");
        let s = honest_side(&tb, &[0, 1], &[0, 0]);
        let pin = pin_mult(&table, std::slice::from_ref(&s), lambda, mu).unwrap();
        assert_eq!((pin[0], pin[1]), (0, 2), "the pin's last-wins index decides");
        assert!(model_mult(&table, 6, &[s], lambda, mu).is_err());
    }

    /// Fold points: boolean, base-subfield, random, repeated.
    pub(crate) fn fold_cases() -> Vec<(String, Vec<B>, Vec<Vec<E>>)> {
        let mut r = xs(0xF01D);
        let mut out = Vec::new();
        for &n in &[0usize, 1, 2, 9, 10, 11, 17] {
            let col: Vec<B> = (0..1usize << n).map(|_| from_u64(r() % P)).collect();
            for &k in &[1usize, 7] {
                let mut pts: Vec<Vec<E>> = Vec::new();
                for j in 0..k {
                    let z: Vec<E> = (0..n)
                        .map(|_| match j % 3 {
                            0 => rand_e(&mut r),
                            1 => crate::goldilocks::lift(B::from(r() & 1)),
                            _ => crate::goldilocks::lift(from_u64(r() % P)),
                        })
                        .collect();
                    pts.push(z);
                }
                if k > 1 {
                    pts[k - 1] = pts[0].clone();
                }
                out.push((format!("n={n} k={k}"), col.clone(), pts));
            }
        }
        let n = 11;
        let col = vec![from_u64(P - 1); 1 << n];
        let pts = vec![(0..n).map(|_| rand_e(&mut r)).collect::<Vec<E>>(); 3];
        out.push(("all p-1".into(), col, pts));
        out
    }

    #[test]
    fn a1b_model_fold_matches_eval_base_at_ext_points() {
        let cases = fold_cases();
        for (name, col, pts) in &cases {
            let refs: Vec<&[E]> = pts.iter().map(|p| p.as_slice()).collect();
            let pin: Vec<X2> = crate::sumcheck_ext::eval_base_at_ext_points(col, &refs).into_iter().map(x2).collect();
            let p2: Vec<Vec<X2>> = pts.iter().map(|z| z.iter().map(|&e| x2(e)).collect()).collect();
            assert_eq!(fold_points(&lim(col), &p2).unwrap(), pin, "{name}");
        }
    }

    /// Column message cases: `(n_vars, cnv)` with and without pad vars.
    pub(crate) fn col_cases() -> Vec<(usize, usize)> {
        vec![(1, 4), (1, 6), (3, 6), (3, 9), (17, 20), (17, 22)]
    }
    pub(crate) fn cols_for(n: usize, seed: u64) -> Vec<Vec<B>> {
        let mut r = xs(seed);
        (0..7).map(|_| (0..1usize << n).map(|_| from_u64(r() % P)).collect()).collect()
    }

    #[test]
    fn a1b_model_messages_match_the_pin_bodies() {
        for (n, cnv) in col_cases() {
            let cols = cols_for(n, n as u64 * 31 + cnv as u64);
            let mut pin = Vec::new();
            crate::gpu1to1::flags::with(crate::gpu1to1::flags::Wp::A1b, false, || {
                pin = fused_col_message(&cols, cnv);
            });
            pin.resize(1usize << cnv, B::from(0u64));
            let lc: Vec<Vec<u64>> = cols.iter().map(|c| lim(c)).collect();
            assert_eq!(col_message(&lc, cnv), lim(&pin), "n={n} cnv={cnv}");
        }
        for &(rows, sm_nv) in &[(1usize, 0usize), (2, 1), (2, 3), (16, 4), (16, 6)] {
            let mut r = xs(rows as u64 + 100 * sm_nv as u64);
            let sm: Vec<Vec<B>> = (0..3).map(|_| (0..rows).map(|_| from_u64(r() % P)).collect()).collect();
            let pin = fused_sm_message(&sm, sm_nv);
            let ls: Vec<Vec<u64>> = sm.iter().map(|c| lim(c)).collect();
            assert_eq!(sm_message(&ls, sm_nv).unwrap(), lim(&pin), "rows={rows} sm_nv={sm_nv}");
        }
    }

    /// A real fused shared-alpha layer: the model on its sides equals the pin.
    #[test]
    fn a1b_model_mult_on_a_real_layer() {
        let tab = TabExp::new(crate::committed_wide_exp::tests::CFG).unwrap();
        let (blocks, _) = crate::committed_wide_exp::tests::layer_fixture(&tab, 0xA1B0);
        let p0 = blocks[0].0;
        let span = zkml_reduction::committed_wide_exp::rho_span_bits(p0.n_dim_vars, p0.cfg.frac_bits);
        let hib = zkml_reduction::committed_wide_exp::hi_bits(tab.live_bits, span).unwrap();
        let mut r = xs(5);
        let (lambda, mu) = (rand_e(&mut r), rand_e(&mut r));
        let table = merged_table(&tab, hib, lambda, mu);
        let mut sides = Vec::new();
        for (_, w) in &blocks {
            sides.push([w.cols[C_LO].clone(), w.cols[C_T0].clone(), w.cols[C_HI].clone()]);
            sides.push([w.sm[SM_LO].clone(), w.sm[SM_T0].clone(), w.sm[SM_HI].clone()]);
        }
        let pin = pin_mult(&table, &sides, lambda, mu).expect("honest layer");
        assert_eq!(model_mult(&table, tab.live_bits, &sides, lambda, mu).unwrap(), pin);
    }
}
