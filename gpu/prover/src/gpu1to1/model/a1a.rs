//! A1A: ungated host model. It shares no code with the pin oracle;
//! the laptop test compares the two.
//!
//! The model restates `build_witness` (`zkml-reduction/src/committed_wide_exp.rs`
//! `:2630-2684`) in plain `u64`/`i128`, in the structure of the device kernel
//! (`cuda/1to1/a1a_witness.cu`): pass 1 per row (values, `e_raw`, the first
//! causal zero), the `u128` row sum as `k1::seg_sum_u64_wide` gives it, then
//! pass 2 (`att`). Field arithmetic is its own (`mulmod` by `u128`,
//! `inv = a^(p-2)`). The host scalars (`rho_span_bits`, `hi_bits`) and the
//! row-arity limbs (`smax_columns`) are not twinned, so they are called as is.

use crate::committed_wide_exp::{
    hi_bits, rho_span_bits, smax_columns, TabExp, WexpParams, WexpWitness, N_COLS,
};

/// The Goldilocks prime.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
/// `zkml-reduction/src/stark/wide_exp_ext.rs:102`, the bound `smax_columns` uses.
pub const MAX_SMAX_BITS: u32 = 60;
/// Largest `hib` the twin takes (a 512 MiB inverse table) [I].
pub const MAX_HIB: u32 = 26;

/// `d_err` bit: a residual outside the derived span (`:2658-2660`).
pub const ERR_SPAN: u32 = 1;
/// `d_err` bit: a row with no causal zero (`:2680`).
pub const ERR_NO_ZERO: u32 = 2;

pub fn canon(v: u64) -> u64 {
    if v >= P { v - P } else { v }
}

pub fn mulmod(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

pub fn powmod(mut a: u64, mut e: u64) -> u64 {
    let mut r = 1u64;
    a = canon(a);
    while e > 0 {
        if e & 1 == 1 {
            r = mulmod(r, a);
        }
        a = mulmod(a, a);
        e >>= 1;
    }
    r
}

/// `inv[k] = k^(p-2)` for `k` in `0..=2^hib`; `inv[0] = 0` (the `C_HINV` rule).
pub fn inv_table(hib: u32) -> Vec<u64> {
    (0..=(1u64 << hib)).map(|k| if k == 0 { 0 } else { powmod(k, P - 2) }).collect()
}

/// The kernel's scalars, derived from `WexpParams` and `TabExp` on the host.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub rows: usize,
    pub cols: usize,
    pub has_mask: bool,
    pub row_lo: usize,
    /// `2^rho_span_bits`, added at a masked position.
    pub off: u64,
    pub live_bits: u32,
    pub hib: u32,
}

/// Why the host model (and the pin) refuses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// Lengths, `hi_bits`, the bit budget, the table length, or `smax_columns`.
    Params,
    /// `d_err` bits of the row kernel.
    Kernel(u32),
    /// A row sum over `u64::MAX` (`:2681`).
    RowSum,
}

/// The host prechecks of the twin: `None` exactly where it refuses before any
/// device call. The pin refuses on all but `hib > MAX_HIB` (a twin skip).
pub fn shape(p: &WexpParams, tab: &TabExp, s_max_len: usize, rho_len: usize) -> Option<Shape> {
    let (rows, cols) = (p.rows(), p.cols());
    if s_max_len != rows || rows.checked_mul(cols)? != rho_len {
        return None;
    }
    let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
    let hib = hi_bits(tab.live_bits, span)?;
    if tab.live_bits + hib > MAX_SMAX_BITS || hib > MAX_HIB {
        return None;
    }
    if tab.t.len() != 1usize << tab.live_bits {
        return None;
    }
    let off = u64::try_from(p.off()).ok()?;
    Some(Shape {
        rows,
        cols,
        has_mask: p.mask.is_some(),
        row_lo: p.mask.unwrap_or(0),
        off,
        live_bits: tab.live_bits,
        hib,
    })
}

/// The 7 columns (`C_LO .. C_ATT`), `mm`, and the raw `e`, canonical `u64`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RowOut {
    pub cols: Vec<Vec<u64>>,
    pub mm: Vec<u64>,
    pub e_raw: Vec<u64>,
}

/// The row kernel: pass 1 then pass 2 per row, and the `d_err` bits.
pub fn row_kernel(sh: &Shape, rho: &[i64], t: &[u64], inv: &[u64]) -> (RowOut, u32) {
    let n = sh.rows * sh.cols;
    let mut o = RowOut { cols: vec![vec![0u64; n]; N_COLS], mm: vec![0u64; n], e_raw: vec![0u64; n] };
    let mut err = 0u32;
    let lim: i128 = 1i128 << (sh.live_bits + sh.hib);
    let live_mask = (1u64 << sh.live_bits) - 1;
    for r in 0..sh.rows {
        let mut first: Option<usize> = None;
        for c in 0..sh.cols {
            let i = r * sh.cols + c;
            let m = sh.has_mask && c > sh.row_lo + r;
            let mut u = rho[i] as i128 + if m { sh.off as i128 } else { 0 };
            if u < 0 || u >= lim {
                err |= ERR_SPAN;
                u = 0;
            }
            let u = u as u64;
            let (lo, hi) = (u & live_mask, u >> sh.live_bits);
            let t0 = t[lo as usize];
            let zm = hi == 0 && !m;
            let e = if zm { t0 } else { 0 };
            let hm = hi + u64::from(m);
            o.cols[0][i] = lo;
            o.cols[1][i] = hi;
            o.cols[2][i] = canon(t0);
            o.cols[3][i] = u64::from(zm);
            o.cols[4][i] = inv[hm as usize];
            o.cols[5][i] = canon(e);
            o.mm[i] = u64::from(m);
            o.e_raw[i] = e;
            if !m && rho[i] == 0 && first.is_none() {
                first = Some(c);
            }
        }
        match first {
            None => err |= ERR_NO_ZERO,
            Some(f) => o.cols[6][r * sh.cols + f] = 1,
        }
    }
    (o, err)
}

/// `k1::seg_sum_u64_wide`: a `u128` sum per segment, refused over `u64::MAX`.
pub fn seg_sum_u64_wide(x: &[u64], offsets: &[u64]) -> Result<Vec<u64>, Refusal> {
    offsets
        .windows(2)
        .map(|w| {
            let s: u128 = x[w[0] as usize..w[1] as usize].iter().map(|&v| v as u128).sum();
            u64::try_from(s).map_err(|_| Refusal::RowSum)
        })
        .collect()
}

/// `0, cols, 2 cols, .., rows * cols`.
pub fn row_offsets(rows: usize, cols: usize) -> Vec<u64> {
    (0..=rows).map(|r| (r * cols) as u64).collect()
}

/// The whole model, as raw `u64` (the device bytes) plus `denom`.
pub fn model_u64(sh: &Shape, rho: &[i64], t: &[u64]) -> Result<(RowOut, Vec<u64>), Refusal> {
    let inv = inv_table(sh.hib);
    let (o, err) = row_kernel(sh, rho, t, &inv);
    if err != 0 {
        return Err(Refusal::Kernel(err));
    }
    let denom = seg_sum_u64_wide(&o.e_raw, &row_offsets(sh.rows, sh.cols))?;
    Ok((o, denom))
}

fn to_b(v: &[u64]) -> Vec<crate::gpu1to1::core::B> {
    v.iter().map(|&x| crate::spec_gl::from_u64(x)).collect()
}

/// The model as a `WexpWitness`, or the refusal.
pub fn model_build_witness(
    p: &WexpParams,
    tab: &TabExp,
    s_max: &[crate::gpu1to1::core::B],
    rho: &[i64],
) -> Result<WexpWitness, Refusal> {
    let sh = shape(p, tab, s_max.len(), rho.len()).ok_or(Refusal::Params)?;
    let sm = smax_columns(p, tab, s_max).ok_or(Refusal::Params)?;
    let (o, denom) = model_u64(&sh, rho, &tab.t)?;
    Ok(WexpWitness { cols: o.cols.iter().map(|c| to_b(c)).collect(), mm: to_b(&o.mm), sm, denom })
}

/// Test fixtures shared by the laptop tests here and the device test tests.
#[cfg(test)]
pub(crate) mod fixtures {
    use crate::committed_wide_exp::{TabExp, WexpParams, WexpWitness, N_COLS, N_SM_COLS};
    use crate::gpu1to1::core::B;
    use std::sync::OnceLock;
    use zkml_reduction::stark::wide_exp_ext::is_masked;
    use zkml_reduction::wide::fixed_point_to_field;
    use zkml_reduction::wide_exp::WideExpConfig;

    /// Copy of `zkml-reduction/src/committed_wide_exp/tests.rs:13-14` (live 9).
    pub const SMALL: WideExpConfig =
        WideExpConfig { digit_bits: 4, num_digits: 4, frac_bits: 6, out_frac_bits: 8 };

    pub fn tab_small() -> &'static TabExp {
        static T: OnceLock<TabExp> = OnceLock::new();
        T.get_or_init(|| TabExp::new(SMALL).expect("SMALL is tabulable"))
    }

    /// `attn_exp_cfg(6)`: live 25, hib 19 at `n_dim_vars = 6` (256 MiB table).
    pub fn tab_prod() -> &'static TabExp {
        static T: OnceLock<TabExp> = OnceLock::new();
        T.get_or_init(|| {
            TabExp::new(zkml_reduction::stark::layer_ext::attn_exp_cfg(6)).expect("prod is tabulable")
        })
    }

    /// `n_dim_vars = 0` with `SMALL` (span 25, hib 17); 6 with the prod config.
    pub fn params(cfg: WideExpConfig, nd: usize, nrv: usize, ncv: usize, mask: Option<usize>) -> WexpParams {
        WexpParams { n_row_vars: nrv, n_col_vars: ncv, mask, n_dim_vars: nd, cfg }
    }

    pub fn xs(seed: u64) -> impl FnMut() -> u64 {
        let mut st = seed | 1;
        move || {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        }
    }

    /// The fixture idea of `src/committed_wide_exp/tests.rs:44-74` (copied: it is
    /// private): per-row causal max, `rho` the residual against the raw score.
    /// `big` puts residuals just under the derived span.
    pub fn witness(p: &WexpParams, seed: u64, big: bool) -> (Vec<B>, Vec<i64>) {
        let (rows, cols) = (p.rows(), p.cols());
        let span = crate::committed_wide_exp::rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
        let mut r = xs(seed);
        let mut s_max = Vec::with_capacity(rows);
        let mut rho = vec![0i64; rows * cols];
        for row in 0..rows {
            let raw: Vec<i64> = (0..cols)
                .map(|c| {
                    if big {
                        let d = ((1i64 << span) - 1 - (r() % 8) as i64) * if c % 3 == 0 { -1 } else { 1 };
                        d / 2
                    } else {
                        (r() % (1 << (p.cfg.frac_bits + 4))) as i64 - (1 << (p.cfg.frac_bits + 3))
                    }
                })
                .collect();
            let causal: Vec<i64> =
                (0..cols).filter(|&c| !is_masked(p.mask, row, c)).map(|c| raw[c]).collect();
            let m = *causal.iter().max().expect("every row has a causal key");
            s_max.push(fixed_point_to_field::<B>(m < 0, m.unsigned_abs(), p.cfg.frac_bits));
            for c in 0..cols {
                rho[row * cols + c] = m - raw[c];
            }
        }
        (s_max, rho)
    }

    /// The `assert_same_witness` pattern of `src/committed_wide_exp/tests.rs:3627-3640`.
    pub fn assert_same_witness(a: &WexpWitness, b: &WexpWitness, at: &str) {
        assert_eq!(a.cols.len(), N_COLS, "{at}");
        assert_eq!(b.cols.len(), N_COLS, "{at}");
        for c in 0..N_COLS {
            assert!(a.cols[c] == b.cols[c], "{at}: column {c} moved");
        }
        assert!(a.mm == b.mm, "{at}: the mask column moved");
        assert_eq!(a.sm.len(), N_SM_COLS, "{at}");
        assert_eq!(b.sm.len(), N_SM_COLS, "{at}");
        for c in 0..N_SM_COLS {
            assert!(a.sm[c] == b.sm[c], "{at}: limb column {c} moved");
        }
        assert!(a.denom == b.denom, "{at}: the denominators moved");
    }

    /// One device-test input: params, the table, `s_max`, `rho`, and whether
    /// the pin accepts it.
    pub struct Case {
        pub name: String,
        pub p: WexpParams,
        pub tab: &'static TabExp,
        pub s_max: Vec<B>,
        pub rho: Vec<i64>,
    }

    /// A synthetic `TabExp` (live 9) with entries `>= p` (the canonical reduce)
    /// and `t[0]` near `u64::MAX` (a row with 2 zeros passes `u64::MAX`).
    pub fn tab_wide() -> &'static TabExp {
        static T: OnceLock<TabExp> = OnceLock::new();
        T.get_or_init(|| {
            let base = TabExp::new(SMALL).expect("SMALL");
            let t = (0..base.t.len() as u64).map(|k| super::P + k * 977 % 0xFFFF_FFFE).collect();
            TabExp { cfg: base.cfg, live_bits: base.live_bits, t }
        })
    }

    fn zeros(n: usize) -> Vec<B> {
        vec![B::from(0u64); n]
    }

    /// The edge classes. `big_shape` adds one `n >= 2^20` shape.
    pub fn cases(big_shape: bool, prod: bool) -> Vec<Case> {
        let mut v = Vec::new();
        let small = tab_small();
        // 1, 2: shapes x masks, honest witnesses, both configs.
        let mut shapes = vec![(1, 1), (2, 3), (4, 4), (4, 5), (5, 6), (6, 7)];
        if big_shape {
            shapes.push((10, 10));
        }
        let mut cfgs: Vec<(WideExpConfig, usize, &'static TabExp)> = vec![(SMALL, 0, small)];
        if prod {
            cfgs.push((zkml_reduction::stark::layer_ext::attn_exp_cfg(6), 6, tab_prod()));
        }
        for &(cfg, nd, tab) in &cfgs {
            for &(nrv, ncv) in &shapes {
                for mask in [None, Some(0), Some(1usize << nrv)] {
                    for big in [false, true] {
                        let p = params(cfg, nd, nrv, ncv, mask);
                        let (s_max, rho) = witness(&p, 7 + (nrv * 31 + ncv) as u64, big);
                        let name = format!("honest live{} ({nrv},{ncv}) {mask:?} big={big}", tab.live_bits);
                        v.push(Case { name, p, tab, s_max, rho });
                    }
                }
            }
        }
        // 3, 4, 5: hand-built rows on (2,3) with mask Some(0): row 0 has c 0..=0
        // causal, row 1 has c 0..=1 causal.
        for &(cfg, nd, tab) in &cfgs {
            let p = params(cfg, nd, 2, 3, Some(0));
            let span = crate::committed_wide_exp::rho_span_bits(nd, cfg.frac_bits);
            let live = tab.live_bits;
            let hib = crate::committed_wide_exp::hi_bits(live, span).expect("two slots");
            let off = 1i64 << span;
            let top = (1i64 << (live + hib)) - 1;
            let base = |p: &WexpParams| -> Vec<i64> {
                // causal zero at c = 0 in every row; masked positions at 0 offset.
                let mut rho = vec![5i64; p.rows() * p.cols()];
                for r in 0..p.rows() {
                    rho[r * p.cols()] = 0;
                    for c in 0..p.cols() {
                        if is_masked(p.mask, r, c) {
                            rho[r * p.cols() + c] = 3;
                        }
                    }
                }
                rho
            };
            let mut push = |name: &str, f: &dyn Fn(&mut Vec<i64>)| {
                let mut rho = base(&p);
                f(&mut rho);
                v.push(Case { name: format!("{name} live{live}"), p, tab, s_max: zeros(p.rows()), rho });
            };
            let c = p.cols();
            push("u=0 zero at c=0", &|_| {});
            push("u=2^live-1 unmasked", &|r| r[c + 1] = (1i64 << live) - 1);
            push("u=2^live unmasked hi=1", &|r| r[c + 1] = 1i64 << live);
            push("u=2^(live+hib)-1 masked hm=2^hib", &|r| r[2] = top - off);
            push("u=2^(live+hib)-1 unmasked", &|r| r[c + 1] = top);
            push("refuse u=-1 unmasked", &|r| r[c + 1] = -1);
            push("refuse u=-1 masked", &|r| r[2] = -1 - off);
            push("refuse u=2^(live+hib) unmasked", &|r| r[c + 1] = top + 1);
            push("refuse u=2^(live+hib) masked", &|r| r[2] = top + 1 - off);
            push("refuse no causal zero", &|r| r[c] = 9);
            push("refuse zero only masked", &|r| {
                r[0] = 9;
                r[1] = 0;
            });
            push("att zero at last causal col", &|r| {
                r[c] = 4;
                r[c + 1] = 0;
            });
            push("att several zeros", &|r| {
                for k in 0..c {
                    r[c + k] = 0;
                }
            });
            push("att zero at c=0 and later", &|r| r[c + 1] = 0);
            // Large negative rho at a masked position stays in span: off + rho >= 0.
            push("masked rho=-off", &|r| r[2] = -off);
            // Non-dyadic s_max: the pin refuses in smax_columns.
            let rho = base(&p);
            let mut s_max = zeros(p.rows());
            s_max[1] = B::from(3u64).inverse_or_zero();
            v.push(Case { name: format!("refuse non-dyadic s_max live{live}"), p, tab, s_max, rho });
            let rho = base(&p);
            v.push(Case { name: format!("refuse s_max length live{live}"), p, tab, s_max: zeros(1), rho });
            let rho = base(&p)[1..].to_vec();
            v.push(Case { name: format!("refuse rho length live{live}"), p, tab, s_max: zeros(p.rows()), rho });
        }
        // 6: synthetic table, entries >= p; one row with 2 zeros passes u64::MAX.
        let wide = tab_wide();
        // (1,1) with mask Some(0): row 0 has c=1 masked, row 1 is all causal.
        let p = params(SMALL, 0, 1, 1, Some(0));
        let only_first = vec![0i64, 3, 0, 1 << 9];
        v.push(Case { name: "wide table canonical".into(), p, tab: wide, s_max: zeros(2), rho: only_first });
        let two_zeros = vec![0i64, 3, 0, 0];
        v.push(Case { name: "refuse wide table row sum".into(), p, tab: wide, s_max: zeros(2), rho: two_zeros });
        v
    }

    /// `B::inverse` or zero, without a panic.
    trait InvOrZero {
        fn inverse_or_zero(self) -> Self;
    }
    impl InvOrZero for B {
        fn inverse_or_zero(self) -> Self {
            use ark_ff::Field;
            self.inverse().unwrap_or(B::from(0u64))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fixtures::*;
    use super::*;
    use crate::committed_wide_exp::build_witness;

    #[test]
    fn a1a_model_arith() {
        assert_eq!(mulmod(P - 1, P - 1), 1);
        assert_eq!(canon(P), 0);
        assert_eq!(canon(P - 1), P - 1);
        let inv = inv_table(9);
        assert_eq!(inv.len(), 513);
        assert_eq!(inv[0], 0);
        for k in 1..inv.len() as u64 {
            assert_eq!(mulmod(k, inv[k as usize]), 1, "inv {k}");
        }
    }

    #[test]
    fn a1a_model_inv_table_is_arkworks() {
        use ark_ff::Field;
        let inv = inv_table(12);
        for (k, &v) in inv.iter().enumerate() {
            let want = if k == 0 { 0 } else { crate::spec_gl::to_u64(B::from(k as u64).inverse().unwrap()) };
            assert_eq!(v, want, "inv[{k}]");
        }
    }
    use crate::gpu1to1::core::B;

    /// Model == pin `build_witness`, whole witness, and refusals equal.
    fn check(cases: &[Case]) -> (usize, usize) {
        let (mut ok, mut refused) = (0, 0);
        for c in cases {
            let pin = build_witness(&c.p, c.tab, &c.s_max, &c.rho);
            let model = model_build_witness(&c.p, c.tab, &c.s_max, &c.rho);
            match (&pin, &model) {
                (Some(a), Ok(b)) => {
                    assert_same_witness(b, a, &c.name);
                    ok += 1;
                }
                (None, Err(_)) => refused += 1,
                _ => panic!("{}: pin {} model {:?}", c.name, pin.is_some(), model.as_ref().err()),
            }
            assert_eq!(c.name.starts_with("refuse"), pin.is_none(), "{}: case label", c.name);
        }
        (ok, refused)
    }

    #[test]
    fn a1a_model_equals_pin_small() {
        let (ok, refused) = check(&cases(false, false));
        eprintln!("a1a model small: ok={ok} refused={refused}");
        assert!(ok >= 40 && refused >= 8);
    }

    #[test]
    fn a1a_model_equals_pin_prod() {
        let (ok, refused) = check(&cases(false, true));
        eprintln!("a1a model small+prod: ok={ok} refused={refused}");
        assert!(ok >= 80 && refused >= 16);
    }

    #[test]
    fn a1a_model_kernel_structure() {
        // The production hib: the last table entry is reached at hm = 2^19.
        let tab = tab_prod();
        let p = params(zkml_reduction::stark::layer_ext::attn_exp_cfg(6), 6, 1, 1, Some(0));
        let sh = shape(&p, tab, 2, 4).expect("prod shape");
        assert_eq!((sh.live_bits, sh.hib, sh.off), (25, 19, 1u64 << 43));
        // The row sum refuses over u64::MAX and not at it.
        assert_eq!(seg_sum_u64_wide(&[u64::MAX, 0], &[0, 2]), Ok(vec![u64::MAX]));
        assert_eq!(seg_sum_u64_wide(&[u64::MAX, 1], &[0, 2]), Err(Refusal::RowSum));
    }
}
