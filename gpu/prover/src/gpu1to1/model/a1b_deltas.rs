//! A1b deltas: host model of `wide_exp_ext::block_witness`.
//! No code shared with the pin oracle: the field decode is `x * 2^frac mod p`
//! on canonical `u64` limbs, with `2^frac` built by doubling. Each check of the
//! pin (`score_deltas` capacity, `smax_ok`, `rhos_in_budget`) is an `Err`;
//! the pin panics on each. Release semantics: `<<` and `-` wrap.

use crate::gpu1to1::core::B;
use crate::wide_exp::WideExpConfig;
use ark_ff::PrimeField;

/// The Goldilocks modulus.
pub const P: u64 = 0xFFFF_FFFF_0000_0001;
/// `CAUSAL_MASK_MAGNITUDE_LOG2` (zr `stark/layer_ext.rs`).
pub const MASK_LOG2: u32 = 26;
/// `MAX_DELTA_BITS` and `MAX_SMAX_BITS` (zr `stark/wide_exp_ext.rs`).
pub const MAX_DELTA: u32 = 62;
pub const MAX_SMAX: u32 = 60;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    Shape,
    DigitCap,
    Smax,
    Budget,
}

pub fn canon(x: B) -> u64 {
    x.into_bigint().0[0]
}

fn add_p(a: u64, b: u64) -> u64 {
    let s = a as u128 + b as u128;
    (s % P as u128) as u64
}

pub fn mul_p(a: u64, b: u64) -> u64 {
    ((a as u128 * b as u128) % P as u128) as u64
}

/// `2^k mod p` by `k` doublings.
pub fn pow2_doubling(k: u32) -> u64 {
    (0..k).fold(1u64, |x, _| add_p(x, x))
}

/// The centred integer of a canonical `y`: positive iff `y <= (p-1)/2`.
pub fn centred(y: u64) -> i128 {
    if y <= (P - 1) / 2 { y as i128 } else { -((P - y) as i128) }
}

/// The public causal mask of `zr::is_masked`.
pub fn masked(mask: Option<usize>, r: usize, c: usize) -> bool {
    matches!(mask, Some(lo) if c > lo + r)
}

/// `(1 << 26) << frac`, wrapping as the release pin does.
pub fn mask_term(frac: u32) -> i64 {
    (1i64 << MASK_LOG2).wrapping_shl(frac)
}

/// The rho budget: `1 << min(num_digits * digit_bits, 62)`.
pub fn cap(cfg: &WideExpConfig) -> i64 {
    1i64 << cfg.num_digits.saturating_mul(cfg.digit_bits).min(MAX_DELTA)
}

/// The digit capacity check of `score_deltas` (`num_digits * digit_bits`).
pub fn digit_ok(delta: u64, cfg: &WideExpConfig) -> bool {
    let w = cfg.num_digits.wrapping_mul(cfg.digit_bits);
    w >= 64 || delta < (1u64 << w)
}

/// `rhos_in_budget` at one position.
pub fn rho_ok(v: i64, is_masked: bool, cap: i64) -> bool {
    if is_masked { v > -cap && v < cap } else { v >= 0 && v < cap }
}

/// `(row max as an integer at frac_bits, rho)`, or the check the pin panics on.
pub fn deltas_model(
    scaled: &[B],
    n_row_vars: usize,
    n_col_vars: usize,
    mask: Option<usize>,
    cfg: &WideExpConfig,
) -> Result<(Vec<i128>, Vec<i64>), Why> {
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    if scaled.len() != rows * cols {
        return Err(Why::Shape);
    }
    let p2 = pow2_doubling(cfg.frac_bits);
    let (mt, cap) = (mask_term(cfg.frac_bits), cap(cfg));
    let mut smax = Vec::with_capacity(rows);
    let mut rho = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let ints: Vec<i128> = scaled[r * cols..(r + 1) * cols].iter().map(|&s| centred(mul_p(canon(s), p2))).collect();
        let m = ints.iter().copied().max().ok_or(Why::Shape)?;
        for (c, &v) in ints.iter().enumerate() {
            let delta = (m - v) as u64;
            if !digit_ok(delta, cfg) {
                return Err(Why::DigitCap);
            }
            let is_m = masked(mask, r, c);
            let x = (delta as i64).wrapping_sub(if is_m { mt } else { 0 });
            if !rho_ok(x, is_m, cap) {
                return Err(Why::Budget);
            }
            rho.push(x);
        }
        if m.unsigned_abs() >= 1u128 << MAX_SMAX {
            return Err(Why::Smax);
        }
        smax.push(m);
    }
    Ok((smax, rho))
}

#[cfg(test)]
pub(crate) mod cases {
    //! Edge class 6 for the laptop and the device test.
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::rand::{rngs::StdRng, SeedableRng};

    /// The six configs of zr `wide_exp.rs` tests, production first.
    pub const CONFIGS: [WideExpConfig; 6] = [
        WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 16, out_frac_bits: 30 },
        WideExpConfig { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 30 },
        WideExpConfig { digit_bits: 4, num_digits: 8, frac_bits: 12, out_frac_bits: 30 },
        WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 18, out_frac_bits: 20 },
        WideExpConfig { digit_bits: 8, num_digits: 4, frac_bits: 16, out_frac_bits: 40 },
        WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 20, out_frac_bits: 48 },
    ];

    /// The field element `v * 2^-frac`.
    pub fn dy(v: i128, frac: u32) -> B {
        crate::wide::fixed_point_to_field::<B>(v < 0, v.unsigned_abs() as u64, frac)
    }

    pub struct Case {
        pub name: String,
        pub nrv: usize,
        pub ncv: usize,
        pub mask: Option<usize>,
        pub cfg: WideExpConfig,
        pub scaled: Vec<B>,
    }

    fn rng(seed: u64) -> StdRng {
        StdRng::seed_from_u64(seed)
    }

    /// Integers in a row-wise band: unmasked positions at most `span` below the
    /// row max, masked ones `2^26` lower again (the honest masked shape).
    fn honest(nrv: usize, ncv: usize, mask: Option<usize>, cfg: WideExpConfig, span: i128, base: i128, r: &mut StdRng) -> Vec<B> {
        use ark_std::rand::Rng;
        let (rows, cols) = (1usize << nrv, 1usize << ncv);
        let mt = (1i128 << MASK_LOG2) << cfg.frac_bits;
        let mut v = Vec::with_capacity(rows * cols);
        for row in 0..rows {
            let top = base + r.gen_range(0..=span.max(1)) - span / 2;
            for c in 0..cols {
                let d = if c == row % cols || span == 0 { 0 } else { r.gen_range(0..=span) };
                let x = top - d - if masked(mask, row, c) { mt } else { 0 };
                v.push(dy(x, cfg.frac_bits));
            }
        }
        v
    }

    pub fn deltas_cases(big: bool) -> Vec<Case> {
        let mut out = Vec::new();
        let r = &mut rng(0xD17A);
        let c0 = CONFIGS[0];
        let mut push = |name: String, nrv, ncv, mask, cfg, scaled| out.push(Case { name, nrv, ncv, mask, cfg, scaled });
        let shapes: &[(usize, usize)] = if big { &[(0, 0), (1, 1), (0, 5), (5, 0), (5, 5), (10, 1), (1, 10), (10, 10)] } else { &[(0, 0), (1, 1), (0, 5), (5, 0), (5, 5), (3, 6)] };
        for (k, cfg) in CONFIGS.iter().enumerate() {
            let budget = cfg.num_digits.saturating_mul(cfg.digit_bits).min(MAX_DELTA);
            let span = (1i128 << budget.min(40)) - 1;
            for &(nrv, ncv) in shapes {
                for mask in [None, Some(0), Some((1usize << ncv).saturating_sub(1usize << nrv))] {
                    let name = format!("cfg{k}_r{nrv}_c{ncv}_m{mask:?}");
                    let s = honest(nrv, ncv, mask, *cfg, span, 1000, r);
                    push(name, nrv, ncv, mask, *cfg, s);
                }
            }
        }
        // all equal, negative row max, s_max at 2^60 - 1 and 2^60
        push("all_equal".into(), 3, 4, None, c0, vec![dy(77, 16); 128]);
        push("neg_max".into(), 2, 3, None, c0, honest(2, 3, None, c0, 1 << 20, -(1 << 40), r));
        push("smax_2p60m1".into(), 0, 2, None, c0, vec![dy((1i128 << 60) - 1, 16); 4]);
        push("smax_2p60".into(), 0, 2, None, c0, vec![dy(1i128 << 60, 16); 4]);
        push("smax_neg_2p60".into(), 0, 2, None, c0, vec![dy(-(1i128 << 60), 16); 4]);
        // the centred flip: scaled values (p-1)/2 and (p+1)/2
        let p2inv = |y: u64| B::from(y) * crate::wide::pow2::<B>(-16);
        push("flip_half".into(), 0, 1, None, c0, vec![p2inv((P - 1) / 2), p2inv((P - 1) / 2)]);
        push("flip_both".into(), 0, 1, None, c0, vec![p2inv((P - 1) / 2), p2inv((P + 1) / 2)]);
        // a random non-dyadic score
        let mut nd = honest(1, 2, None, c0, 100, 5, r);
        nd[3] = B::rand(r);
        push("non_dyadic".into(), 1, 2, None, c0, nd);
        // the unmasked budget edge at 2^62 (cfg0): delta 2^62 - 1 and 2^62
        for (name, d) in [("delta_cap_m1", (1i128 << 62) - 1), ("delta_cap", 1i128 << 62)] {
            push(name.into(), 0, 1, None, c0, vec![dy(1 << 20, 16), dy((1 << 20) - d, 16)]);
        }
        // cfg1: digit capacity 2^32 (num_digits * digit_bits < 64)
        let c1 = CONFIGS[1];
        for (name, d) in [("digit_cap_m1", (1i128 << 32) - 1), ("digit_cap", 1i128 << 32)] {
            push(name.into(), 0, 1, None, c1, vec![dy(0, 16), dy(-d, 16)]);
        }
        // frac 36: mask_term = 2^62. A masked score with scaled value (p-1)/2:
        // the pin refuses (s_max), a decode with `<` in place of `<=` accepts.
        let c36 = WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 36, out_frac_bits: 30 };
        let half36 = B::from((P - 1) / 2) * crate::wide::pow2::<B>(-36);
        push("frac36_masked_half".into(), 0, 1, Some(0), c36, vec![B::from(0u64), half36]);
        // masked rho edges (cfg0, cap 2^62): cap-1, cap, and -2^42 (delta 0).
        // rho >= -mask_term for honest deltas: -(cap-1), -cap are unreachable.
        let mt0 = (1i128 << MASK_LOG2) << 16;
        for (name, rho) in [("mrho_cap_m1", (1i128 << 62) - 1), ("mrho_cap", 1i128 << 62), ("mrho_neg_mt", -mt0)] {
            push(name.into(), 0, 1, Some(0), c0, vec![dy(0, 16), dy(-(rho + mt0), 16)]);
        }
        // verifier edges: all zero masked under cfg1 (masked rho -2^42 < -2^32)
        push("v_zero_masked_cfg1".into(), 2, 2, Some(0), CONFIGS[1], vec![B::from(0u64); 16]);
        // every entry p-1 (centred -2^16): all equal at the top field value
        push("v_all_pm1".into(), 2, 3, None, c0, vec![-B::from(1u64); 32]);
        // 1 x 2^15 row, max at col 257 (2nd stride of thread 1), mask from 300
        let mut wide = Vec::with_capacity(1 << 15);
        for c in 0..(1usize << 15) {
            let v: i128 = if c == 257 { 2000 } else { 1000 - (c % 37) as i128 };
            wide.push(dy(v - if c > 300 { mt0 } else { 0 }, 16));
        }
        push("v_wide_max257".into(), 0, 15, Some(300), c0, wide);
        // 2^12 rows of 2 columns, mask Some(0): only row 0 has a masked entry
        push("v_tall_4096".into(), 12, 1, Some(0), c0, honest(12, 1, Some(0), c0, 5, -7, r));
        // masked digit capacity at frac 0, cfg w = 32: delta 2^32 - 1 and 2^32
        // (rho = delta - 2^26 stays inside the 2^32 budget, so only the digit check refuses)
        let cd = WideExpConfig { digit_bits: 8, num_digits: 4, frac_bits: 0, out_frac_bits: 30 };
        for (name, d) in [("v_mdigit_cap_m1", (1i128 << 32) - 1), ("v_mdigit_cap", 1i128 << 32)] {
            push(name.into(), 0, 1, Some(0), cd, vec![dy(0, 0), dy(-d, 0)]);
        }
        out
    }

    /// The `edges::a1b_deltas` set (`big` adds the box cases).
    #[cfg(not(feature = "field_k3"))]
    pub fn l15_cases(big: bool) -> Vec<Case> {
        use crate::gpu1to1::edges::a1b_deltas as l15;
        let mut v = l15::cases();
        if big {
            v.extend(l15::big_cases());
        }
        v.into_iter()
            .map(|c| {
                let s = c.spec;
                Case { scaled: s.scaled(), nrv: s.n_row_vars, ncv: s.n_col_vars, mask: s.mask_opt(), cfg: s.cfg, name: c.name }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::cases::*;
    use super::*;
    use crate::gpu1to1::flags::{self, Wp};

    fn silent<R>(f: impl FnOnce() -> R) -> std::thread::Result<R> {
        let h = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
        std::panic::set_hook(h);
        r
    }

    #[test]
    fn a1b_deltas_model_pow2_and_centre() {
        for k in [0u32, 1, 12, 16, 20, 63, 64, 70] {
            assert_eq!(pow2_doubling(k), canon(crate::wide::pow2::<B>(k as i32)), "k={k}");
        }
        assert_eq!(centred((P - 1) / 2), ((P - 1) / 2) as i128);
        assert_eq!(centred((P + 1) / 2), -(((P - 1) / 2) as i128));
    }

    #[test]
    fn a1b_deltas_model_equals_pin() {
        let want = [
            ("all_equal", true), ("neg_max", true), ("smax_2p60m1", true), ("smax_2p60", false),
            ("smax_neg_2p60", false), ("flip_half", false), ("flip_both", false), ("non_dyadic", false),
            ("delta_cap_m1", true), ("delta_cap", false), ("digit_cap_m1", true), ("digit_cap", false),
            ("mrho_cap_m1", true), ("mrho_cap", false), ("mrho_neg_mt", true), ("frac36_masked_half", false),
            ("v_zero_masked_cfg1", false), ("v_all_pm1", true), ("v_wide_max257", true), ("v_tall_4096", true),
            ("v_mdigit_cap_m1", true), ("v_mdigit_cap", false),
        ];
        // `true`: model == pin; `false`: both refuse; any other outcome panics.
        let check = |cs: &Case| -> bool {
            let m = deltas_model(&cs.scaled, cs.nrv, cs.ncv, cs.mask, &cs.cfg);
            if let Some(&(_, w)) = want.iter().find(|(n, _)| *n == cs.name) {
                assert_eq!(m.is_ok(), w, "{}: expected ok={w}, got {:?}", cs.name, m.as_ref().err());
            }
            let pin = silent(|| {
                let mut out = None;
                flags::with(Wp::A1b, false, || {
                    out = Some(crate::stark::wide_exp_ext::block_witness(&cs.scaled, cs.nrv, cs.ncv, cs.mask, &cs.cfg))
                });
                out
            });
            match (m, pin) {
                (Ok((m, rho)), Ok(Some((s_pin, rho_pin)))) => {
                    let s: Vec<B> = m.iter().map(|&v| dy(v, cs.cfg.frac_bits)).collect();
                    assert_eq!(s, s_pin, "{}: s_max", cs.name);
                    assert_eq!(rho, rho_pin, "{}: rho", cs.name);
                    true
                }
                (Err(_), Err(_)) => false,
                (m, p) => panic!("{}: model {:?} vs pin panicked={}", cs.name, m.err(), p.is_err()),
            }
        };
        let count = |v: Vec<Case>| v.iter().fold((0, 0), |(a, b), cs| if check(cs) { (a + 1, b) } else { (a, b + 1) });
        let (ok, refused) = count(deltas_cases(false));
        #[cfg(not(feature = "field_k3"))]
        {
            let (l15_ok, l15_ref) = count(l15_cases(false));
            eprintln!("[A1B-DELTAS-MODEL] ok={ok} refused={refused} l15_ok={l15_ok} l15_refused={l15_ref}");
            assert!(ok > 0 && refused > 0 && l15_ok > 0 && l15_ref > 0);
        }
        // The edges::a1b_deltas set is GF(p^2) only.
        #[cfg(feature = "field_k3")]
        {
            eprintln!("[A1B-DELTAS-MODEL] ok={ok} refused={refused} (no l15 set at k = 3)");
            assert!(ok > 0 && refused > 0);
        }
    }
}
