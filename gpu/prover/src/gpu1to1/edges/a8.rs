//! A8 edge set: the resident ops `wide_exp`, `rope`, `cast`. `quant_cases()` is
//! also used by the A2c edge set. The tie and operand reading are not covered
//! here. Oracle for the cast values: the pin `Dyadic::quantize_dyadic` (the
//! self-test brackets every grid tie with it).
#![allow(dead_code)]
use super::cast_common::{bf16_codes, fp8_codes, fp8_canonical};
use super::*;
use crate::dyadic::Dyadic;
use crate::wide_exp::WideExpConfig;
use zkml_reduction::bf16::Bf16;
use zkml_reduction::fp8::Fp8;

// ---- wide_exp ----

/// `attn_exp_cfg(6)` and the six `CONFIGS` of `zkml-reduction/src/wide_exp.rs:510-518` (copied: the
/// const is `pub(super)` in a test module). Three have `num_digits * digit_bits = 32`, so the
/// capacity refusal is reachable.
pub fn wexp_configs() -> Vec<WideExpConfig> {
    let c = |digit_bits, num_digits, frac_bits, out_frac_bits| WideExpConfig { digit_bits, num_digits, frac_bits, out_frac_bits };
    vec![
        zkml_reduction::stark::layer_ext::attn_exp_cfg(6),
        c(8, 8, 16, 30),
        c(8, 4, 16, 30),
        c(4, 8, 12, 30),
        c(8, 8, 18, 20),
        c(8, 4, 16, 40),
        c(8, 8, 20, 48),
    ]
}
/// `rows x cols` as `(n_row_vars, n_col_vars)`: 1x1, 1x128 (decode), 5x7, 128x128; 4096x4096 is box only.
pub const WEXP_SHAPES: [(usize, usize); 4] = [(0, 0), (0, 7), (5, 7), (7, 7)];
pub const WEXP_SHAPE_BIG: (usize, usize) = (12, 12);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scores {
    /// Every delta is 0.
    AllEqual,
    Negative,
    /// Masked entries at `-2^CAUSAL_MASK_MAGNITUDE_LOG2` (high digits non-zero).
    Masked,
    MaxAtCol0,
    MaxAtLastCol,
    /// Field values near `(p-1)/2` and `(p+1)/2` (the centred sign flip).
    NearHalfP,
    /// Not an exact dyadic: it aliases; device and pin must alias the same.
    NonDyadic,
    /// A delta of `2^32` under a 32-bit config (refusal).
    Delta2p32,
    Rand,
}
pub const ALL_SCORES: [Scores; 9] = [
    Scores::AllEqual, Scores::Negative, Scores::Masked, Scores::MaxAtCol0, Scores::MaxAtLastCol, Scores::NearHalfP,
    Scores::NonDyadic, Scores::Delta2p32, Scores::Rand,
];

// ---- rope ----
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeFmt {
    Fp8,
    Bf16,
}
/// `(n_row_vars, n_col_vars)`: (0,1), (0,6), (7,6), (12,6); `q_base` 0, 5, 4095.
pub const ROPE_SHAPES: [(usize, usize); 4] = [(0, 1), (0, 6), (7, 6), (12, 6)];
pub const ROPE_Q_BASE: [usize; 3] = [0, 5, 4095];

// ---- cast ----

/// One call of `Dyadic::quantize_dyadic(sign, magnitude, exp2)`: the value `(-1)^sign * mag * 2^exp2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct QuantCase {
    pub alphabet: Alphabet,
    pub sign: bool,
    pub mag: u64,
    pub exp2: i32,
    pub class: &'static str,
}
/// The cast domain stops at `2^62` (a magnitude of `2^62` or more is a refusal, the lowest bad index wins).
pub const MAG_LIMIT: u64 = 1 << 62;
pub const EXP2_LIST: [i32; 5] = [0, -6, -21, -40, -53];
/// Generic magnitudes: 0, 1, 2^53 - 1, 2^53 + 1, 2^62 - 1, 2^62 (refusal).
pub const MAGS: [u64; 6] = [0, 1, (1 << 53) - 1, (1 << 53) + 1, (1 << 62) - 1, 1 << 62];

fn pos_fp8_magnitudes(e: i32) -> Vec<u64> {
    // the exact integer `m * 2^(k - e)` of every positive fp8 code that fits (k >= e)
    let mut v = Vec::new();
    for c in fp8_codes().iter().filter(|c| fp8_canonical(c) && !c.sign) {
        let (_, m, k) = c.dyadic();
        if m == 0 || k < e {
            continue;
        }
        let sh = (k - e) as u32;
        if sh < 63 {
            if let Some(x) = (m as u64).checked_mul(1u64 << sh) {
                if x < MAG_LIMIT {
                    v.push(x);
                }
            }
        }
    }
    v.sort();
    v.dedup();
    v
}

/// The cast quantize cases: the generic magnitudes, both signs, every `exp2`,
/// and for fp8 the grid: each code, one below and one above it, each midpoint
/// between neighbours (a tie) and the two integers around it,
/// subnormal-to-normal carry, saturation at the maximum and one below/above.
pub fn quant_cases() -> Vec<QuantCase> {
    let mut v = Vec::new();
    for &alphabet in &[Alphabet::Fp8, Alphabet::Bf16] {
        for &sign in &[false, true] {
            for &exp2 in EXP2_LIST.iter() {
                for &mag in MAGS.iter() {
                    v.push(QuantCase { alphabet, sign, mag, exp2, class: "generic" });
                }
            }
        }
    }
    for &exp2 in &[-21i32, -30, -40] {
        let g = pos_fp8_magnitudes(exp2);
        for (i, &m) in g.iter().enumerate() {
            for &sign in &[false, true] {
                v.push(QuantCase { alphabet: Alphabet::Fp8, sign, mag: m, exp2, class: "grid" });
                if m > 0 {
                    v.push(QuantCase { alphabet: Alphabet::Fp8, sign, mag: m - 1, exp2, class: "grid_below" });
                }
                if m + 1 < MAG_LIMIT {
                    v.push(QuantCase { alphabet: Alphabet::Fp8, sign, mag: m + 1, exp2, class: "grid_above" });
                }
                if let Some(&n) = g.get(i + 1) {
                    let sum = m as u128 + n as u128;
                    let tie = (sum / 2) as u64;
                    if sum % 2 == 0 {
                        for (d, cl) in [(-1i64, "tie_below"), (0, "tie"), (1, "tie_above")] {
                            v.push(QuantCase { alphabet: Alphabet::Fp8, sign, mag: (tie as i64 + d) as u64, exp2, class: cl });
                        }
                    }
                }
            }
        }
        // saturation: the maximum fp8 magnitude, one below, one above and far above
        let (mm, mk) = Fp8::max_dyadic();
        if mk >= exp2 {
            let top = (mm as u64) << (mk - exp2) as u32;
            for (d, cl) in [(-1i64, "sat_below"), (0, "sat"), (1, "sat_above")] {
                for &sign in &[false, true] {
                    v.push(QuantCase { alphabet: Alphabet::Fp8, sign, mag: (top as i64 + d) as u64, exp2, class: cl });
                }
            }
            v.push(QuantCase { alphabet: Alphabet::Fp8, sign: false, mag: (top * 2).min(MAG_LIMIT - 1), exp2, class: "sat_far" });
        }
    }
    // bf16: the FTZ edge and the mantissa carry at the top of each binade, from the codes
    for &exp2 in &[-21i32, -40] {
        for c in bf16_codes().iter().filter(|c| c.mantissa <= 127 && c.exp <= 254 && !c.sign) {
            let (_, m, k) = c.dyadic();
            if m == 0 || k < exp2 || k - exp2 >= 62 {
                continue;
            }
            let x = (m as u64) << (k - exp2) as u32;
            if x == 0 || x >= MAG_LIMIT {
                continue;
            }
            for &sign in &[false, true] {
                for (d, cl) in [(-1i64, "bf_below"), (0, "bf"), (1, "bf_above")] {
                    let mag = x as i64 + d;
                    if mag > 0 {
                        v.push(QuantCase { alphabet: Alphabet::Bf16, sign, mag: mag as u64, exp2, class: cl });
                    }
                }
            }
        }
    }
    v
}

/// Embedding tables: all 256 fp8 patterns and all 65,536 bf16 bit patterns (sign, exp 0..=255, mantissa 0..=127 as bits).
pub fn fp8_patterns() -> Vec<u8> {
    (0..=255u8).collect()
}
pub fn bf16_patterns() -> Vec<u16> {
    (0..=65535u16).collect()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    WideExp { cfg: WideExpConfig, n_row_vars: usize, n_col_vars: usize, scores: Scores, seed: u64 },
    Rope { fmt: RopeFmt, n_row_vars: usize, n_col_vars: usize, q_base: usize, llama3: bool, x: Fill, seed: u64 },
    Quant(QuantCase),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub kind: Kind,
}

pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for (ci, cfg) in wexp_configs().into_iter().enumerate() {
        for &(nrv, ncv) in WEXP_SHAPES.iter() {
            for &scores in ALL_SCORES.iter() {
                // the full score list at the production config, a reduced one at the others
                if ci > 0 && !matches!(scores, Scores::Rand | Scores::AllEqual | Scores::Delta2p32 | Scores::Masked) {
                    continue;
                }
                out.push(Case {
                    name: format!("a8/wexp/cfg{ci}/{nrv}x{ncv}/{scores:?}"),
                    class: "wexp",
                    kind: Kind::WideExp { cfg, n_row_vars: nrv, n_col_vars: ncv, scores, seed: SEEDS[0] },
                });
            }
        }
    }
    for fmt in [RopeFmt::Fp8, RopeFmt::Bf16] {
        for &(nrv, ncv) in ROPE_SHAPES.iter() {
            for &q_base in ROPE_Q_BASE.iter() {
                for llama3 in [false, true] {
                    for x in [Fill::Zero, Fill::Ones, Fill::PMinus1, Fill::Rand] {
                        out.push(Case {
                            name: format!("a8/rope/{fmt:?}/{nrv}x{ncv}/q{q_base}/l3{}/{}", llama3 as u8, x.tag()),
                            class: "rope",
                            kind: Kind::Rope { fmt, n_row_vars: nrv, n_col_vars: ncv, q_base, llama3, x, seed: SEEDS[0] },
                        });
                    }
                }
            }
        }
    }
    for (i, q) in quant_cases().into_iter().enumerate() {
        out.push(Case { name: format!("a8/quant/{i}/{:?}/{}", q.alphabet, q.class), class: "quant", kind: Kind::Quant(q) });
    }
    out
}

/// Box only: the 4096 x 4096 wide-exp shape.
pub fn big_cases() -> Vec<Case> {
    let cfg = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    [Scores::Rand, Scores::Masked, Scores::AllEqual]
        .iter()
        .map(|&scores| Case {
            name: format!("a8/wexp/cfg0/4096x4096/{scores:?}"),
            class: "wexp",
            kind: Kind::WideExp { cfg, n_row_vars: WEXP_SHAPE_BIG.0, n_col_vars: WEXP_SHAPE_BIG.1, scores, seed: SEEDS[0] },
        })
        .collect()
}

#[cfg(test)]
mod selftest {
    use super::*;

    #[test]
    fn non_empty_deterministic_unique() {
        let c = cases();
        assert!(c.len() > 1000, "{}", c.len());
        assert_eq!(c, cases());
        let names: Vec<String> = c.iter().map(|x| x.name.clone()).collect();
        assert!(first_dup(&names).is_none(), "{:?}", first_dup(&names));
        assert!(!big_cases().is_empty());
        for k in ["wexp", "rope", "quant"] {
            assert!(c.iter().any(|x| x.class == k), "{k}");
        }
    }

    #[test]
    fn wide_exp_configs_and_the_capacity_refusal() {
        let cs = wexp_configs();
        assert_eq!(cs.len(), 7);
        assert_eq!(cs.iter().filter(|c| c.num_digits * c.digit_bits == 32).count(), 3);
        assert_eq!(cs[0].frac_bits, 21);
        assert!(cs.iter().all(|c| c.is_admissible()), "every listed config builds tables");
        for s in ALL_SCORES {
            assert!(cases().iter().any(|x| matches!(&x.kind, Kind::WideExp { scores, .. } if *scores == s)), "{s:?}");
        }
        assert!(cases().iter().any(|x| matches!(&x.kind, Kind::WideExp { n_row_vars: 0, n_col_vars: 0, .. })));
        assert!(cases().iter().any(|x| matches!(&x.kind, Kind::WideExp { n_row_vars: 0, n_col_vars: 7, .. })));
    }

    #[test]
    fn rope_axes() {
        let c = cases();
        for (n, m) in ROPE_SHAPES {
            assert!(c.iter().any(|x| matches!(&x.kind, Kind::Rope { n_row_vars, n_col_vars, .. } if (*n_row_vars, *n_col_vars) == (n, m))));
        }
        for q in ROPE_Q_BASE {
            assert!(c.iter().any(|x| matches!(&x.kind, Kind::Rope { q_base, .. } if *q_base == q)));
        }
        assert!(c.iter().any(|x| matches!(&x.kind, Kind::Rope { llama3: true, fmt: RopeFmt::Bf16, .. })));
        assert!(c.iter().any(|x| matches!(&x.kind, Kind::Rope { llama3: false, fmt: RopeFmt::Fp8, .. })));
    }

    #[test]
    fn quant_cases_bracket_the_pin_rounding_boundaries() {
        let q = quant_cases();
        assert!(q.len() > 1000, "{}", q.len());
        assert_eq!(q, quant_cases());
        for m in MAGS {
            assert!(q.iter().any(|x| x.mag == m), "{m}");
        }
        assert!(q.iter().any(|x| x.sign) && q.iter().any(|x| !x.sign));
        for cl in ["grid", "grid_below", "grid_above", "tie", "tie_below", "tie_above", "sat", "sat_below", "sat_above", "bf", "bf_below", "bf_above"] {
            assert!(q.iter().any(|x| x.class == cl), "{cl}");
        }
        // the pin quantizer, exact at a grid point, and a tie sits between two different codes
        let qf = |x: &QuantCase| Fp8::quantize_dyadic(x.sign, x.mag, x.exp2);
        let mut flips = 0;
        for x in q.iter().filter(|x| x.alphabet == Alphabet::Fp8 && x.class == "tie" && !x.sign) {
            let lo = QuantCase { mag: x.mag - 1, ..*x };
            let hi = QuantCase { mag: x.mag + 1, ..*x };
            assert_ne!(qf(&lo), qf(&hi), "a tie must separate two codes: {x:?}");
            flips += 1;
        }
        assert!(flips > 50, "{flips}");
        // grid points quantize to a code whose exact value is the grid point
        for x in q.iter().filter(|x| x.class == "grid" && !x.sign).take(60) {
            let c = qf(x);
            let (_, m, k) = c.dyadic();
            assert_eq!((m as u128) << (k - x.exp2) as u32, x.mag as u128, "{x:?}");
        }
        // saturation: at and above the maximum the result is the maximum code
        let top = qf(q.iter().find(|x| x.class == "sat" && !x.sign).unwrap());
        let above = qf(q.iter().find(|x| x.class == "sat_far").unwrap());
        assert_eq!(top, above);
        // no case is past the cast domain except the listed 2^62 refusals
        assert!(q.iter().all(|x| x.mag <= MAG_LIMIT));
        assert!(q.iter().filter(|x| x.mag >= MAG_LIMIT).all(|x| x.class == "generic"));
        assert_eq!(fp8_patterns().len(), 256);
        assert_eq!(bf16_patterns().len(), 65536);
        let _: Option<Bf16> = None;
    }
}
