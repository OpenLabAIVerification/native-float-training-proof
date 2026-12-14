//! A1b deltas leaf edge set: `block_witness(scaled, n_row_vars, n_col_vars,
//! mask, cfg) -> (s_max, rho)` (H36, `src/stark/wide_exp_ext.rs:312`).
//! The pin panics on an out-of-budget
//! input and the twin returns `None`; `pin_outcome()` (test only) runs the pin under `catch_unwind` so a
//! case says which of the two it is. Configs and shapes come from `edges::a8` and `edges::a1a`.
#![allow(dead_code)]
use super::a1a::MaskKind;
use super::*;
use crate::wide_exp::WideExpConfig;
use ark_ff::Field;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Score {
    /// Every score equal (every delta 0).
    AllEqual,
    /// Row max negative (`s_max < 0`), small deltas.
    NegativeMax,
    Rand,
    /// Raw field scores `(p-1)/2` and `(p+1)/2` (the centred sign flip).
    NearHalfP,
    /// Not an exact dyadic: the pin panics, the twin gives `None`.
    NonDyadic,
    /// A delta of `2^cap_bits - 1` (unmasked budget edge, accepted).
    DeltaCapM1,
    /// A delta of `2^cap_bits` (refused).
    DeltaCap,
    /// `|s_max|` of `2^60 - 1`, `2^60` (the `MAX_SMAX_BITS` edge), both signs.
    SmaxMag { mag_log2: u32, neg: bool, minus_one: bool },
    /// A masked residual `rho = k` placed at a masked position (needs a mask).
    MaskedRho(RhoK),
    /// A delta of `2^(num_digits * digit_bits)` (a config under 64 bits).
    DeltaDigits,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RhoK {
    CapM1,
    Cap,
    NegCapM1,
    NegCap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeltasSpec {
    pub cfg: WideExpConfig,
    pub n_row_vars: usize,
    pub n_col_vars: usize,
    pub mask: MaskKind,
    pub score: Score,
    pub seed: u64,
}

fn int_to_b(v: i128, frac: u32) -> B {
    let inv = b_of(1u64 << frac).inverse().unwrap_or_else(|| b_of(1));
    let m = b_of(v.unsigned_abs() as u64);
    // |v| beyond 2^64 reduces mod p: callers keep |v| < 2^64
    let x = m * inv;
    if v < 0 { -x } else { x }
}

impl DeltasSpec {
    pub fn rows(&self) -> usize {
        1 << self.n_row_vars
    }
    pub fn cols(&self) -> usize {
        1 << self.n_col_vars
    }
    pub fn mask_opt(&self) -> Option<usize> {
        self.mask.mask(self.n_row_vars)
    }
    pub fn cap_bits(&self) -> u32 {
        zkml_reduction::stark::wide_exp_ext::delta_budget_bits(&self.cfg)
    }
    fn is_masked_at(&self, r: usize, c: usize) -> bool {
        match self.mask_opt() {
            None => false,
            Some(row_lo) => c > row_lo + r,
        }
    }
    /// The masked score matrix `scaled`, `rows * cols` B.
    pub fn scaled(&self) -> Vec<B> {
        let (rows, cols, frac) = (self.rows(), self.cols(), self.cfg.frac_bits);
        let mask_term: i128 = ((1i128 << crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2) << frac) as i128;
        let cap = self.cap_bits();
        let mut rng = Sm64(self.seed ^ ((rows * cols) as u64));
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            let s_max: i128 = match self.score {
                Score::NegativeMax => -(1 << 12) - rng.below(1 << 10) as i128,
                Score::SmaxMag { mag_log2, neg, minus_one } => {
                    let m = (1i128 << mag_log2) - i128::from(minus_one);
                    if neg { -m } else { m }
                }
                Score::AllEqual => 5,
                _ => rng.below(1 << 14) as i128 - (1 << 13),
            };
            for c in 0..cols {
                let masked = self.is_masked_at(r, c);
                // unmasked entries: s_max - delta; the max sits at column 0
                let mut delta: i128 = match self.score {
                    Score::AllEqual | Score::SmaxMag { .. } => 0,
                    Score::DeltaCapM1 if c == cols - 1 && r == 0 => (1i128 << cap) - 1,
                    Score::DeltaCap if c == cols - 1 && r == 0 => 1i128 << cap,
                    Score::DeltaDigits if c == cols - 1 && r == 0 => 1i128 << (self.cfg.num_digits * self.cfg.digit_bits).min(100),
                    _ if c == 0 => 0,
                    _ => rng.below(1 << 10) as i128,
                };
                let mut v = s_max - delta;
                if let Score::MaskedRho(k) = self.score {
                    if masked && r == 0 {
                        let cap_i = 1i128 << cap;
                        let rho = match k {
                            RhoK::CapM1 => cap_i - 1,
                            RhoK::Cap => cap_i,
                            RhoK::NegCapM1 => -(cap_i - 1),
                            RhoK::NegCap => -cap_i,
                        };
                        delta = rho + mask_term;
                        v = s_max - delta;
                    }
                } else if masked {
                    v = s_max - delta - mask_term;
                }
                out.push(match self.score {
                    Score::NearHalfP if (r + c) % 2 == 0 => b_of((P - 1) / 2),
                    Score::NearHalfP => b_of((P + 1) / 2),
                    Score::NonDyadic if r == 0 && c == cols - 1 => b_of(3).inverse().unwrap_or_else(|| b_of(1)),
                    _ => int_to_b(v, frac),
                });
            }
        }
        out
    }
    /// Test only: the pin outcome (`Ok` rows or a panic).
    #[cfg(test)]
    pub fn pin_outcome(&self) -> Option<(Vec<B>, Vec<i64>)> {
        let sc = self.scaled();
        let (nr, nc, m, cfg) = (self.n_row_vars, self.n_col_vars, self.mask_opt(), self.cfg);
        std::panic::catch_unwind(move || crate::stark::wide_exp_ext::block_witness(&sc, nr, nc, m, &cfg)).ok()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub spec: DeltasSpec,
}

/// `n_row_vars`, `n_col_vars` in {0, 1, 5, 10} (10 x 10 is a box case).
pub const DIMS: [usize; 3] = [0, 1, 5];

fn scores_list() -> Vec<Score> {
    vec![
        Score::AllEqual, Score::NegativeMax, Score::Rand, Score::NearHalfP, Score::NonDyadic, Score::DeltaCapM1, Score::DeltaCap,
        Score::SmaxMag { mag_log2: 60, neg: false, minus_one: true },
        Score::SmaxMag { mag_log2: 60, neg: false, minus_one: false },
        Score::SmaxMag { mag_log2: 60, neg: true, minus_one: true },
        Score::SmaxMag { mag_log2: 60, neg: true, minus_one: false },
        Score::MaskedRho(RhoK::CapM1), Score::MaskedRho(RhoK::Cap), Score::MaskedRho(RhoK::NegCapM1), Score::MaskedRho(RhoK::NegCap),
        Score::DeltaDigits,
    ]
}

pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for (ci, cfg) in super::a8::wexp_configs().into_iter().enumerate() {
        for &nrv in DIMS.iter() {
            for &ncv in DIMS.iter() {
                for mask in [MaskKind::NoMask, MaskKind::Zero, MaskKind::Full] {
                    for score in scores_list() {
                        // the full list at the production config, the budget classes at the others
                        if ci > 0 && !matches!(score, Score::Rand | Score::AllEqual | Score::DeltaCapM1 | Score::DeltaCap | Score::DeltaDigits) {
                            continue;
                        }
                        if matches!(score, Score::MaskedRho(_)) && mask == MaskKind::NoMask {
                            continue;
                        }
                        if matches!(score, Score::DeltaCap | Score::DeltaCapM1 | Score::DeltaDigits) && ncv == 0 {
                            continue; // the delta sits in the last column, which is column 0 here
                        }
                        if score == Score::DeltaDigits && cfg.num_digits * cfg.digit_bits >= 64 {
                            continue;
                        }
                        let spec = DeltasSpec { cfg, n_row_vars: nrv, n_col_vars: ncv, mask, score, seed: SEEDS[0] };
                        out.push(Case { name: format!("a1b_deltas/cfg{ci}/{nrv}x{ncv}/{mask:?}/{score:?}"), class: "deltas", spec });
                    }
                }
            }
        }
    }
    out
}

/// Box only: 2^10 x 2^10.
pub fn big_cases() -> Vec<Case> {
    let cfg = super::a8::wexp_configs()[0];
    [Score::Rand, Score::AllEqual, Score::NegativeMax]
        .iter()
        .flat_map(|&score| [MaskKind::NoMask, MaskKind::Zero, MaskKind::Full].map(|mask| (score, mask)))
        .map(|(score, mask)| Case {
            name: format!("a1b_deltas/cfg0/10x10/{mask:?}/{score:?}"),
            class: "deltas",
            spec: DeltasSpec { cfg, n_row_vars: 10, n_col_vars: 10, mask, score, seed: SEEDS[0] },
        })
        .collect()
}

#[cfg(test)]
mod selftest {
    use super::*;

    #[test]
    fn non_empty_deterministic_unique() {
        let c = cases();
        assert!(c.len() > 500, "{}", c.len());
        assert_eq!(c, cases());
        let names: Vec<String> = c.iter().map(|x| x.name.clone()).collect();
        assert!(first_dup(&names).is_none(), "{:?}", first_dup(&names));
        assert!(!big_cases().is_empty());
        assert!(c.iter().all(|x| x.spec.scaled().len() == x.spec.rows() * x.spec.cols()));
    }

    #[test]
    fn the_pin_accepts_and_refuses_where_the_classes_say() {
        let c = cases();
        let mut ok = 0;
        let mut refused = 0;
        let mut seen: std::collections::HashMap<String, (usize, usize)> = Default::default();
        for x in c.iter().filter(|x| x.spec.n_row_vars <= 1 && x.spec.n_col_vars >= 1 && x.spec.cfg.frac_bits == 21) {
            let accepted = x.spec.pin_outcome().is_some();
            let key = format!("{:?}", x.spec.score);
            let e = seen.entry(key).or_default();
            if accepted { e.0 += 1; ok += 1 } else { e.1 += 1; refused += 1 }
        }
        eprintln!("A1B_DELTAS_OUTCOMES {seen:?}");
        let get = |k: &str| seen.get(k).copied().unwrap_or((0, 0));
        // classes that must be accepted / refused (the device test compares the
        // twin with the pin on both)
        assert!(get("AllEqual").0 > 0 && get("AllEqual").1 == 0, "{:?}", get("AllEqual"));
        assert!(get("Rand").0 > 0 && get("Rand").1 == 0, "{:?}", get("Rand"));
        assert!(get("NegativeMax").0 > 0 && get("NegativeMax").1 == 0);
        assert!(get("NonDyadic").1 > 0 && get("NonDyadic").0 == 0, "{:?}", get("NonDyadic"));
        assert!(get("DeltaCapM1").0 > 0, "{:?}", get("DeltaCapM1"));
        assert!(get("DeltaCap").1 > 0 && get("DeltaCap").0 == 0, "{:?}", get("DeltaCap"));
        assert!(ok > 20 && refused > 20, "ok {ok} refused {refused}");
    }

    #[test]
    fn shapes_masks_and_configs() {
        let c = cases();
        for n in DIMS {
            assert!(c.iter().any(|x| x.spec.n_row_vars == n) && c.iter().any(|x| x.spec.n_col_vars == n));
        }
        for m in [MaskKind::NoMask, MaskKind::Zero, MaskKind::Full] {
            assert!(c.iter().any(|x| x.spec.mask == m));
        }
        assert!(c.iter().any(|x| matches!(x.spec.score, Score::MaskedRho(RhoK::NegCap))));
        assert!(c.iter().any(|x| x.spec.cfg.num_digits * x.spec.cfg.digit_bits < 64 && x.spec.score == Score::DeltaDigits));
        assert!(big_cases().iter().all(|x| x.spec.n_row_vars == 10 && x.spec.n_col_vars == 10));
    }
}
