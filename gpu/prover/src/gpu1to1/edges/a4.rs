//! A4 edge set: the committed requant argument (H25 witness, H26 lookup, H27
//! zero-check). The witness part runs the pin
//! `committed_requant::build_witness(p, z, d, cpr)` in the self-test, so each
//! case says whether the pin builds it or refuses (`None`). The lookup columns
//! and the zero-check shapes are data specs.
#![allow(dead_code)]
use super::*;
use zkml_reduction::committed_requant::{argument_supported, attn_params};
use zkml_reduction::committed_requant_skeleton::{ReqParams, DEPLOYED};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamsKind {
    Deployed,
    /// `attn_params(18, denominator_ceiling(cols, attn_exp_cfg(6)))` for `cols` = 128, 1024, 4096
    /// (the 1x128x1, 1x1024x1, 1x4096x1 shapes).
    Attn { cols: usize },
    RangeBits(u32),
    DMaxBits(u32),
}
impl ParamsKind {
    pub fn params(self) -> Option<ReqParams> {
        match self {
            ParamsKind::Deployed => Some(DEPLOYED),
            ParamsKind::Attn { cols } => {
                let cfg = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
                attn_params(18, zkml_reduction::stark::wide_exp_ext::denominator_ceiling(cols, &cfg)?)
            }
            ParamsKind::RangeBits(r) => Some(ReqParams { range_bits: r, ..DEPLOYED }),
            ParamsKind::DMaxBits(b) => Some(ReqParams { d_max_bits: b, ..DEPLOYED }),
        }
    }
}

/// The numerator `z` (an i128 per element).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZClass {
    Zero,
    PlusOne,
    MinusOne,
    HalfP,
    MinusHalfP,
    HalfPPlus1,
    MinusHalfPPlus1,
    I128Min,
    I128Max,
    /// `|q| = 2^q_bits - 1` (accepted) with `q_bits = 63 - d_max_bits`.
    QCapMinus1,
    /// `|q| = 2^q_bits` (refused).
    QCap,
    /// `z = k*d + d/2` and `z = k*d - d/2`: ties `2r = +-d` (so `t = 0`).
    TiePos,
    TieNeg,
    Rand,
}
/// The row denominator `d`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DClass {
    One,
    Pow2DMax,
    Pow2DMaxPlus1,
    Zero,
    Rand,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WitnessSpec {
    pub params: ParamsKind,
    pub z: ZClass,
    pub d: DClass,
    pub rows: usize,
    pub cpr: usize,
    pub seed: u64,
}
impl WitnessSpec {
    /// `None` when the params are not buildable (`attn_params` refusal).
    pub fn built_params(&self) -> Option<ReqParams> {
        self.params.params()
    }
    pub fn d_vec(&self) -> Vec<u128> {
        let bits = self.built_params().map_or(32, |p| p.d_max_bits);
        let mut r = Sm64(self.seed ^ 0xD);
        (0..self.rows)
            .map(|_| match self.d {
                DClass::One => 1,
                DClass::Pow2DMax => 1u128 << bits,
                DClass::Pow2DMaxPlus1 => (1u128 << bits) + 1,
                DClass::Zero => 0,
                DClass::Rand => 1 + (r.next_u64() as u128 % (1u128 << bits.min(63))),
            })
            .collect()
    }
    pub fn z_vec(&self) -> Vec<i128> {
        let h = ((P - 1) / 2) as i128;
        let bits = self.built_params().map_or(32, |p| p.d_max_bits);
        let q_bits = 63u32.saturating_sub(bits);
        let d = self.d_vec();
        let mut r = Sm64(self.seed ^ 0x2);
        let n = self.rows * self.cpr;
        (0..n)
            .map(|i| {
                let dd = d[i / self.cpr.max(1)].max(1) as i128;
                match self.z {
                    ZClass::Zero => 0,
                    ZClass::PlusOne => 1,
                    ZClass::MinusOne => -1,
                    ZClass::HalfP => h,
                    ZClass::MinusHalfP => -h,
                    ZClass::HalfPPlus1 => h + 1,
                    ZClass::MinusHalfPPlus1 => -(h + 1),
                    // d inside the i128 limits: the pin's `q * d` and `q.abs()` overflow there
                    ZClass::I128Min => i128::MIN + dd,
                    ZClass::I128Max => i128::MAX - dd,
                    ZClass::QCapMinus1 => ((1i128 << q_bits) - 1).saturating_mul(dd),
                    ZClass::QCap => (1i128 << q_bits).saturating_mul(dd),
                    ZClass::TiePos => 3 * dd + dd / 2,
                    ZClass::TieNeg => -(3 * dd) - dd / 2,
                    ZClass::Rand => (r.next_u64() as i128) - (1 << 62),
                }
            })
            .collect()
    }
}

/// H26: dishonest and honest lookup columns, `mu` with `c1 = 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LookupSpec {
    pub n_cols: usize,
    pub len: usize,
    pub col: Fill,
    pub mu_c1_zero: bool,
    pub seed: u64,
}
impl LookupSpec {
    pub fn cols(&self) -> Vec<Vec<B>> {
        (0..self.n_cols).map(|i| fill_b(self.col, self.len, self.seed.wrapping_add(i as u64))).collect()
    }
    pub fn mu(&self) -> E {
        let v = Sm64(self.seed ^ 0xA).next_e();
        e_of([v[0], if self.mu_c1_zero { 0 } else { v[1] }])
    }
}
/// H27 zero-check: `n` = 2 or 2^13, slot 5 live or dead, `nu0 = 0` or random.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZcSpec {
    pub n: usize,
    pub slot5_live: bool,
    pub nu0_zero: bool,
    pub seed: u64,
}
impl ZcSpec {
    pub fn tau(&self) -> Vec<E> {
        fill_e(Fill::Rand, self.n.trailing_zeros() as usize, self.seed)
    }
    pub fn nu(&self) -> Vec<E> {
        let mut v = fill_e(Fill::Rand, 10, self.seed ^ 0x77);
        if self.nu0_zero {
            v[0] = e_of([0, 0]);
        }
        v
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    Witness(WitnessSpec),
    Lookup(LookupSpec),
    ZeroCheck(ZcSpec),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub kind: Kind,
}

pub const PARAM_KINDS: [ParamsKind; 7] = [
    ParamsKind::Deployed,
    ParamsKind::Attn { cols: 128 },
    ParamsKind::Attn { cols: 1024 },
    ParamsKind::Attn { cols: 4096 },
    ParamsKind::RangeBits(10),
    ParamsKind::RangeBits(20),
    ParamsKind::DMaxBits(1),
];
pub const ALL_Z: [ZClass; 14] = [
    ZClass::Zero, ZClass::PlusOne, ZClass::MinusOne, ZClass::HalfP, ZClass::MinusHalfP, ZClass::HalfPPlus1, ZClass::MinusHalfPPlus1,
    ZClass::I128Min, ZClass::I128Max, ZClass::QCapMinus1, ZClass::QCap, ZClass::TiePos, ZClass::TieNeg, ZClass::Rand,
];
pub const ALL_D: [DClass; 5] = [DClass::One, DClass::Pow2DMax, DClass::Pow2DMaxPlus1, DClass::Zero, DClass::Rand];

pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    let mut kinds: Vec<ParamsKind> = PARAM_KINDS.to_vec();
    kinds.push(ParamsKind::DMaxBits(61));
    for pk in kinds {
        for z in ALL_Z {
            for d in ALL_D {
                for (rows, cpr) in [(1usize, 1usize), (3, 4)] {
                    if (rows, cpr) != (1, 1) && !matches!(d, DClass::Rand | DClass::One) {
                        continue;
                    }
                    let spec = WitnessSpec { params: pk, z, d, rows, cpr, seed: s };
                    out.push(Case { name: format!("a4/witness/{pk:?}/{z:?}/{d:?}/{rows}x{cpr}"), class: "witness", kind: Kind::Witness(spec) });
                }
            }
        }
    }
    for col in [Fill::PMinus1, Fill::Const(1 << 63), Fill::Const(1 << 32), Fill::Rand, Fill::Zero] {
        for mu_c1_zero in [false, true] {
            for (n_cols, len) in [(1usize, 2usize), (4, 257), (10, 4096)] {
                let spec = LookupSpec { n_cols, len, col, mu_c1_zero, seed: s };
                out.push(Case { name: format!("a4/lookup/{}/{}x{len}/mu{}", fill_name(col), n_cols, mu_c1_zero as u8), class: "lookup", kind: Kind::Lookup(spec) });
            }
        }
    }
    for n in [2usize, 4, 1 << 13] {
        for slot5_live in [false, true] {
            for nu0_zero in [false, true] {
                let spec = ZcSpec { n, slot5_live, nu0_zero, seed: s };
                out.push(Case { name: format!("a4/zerocheck/n{n}/slot5{}/nu0z{}", slot5_live as u8, nu0_zero as u8), class: "zerocheck", kind: Kind::ZeroCheck(spec) });
            }
        }
    }
    out
}

/// Box only: the zero-check at 2^20.
pub fn big_cases() -> Vec<Case> {
    [false, true]
        .iter()
        .map(|&l| Case {
            name: format!("a4/zerocheck/n{}/slot5{}", 1 << 20, l as u8),
            class: "zerocheck",
            kind: Kind::ZeroCheck(ZcSpec { n: 1 << 20, slot5_live: l, nu0_zero: false, seed: SEEDS[0] }),
        })
        .collect()
}

#[cfg(test)]
mod selftest {
    use super::*;
    use zkml_reduction::committed_requant::build_witness;

    #[test]
    fn non_empty_deterministic_unique() {
        let c = cases();
        assert!(c.len() > 600, "{}", c.len());
        assert_eq!(c, cases());
        let names: Vec<String> = c.iter().map(|x| x.name.clone()).collect();
        assert!(first_dup(&names).is_none(), "{:?}", first_dup(&names));
        assert!(!big_cases().is_empty());
    }

    #[test]
    fn params_are_the_pin_params() {
        assert_eq!(ParamsKind::Deployed.params().unwrap(), DEPLOYED);
        for cols in [128usize, 1024, 4096] {
            let p = ParamsKind::Attn { cols }.params().expect("attn params");
            assert!(argument_supported(&p), "{p:?}");
        }
        assert_eq!(ParamsKind::RangeBits(20).params().unwrap().range_bits, 20);
        assert_eq!(ParamsKind::DMaxBits(1).params().unwrap().d_max_bits, 1);
    }

    #[test]
    fn the_pin_builds_or_refuses_across_the_classes() {
        let (mut some, mut none) = (0, 0);
        let mut by_z: std::collections::HashMap<String, (usize, usize)> = Default::default();
        for x in cases() {
            let Kind::Witness(w) = &x.kind else { continue };
            let Some(p) = w.built_params() else { continue };
            let (z, d) = (w.z_vec(), w.d_vec());
            assert_eq!((z.len(), d.len()), (w.rows * w.cpr, w.rows));
            // the pin's `build_witness` never panics on these (it returns None); a panic here is a bad case
            let got = build_witness(&p, &z, &d, w.cpr);
            let e = by_z.entry(format!("{:?}", w.z)).or_default();
            if got.is_some() { some += 1; e.0 += 1 } else { none += 1; e.1 += 1 }
        }
        eprintln!("A4_OUTCOMES {by_z:?}");
        assert!(some > 50 && none > 50, "some {some} none {none}");
        let get = |k: &str| by_z.get(k).copied().unwrap_or((0, 0));
        assert!(get("Zero").0 > 0, "z = 0 builds for some d");
        assert!(get("I128Min").1 > 0 && get("I128Min").0 == 0, "i128::MIN is refused: {:?}", get("I128Min"));
        assert!(get("QCap").1 > 0 && get("QCap").0 == 0, "|q| = 2^q_bits is refused: {:?}", get("QCap"));
        assert!(get("QCapMinus1").0 > 0, "|q| = 2^q_bits - 1 builds: {:?}", get("QCapMinus1"));
    }

    #[test]
    fn lookup_and_zero_check_shapes() {
        let c = cases();
        let ls: Vec<&LookupSpec> = c.iter().filter_map(|x| if let Kind::Lookup(s) = &x.kind { Some(s) } else { None }).collect();
        assert!(ls.iter().any(|s| s.mu_c1_zero && raw_e(s.mu())[1] == 0) && ls.iter().any(|s| !s.mu_c1_zero));
        assert!(ls.iter().any(|s| s.col == Fill::PMinus1) && ls.iter().any(|s| s.col == Fill::Const(1 << 63)));
        assert!(ls.iter().all(|s| s.cols().len() == s.n_cols && s.cols().iter().all(|v| v.len() == s.len)));
        let zs: Vec<&ZcSpec> = c.iter().filter_map(|x| if let Kind::ZeroCheck(s) = &x.kind { Some(s) } else { None }).collect();
        for n in [2usize, 1 << 13] {
            assert!(zs.iter().any(|s| s.n == n));
        }
        assert!(zs.iter().any(|s| s.slot5_live) && zs.iter().any(|s| !s.slot5_live) && zs.iter().any(|s| s.nu0_zero));
        assert_eq!(raw_e(ZcSpec { n: 4, slot5_live: true, nu0_zero: true, seed: 1 }.nu()[0]), [0, 0]);
        assert_eq!(ZcSpec { n: 1 << 13, slot5_live: true, nu0_zero: false, seed: 1 }.tau().len(), 13);
    }
}
