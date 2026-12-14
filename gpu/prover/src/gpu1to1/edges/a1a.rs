//! A1a edge set: the wide-exp witness `build_witness(p, tab, s_max, rho)`.
//! Hook H16. Oracle: the pin `build_witness`
//! (`zkml-reduction/src/committed_wide_exp.rs:2631`); the self-test runs it on
//! every `Small` case and checks that `expect_some()` is what the pin returns.
//! Table contents are `TabExp::new(cfg)` unless `table()` returns a synthetic
//! `t`.
#![allow(dead_code)]
use super::*;
use crate::committed_wide_exp::{block_mask_column, hi_bits, live_delta_bits, rho_span_bits, WexpParams};
use crate::wide_exp::WideExpConfig;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CfgKind {
    /// `SMALL` of `committed_wide_exp/tests.rs:13` (live 9): a table you can enumerate.
    Small,
    /// `attn_exp_cfg(6)` (live 25, hib 19): the production head dim.
    Attn6,
}
impl CfgKind {
    pub fn cfg(self) -> WideExpConfig {
        match self {
            CfgKind::Small => WideExpConfig { digit_bits: 4, num_digits: 4, frac_bits: 6, out_frac_bits: 8 },
            CfgKind::Attn6 => zkml_reduction::stark::layer_ext::attn_exp_cfg(6),
        }
    }
    pub fn n_dim_vars(self) -> usize {
        match self {
            CfgKind::Small => 4,
            CfgKind::Attn6 => 6,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskKind {
    /// A site with no mask.
    NoMask,
    /// `Some(0)`.
    Zero,
    /// `Some(2^n_row_vars)`.
    Full,
}
impl MaskKind {
    pub fn mask(self, n_row_vars: usize) -> Option<usize> {
        match self {
            MaskKind::NoMask => None,
            MaskKind::Zero => Some(0),
            MaskKind::Full => Some(1 << n_row_vars),
        }
    }
}

/// The residual classes injected at some positions (the final `u = rho + mm * 2^span`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UClass {
    /// Small non-negative residuals only.
    Plain,
    /// `u = 0`.
    Zero,
    /// `u = 2^live - 1` (the last live entry, `hi = 0`).
    LiveMax,
    /// `u = 2^live` (unmasked `hi = 1`: an inverse at an unmasked position).
    HiOne,
    /// `u = 2^(live + hib) - 1` (masked `hm = 2^hib`, the last table entry).
    Top,
    /// All of the above in turn, and a random in-range `u`.
    Mixed,
}
/// What makes the pin return `None`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    None,
    /// `u = -1`.
    UNeg1,
    /// `u = 2^(live + hib)`.
    UOver,
    /// Row 0 has no causal zero.
    NoCausalZero,
    /// Row 0's only zero residual is at a masked position.
    ZeroOnlyMasked,
    /// `s_max[0]` is not an exact dyadic.
    NonDyadicSmax,
    /// A row's `denom` passes `u64::MAX` (needs the `SynthOverflow` table).
    DenomOverflow,
}
/// Where the causal zero (`att`) of each row is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZeroAt {
    Col0,
    LastCausal,
    /// Several zeros: only the first counts.
    Several,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TabKind {
    /// `TabExp::new(cfg)`.
    Real,
    /// Entries `>= p` (a canonical reduce): `Small` only, with every unmasked non-zero residual
    /// in the dead half (`hi >= 1`) so no row sum passes `u64::MAX`.
    SynthGeP,
    /// Every entry `u64::MAX`: any row with two live-zero positions passes `u64::MAX`.
    SynthOverflow,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WexpSpec {
    pub n_row_vars: usize,
    pub n_col_vars: usize,
    pub mask: MaskKind,
    pub cfg: CfgKind,
    pub u: UClass,
    pub zero_at: ZeroAt,
    pub refusal: Refusal,
    pub tab: TabKind,
    pub seed: u64,
}

impl WexpSpec {
    pub fn params(&self) -> WexpParams {
        WexpParams {
            n_row_vars: self.n_row_vars,
            n_col_vars: self.n_col_vars,
            mask: self.mask.mask(self.n_row_vars),
            n_dim_vars: self.cfg.n_dim_vars(),
            cfg: self.cfg.cfg(),
        }
    }
    pub fn rows(&self) -> usize {
        1 << self.n_row_vars
    }
    pub fn cols(&self) -> usize {
        1 << self.n_col_vars
    }
    pub fn live_bits(&self) -> u32 {
        live_delta_bits(&self.cfg.cfg()).unwrap_or(0)
    }
    pub fn span(&self) -> u32 {
        rho_span_bits(self.cfg.n_dim_vars(), self.cfg.cfg().frac_bits)
    }
    pub fn hib(&self) -> u32 {
        hi_bits(self.live_bits(), self.span()).unwrap_or(0)
    }
    /// The synthetic exp table (length `2^live`), or `None` for `TabExp::new(cfg)`. Build the
    /// `TabExp` with its pub fields: `TabExp { cfg, live_bits, t }`.
    pub fn table(&self) -> Option<Vec<u64>> {
        let n = 1usize << self.live_bits();
        match self.tab {
            TabKind::Real => None,
            TabKind::SynthGeP => Some((0..n as u64).map(|d| if d == 0 { 5 } else { P + d }).collect()),
            TabKind::SynthOverflow => Some(vec![u64::MAX; n]),
        }
    }
    /// The `rows * cols` residuals.
    pub fn rho(&self) -> Vec<i64> {
        let (rows, cols) = (self.rows(), self.cols());
        let p = self.params();
        let mm = block_mask_column(&p);
        let masked = |r: usize, c: usize| mm[r * cols + c] != b_of(0);
        let (live, hib, off) = (self.live_bits(), self.hib(), 1i64 << self.span());
        let mut rng = Sm64(self.seed ^ ((rows * cols) as u64));
        let high_base = self.tab == TabKind::SynthGeP;
        let mut rho = vec![0i64; rows * cols];
        let mut zero_cols: Vec<Vec<usize>> = vec![vec![]; rows];
        for r in 0..rows {
            let um: Vec<usize> = (0..cols).filter(|&c| !masked(r, c)).collect();
            // base: positive residuals (never zero); the dead half for the synthetic-table case
            for c in 0..cols {
                let small = 1 + (rng.below(1 << 10)) as i64;
                rho[r * cols + c] = if high_base && !masked(r, c) { (1i64 << live) + small } else { small };
            }
            let zs: Vec<usize> = match self.zero_at {
                ZeroAt::Col0 => vec![0],
                ZeroAt::LastCausal => vec![*um.last().unwrap_or(&0)],
                ZeroAt::Several => um.iter().copied().step_by(2).take(3).collect(),
            };
            for &c in &zs {
                rho[r * cols + c] = 0;
            }
            zero_cols[r] = zs;
        }
        // injected u classes at positions (c + r) % 5 == 3, off the zero columns
        let top = (1i64 << (live + hib)) - 1;
        let classes = [0i64, (1 << live) - 1, 1 << live, top];
        let mut k = 0usize;
        for r in 0..rows {
            for c in 0..cols {
                if (c + r) % 5 != 3 || zero_cols[r].contains(&c) {
                    continue;
                }
                let u = match self.u {
                    UClass::Plain => continue,
                    UClass::Zero => 0,
                    UClass::LiveMax => classes[1],
                    UClass::HiOne => classes[2],
                    UClass::Top => top,
                    UClass::Mixed => {
                        k += 1;
                        if k % 5 == 0 { rng.below(top as u64 + 1) as i64 } else { classes[k % 4] }
                    }
                };
                // the synthetic-table case needs every unmasked residual to stay out of the live half
                if high_base && !masked(r, c) && u < (1 << live) && u != 0 {
                    continue;
                }
                rho[r * cols + c] = u - if masked(r, c) { off } else { 0 };
            }
        }
        // refusals act on row 0
        let um0: Vec<usize> = (0..cols).filter(|&c| !masked(0, c)).collect();
        let m0: Vec<usize> = (0..cols).filter(|&c| masked(0, c)).collect();
        let last_um = *um0.last().unwrap_or(&0);
        match self.refusal {
            Refusal::None | Refusal::NonDyadicSmax | Refusal::DenomOverflow => {}
            Refusal::UNeg1 => rho[last_um] = if masked(0, last_um) { -1 - off } else { -1 },
            Refusal::UOver => rho[last_um] = (1i64 << (live + hib)) - if masked(0, last_um) { off } else { 0 },
            Refusal::NoCausalZero => {
                for &c in &um0 {
                    if rho[c] == 0 {
                        rho[c] = 1;
                    }
                }
            }
            Refusal::ZeroOnlyMasked => {
                for &c in &um0 {
                    if rho[c] == 0 {
                        rho[c] = 1;
                    }
                }
                if let Some(&c) = m0.first() {
                    rho[c] = -off; // u = 0 at a masked position
                }
            }
        }
        rho
    }
    /// The row maxima as field elements (`x = v / 2^frac`); one is non-dyadic for `NonDyadicSmax`.
    pub fn s_max(&self) -> Vec<B> {
        use ark_ff::Field;
        let rows = self.rows();
        let frac = self.cfg.cfg().frac_bits;
        let inv2f = b_of(1u64 << frac).inverse().unwrap_or_else(|| b_of(1));
        let mut rng = Sm64(self.seed ^ 0x5A);
        let mut v: Vec<B> = (0..rows)
            .map(|_| {
                let mag = rng.below(1 << 20) as i64 - (1 << 19);
                let x = b_of(mag.unsigned_abs()) * inv2f;
                if mag < 0 { -x } else { x }
            })
            .collect();
        if self.refusal == Refusal::NonDyadicSmax {
            v[0] = b_of(3).inverse().unwrap_or_else(|| b_of(1));
        }
        v
    }
    /// Must the pin return `Some`?
    pub fn expect_some(&self) -> bool {
        self.refusal == Refusal::None
    }
}

/// The inverse table: every `hm` in `0..=2^hib` for hib 9 and 19; 0 maps to 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HinvSpec {
    pub hib: u32,
}
impl HinvSpec {
    pub fn values(&self) -> Vec<u64> {
        (0..=(1u64 << self.hib)).collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    Witness(WexpSpec),
    Hinv(HinvSpec),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub kind: Kind,
}

/// Item 1: shapes `(nrv, ncv)`.
pub const SHAPES: [(usize, usize); 6] = [(1, 1), (2, 3), (4, 4), (4, 5), (5, 6), (6, 7)];
/// One shape at `n >= 2^20` (a box case).
pub const SHAPE_BIG: (usize, usize) = (10, 10);

fn w(nrv: usize, ncv: usize, mask: MaskKind, cfg: CfgKind, u: UClass, zero_at: ZeroAt, refusal: Refusal, tab: TabKind) -> WexpSpec {
    WexpSpec { n_row_vars: nrv, n_col_vars: ncv, mask, cfg, u, zero_at, refusal, tab, seed: SEEDS[0] }
}

fn nm(x: &WexpSpec) -> String {
    format!(
        "a1a/{:?}/{}x{}/{:?}/{:?}/{:?}/{:?}/{:?}",
        x.cfg, x.n_row_vars, x.n_col_vars, x.mask, x.u, x.zero_at, x.refusal, x.tab
    )
}

fn push(out: &mut Vec<Case>, x: WexpSpec) {
    let name = nm(&x);
    if !out.iter().any(|c| c.name == name) {
        out.push(Case { name, class: "witness", kind: Kind::Witness(x) });
    }
}

pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    let masks = [MaskKind::NoMask, MaskKind::Zero, MaskKind::Full];
    // shapes x masks x configs: the plain witness and the mixed residual classes
    for &(nrv, ncv) in SHAPES.iter() {
        for &mask in &masks {
            for cfg in [CfgKind::Small, CfgKind::Attn6] {
                push(&mut out, w(nrv, ncv, mask, cfg, UClass::Plain, ZeroAt::Col0, Refusal::None, TabKind::Real));
                push(&mut out, w(nrv, ncv, mask, cfg, UClass::Mixed, ZeroAt::LastCausal, Refusal::None, TabKind::Real));
            }
        }
    }
    // each u class, and where the zero is
    for &(nrv, ncv) in &[(2usize, 3usize), (4, 5), (6, 7)] {
        for &mask in &masks {
            for cfg in [CfgKind::Small, CfgKind::Attn6] {
                for u in [UClass::Zero, UClass::LiveMax, UClass::HiOne, UClass::Top] {
                    push(&mut out, w(nrv, ncv, mask, cfg, u, ZeroAt::Col0, Refusal::None, TabKind::Real));
                }
                for z in [ZeroAt::Col0, ZeroAt::LastCausal, ZeroAt::Several] {
                    push(&mut out, w(nrv, ncv, mask, cfg, UClass::Plain, z, Refusal::None, TabKind::Real));
                }
            }
        }
    }
    // refusals (the pin returns None)
    for &(nrv, ncv) in &[(1usize, 1usize), (2, 3), (4, 5)] {
        for &mask in &masks {
            for cfg in [CfgKind::Small, CfgKind::Attn6] {
                for r in [Refusal::UNeg1, Refusal::UOver, Refusal::NoCausalZero, Refusal::ZeroOnlyMasked, Refusal::NonDyadicSmax] {
                    push(&mut out, w(nrv, ncv, mask, cfg, UClass::Plain, ZeroAt::Col0, r, TabKind::Real));
                }
            }
        }
    }
    // a synthetic table with entries >= p, and a row sum past u64::MAX
    for &(nrv, ncv) in &[(1usize, 1usize), (2, 3), (4, 5)] {
        for &mask in &masks {
            push(&mut out, w(nrv, ncv, mask, CfgKind::Small, UClass::Zero, ZeroAt::Col0, Refusal::None, TabKind::SynthGeP));
            push(&mut out, w(nrv, ncv, mask, CfgKind::Small, UClass::Plain, ZeroAt::Several, Refusal::DenomOverflow, TabKind::SynthOverflow));
        }
    }
    // the inverse table
    for hib in [9u32, 19] {
        out.push(Case { name: format!("a1a/hinv/hib{hib}"), class: "hinv", kind: Kind::Hinv(HinvSpec { hib }) });
    }
    out
}

/// Box only: one shape with `n >= 2^20`.
pub fn big_cases() -> Vec<Case> {
    let mut out = Vec::new();
    for mask in [MaskKind::Zero, MaskKind::Full] {
        for cfg in [CfgKind::Small, CfgKind::Attn6] {
            for u in [UClass::Plain, UClass::Mixed] {
                push(&mut out, w(SHAPE_BIG.0, SHAPE_BIG.1, mask, cfg, u, ZeroAt::LastCausal, Refusal::None, TabKind::Real));
            }
        }
    }
    out
}

#[cfg(test)]
mod selftest {
    use super::*;
    use crate::committed_wide_exp::{build_witness, TabExp};

    #[test]
    fn non_empty_deterministic_unique() {
        let c = cases();
        assert!(c.len() > 200, "{}", c.len());
        assert_eq!(c, cases());
        let names: Vec<String> = c.iter().map(|x| x.name.clone()).collect();
        assert!(first_dup(&names).is_none(), "{:?}", first_dup(&names));
        let b = big_cases();
        assert!(!b.is_empty() && b.iter().all(|x| matches!(&x.kind, Kind::Witness(s) if s.n_row_vars + s.n_col_vars >= 20)));
        assert!(c.iter().all(|x| !matches!(&x.kind, Kind::Witness(s) if s.n_row_vars + s.n_col_vars >= 20)));
    }

    #[test]
    fn config_facts() {
        let a = WexpSpec { n_row_vars: 1, n_col_vars: 1, mask: MaskKind::NoMask, cfg: CfgKind::Attn6, u: UClass::Plain, zero_at: ZeroAt::Col0, refusal: Refusal::None, tab: TabKind::Real, seed: 1 };
        assert_eq!((a.live_bits(), a.span(), a.hib()), (25, 43, 19));
        let s = WexpSpec { cfg: CfgKind::Small, ..a };
        assert_eq!(s.live_bits(), 9);
        assert!(s.hib() >= 1 && s.live_bits() + s.hib() == s.span() + 1);
        assert_eq!(MaskKind::Zero.mask(3), Some(0));
        assert_eq!(MaskKind::Full.mask(3), Some(8));
        assert_eq!(MaskKind::NoMask.mask(3), None);
    }

    #[test]
    fn covers_the_brief_items() {
        let c = cases();
        let ws: Vec<&WexpSpec> = c.iter().filter_map(|x| if let Kind::Witness(s) = &x.kind { Some(s) } else { None }).collect();
        for sh in SHAPES {
            assert!(ws.iter().any(|s| (s.n_row_vars, s.n_col_vars) == sh), "{sh:?}");
        }
        for m in [MaskKind::NoMask, MaskKind::Zero, MaskKind::Full] {
            assert!(ws.iter().any(|s| s.mask == m));
        }
        for u in [UClass::Zero, UClass::LiveMax, UClass::HiOne, UClass::Top, UClass::Mixed] {
            assert!(ws.iter().any(|s| s.u == u), "{u:?}");
        }
        for r in [Refusal::UNeg1, Refusal::UOver, Refusal::NoCausalZero, Refusal::ZeroOnlyMasked, Refusal::NonDyadicSmax, Refusal::DenomOverflow] {
            assert!(ws.iter().any(|s| s.refusal == r), "{r:?}");
        }
        for z in [ZeroAt::Col0, ZeroAt::LastCausal, ZeroAt::Several] {
            assert!(ws.iter().any(|s| s.zero_at == z));
        }
        assert!(ws.iter().any(|s| s.cfg == CfgKind::Small) && ws.iter().any(|s| s.cfg == CfgKind::Attn6));
        assert!(ws.iter().any(|s| s.tab == TabKind::SynthGeP) && ws.iter().any(|s| s.tab == TabKind::SynthOverflow));
        assert!(c.iter().any(|x| matches!(&x.kind, Kind::Hinv(h) if h.hib == 9)) && c.iter().any(|x| matches!(&x.kind, Kind::Hinv(h) if h.hib == 19)));
        assert_eq!(HinvSpec { hib: 9 }.values().len(), 513);
        assert_eq!(*HinvSpec { hib: 19 }.values().last().unwrap(), 1 << 19);
    }

    #[test]
    fn the_pin_agrees_with_expect_some_on_every_small_case() {
        let c = cases();
        let mut some = 0;
        let mut none = 0;
        let real = TabExp::new(CfgKind::Small.cfg()).unwrap();
        for x in &c {
            let Kind::Witness(s) = &x.kind else { continue };
            if s.cfg != CfgKind::Small {
                continue;
            }
            let p = s.params();
            let rho = s.rho();
            let sm = s.s_max();
            assert_eq!((rho.len(), sm.len()), (s.rows() * s.cols(), s.rows()), "{}", x.name);
            let synth;
            let tab: &TabExp = match s.table() {
                None => &real,
                Some(t) => {
                    assert_eq!(t.len(), 1usize << s.live_bits());
                    synth = TabExp { cfg: s.cfg.cfg(), live_bits: s.live_bits(), t };
                    &synth
                }
            };
            let got = build_witness(&p, tab, &sm, &rho);
            assert_eq!(got.is_some(), s.expect_some(), "{}", x.name);
            if got.is_some() { some += 1 } else { none += 1 }
        }
        assert!(some > 40 && none > 20, "some {some} none {none}");
    }

    #[test]
    fn injected_classes_reach_the_pin_u_values() {
        // Attn6 has no cheap table here: check the u values the spec writes, from rho and the mask.
        let c = cases();
        for x in &c {
            let Kind::Witness(s) = &x.kind else { continue };
            if s.cfg != CfgKind::Attn6 || s.refusal != Refusal::None || s.tab != TabKind::Real {
                continue;
            }
            let p = s.params();
            let mm = block_mask_column(&p);
            let rho = s.rho();
            let (live, hib, off) = (s.live_bits(), s.hib(), s.span());
            let lim = 1i128 << (live + hib);
            let us: Vec<i128> = (0..rho.len()).map(|i| rho[i] as i128 + if mm[i] != b_of(0) { 1i128 << off } else { 0 }).collect();
            assert!(us.iter().all(|&u| (0..lim).contains(&u)), "{}: a valid case holds an out-of-range u", x.name);
            match s.u {
                UClass::LiveMax => assert!(us.contains(&((1i128 << live) - 1)) || us.len() < 6, "{}", x.name),
                UClass::HiOne => assert!(us.contains(&(1i128 << live)) || us.len() < 6, "{}", x.name),
                UClass::Top => assert!(us.contains(&(lim - 1)) || us.len() < 6, "{}", x.name),
                _ => {}
            }
        }
        // the refusal u values really sit outside the range
        let r = |refusal| WexpSpec { n_row_vars: 2, n_col_vars: 3, mask: MaskKind::NoMask, cfg: CfgKind::Attn6, u: UClass::Plain, zero_at: ZeroAt::Col0, refusal, tab: TabKind::Real, seed: 1 };
        let lim = 1i128 << (25 + 19);
        assert!(r(Refusal::UNeg1).rho().iter().any(|&u| u == -1));
        assert!(r(Refusal::UOver).rho().iter().any(|&u| u as i128 == lim));
        assert!(!r(Refusal::None).rho().iter().any(|&u| u < 0 || u as i128 >= lim));
    }

    #[test]
    fn synthetic_tables_are_what_they_say() {
        let s = WexpSpec { n_row_vars: 1, n_col_vars: 1, mask: MaskKind::NoMask, cfg: CfgKind::Small, u: UClass::Zero, zero_at: ZeroAt::Col0, refusal: Refusal::None, tab: TabKind::SynthGeP, seed: 1 };
        let t = s.table().unwrap();
        assert!(t.iter().skip(1).all(|&e| e >= P) && t[0] < P);
        let o = WexpSpec { tab: TabKind::SynthOverflow, ..s };
        assert!(o.table().unwrap().iter().all(|&e| e == u64::MAX));
        assert!(WexpSpec { tab: TabKind::Real, ..s }.table().is_none());
        // the s_max column is exact dyadic except in the refusal case
        let ok = s.s_max();
        for m in &ok {
            assert!(crate::wide::decompose_exact_dyadic::<B>(*m, s.cfg.cfg().frac_bits, 60).is_some());
        }
        let bad = WexpSpec { refusal: Refusal::NonDyadicSmax, ..s }.s_max();
        assert!(crate::wide::decompose_exact_dyadic::<B>(bad[0], s.cfg.cfg().frac_bits, 60).is_none());
    }
}
