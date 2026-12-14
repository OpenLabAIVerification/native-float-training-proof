//! A1C edge set: the wide-exp data commit (H20, fused and as-built) and the
//! stacked zero-check round 0 (H21). The test-only fault classes (forced
//! `DevErr` after the pad draw, `fused_sm_message_dev` live or `Unimplemented`)
//! are test modes, not data. Oracles: the commit case is staged by the pin
//! `stage_wexp_block` (the self-test checks the shape of the staged block); the
//! zero-check is the pin `zc_rows` + `prove3_ext_stacked` on a prior transcript
//! (`run_pin`), which gives the sum, the proof, the point, the final `f` and
//! `g` and the digest. `hide_col = private && acts` (`fused_col_hides`);
//! `(private = false, acts = true)` is the same as `(false, false)` and is kept
//! as its own name.
#![allow(dead_code)]
use super::a1a::MaskKind;
use super::a1b::Cfg;
use super::*;
use ark_ff::Field;
use zkml_reduction::committed_wide_exp::{
    block_mask_column, build_witness, TabExp, WexpParams, WexpWitness, N_COLS, N_SM_COLS,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColKind {
    Rand,
    Zero,
    PMinus1,
    /// The pin `build_witness` of a block with one causal zero per row.
    Real,
}
impl ColKind {
    fn tag(self) -> &'static str {
        match self {
            ColKind::Rand => "rand",
            ColKind::Zero => "zero",
            ColKind::PMinus1 => "pm1",
            ColKind::Real => "real",
        }
    }
    fn fill(self) -> Fill {
        match self {
            ColKind::Zero => Fill::Zero,
            ColKind::PMinus1 => Fill::PMinus1,
            _ => Fill::Rand,
        }
    }
}

pub fn params_of(nrv: usize, ncv: usize, mask: MaskKind) -> WexpParams {
    WexpParams { n_row_vars: nrv, n_col_vars: ncv, mask: mask.mask(nrv), n_dim_vars: 0, cfg: Cfg::Small.cfg() }
}

fn smax_b(v: i64, frac: u32) -> B {
    let x = b_of(v.unsigned_abs()) * b_of(1u64 << frac).inverse().unwrap_or_else(|| b_of(1));
    if v < 0 { -x } else { x }
}

/// A block through the pin `build_witness`: `rho = 0` at column 0 (and at every masked position),
/// small non-negative `rho` elsewhere, `s_max` an exact dyadic that differs per row.
pub fn real_block(p: &WexpParams, seed: u64) -> Option<WexpWitness> {
    let (rows, cols) = (p.rows(), p.cols());
    let mm = block_mask_column(p);
    let mut r = Sm64(seed ^ 0x8EA1);
    let mut rho = vec![0i64; rows * cols];
    for i in 0..rows * cols {
        let masked = mm[i] != b_of(0);
        if !masked && i % cols != 0 {
            rho[i] = r.below(1 << 8) as i64;
        }
    }
    let s_max: Vec<B> = (0..rows).map(|k| smax_b(k as i64 * 3 - 5, p.cfg.frac_bits)).collect();
    build_witness(p, Cfg::Small.tab(), &s_max, &rho)
}

// ---- data commit (H20) ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CommitSpec {
    pub n_row_vars: usize,
    pub n_col_vars: usize,
    pub mask: MaskKind,
    /// `ZKML_WEXP_FUSED`: the fused block (`hook_data_commit_fused`) or the as-built one (`_cols`).
    pub fused: bool,
    pub private: bool,
    pub acts: bool,
    pub col: ColKind,
    pub seed: u64,
}
impl CommitSpec {
    pub fn name(&self) -> String {
        format!(
            "a1c/commit/{}x{}/{:?}/{}/priv{}/acts{}/{}",
            self.n_row_vars,
            self.n_col_vars,
            self.mask,
            if self.fused { "fused" } else { "cols" },
            self.private as u8,
            self.acts as u8,
            self.col.tag()
        )
    }
    pub fn params(&self) -> WexpParams {
        params_of(self.n_row_vars, self.n_col_vars, self.mask)
    }
    /// `fused_col_hides(private, acts)`, spelled out (the pin function reads a global).
    pub fn hide_col(&self) -> bool {
        self.private && self.acts
    }
    pub fn cnv(&self) -> usize {
        zkml_reduction::committed_wide_exp::fused_col_n_vars_at(&self.params(), self.hide_col())
    }
    pub fn sm_nv(&self) -> usize {
        zkml_reduction::committed_wide_exp::sm_n_vars(self.n_row_vars, self.private)
    }
    pub fn snv(&self) -> usize {
        zkml_reduction::committed_wide_exp::fused_sm_n_vars(self.n_row_vars, self.private)
    }
    /// `None` only for a `Real` block the pin refuses (none of the listed shapes).
    pub fn witness(&self) -> Option<WexpWitness> {
        let p = self.params();
        if self.col == ColKind::Real {
            return real_block(&p, self.seed);
        }
        let (n, rows) = (1usize << p.n_vars(), p.rows());
        let f = self.col.fill();
        Some(WexpWitness {
            cols: (0..N_COLS).map(|j| fill_b(f, n, self.seed ^ ((j as u64) << 8))).collect(),
            mm: block_mask_column(&p),
            sm: (0..N_SM_COLS).map(|j| fill_b(f, rows, self.seed ^ 0x5500 ^ j as u64)).collect(),
            denom: vec![0; rows],
        })
    }
    pub fn big(&self) -> bool {
        self.n_row_vars + self.n_col_vars > 16
    }
}

/// `(nrv, ncv)`: (1,1), (2,3), (4,4), (4,5), (6,7), (9,10); the last is box
/// only.
pub const COMMIT_SHAPES: [(usize, usize); 6] = [(1, 1), (2, 3), (4, 4), (4, 5), (6, 7), (9, 10)];

pub fn commit_cases() -> Vec<CommitSpec> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    for (nrv, ncv) in COMMIT_SHAPES {
        if nrv + ncv > 16 {
            continue;
        }
        for fused in [true, false] {
            for (private, acts) in [(false, false), (true, false), (true, true), (false, true)] {
                // `acts` needs the fusion
                if !fused && acts {
                    continue;
                }
                for mask in [MaskKind::NoMask, MaskKind::Full] {
                    // mask `Zero` is run on two shapes below
                    for col in [ColKind::Rand, ColKind::Zero, ColKind::PMinus1, ColKind::Real] {
                        if (nrv + ncv > 9) && !matches!(col, ColKind::Rand | ColKind::Real) {
                            continue;
                        }
                        out.push(CommitSpec { n_row_vars: nrv, n_col_vars: ncv, mask, fused, private, acts, col, seed: s });
                    }
                }
            }
        }
    }
    // mask Some(0) on two shapes
    for (nrv, ncv) in [(1usize, 1usize), (4, 4)] {
        for fused in [true, false] {
            out.push(CommitSpec { n_row_vars: nrv, n_col_vars: ncv, mask: MaskKind::Zero, fused, private: true, acts: fused, col: ColKind::Real, seed: s });
        }
    }
    out
}
pub fn commit_big_cases() -> Vec<CommitSpec> {
    let (nrv, ncv) = (9, 10);
    let mut out = Vec::new();
    for fused in [true, false] {
        for (private, acts) in [(false, false), (true, false), (true, true)] {
            if !fused && acts {
                continue;
            }
            for col in [ColKind::Rand, ColKind::Real] {
                out.push(CommitSpec { n_row_vars: nrv, n_col_vars: ncv, mask: MaskKind::Full, fused, private, acts, col, seed: SEEDS[0] });
            }
        }
    }
    out
}

// ---- zero-check (H21) ----

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MmKind {
    /// No mask (`mm` all 0).
    Zero,
    /// `mm` all 1 (a column vector of ones).
    One,
    /// The causal mask of `block_mask_column`.
    Causal,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nu0 {
    Zero,
    One,
    Rand,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TauKind {
    Rand,
    /// Coordinates alternate 0 and 1 (a boolean point).
    ZeroOne,
    /// `c1 = 0` everywhere.
    Base,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Live {
    /// `tab.live_bits = 0` (`live_shift = 1`).
    Zero,
    /// The small-table reference value.
    Ref,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZcSpec {
    pub n_row_vars: usize,
    pub n_col_vars: usize,
    pub mm: MmKind,
    pub nu0: Nu0,
    pub tau: TauKind,
    pub col: ColKind,
    pub live: Live,
    pub seed: u64,
}
impl ZcSpec {
    pub fn name(&self) -> String {
        format!(
            "a1c/zc/{}x{}/mm{:?}/nu{:?}/tau{:?}/{}/live{:?}",
            self.n_row_vars,
            self.n_col_vars,
            self.mm,
            self.nu0,
            self.tau,
            self.col.tag(),
            self.live
        )
    }
    pub fn n_vars(&self) -> usize {
        self.n_row_vars + self.n_col_vars
    }
    /// The element count `rows * cols`, the `n` of the hook.
    pub fn n(&self) -> usize {
        1usize << self.n_vars()
    }
    pub fn params(&self) -> WexpParams {
        params_of(self.n_row_vars, self.n_col_vars, if self.mm == MmKind::Causal { MaskKind::Full } else { MaskKind::NoMask })
    }
    /// `TabExp` for the zero-check: only `live_bits` is read (`live_shift`).
    pub fn tab(&self) -> TabExp {
        let live_bits = match self.live {
            Live::Zero => 0,
            Live::Ref => Cfg::Small.tab().live_bits,
        };
        TabExp { cfg: Cfg::Small.cfg(), live_bits, t: vec![] }
    }
    pub fn nu(&self) -> [E; 8] {
        let nu0 = match self.nu0 {
            Nu0::Zero => e_of([0, 0]),
            Nu0::One => e_of([1, 0]),
            Nu0::Rand => e_of(Sm64(self.seed ^ 0x90).next_e()),
        };
        let mut nu = [e_of([1, 0]); 8];
        for k in 1..8 {
            nu[k] = nu[k - 1] * nu0;
        }
        nu
    }
    pub fn tau(&self) -> Vec<E> {
        let mut r = Sm64(self.seed ^ 0x7A);
        (0..self.n_vars())
            .map(|i| match self.tau {
                TauKind::Rand => e_of(r.next_e()),
                TauKind::ZeroOne => e_of([(i % 2) as u64, 0]),
                TauKind::Base => e_of([r.next_b(), 0]),
            })
            .collect()
    }
    /// `(cols, mm)`: seven columns and the mask, each of length `n`.
    pub fn witness(&self) -> Option<(Vec<Vec<B>>, Vec<B>)> {
        let n = self.n();
        let mm = match self.mm {
            MmKind::Zero => vec![b_of(0); n],
            MmKind::One => vec![b_of(1); n],
            MmKind::Causal => block_mask_column(&self.params()),
        };
        if self.col == ColKind::Real {
            // the pin witness: causal mask or none
            let p = params_of(self.n_row_vars, self.n_col_vars, if self.mm == MmKind::Zero { MaskKind::NoMask } else { MaskKind::Full });
            let w = real_block(&p, self.seed)?;
            let mm = if self.mm == MmKind::One { vec![b_of(1); n] } else { w.mm };
            return Some((w.cols, mm));
        }
        let f = self.col.fill();
        Some(((0..N_COLS).map(|j| fill_b(f, n, self.seed ^ ((j as u64) << 8))).collect(), mm))
    }
    pub fn big(&self) -> bool {
        super::big(self.n())
    }
    /// The pin body (hook off): `(sum, proof, point, f_final, g_final)` and the digest after it.
    pub fn run_pin(&self) -> Option<(E, E, E, Vec<E>, [u8; 32])> {
        let (cols, mm) = self.witness()?;
        let (tab, nu, tau) = (self.tab(), self.nu(), self.tau());
        let mut t = prior_transcript(self.seed, 3);
        let (live, at) = zkml_reduction::committed_wide_exp::zc_rows(&tab, &cols, &mm, &nu, &tau);
        let (sum, _proof, pt, _, f, g) = crate::sumcheck_ext::prove3_ext_stacked(self.n(), live, &at, &mut t);
        Some((sum, f, g, pt, t.digest()))
    }
}

/// `(nrv, ncv)` for `n` = 2, 4, 2^8, 2^13, 2^16, 2^20.
pub const ZC_SHAPES: [(usize, usize); 6] = [(0, 1), (1, 1), (3, 5), (6, 7), (8, 8), (10, 10)];

pub fn zc_cases() -> Vec<ZcSpec> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    for (nrv, ncv) in ZC_SHAPES {
        if nrv + ncv > 16 {
            continue;
        }
        for mm in [MmKind::Zero, MmKind::One, MmKind::Causal] {
            for col in [ColKind::Rand, ColKind::Real] {
                out.push(ZcSpec { n_row_vars: nrv, n_col_vars: ncv, mm, nu0: Nu0::Rand, tau: TauKind::Rand, col, live: Live::Ref, seed: s });
            }
        }
        for nu0 in [Nu0::Zero, Nu0::One] {
            out.push(ZcSpec { n_row_vars: nrv, n_col_vars: ncv, mm: MmKind::Causal, nu0, tau: TauKind::Rand, col: ColKind::Rand, live: Live::Ref, seed: s });
        }
        for tau in [TauKind::ZeroOne, TauKind::Base] {
            out.push(ZcSpec { n_row_vars: nrv, n_col_vars: ncv, mm: MmKind::Causal, nu0: Nu0::Rand, tau, col: ColKind::Rand, live: Live::Ref, seed: s });
        }
        for col in [ColKind::Zero, ColKind::PMinus1] {
            out.push(ZcSpec { n_row_vars: nrv, n_col_vars: ncv, mm: MmKind::One, nu0: Nu0::Rand, tau: TauKind::Rand, col, live: Live::Ref, seed: s });
        }
        out.push(ZcSpec { n_row_vars: nrv, n_col_vars: ncv, mm: MmKind::Causal, nu0: Nu0::Rand, tau: TauKind::Rand, col: ColKind::Rand, live: Live::Zero, seed: s });
    }
    out
}
pub fn zc_big_cases() -> Vec<ZcSpec> {
    let (nrv, ncv) = ZC_SHAPES[5];
    let s = SEEDS[0];
    let mk = |mm, col, tau| ZcSpec { n_row_vars: nrv, n_col_vars: ncv, mm, nu0: Nu0::Rand, tau, col, live: Live::Ref, seed: s };
    vec![
        mk(MmKind::Causal, ColKind::Rand, TauKind::Rand),
        mk(MmKind::Causal, ColKind::Real, TauKind::Rand),
        mk(MmKind::Zero, ColKind::Rand, TauKind::ZeroOne),
        mk(MmKind::One, ColKind::PMinus1, TauKind::Rand),
    ]
}

// ---- all cases ----

#[derive(Clone, Debug, PartialEq)]
pub enum Kind {
    Commit(CommitSpec),
    ZeroCheck(ZcSpec),
}
#[derive(Clone, Debug, PartialEq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub kind: Kind,
}
pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    for c in commit_cases() {
        out.push(Case { name: c.name(), class: "commit", kind: Kind::Commit(c) });
    }
    for c in zc_cases() {
        out.push(Case { name: c.name(), class: "zerocheck", kind: Kind::ZeroCheck(c) });
    }
    out
}
pub fn big_cases() -> Vec<Case> {
    let mut out = Vec::new();
    for c in commit_big_cases() {
        out.push(Case { name: c.name(), class: "commit", kind: Kind::Commit(c) });
    }
    for c in zc_big_cases() {
        out.push(Case { name: c.name(), class: "zerocheck", kind: Kind::ZeroCheck(c) });
    }
    out
}

#[cfg(test)]
mod selftest {
    use super::*;
    use zkml_reduction::committed_wide_exp::{CommittedWideExpOverride, WexpActHideOverride, WexpFusedOverride};

    #[test]
    fn non_empty_deterministic_unique() {
        let c = cases();
        assert!(c.len() > 150, "{}", c.len());
        assert_eq!(c, cases());
        let mut names: Vec<String> = c.iter().map(|x| x.name.clone()).collect();
        names.extend(big_cases().iter().map(|x| x.name.clone()));
        assert!(first_dup(&names).is_none(), "{:?}", first_dup(&names));
    }

    #[test]
    fn real_blocks_come_out_of_the_pin_and_have_a_causal_zero_per_row() {
        for (nrv, ncv) in [(1usize, 1usize), (2, 3), (4, 4), (4, 5), (6, 7)] {
            for mask in [MaskKind::NoMask, MaskKind::Zero, MaskKind::Full] {
                let p = params_of(nrv, ncv, mask);
                let w = real_block(&p, 5).unwrap_or_else(|| panic!("{nrv}x{ncv} {mask:?}: the pin refused"));
                assert_eq!((w.cols.len(), w.sm.len(), w.denom.len()), (N_COLS, N_SM_COLS, p.rows()));
                // C_ATT (6): exactly one attained zero per row
                let cols = p.cols();
                for r in 0..p.rows() {
                    let a: u64 = (0..cols).map(|c| crate::spec_gl::to_u64(w.cols[6][r * cols + c])).sum();
                    assert_eq!(a, 1, "{nrv}x{ncv} row {r}");
                }
            }
        }
    }

    #[test]
    fn the_pin_stages_each_commit_case_in_the_right_arm() {
        let t0 = std::time::Instant::now();
        let mut n = 0;
        for c in commit_cases() {
            // all shapes run, hiding pads included
            let _a = CommittedWideExpOverride::on(true);
            let _b = WexpFusedOverride::on(c.fused);
            let _h = WexpActHideOverride::on(c.acts);
            let wit = c.witness().unwrap_or_else(|| panic!("{}: witness", c.name()));
            let p = c.params();
            let mut t = prior_transcript(c.seed, 2);
            let st = crate::committed_wide_exp::stage_wexp_block(&p, &wit, &mut t, c.private, c.acts)
                .unwrap_or_else(|| panic!("{}: the pin refused to stage", c.name()));
            if c.fused {
                assert_eq!((st.col_comms.len(), st.sm_comms.len()), (1, 1), "{}", c.name());
                if !c.hide_col() {
                    assert!(!st.col_comms[0].hide, "{}", c.name());
                }
            } else {
                assert_eq!((st.col_comms.len(), st.sm_comms.len()), (N_COLS, N_SM_COLS), "{}", c.name());
                assert!(st.col_comms.iter().all(|x| !x.hide), "{}", c.name());
            }
            assert_eq!(c.cnv() >= p.n_vars() + 3, true, "{}", c.name());
            n += 1;
        }
        eprintln!("A1C_COMMIT staged {n} in {:?}", t0.elapsed());
    }

    #[test]
    fn the_pin_zero_check_runs_every_small_class_and_is_deterministic() {
        let mut n = 0;
        let mut zero_sums = 0;
        for c in zc_cases() {
            if c.n_vars() > 13 {
                continue;
            }
            let a = c.run_pin().unwrap_or_else(|| panic!("{}: no witness", c.name()));
            let b = c.run_pin().expect("second run");
            assert_eq!((raw_e(a.0), a.4), (raw_e(b.0), b.4), "{}", c.name());
            assert_eq!(a.3.len(), c.n_vars() + 2, "{}: n_vars + 2 rounds", c.name());
            if raw_e(a.0) == [0, 0] {
                zero_sums += 1;
            }
            n += 1;
        }
        eprintln!("A1C_ZC ran {n} zero_sums {zero_sums}");
        assert!(n > 40);
    }

    #[test]
    fn the_class_axes_change_the_pin_answer() {
        let base = ZcSpec { n_row_vars: 3, n_col_vars: 5, mm: MmKind::Causal, nu0: Nu0::Rand, tau: TauKind::Rand, col: ColKind::Rand, live: Live::Ref, seed: SEEDS[0] };
        let d = |c: ZcSpec| c.run_pin().expect("pin").4;
        let b = d(base);
        assert_ne!(b, d(ZcSpec { mm: MmKind::One, ..base }));
        assert_ne!(b, d(ZcSpec { nu0: Nu0::Zero, ..base }));
        assert_ne!(b, d(ZcSpec { live: Live::Zero, ..base }));
        assert_ne!(b, d(ZcSpec { tau: TauKind::ZeroOne, ..base }));
        assert_ne!(b, d(ZcSpec { col: ColKind::Real, ..base }));
    }

    #[test]
    fn nu_is_the_power_list_of_nu0() {
        let c = ZcSpec { n_row_vars: 1, n_col_vars: 1, mm: MmKind::Zero, nu0: Nu0::Zero, tau: TauKind::Rand, col: ColKind::Rand, live: Live::Ref, seed: 1 };
        let nu = c.nu();
        assert_eq!(raw_e(nu[0]), [1, 0]);
        assert!(nu[1..].iter().all(|x| raw_e(*x) == [0, 0]));
        let c = ZcSpec { nu0: Nu0::Rand, ..c };
        let nu = c.nu();
        assert_eq!(raw_e(nu[2]), raw_e(nu[1] * nu[1]));
    }

    /// Box only: the (9, 10) commits through the pin and the 2^20 zero-checks.
    #[test]
    #[ignore = "box only: (9, 10) commits through the pin and 2^20 zero-checks"]
    fn box_big_cases_run_through_the_pin() {
        for c in commit_big_cases() {
            let _a = CommittedWideExpOverride::on(true);
            let _b = WexpFusedOverride::on(c.fused);
            let _h = WexpActHideOverride::on(c.acts);
            let wit = c.witness().expect("witness");
            let p = c.params();
            let mut t = prior_transcript(c.seed, 2);
            let t0 = std::time::Instant::now();
            let st = crate::committed_wide_exp::stage_wexp_block(&p, &wit, &mut t, c.private, c.acts).expect("staged");
            eprintln!("A1C_BOX {} {} commits in {:?}", c.name(), st.col_comms.len(), t0.elapsed());
        }
        for c in zc_big_cases() {
            let t0 = std::time::Instant::now();
            let r = c.run_pin().expect("pin");
            eprintln!("A1C_BOX {} point {} in {:?}", c.name(), r.3.len(), t0.elapsed());
            assert_eq!(r.3.len(), c.n_vars() + 2);
        }
    }
}
