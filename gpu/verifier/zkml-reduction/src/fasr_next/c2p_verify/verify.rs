//! The C2' verifier: auditor-held statement and input checks, the parse of
//! wire items 0-6, transcript replay, then the checks V2-V8 in order (spec
//! v1.3.4 10.7, 10.21; `RPCS/verifier_spec_v0.md` 3-6; hiding modes H1-K3
//! (mode 3) and H1-K3E (mode 7) from `RPCS/note_h1_rpcsv.txt`).

use super::gf::{self, E, F};
use super::merkle;
use crate::fasr_next::field::canon;
use crate::fasr_next::fs::{FsChain, Tag};

/// The 15 `c2p/*` tags of an opening (spec v1.3.1 2.3, 9.4, 9.5) and the 6
/// of a group end (v1.4.3).
pub mod tags {
    use crate::fasr_next::fs::Tag;
    pub const OPEN: Tag = Tag::new(b"c2p/open");
    pub const CLAIMS: Tag = Tag::new(b"c2p/claims");
    pub const GAMMA: Tag = Tag::new(b"c2p/gamma");
    pub const RED_ROUND: Tag = Tag::new(b"c2p/red_round");
    pub const RED_CH: Tag = Tag::new(b"c2p/red_ch");
    pub const ROW_VALS: Tag = Tag::new(b"c2p/row_vals");
    pub const ALPHA: Tag = Tag::new(b"c2p/alpha");
    pub const ROOT: Tag = Tag::new(b"c2p/root");
    pub const OOD: Tag = Tag::new(b"c2p/ood");
    pub const OOD_ANS: Tag = Tag::new(b"c2p/ood_ans");
    pub const FINAL: Tag = Tag::new(b"c2p/final");
    pub const QUERY: Tag = Tag::new(b"c2p/query");
    pub const COMB: Tag = Tag::new(b"c2p/comb");
    pub const SC_ROUND: Tag = Tag::new(b"c2p/sc_round");
    pub const SC_CH: Tag = Tag::new(b"c2p/sc_ch");
    /// Group end of deferred layer openings (v1.4.3 11.7 (d), 9.4, 9.5).
    pub const DEFER: Tag = Tag::new(b"c2p/defer");
    pub const BETA: Tag = Tag::new(b"c2p/beta");
    pub const DRED_ROUND: Tag = Tag::new(b"c2p/dred_round");
    pub const DRED_CH: Tag = Tag::new(b"c2p/dred_ch");
    pub const DVALS: Tag = Tag::new(b"c2p/dvals");
    pub const DELTA: Tag = Tag::new(b"c2p/delta");
}
use tags::*;

/// Base tree domain of commitment `oracle` (10.7 ids).
pub fn base_domain(oracle: u32) -> u32 {
    0xC200_0000 | oracle
}
/// Tail tree domain of oracle `g_i` (1-based; 10.7 ids).
pub fn tail_domain(i: u32) -> u32 {
    0xC201_0000 | i
}

/// `field_id` of GF(p^3) (spec 2.2); C2' runs only there (10.7).
pub const FIELD_GF3: u32 = 0x474C_0307;
/// `field_id` of GF(p^2): refused by C2'.
pub const FIELD_GF2: u32 = 0x474C_0207;
/// Base oracle ids of a proof: main, cast `Y`, exp `Y`.
pub const ORACLES: [u32; 3] = [1, 2, 3];
/// Largest `layer`: salt-label bits 16-31 are reserved.
pub const MAX_LAYER: u32 = 0xFFFF;
/// `Params` at the settled point (10.7 ids table).
pub const SETTLED: Params = Params { rate0: 2, rate_tail: 3, fold: 4, final_log: 9, sec_bits: 128, ood: 0 };

/// T1 `mode` byte: bit 0 salted leaves, bit 1 hiding, bit 2 `E` mask cells
/// (spec 10.21). Proof-level modes: 0, 3 or 7 (the hiding mode in force).
pub const MODE_OPEN: u8 = 0;
pub const MODE_SALTED: u8 = 1;
/// H1-K3: 4 mask rows of base cells, pads `P = 256`.
pub const MODE_H1: u8 = 3;
/// H1-K3E: 2 mask rows of `E` cells, pads `P = 512`.
pub const MODE_H1K3E: u8 = 7;
/// Rule 2 of 10.21: the lead switches this to 7; then mode 3 is refused.
pub const HIDING_MODE_IN_FORCE: u8 = MODE_H1;
/// Oracle id of the ZK mask commitment (hiding modes only).
pub const ORACLE_MASK: u32 = 4;
/// `log_m` of the mode-3 ZK mask: 4 rows.
pub const MASK_LOG_M: u32 = 2;
/// `log_m` of the mode-7 ZK mask: 2 rows of `E` cells.
pub const MASK_E_LOG_M: u32 = 1;
/// Pad coefficients at the top of every data row in mode 3.
pub const ZK_PAD_COEFFS: u64 = 256;
/// Pad coefficients in mode 7: 8 aligned 256-blocks.
pub const ZK_PAD_COEFFS_E: u64 = 2048;
/// Pad coefficients per row of oracle 6 (BR14) in mode 7 (D37, 2 openings).
pub const ZK_PAD_COEFFS_BOUNDARY: u64 = 4096;
/// Pad coefficients per row of the model oracle 5 in mode 7 (P_R = 2^19).
pub const ZK_PAD_COEFFS_MODEL: u64 = 1 << 19;
/// Floors on `n = ell_max` (10.21 rule 5): mode 7 and mode 3.
pub const ZK_E_MIN_ELL: u32 = 19;
pub const ZK_MIN_ELL: u32 = 25;
/// Ceiling on `n` in both hiding modes: the lemmas stop at `n = 25`
/// (`h1_zk.txt` v4 3 and 12.2); the schedule alone allows up to 30.
pub const ZK_MAX_ELL: u32 = 25;

/// The mode sets bit 1 (pads, mask, 3 mask claims).
pub fn is_hiding(mode: u8) -> bool {
    mode & 2 != 0
}

/// Pad coefficients per data row in a hiding mode.
pub fn pad_coeffs(mode: u8) -> u64 {
    if mode == MODE_H1K3E { ZK_PAD_COEFFS_E } else { ZK_PAD_COEFFS }
}

/// [`pad_coeffs`] of 1 data oracle: 5/8/9 hold 2^19 and 6 holds 4096 in mode 7.
pub fn pad_coeffs_of(mode: u8, oracle: u32) -> u64 {
    if mode == MODE_H1K3E && matches!(oracle, ORACLE_MODEL | ORACLE_OPT_IN | ORACLE_OPT_OUT) {
        ZK_PAD_COEFFS_MODEL
    } else if mode == MODE_H1K3E && oracle == ORACLE_BOUNDARY {
        ZK_PAD_COEFFS_BOUNDARY
    } else {
        pad_coeffs(mode)
    }
}

/// `log_m` of the mask in a hiding mode; its `log_n` is `ell_max + log_m`.
pub fn mask_log_m(mode: u8) -> u32 {
    if mode == MODE_H1K3E { MASK_E_LOG_M } else { MASK_LOG_M }
}

/// Base-field coordinates per cell: 3 for the mode-7 mask, else 1.
pub fn cell_coords(mode: u8, oracle: u32) -> usize {
    if mode == MODE_H1K3E && matches!(oracle, ORACLE_MASK | ORACLE_END_MASK | ORACLE_END_MASK_EXT | ORACLE_HEAD_MASK) {
        3
    } else {
        1
    }
}
/// Oracle ids of the proof-end opening `O_end` (v1.4 11.4 (d), Stage C):
/// model (5), boundary (6), mask (7), optimizer state in/out (8, 9),
/// reserved tail (10), and extended mask (15) when any data oracle >= 8.
pub const ORACLE_MODEL: u32 = 5;
pub const ORACLE_BOUNDARY: u32 = 6;
pub const ORACLE_END_MASK: u32 = 7;
pub const ORACLE_OPT_IN: u32 = 8;
pub const ORACLE_OPT_OUT: u32 = 9;
pub const ORACLE_TAIL: u32 = 10;
pub const ORACLE_END_MASK_EXT: u32 = 15;
/// T1 layer field and label field `a` of `O_end`: opening index 1.
pub const END_LAYER_FIELD: u32 = 0x0001_0000;
/// Canonical commitment oracle id: `ORACLE_OPT_OUT` (9) maps to `ORACLE_OPT_IN`
/// (8) so Step 1's `OR14_out` and Step 2's `OR14_in` share `DOMAIN_OPT`.
pub fn commit_oracle(oracle: u32) -> u32 {
    if oracle == ORACLE_OPT_OUT { ORACLE_OPT_IN } else { oracle }
}
/// Data oracle ids admitted in `O_end`: 5, 6, 8, 9 and the tail 10.
pub fn is_end_data_oracle(oracle: u32) -> bool {
    matches!(oracle, ORACLE_MODEL | ORACLE_BOUNDARY | ORACLE_OPT_IN | ORACLE_OPT_OUT | ORACLE_TAIL)
}
/// Mask oracle id of `O_end`: 15 when any data oracle >= 8, else 7.
pub fn end_mask_id(cs: &[Commitment]) -> u32 {
    if cs.iter().any(|c| is_end_data_oracle(c.oracle) && c.oracle >= ORACLE_OPT_IN) {
        ORACLE_END_MASK_EXT
    } else {
        ORACLE_END_MASK
    }
}
/// Base tree domain in `O_end`: masks 7 and 15 carry opening index 1 in bits
/// 8-15 (`0xC2000107`, `0xC200010F`); oracles 8 and 9 share `0xC2000008`.
pub fn end_base_domain(oracle: u32) -> u32 {
    let co = commit_oracle(oracle);
    if co == ORACLE_END_MASK || co == ORACLE_END_MASK_EXT { base_domain(co) | 1 << 8 } else { base_domain(co) }
}
/// Tail tree domain of `g_i` in `O_end`: `0xC2010100 OR i`.
pub fn end_tail_domain(i: u32) -> u32 {
    tail_domain(i) | 1 << 8
}
/// Oracle ids of the head-backward opening (spec v2.6 6.1, opening index 2):
/// data `O_head_bwd` (11) and its mask (12), mode 7 only.
pub const ORACLE_HEAD_BWD: u32 = 11;
pub const ORACLE_HEAD_MASK: u32 = 12;
/// T1 layer field and label field `a` of the head-backward opening.
pub const HEAD_LAYER_FIELD: u32 = 0x0002_0000;
/// Settled shapes of the head-backward opening: data `(26, 6)`, mask
/// `(ell_max + 1, 1)` = `(21, 1)` in `E` cells.
pub const HEAD_BWD_SHAPE: Shape = Shape { log_n: 26, log_m: 6, oracle: ORACLE_HEAD_BWD };
pub const HEAD_MASK_SHAPE: Shape = Shape { log_n: 21, log_m: 1, oracle: ORACLE_HEAD_MASK };
/// Base tree domain in the head-backward opening: `0xC200000B` for 11, the
/// mask 12 carries opening index 2 in bits 8-15 (`0xC200020C`).
pub fn head_base_domain(oracle: u32) -> u32 {
    if oracle == ORACLE_HEAD_MASK { base_domain(oracle) | 2 << 8 } else { base_domain(oracle) }
}
/// Tail tree domain of `g_i` in the head-backward opening: `0xC2010200 OR i`.
pub fn head_tail_domain(i: u32) -> u32 {
    tail_domain(i) | 2 << 8
}
/// The mask claim coordinates in `k` order: `X`, `X^2`, `X + X^2`.
pub const ZK_COORDS: [E; 3] = [
    E([F::ZERO, F::ONE, F::ZERO]),
    E([F::ZERO, F::ZERO, F::ONE]),
    E([F::ZERO, F::ONE, F::ONE]),
];

/// Decoding regime of the query rule. Only `Unique` is accepted.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Regime {
    Unique,
    Johnson,
    Capacity,
}

/// One commitment's public shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Shape {
    pub log_n: u32,
    pub log_m: u32,
    pub oracle: u32,
}

/// What the auditor derives from the statement, never from the proof.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Statement {
    pub field_id: u32,
    pub regime: Regime,
    pub params: Params,
    pub layer: u32,
    /// T1 `mode` of every commitment.
    pub mode: u8,
    /// In commitment order.
    pub shapes: Vec<Shape>,
}

impl Statement {
    /// The settled layer: main `(31, 6)` (`(33, 8)` for option A), cast `Y`
    /// `(21, 3)`, exp `Y` `(27, 3)`; GF(p^3), Unique. Open: mode 0. Hiding:
    /// [`HIDING_MODE_IN_FORCE`] and its mask as oracle 4.
    pub fn settled(layer: u32, hiding: bool, option_a: bool) -> Statement {
        Statement::settled_mode(layer, if hiding { HIDING_MODE_IN_FORCE } else { MODE_OPEN }, option_a)
    }

    /// The settled shapes in `mode`. A hiding mode adds the mask: mode 3
    /// `(ell_max + 2, 2)` = `(27, 2)`, mode 7 `(ell_max + 1, 1)` = `(26, 1)`
    /// in `E` cells. Only [`Statement::settled`] passes [`check_settled`].
    pub fn settled_mode(layer: u32, mode: u8, option_a: bool) -> Statement {
        let main = if option_a { (33, 8) } else { (31, 6) };
        let sh = |(log_n, log_m): (u32, u32), oracle| Shape { log_n, log_m, oracle };
        let mut shapes = vec![sh(main, 1), sh((21, 3), 2), sh((27, 3), 3)];
        if is_hiding(mode) {
            let ell_max = shapes.iter().map(|s| s.log_n - s.log_m).max().expect("3 shapes");
            let lm = mask_log_m(mode);
            shapes.push(sh((ell_max + lm, lm), ORACLE_MASK));
        }
        Statement { field_id: FIELD_GF3, regime: Regime::Unique, params: SETTLED, layer, mode, shapes }
    }
}

/// Proof level: the statement is a settled one (either layout, open or the
/// hiding mode in force); anything else is refused before any transcript
/// event.
pub fn check_settled(st: &Statement) -> Result<(), Refusal> {
    let any = [false, true].iter().any(|&h| [false, true].iter().any(|&a| *st == Statement::settled(st.layer, h, a)));
    if any {
        return Ok(());
    }
    let why = if st.params != SETTLED {
        format!("Params {:?} are not the settled point", st.params)
    } else if is_hiding(st.mode) && st.mode != HIDING_MODE_IN_FORCE {
        format!("mode {} is not the hiding mode in force ({HIDING_MODE_IN_FORCE})", st.mode)
    } else if st.mode != MODE_OPEN && st.mode != HIDING_MODE_IN_FORCE {
        format!("mode {} is not a proof-level mode", st.mode)
    } else {
        String::from("statement is not a settled layout")
    };
    refuse(Site::Statement, why)
}

/// The named checks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Site {
    /// Auditor-held statement: field, regime, `Params` and shapes differ.
    /// Before any transcript event.
    Statement,
    /// Section 3 refusals, before any transcript event.
    Input,
    Shape,
    ScReduce,
    RowVals,
    BaseOpen,
    FinalQuery,
    ScTail,
    TailOpen,
    FinalSc,
    FinalCheck,
    /// Group end (v1.4.3 11.7 (d) E3): `s0 + s1` against the running claim.
    DeferReduce,
    /// Group end E4: the last round value against the `w` values.
    DeferFinal,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Refusal {
    pub site: Site,
    pub why: String,
}

pub(crate) fn refuse<T>(site: Site, why: impl Into<String>) -> Result<T, Refusal> {
    Err(Refusal { site, why: why.into() })
}

/// Input and transcript rules that tests switch off (test builds only).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rule {
    /// 10.21 rules 5 and 6: the `K = 1` fallback, the floors, the ceiling.
    Scope = 16,
    /// "zk mask shape".
    MaskShape = 17,
    /// The mode-7 pad slot `512 m` ("claim on the pad slot"); off: `256 m`.
    PadSlotE = 18,
    /// The mask claims in T2; off: T2 omits them, the batch keeps them.
    MaskInT2 = 19,
    /// Group end: `c2p/dvals` before `c2p/delta` (DF-6); off: `delta` first.
    DeltaAfterDvals = 20,
    /// Group end: `beta^s`, `delta^s` with `s` in ascending `l`; off: descending.
    Ascending = 21,
    /// RED-1: the root of `g_1` (or the final message) before the round-0
    /// queries; off: the v1.3 order (queries first).
    RootBeforeQueries = 22,
    /// A linear claim in a layer opening needs a hiding mode (P-CLAIM-16 Q4).
    LinLayerNeedsHiding = 23,
    /// "secret claim in clear": no single claim on 10 (`O_end`, hiding) or 11.
    SecretClear = 24,
}

/// Kill checks (fasr-arith 3.1), test builds only: [`kill::off`] turns the
/// soundness check of 1 site off on this thread. For `BaseOpen` and
/// `TailOpen` that is the Merkle path; their value `>= p` refusals stay.
/// [`kill::off_rule`] does the same for 1 [`Rule`].
#[cfg(any(test, feature = "test-support"))]
pub mod kill {
    use super::{Rule, Site};
    use std::cell::Cell;

    thread_local! {
        static OFF: Cell<u32> = const { Cell::new(0) };
    }

    /// Guard: the site or rule is off until it drops.
    pub struct Off(u32);

    fn set(bit: u32) -> Off {
        Off(OFF.with(|o| {
            let prev = o.get();
            o.set(prev | 1 << bit);
            prev
        }))
    }

    pub fn off(s: Site) -> Off {
        set(s as u32)
    }

    pub fn off_rule(r: Rule) -> Off {
        set(r as u32)
    }

    impl Drop for Off {
        fn drop(&mut self) {
            OFF.with(|o| o.set(self.0));
        }
    }

    pub fn is_off(bit: u32) -> bool {
        OFF.with(|o| (o.get() >> bit) & 1 == 1)
    }
}

/// Test control (G5_CONTROL=tail): the tail sum-check compare is skipped.
#[inline]
fn g5_tail_off() -> bool {
    #[cfg(test)]
    {
        std::env::var("G5_CONTROL").as_deref() == Ok("tail")
    }
    #[cfg(not(test))]
    {
        false
    }
}

/// The check of site `s` runs: always, outside test builds.
#[inline]
pub(crate) fn live(s: Site) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        !kill::is_off(s as u32)
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        let _ = s;
        true
    }
}

/// Query uses per round, test builds only: round 0 is the base round, round
/// `i` the tail oracle `g_i`; `(drawn, checked)` per round on this thread.
/// A query is checked where its value enters a compare with the final
/// message or the combination of the next sum-check.
#[cfg(test)]
pub(crate) mod qcount {
    use std::cell::RefCell;

    thread_local! {
        static C: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
    }

    fn at(round: usize, f: impl FnOnce(&mut (u64, u64))) {
        C.with(|c| {
            let mut c = c.borrow_mut();
            if c.len() <= round {
                c.resize(round + 1, (0, 0));
            }
            f(&mut c[round]);
        })
    }

    pub(super) fn drawn(round: usize, n: usize) {
        at(round, |e| e.0 += n as u64)
    }

    pub(super) fn checked(round: usize) {
        at(round, |e| e.1 += 1)
    }

    /// The counts since the last call; clears them.
    pub fn take() -> Vec<(u64, u64)> {
        C.with(|c| std::mem::take(&mut *c.borrow_mut()))
    }
}

/// Query value `v` of round `round` as a check uses it (counted in tests).
#[inline]
fn tally<T>(round: usize, v: T) -> T {
    #[cfg(test)]
    qcount::checked(round);
    let _ = round;
    v
}

/// Queries drawn in round `round` (counted in tests).
#[inline]
fn drawn(round: usize, n: usize) {
    #[cfg(test)]
    qcount::drawn(round, n);
    let _ = (round, n);
}

/// Rule `r` applies: always, outside test builds.
#[inline]
pub(crate) fn rule(r: Rule) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    {
        !kill::is_off(r as u32)
    }
    #[cfg(not(any(test, feature = "test-support")))]
    {
        let _ = r;
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Params {
    pub rate0: u32,
    pub rate_tail: u32,
    pub fold: u32,
    pub final_log: u32,
    pub sec_bits: u32,
    pub ood: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Commitment {
    pub root: [u8; 32],
    pub log_n: u32,
    pub log_m: u32,
    pub layer: u32,
    pub oracle: u32,
    /// T1 `mode` byte: 0 open, 1 salted, 3 H1-K3, 7 H1-K3E.
    pub mode: u8,
}

impl Commitment {
    pub fn salted(&self) -> bool {
        self.mode & 1 == 1
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    pub offset: u64,
    pub log_size: u32,
    pub point: Vec<E>,
    pub value: E,
}

impl Claim {
    fn key(&self) -> (u64, u32, Vec<u8>, [u8; 24]) {
        let pb: Vec<u8> = self.point.iter().flat_map(|e| e.to_bytes()).collect();
        (self.offset, self.log_size, pb, self.value.to_bytes())
    }
}

/// 1 term of a linear claim (v1.4 11.6 (b)): `coef` times the MLE of the
/// slot `(offset, log_size)` of commitment `oracle` at `point`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinTerm {
    pub oracle: u32,
    pub offset: u64,
    pub log_size: u32,
    pub point: Vec<E>,
    pub coef: E,
}

impl LinTerm {
    /// `(oracle, slot, point)`: 2 terms with 1 key are 1 repeated term.
    fn key(&self) -> Vec<u8> {
        let mut b = self.bytes();
        b.truncate(b.len() - 24);
        b
    }
    /// T2 bytes: `u32 oracle ++ u64 offset ++ u32 log_size ++ pt ++ coef`.
    pub fn bytes(&self) -> Vec<u8> {
        let mut b = Vec::with_capacity(16 + 24 * (self.point.len() + 1));
        b.extend_from_slice(&self.oracle.to_le_bytes());
        b.extend_from_slice(&self.offset.to_le_bytes());
        b.extend_from_slice(&self.log_size.to_le_bytes());
        for e in &self.point {
            b.extend_from_slice(&e.to_bytes());
        }
        b.extend_from_slice(&self.coef.to_bytes());
        b
    }
}

/// A linear claim of `O_end`: `sum_terms coef MLE(slot)(point) = value`,
/// 1 power of `gamma`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinClaim {
    pub terms: Vec<LinTerm>,
    pub value: E,
}

impl LinClaim {
    /// T2 bytes: `u32 n_terms ++` the terms sorted by their bytes `++ value`.
    pub fn bytes(&self) -> Vec<u8> {
        let mut ts: Vec<Vec<u8>> = self.terms.iter().map(LinTerm::bytes).collect();
        ts.sort();
        let mut b = (self.terms.len() as u32).to_le_bytes().to_vec();
        for t in ts {
            b.extend_from_slice(&t);
        }
        b.extend_from_slice(&self.value.to_bytes());
        b
    }
}

/// Linear claims in T2 order: terms and claims sorted by their bytes
/// (unsigned lexicographic, integers little-endian).
pub fn canonical_lin(lin: &[LinClaim]) -> Vec<LinClaim> {
    let mut v: Vec<LinClaim> = lin
        .iter()
        .map(|c| {
            let mut t = c.terms.clone();
            t.sort_by_cached_key(LinTerm::bytes);
            LinClaim { terms: t, value: c.value }
        })
        .collect();
    v.sort_by_cached_key(LinClaim::bytes);
    v
}

/// `t(r) = ceil(sec_bits / -log2((1 + 2^-r) / 2))`.
pub fn query_count(sec_bits: u32, r: u32) -> u32 {
    let bits = -((1.0 + (-(r as f64)).exp2()) / 2.0).log2();
    (sec_bits as f64 / bits).ceil() as u32
}

/// Sizes that follow from the public input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Schedule {
    pub ell: Vec<u32>,
    pub ell_max: u32,
    /// `ell_max + rate0`.
    pub base_log: u32,
    /// `(msg, leaf_log)` per tail oracle `g_1 .. g_M`.
    pub tails: Vec<(u32, u32)>,
    pub fm: u32,
    pub t0: u32,
    pub t_tail: u32,
}

/// Which opening the input check runs for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Kind {
    /// A layer opening (10.7): oracles 1-3, the mask 4.
    Layer,
    /// The proof-end opening `O_end` (v1.4 11.4): oracles 5, 6, the mask 7.
    End,
    /// The head-backward opening (spec v2.6 6.1): oracle 11, the mask 12.
    HeadBwd,
}

impl Kind {
    fn mask(self, cs: &[Commitment]) -> u32 {
        match self {
            Kind::Layer => ORACLE_MASK,
            Kind::End => end_mask_id(cs),
            Kind::HeadBwd => ORACLE_HEAD_MASK,
        }
    }
    /// The data oracle a hiding opening of this kind never opens in clear.
    fn secret(self) -> Option<u32> {
        match self {
            Kind::Layer => None,
            Kind::End => Some(ORACLE_TAIL),
            Kind::HeadBwd => Some(ORACLE_HEAD_BWD),
        }
    }
}

/// Section 3 input checks and the schedule; no transcript use. At the
/// settled `Params` (every proof-level opening) a hiding opening also obeys
/// the scope rules of 10.21: no `K = 1` fallback, and `ell_max` inside the
/// lemma's range (mode 7: 19 to 25; mode 3: 25 only).
pub fn schedule(p: &Params, cs: &[Commitment], claims: &[Vec<Claim>]) -> Result<Schedule, Refusal> {
    schedule_in(Kind::Layer, p, cs, claims, &[])
}

/// [`schedule`] for `O_end` (v1.4 11.4, 11.6 (b)): oracles 5, 6 (7 in a
/// hiding mode), layer field `0x00010000`, and the linear claims.
pub fn schedule_end(p: &Params, cs: &[Commitment], claims: &[Vec<Claim>], lin: &[LinClaim]) -> Result<Schedule, Refusal> {
    schedule_in(Kind::End, p, cs, claims, lin)
}

/// [`schedule`] for the head-backward opening: oracle 11 and the mask 12,
/// layer field `0x00020000`, mode 7, linear claims only on 11.
pub fn schedule_head(p: &Params, cs: &[Commitment], claims: &[Vec<Claim>], lin: &[LinClaim]) -> Result<Schedule, Refusal> {
    schedule_in(Kind::HeadBwd, p, cs, claims, lin)
}

/// Slot of `log_size` at `offset` inside a commitment of `log_n`.
fn slot_ok(log_n: u32, offset: u64, log_size: u32, point_len: usize) -> Result<(), &'static str> {
    if log_size > log_n || point_len != log_size as usize {
        return Err("claim size");
    }
    let size = 1u64 << log_size;
    if offset % size != 0 || offset.checked_add(size).is_none_or(|e| e > 1u64 << log_n) {
        return Err("claim slot");
    }
    Ok(())
}

pub(crate) fn schedule_in(
    kind: Kind,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    lin: &[LinClaim],
) -> Result<Schedule, Refusal> {
    let bad = |w: &str| refuse::<Schedule>(Site::Input, w);
    if p.rate0 == 0 || p.rate_tail == 0 {
        return bad("rate 0");
    }
    if p.fold == 0 || p.fold > 8 {
        return bad("fold out of range");
    }
    if p.final_log.saturating_add(1) < p.fold {
        return bad("final_log + 1 < fold");
    }
    if p.sec_bits == 0 || p.sec_bits > 256 {
        return bad("sec_bits out of range");
    }
    if cs.is_empty() {
        return bad("K = 0");
    }
    if claims.len() != cs.len() {
        return bad("claim lists != K");
    }
    for c in cs {
        match c.mode {
            MODE_OPEN | MODE_SALTED | MODE_H1 | MODE_H1K3E => {}
            2 => return bad("zk needs salted leaves (mode 2)"),
            _ => return bad("mode not 0, 1, 3 or 7"),
        }
        if c.mode != cs[0].mode {
            return bad("batch config (mixed modes)");
        }
    }
    let mode = cs[0].mode;
    let h1 = is_hiding(mode);
    let mask_id = kind.mask(cs);
    if kind == Kind::HeadBwd && mode != MODE_H1K3E {
        return bad("head-backward opening not in mode 7");
    }
    if kind == Kind::Layer && !h1 && !lin.is_empty() && rule(Rule::LinLayerNeedsHiding) {
        return bad("linear claim in a non-hiding layer opening");
    }
    let mut ell = Vec::with_capacity(cs.len());
    for (x, c) in cs.iter().enumerate() {
        if c.log_m > 8 || c.log_m > c.log_n {
            return bad("log_m");
        }
        let e = c.log_n - c.log_m;
        if e.saturating_add(p.rate0) > 32 {
            return bad("ell + rate0 > 32");
        }
        if c.layer != cs[0].layer {
            return bad("mixed layer");
        }
        match kind {
            Kind::Layer if c.layer > MAX_LAYER => return bad("layer > 0xFFFF"),
            Kind::End if c.layer != END_LAYER_FIELD => {
                return bad("layer field of the proof-end opening is not 0x00010000");
            }
            Kind::HeadBwd if c.layer != HEAD_LAYER_FIELD => {
                return bad("layer field of the head-backward opening is not 0x00020000");
            }
            _ => {}
        }
        let data_ok = match kind {
            Kind::Layer => ORACLES.contains(&c.oracle),
            Kind::End => is_end_data_oracle(c.oracle),
            Kind::HeadBwd => c.oracle == ORACLE_HEAD_BWD,
        };
        if !data_ok && !(h1 && c.oracle == mask_id) {
            return bad(match kind {
                Kind::Layer => "oracle id: not in {1, 2, 3} (4 only in a hiding mode)",
                Kind::End => "oracle id: not in {5, 6} (7 only in a hiding mode) in the proof-end opening",
                Kind::HeadBwd => "oracle id: not in {11} (12 the mask) in the head-backward opening",
            });
        }
        if h1 && kind.secret() == Some(c.oracle) && !claims[x].is_empty() && rule(Rule::SecretClear) {
            return bad("secret claim in clear");
        }
        if cs[..x].iter().any(|o| o.oracle == c.oracle) {
            return bad("repeated oracle");
        }
        if x > 0 && cs[x - 1].oracle > c.oracle {
            return bad("oracles not ascending");
        }
        for cl in &claims[x] {
            if let Err(w) = slot_ok(c.log_n, cl.offset, cl.log_size, cl.point.len()) {
                return bad(w);
            }
        }
        ell.push(e);
    }
    // Linear claims (O_end only): `(x, term)` per term.
    let mut terms: Vec<(usize, &LinTerm)> = Vec::new();
    for lc in lin {
        if lc.terms.len() < 2 {
            return bad("linear claim with fewer than 2 terms");
        }
        let mut keys = std::collections::BTreeSet::new();
        for t in &lc.terms {
            if t.oracle == mask_id || (kind == Kind::End && (t.oracle == ORACLE_END_MASK || t.oracle == ORACLE_END_MASK_EXT)) {
                return bad("linear claim term on the mask");
            }
            if t.coef == E::ZERO {
                return bad("linear claim term with zero coefficient");
            }
            let Some(x) = cs.iter().position(|c| c.oracle == t.oracle) else {
                return bad("oracle id: linear claim term outside the opening");
            };
            if let Err(w) = slot_ok(cs[x].log_n, t.offset, t.log_size, t.point.len()) {
                return bad(w);
            }
            if !keys.insert(t.key()) {
                return bad("linear claim with a repeated term");
            }
            terms.push((x, t));
        }
    }
    let is_mask = |x: usize| h1 && cs[x].oracle == mask_id;
    if h1 {
        let Some(mx) = (0..cs.len()).find(|&x| is_mask(x)) else {
            return bad("zk mask missing");
        };
        let data: Vec<usize> = (0..cs.len()).filter(|&x| !is_mask(x)).collect();
        let Some(ell_data) = data.iter().map(|&x| ell[x]).max() else {
            return bad("zk mask alone");
        };
        let scope = *p == SETTLED && rule(Rule::Scope);
        let scope_ok = match kind {
            Kind::Layer => cs.iter().map(|c| c.oracle).eq([1, 2, 3, ORACLE_MASK]),
            Kind::End => {
                let os: Vec<u32> = cs.iter().map(|c| c.oracle).collect();
                os == [ORACLE_MODEL, ORACLE_BOUNDARY, ORACLE_END_MASK]
                    || os == [ORACLE_MODEL, ORACLE_BOUNDARY, ORACLE_OPT_IN, ORACLE_OPT_OUT, ORACLE_END_MASK_EXT]
                    || os == [ORACLE_MODEL, ORACLE_BOUNDARY, ORACLE_OPT_IN, ORACLE_OPT_OUT, ORACLE_TAIL, ORACLE_END_MASK_EXT]
            }
            Kind::HeadBwd => cs.iter().map(|c| c.oracle).eq([ORACLE_HEAD_BWD, ORACLE_HEAD_MASK]),
        };
        if scope && !scope_ok {
            return bad("hiding opening under the K = 1 fallback");
        }
        let lm = mask_log_m(mode);
        if rule(Rule::MaskShape) && (cs[mx].log_m != lm || cs[mx].log_n != ell_data + lm) {
            return bad("zk mask shape");
        }
        if scope && mode == MODE_H1K3E && ell_data < ZK_E_MIN_ELL {
            return bad("hiding opening below the H1-K3E floor");
        }
        if scope && mode == MODE_H1 && ell_data < ZK_MIN_ELL {
            return bad("hiding opening below the H1-K3 floor");
        }
        if scope && mode == MODE_H1K3E && ell_data > ZK_MAX_ELL {
            return bad("hiding opening above the H1-K3E ceiling");
        }
        if scope && mode == MODE_H1 && ell_data > ZK_MAX_ELL {
            return bad("hiding opening above the H1-K3 ceiling");
        }
        for &x in &data {
            let pc = if mode == MODE_H1K3E && !rule(Rule::PadSlotE) { ZK_PAD_COEFFS } else { pad_coeffs_of(mode, cs[x].oracle) };
            if 1u64 << ell[x] <= pc {
                return bad("row too short for the zk pads");
            }
            let pad = (1u64 << cs[x].log_n) - (pc << cs[x].log_m);
            if claims[x].iter().any(|cl| cl.offset + (1u64 << cl.log_size) > pad)
                || terms.iter().any(|&(tx, t)| tx == x && t.offset + (1u64 << t.log_size) > pad)
            {
                return bad("claim on the pad slot");
            }
        }
        if !claims[mx].is_empty() {
            return bad("zk mask claims are built, not given");
        }
    }
    if (0..cs.len()).any(|x| !is_mask(x) && claims[x].is_empty() && !terms.iter().any(|&(tx, _)| tx == x)) {
        return bad("commitment with 0 claims");
    }
    let ell_max = *ell.iter().max().expect("K >= 1");
    let mut s = sizes(p, ell_max)?;
    s.ell = ell;
    Ok(s)
}

/// The sizes that follow from `ell_max` alone (`ell` left empty).
pub(crate) fn sizes(p: &Params, ell_max: u32) -> Result<Schedule, Refusal> {
    let bad = |w: &str| refuse::<Schedule>(Site::Input, w);
    let base_log = ell_max + p.rate0;
    if base_log > 32 {
        return bad("base leaves > 2^32");
    }
    let mut tails = Vec::new();
    let mut msg = ell_max;
    while msg > p.final_log {
        if msg.saturating_add(p.rate_tail) > 32 {
            return bad("tail oracle > 2^32");
        }
        tails.push((msg, msg + p.rate_tail - p.fold));
        msg -= p.fold;
    }
    Ok(Schedule {
        ell: Vec::new(),
        ell_max,
        base_log,
        tails,
        fm: msg,
        t0: query_count(p.sec_bits, p.rate0),
        t_tail: query_count(p.sec_bits, p.rate_tail),
    })
}

/// Field and regime of the statement. No transcript use.
pub fn check_field_regime(st: &Statement) -> Result<(), Refusal> {
    let bad = |w: String| refuse::<()>(Site::Statement, w);
    if st.field_id != FIELD_GF3 {
        return bad(format!("field_id {:#010x}: C2' runs only at GF(p^3)", st.field_id));
    }
    if st.regime != Regime::Unique {
        let ell = |s: &Shape| s.log_n.wrapping_sub(s.log_m);
        if st.shapes.iter().any(|s| ell(s) != ell(&st.shapes[0])) {
            return bad(format!("{:?} with different row lengths: P-PCS1 (b) needs Unique", st.regime));
        }
        return bad(format!("{:?}: only Unique", st.regime));
    }
    Ok(())
}

/// The opening's T1 data (roots aside) against the statement.
pub fn check_header(st: &Statement, p: &Params, cs: &[Commitment]) -> Result<(), Refusal> {
    let bad = |w: String| refuse::<()>(Site::Statement, w);
    if *p != st.params {
        return bad(format!("Params {p:?} != statement {:?}", st.params));
    }
    let differ = "commitments differ from the statement";
    if cs.len() != st.shapes.len() {
        return bad(format!("{differ}: K {} != {}", cs.len(), st.shapes.len()));
    }
    for (x, (c, s)) in cs.iter().zip(&st.shapes).enumerate() {
        let got = Shape { log_n: c.log_n, log_m: c.log_m, oracle: c.oracle };
        if got != *s {
            return bad(format!("{differ}: X{x} shape {got:?} != {s:?}"));
        }
        if c.layer != st.layer || c.mode != st.mode {
            return bad(format!("{differ}: X{x} layer or mode"));
        }
    }
    Ok(())
}

/// Claims of each commitment in canonical order.
pub fn canonical(claims: &[Vec<Claim>]) -> Vec<Vec<Claim>> {
    claims
        .iter()
        .map(|l| {
            let mut v = l.clone();
            v.sort_by_cached_key(|c| c.key());
            v
        })
        .collect()
}

pub(crate) fn challenge<C: FsChain>(ch: &mut C, tag: Tag) -> E {
    let c = ch.squeeze_coords(tag, 3);
    assert_eq!(c.len(), 3, "3 coordinates");
    let f = |i: usize| F::from_canonical(canon(c[i])).expect("canonical limb");
    E([f(0), f(1), f(2)])
}

pub(crate) struct Reader<'a> {
    pub(crate) b: &'a [u8],
    pub(crate) at: usize,
}

impl<'a> Reader<'a> {
    pub(crate) fn take(&mut self, n: usize, what: &str) -> Result<&'a [u8], Refusal> {
        match self.at.checked_add(n) {
            Some(end) if end <= self.b.len() => {
                let s = &self.b[self.at..end];
                self.at = end;
                Ok(s)
            }
            _ => refuse(Site::Shape, format!("too few bytes for {what}")),
        }
    }
    pub(crate) fn es(&mut self, n: usize, what: &str) -> Result<(&'a [u8], Vec<E>), Refusal> {
        let raw = self.take(n.checked_mul(24).ok_or_else(|| sh(what))?, what)?;
        let mut v = Vec::with_capacity(n);
        for c in raw.chunks_exact(24) {
            match E::from_bytes(c) {
                Some(e) => v.push(e),
                None => return refuse(Site::Shape, format!("limb >= p in {what}")),
            }
        }
        Ok((raw, v))
    }
}

fn sh(what: &str) -> Refusal {
    Refusal { site: Site::Shape, why: format!("size overflow in {what}") }
}

enum Term {
    Eq,
    /// `pow_y` on the variables from `v0` on.
    Pow { y: E, v0: usize },
}

fn term_at(t: &Term, r: &[E], pt: &[E]) -> E {
    match t {
        Term::Eq => r.iter().zip(pt).fold(E::ONE, |a, (&ri, &xi)| a * gf::eq1(ri, xi)),
        Term::Pow { y, v0 } => {
            let mut acc = E::ONE;
            let mut yb = *y;
            for &x in &pt[*v0..] {
                acc = acc * (E::ONE - x + x * yb);
                yb = yb.square();
            }
            acc
        }
    }
}

fn sorted_set(qs: &[u64], shift: u32) -> Vec<u64> {
    let mut v: Vec<u64> = qs.iter().map(|q| q >> shift).collect();
    v.sort_unstable();
    v.dedup();
    v
}

/// Byte offsets of the wire sections and opened leaves (tests and tampers).
#[derive(Clone, Debug, Default)]
pub struct Layout {
    /// Wire item 0 (modes 3, 7: the 3 mask values); 0 B in modes 0 and 1.
    pub zk_vals: usize,
    pub sc_reduce: usize,
    pub row_vals: usize,
    pub tail_roots: usize,
    pub ood_ans: usize,
    pub final_msg: usize,
    pub sc_tail: usize,
    /// Per commitment: `(leaf index, offset)` in wire order.
    pub base: Vec<Vec<(u64, usize)>>,
    pub base_leaf: Vec<usize>,
    /// Per tail oracle `g_i`: `(leaf index, offset)` in wire order.
    pub tail: Vec<Vec<(u64, usize)>>,
    pub tail_leaf: Vec<usize>,
    pub q0: Vec<u64>,
    pub tq: Vec<Vec<u64>>,
    pub len: usize,
}

/// Verify one batched opening from its wire bytes against the auditor's
/// statement `st`, which must be a settled one ([`check_settled`]; a hiding
/// statement in [`HIDING_MODE_IN_FORCE`]). `p` and `cs` are the opening's T1
/// data; `claims` the caller's claims per commitment (empty for the ZK mask:
/// the verifier builds its 3 claims).
/// `ch` is the caller's chain (spec 2.2); on `Ok` it has absorbed and
/// squeezed exactly T1-T11; on a `Statement` or `Input` refusal, or a
/// `Shape` refusal in wire items 0-6, it is untouched.
pub fn verify<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    proof: &[u8],
) -> Result<(), Refusal> {
    check_settled(st)?;
    run(ch, st, p, cs, claims, None, proof, None)
}

/// [`verify`] for test-build statements: the settled `Params`, GF(p^3) and
/// Unique stay required; the shapes, the salted-only mode 1 and a hiding
/// mode other than the one in force may differ from the settled statements.
/// The scope rules of 10.21 apply (settled `Params`). Not in a build of
/// record.
#[cfg(any(test, feature = "test-support"))]
pub fn verify_test<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    proof: &[u8],
) -> Result<(), Refusal> {
    if st.params != SETTLED {
        return refuse(Site::Statement, format!("Params {:?} are not the settled point", st.params));
    }
    run(ch, st, p, cs, claims, None, proof, None)
}

/// [`verify`] for the KAT `Params` and statements (no settled check).
#[cfg(test)]
pub(crate) fn verify_kat<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    proof: &[u8],
) -> Result<(), Refusal> {
    run(ch, st, p, cs, claims, None, proof, None)
}

/// [`verify_kat`], and on the way record the wire layout into `rec`.
#[cfg(test)]
pub(crate) fn verify_rec<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    proof: &[u8],
    rec: Option<&mut Layout>,
) -> Result<(), Refusal> {
    run(ch, st, p, cs, claims, None, proof, rec)
}

/// The layer opening with no statement door (the version-4 door is
/// [`super::v4::verify_layer_v4`]).
pub(crate) fn run_layer<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    proof: &[u8],
) -> Result<(), Refusal> {
    run(ch, st, p, cs, claims, None, proof, None)
}

/// The layer opening with linear claims (d0 D20; MC-7, BC-1): T2 gains
/// `n_lin` and the claims, all absorbed before gamma. Terms on oracles 1-3
/// only: the mask 4 and any other oracle are an input refusal before the
/// first transcript event. `Some(&[])` is `n_lin = 0`, which differs from
/// [`run_layer`] (no `n_lin` at all). The named form sites run in
/// `msc::check_forms_in`, on the wire list, before this call.
pub(crate) fn run_layer_lin<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    lin: &[LinClaim],
    proof: &[u8],
) -> Result<(), Refusal> {
    run(ch, st, p, cs, claims, Some(lin), proof, None)
}

/// [`run_layer_lin`], and on the way record the wire layout into `rec`.
#[cfg(test)]
pub(crate) fn run_layer_lin_rec<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims: &[Vec<Claim>],
    lin: &[LinClaim],
    proof: &[u8],
    rec: Option<&mut Layout>,
) -> Result<(), Refusal> {
    run(ch, st, p, cs, claims, Some(lin), proof, rec)
}

/// The commitment index of `oracle` (the input check placed every term).
fn oracle_x(cs: &[Commitment], oracle: u32) -> usize {
    cs.iter().position(|c| c.oracle == oracle).expect("term oracle checked")
}

#[allow(clippy::too_many_arguments)]
fn run<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims_in: &[Vec<Claim>],
    lin_in: Option<&[LinClaim]>,
    proof: &[u8],
    rec: Option<&mut Layout>,
) -> Result<(), Refusal> {
    // V0: statement and input checks; no transcript event yet.
    check_field_regime(st)?;
    let s = schedule_in(Kind::Layer, p, cs, claims_in, lin_in.unwrap_or(&[]))?;
    check_header(st, p, cs)?;
    let h1 = is_hiding(cs[0].mode);

    // V1: wire items 0-6 (sizes from the public input alone), before T1;
    // openings are read where they are checked, then left-over bytes refused.
    let mut rd = Reader { b: proof, at: 0 };
    let mut lay = Layout { len: proof.len(), ..Layout::default() };
    let pw = rd.prefix_items(h1, s.ell_max as usize, row_count(cs), &mut lay)?;
    let tw = rd.tail_items(p, &s, &mut lay)?;

    // The 3 mask claims (modes 3, 7): public points, values from item 0.
    let claims = canonical(&with_mask_claims(cs, claims_in, &pw.zk_vals, ORACLE_MASK));
    let lin = lin_in.map(canonical_lin);
    let t2 = t2_sections(cs, &claims, h1, ORACLE_MASK, lin.as_deref());
    let terms: Vec<(Vec<(usize, &LinTerm)>, E)> = lin
        .iter()
        .flatten()
        .map(|c| {
            let ts = c.terms.iter().map(|t| (oracle_x(cs, t.oracle), t)).collect();
            (ts, c.value)
        })
        .collect();
    let (slots, values) = batch_of(&claims, &terms, mask_index(cs, ORACLE_MASK));
    let pre = prefix_events(ch, p, cs, &s, &t2, &slots, &values, &pw)?;
    let srcs = base_srcs(cs, &s, pre.alpha, E::ONE, base_domain);
    rounds_t7_t11(ch, p, &s, &srcs, &tw, tail_domain, &pre.r, pre.v, cs[0].salted(), &mut rd, lay, rec)
}

/// Verify an `O_end` opening (standard `[5, 6 (, 7)]` or Stage C extended
/// `[5, 6, 8, 9 (, 10) (, 15)]`) at [`SETTLED`] `Params` and mode `0` or
/// `7`, using `end_base_domain` (`DOMAIN_OPT = 0xC200_0008` for both oracles 8 and 9,
/// `0xC200_010F` for mask 15) and `end_tail_domain`. Requires an explicit root
/// pin for `ORACLE_OPT_IN` (8) whenever oracle 8 is present, checks every entry
/// of `expected_roots` at `Site::Statement` before any transcript event, and
/// derives clear-claim hiding for `{5, 8, 9, 10}` directly from `is_hiding(mode)`.
#[allow(clippy::too_many_arguments)]
pub fn verify_end_ext<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims_in: &[Vec<Claim>],
    lin_in: &[LinClaim],
    expected_roots: &[(u32, [u8; 32])],
    proof: &[u8],
) -> Result<(), Refusal> {
    if *p != SETTLED || st.params != SETTLED {
        return refuse(Site::Statement, format!("Params {:?} are not the settled point", st.params));
    }
    verify_end_ext_inner(ch, st, p, cs, claims_in, lin_in, expected_roots, proof)
}

/// [`verify_end_ext`] for KAT `Params` (test builds only); enforces every
/// mode, root-pin, hiding, schedule, and Merkle check identically.
#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::too_many_arguments)]
pub fn verify_end_ext_kat<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims_in: &[Vec<Claim>],
    lin_in: &[LinClaim],
    expected_roots: &[(u32, [u8; 32])],
    proof: &[u8],
) -> Result<(), Refusal> {
    verify_end_ext_inner(ch, st, p, cs, claims_in, lin_in, expected_roots, proof)
}

#[allow(clippy::too_many_arguments)]
fn verify_end_ext_inner<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims_in: &[Vec<Claim>],
    lin_in: &[LinClaim],
    expected_roots: &[(u32, [u8; 32])],
    proof: &[u8],
) -> Result<(), Refusal> {
    check_field_regime(st)?;
    if st.mode != MODE_OPEN && st.mode != MODE_H1K3E {
        return refuse(Site::Statement, format!("mode {} is not an O_end mode (0 or 7)", st.mode));
    }
    check_header(st, p, cs)?;
    if cs.iter().any(|c| c.oracle == ORACLE_OPT_IN)
        && !expected_roots.iter().any(|&(o, _)| o == ORACLE_OPT_IN)
    {
        return refuse(Site::Statement, "missing mandatory root pin for oracle 8 (OR14_in)");
    }
    pin_roots(cs, expected_roots)?;
    let s = schedule_end(p, cs, claims_in, lin_in)?;
    let h1 = is_hiding(cs[0].mode);
    if h1 {
        for (c, cl) in cs.iter().zip(claims_in) {
            if matches!(c.oracle, ORACLE_MODEL | ORACLE_OPT_IN | ORACLE_OPT_OUT) && !cl.is_empty() {
                return refuse(Site::Input, "weight claim in clear");
            }
        }
    }
    lin_opening_events(ch, p, cs, &s, claims_in, lin_in, end_mask_id(cs), end_base_domain, end_tail_domain, proof)
}

/// Every `(oracle, root)` of `expected_roots` against the commitments.
fn pin_roots(cs: &[Commitment], expected_roots: &[(u32, [u8; 32])]) -> Result<(), Refusal> {
    for &(oracle, want) in expected_roots {
        let Some(c) = cs.iter().find(|c| c.oracle == oracle) else {
            return refuse(Site::Statement, format!("missing expected root for oracle {oracle}"));
        };
        if c.root != want {
            return refuse(Site::Statement, format!("root mismatch for oracle {oracle}"));
        }
    }
    Ok(())
}

/// Wire items and T2-T11 of a scheduled opening with linear claims: mask
/// `mask_id`, base and tail tree domains `base_dom` and `tail_dom`.
#[allow(clippy::too_many_arguments)]
fn lin_opening_events<C: FsChain>(
    ch: &mut C,
    p: &Params,
    cs: &[Commitment],
    s: &Schedule,
    claims_in: &[Vec<Claim>],
    lin_in: &[LinClaim],
    mask_id: u32,
    base_dom: fn(u32) -> u32,
    tail_dom: fn(u32) -> u32,
    proof: &[u8],
) -> Result<(), Refusal> {
    let h1 = is_hiding(cs[0].mode);
    let mut rd = Reader { b: proof, at: 0 };
    let mut lay = Layout { len: proof.len(), ..Layout::default() };
    let pw = rd.prefix_items(h1, s.ell_max as usize, row_count(cs), &mut lay)?;
    let tw = rd.tail_items(p, s, &mut lay)?;
    let claims = canonical(&with_mask_claims(cs, claims_in, pw.zk_vals(), mask_id));
    let lin = canonical_lin(lin_in);
    let t2 = t2_sections(cs, &claims, h1, mask_id, Some(&lin));
    let terms: Vec<(Vec<(usize, &LinTerm)>, E)> = lin
        .iter()
        .map(|c| {
            let ts = c.terms.iter().map(|t| (oracle_x(cs, t.oracle), t)).collect();
            (ts, c.value)
        })
        .collect();
    let (slots, values) = batch_of(&claims, &terms, mask_index(cs, mask_id));
    let pre = prefix_events(ch, p, cs, s, &t2, &slots, &values, &pw)?;
    let srcs = base_srcs(cs, s, pre.alpha, E::ONE, base_dom);
    rounds_t7_t11(ch, p, s, &srcs, &tw, tail_dom, &pre.r, pre.v, cs[0].salted(), &mut rd, lay, None)
}

/// Verify the head-backward opening (spec v2.6 6.1, opening index 2): data
/// oracle 11 at `(26, 6)` and mask 12 at `(21, 1)` in `E` cells, layer field
/// `0x00020000`, mode 7 at [`SETTLED`] `Params`, with `head_base_domain`
/// (`0xC200000B`, `0xC200020C`) and `head_tail_domain` (`0xC2010200 OR i`).
/// Oracle 11 opens through linear claims only; every entry of
/// `expected_roots` is checked at `Site::Statement` before any event.
#[allow(clippy::too_many_arguments)]
pub fn verify_head_bwd_opening<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims_in: &[Vec<Claim>],
    lin_in: &[LinClaim],
    expected_roots: &[(u32, [u8; 32])],
    proof: &[u8],
) -> Result<(), Refusal> {
    if *p != SETTLED || st.params != SETTLED {
        return refuse(Site::Statement, format!("Params {:?} are not the settled point", st.params));
    }
    if st.shapes != [HEAD_BWD_SHAPE, HEAD_MASK_SHAPE] {
        return refuse(Site::Statement, format!("head-backward shapes {:?} are not (26, 6) and (21, 1)", st.shapes));
    }
    verify_head_bwd_inner(ch, st, p, cs, claims_in, lin_in, expected_roots, proof)
}

/// [`verify_head_bwd_opening`] for KAT `Params` and shapes (test builds
/// only); every other check is the same.
#[cfg(any(test, feature = "test-support"))]
#[allow(clippy::too_many_arguments)]
pub fn verify_head_bwd_opening_kat<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims_in: &[Vec<Claim>],
    lin_in: &[LinClaim],
    expected_roots: &[(u32, [u8; 32])],
    proof: &[u8],
) -> Result<(), Refusal> {
    verify_head_bwd_inner(ch, st, p, cs, claims_in, lin_in, expected_roots, proof)
}

#[allow(clippy::too_many_arguments)]
fn verify_head_bwd_inner<C: FsChain>(
    ch: &mut C,
    st: &Statement,
    p: &Params,
    cs: &[Commitment],
    claims_in: &[Vec<Claim>],
    lin_in: &[LinClaim],
    expected_roots: &[(u32, [u8; 32])],
    proof: &[u8],
) -> Result<(), Refusal> {
    check_field_regime(st)?;
    if st.mode != MODE_H1K3E {
        return refuse(Site::Statement, format!("mode {} is not the head-backward mode (7)", st.mode));
    }
    if st.layer != HEAD_LAYER_FIELD {
        return refuse(Site::Statement, format!("layer field {:#010x} is not 0x00020000", st.layer));
    }
    check_header(st, p, cs)?;
    pin_roots(cs, expected_roots)?;
    let s = schedule_head(p, cs, claims_in, lin_in)?;
    lin_opening_events(ch, p, cs, &s, claims_in, lin_in, ORACLE_HEAD_MASK, head_base_domain, head_tail_domain, proof)
}

/// Rows of all commitments of 1 opening.
pub(crate) fn row_count(cs: &[Commitment]) -> usize {
    cs.iter().map(|c| 1usize << c.log_m).sum()
}

/// `claims_in` with the 3 mask claims on oracle `mask_id` (hiding modes).
pub(crate) fn with_mask_claims(cs: &[Commitment], claims_in: &[Vec<Claim>], zk_vals: &[E], mask_id: u32) -> Vec<Vec<Claim>> {
    let mut claims = claims_in.to_vec();
    if let Some(mx) = cs.iter().position(|c| is_hiding(c.mode) && c.oracle == mask_id) {
        let n = cs[mx].log_n;
        for (&c, &v) in ZK_COORDS.iter().zip(zk_vals) {
            claims[mx].push(Claim { offset: 0, log_size: n, point: vec![c; n as usize], value: v });
        }
    }
    claims
}

fn claim_bytes(out: &mut Vec<u8>, l: &[Claim]) {
    out.extend_from_slice(&(l.len() as u32).to_le_bytes());
    for c in l {
        out.extend_from_slice(&c.offset.to_le_bytes());
        out.extend_from_slice(&c.log_size.to_le_bytes());
        for e in &c.point {
            out.extend_from_slice(&e.to_bytes());
        }
        out.extend_from_slice(&c.value.to_bytes());
    }
}

/// T2: 1 section per commitment (10.7). With `lin` (`O_end`, version 4):
/// `u32 n_lin ++` the linear claims go after the data sections, before the
/// mask section (11.6 (b)).
pub(crate) fn t2_sections(cs: &[Commitment], claims: &[Vec<Claim>], h1: bool, mask_id: u32, lin: Option<&[LinClaim]>) -> Vec<u8> {
    let mut cl = Vec::new();
    let is_mask = |x: usize| h1 && cs[x].oracle == mask_id;
    let mask_in = |x: usize| -> &[Claim] { if rule(Rule::MaskInT2) { &claims[x] } else { &[] } };
    for x in (0..cs.len()).filter(|&x| !is_mask(x)) {
        claim_bytes(&mut cl, &claims[x]);
    }
    if let Some(lin) = lin {
        cl.extend_from_slice(&(lin.len() as u32).to_le_bytes());
        for c in lin {
            cl.extend_from_slice(&c.bytes());
        }
    }
    for x in (0..cs.len()).filter(|&x| is_mask(x)) {
        claim_bytes(&mut cl, mask_in(x));
    }
    cl
}

/// 1 weighted slot of the claim batch: a claim, or 1 term of a linear
/// claim; its weight is `coef gamma^i`, `i` its claim's place in T2.
pub(crate) struct Wslot<'a> {
    x: usize,
    offset: u64,
    log_size: u32,
    point: &'a [E],
    coef: E,
    i: usize,
}

/// The batch in T2 order: data claims by commitment, then the linear
/// claims (`(x, term)` lists with their values), then the claims of the
/// mask `mask_x` (R4). Returns the slots and the values.
pub(crate) fn batch_of<'a>(
    claims: &'a [Vec<Claim>],
    lin: &[(Vec<(usize, &'a LinTerm)>, E)],
    mask_x: Option<usize>,
) -> (Vec<Wslot<'a>>, Vec<E>) {
    let mut slots = Vec::new();
    let mut values = Vec::new();
    let push = |x: usize, c: &'a Claim, slots: &mut Vec<Wslot<'a>>, values: &mut Vec<E>| {
        slots.push(Wslot { x, offset: c.offset, log_size: c.log_size, point: &c.point, coef: E::ONE, i: values.len() });
        values.push(c.value);
    };
    for (x, l) in claims.iter().enumerate() {
        if Some(x) != mask_x {
            for c in l {
                push(x, c, &mut slots, &mut values);
            }
        }
    }
    for (ts, v) in lin {
        for &(x, t) in ts {
            slots.push(Wslot { x, offset: t.offset, log_size: t.log_size, point: &t.point, coef: t.coef, i: values.len() });
        }
        values.push(*v);
    }
    if let Some(mx) = mask_x {
        for c in &claims[mx] {
            push(mx, c, &mut slots, &mut values);
        }
    }
    (slots, values)
}

/// Index of the mask commitment `mask_id` (hiding modes).
pub(crate) fn mask_index(cs: &[Commitment], mask_id: u32) -> Option<usize> {
    cs.iter().position(|c| is_hiding(c.mode) && c.oracle == mask_id)
}

/// Wire items 0-2 of an opening (the prefix, T1-T6).
pub(crate) struct PrefixWire<'a> {
    zk_vals: Vec<E>,
    red_raw: &'a [u8],
    red: Vec<E>,
    rows_raw: &'a [u8],
    rows: Vec<E>,
}

/// Wire items 3-6 (tail roots, OOD answers, final message, tail and final
/// sum-check rounds), read before the first event.
pub(crate) struct TailWire<'a> {
    roots_raw: &'a [u8],
    ood_raw: &'a [u8],
    ood_ans: Vec<E>,
    final_raw: &'a [u8],
    final_msg: Vec<E>,
    sct_raw: &'a [u8],
    sct: Vec<E>,
}

impl PrefixWire<'_> {
    /// Wire item 0: the 3 mask values (hiding modes).
    pub(crate) fn zk_vals(&self) -> &[E] {
        &self.zk_vals
    }
}

impl<'a> Reader<'a> {
    pub(crate) fn prefix_items(&mut self, h1: bool, ell_max: usize, sum_m: usize, lay: &mut Layout) -> Result<PrefixWire<'a>, Refusal> {
        let zk_vals = if h1 { self.es(3, "zk mask values")?.1 } else { Vec::new() };
        lay.sc_reduce = self.at;
        let (red_raw, red) = self.es(3 * ell_max, "sc_reduce")?;
        lay.row_vals = self.at;
        let (rows_raw, rows) = self.es(sum_m, "row_vals")?;
        Ok(PrefixWire { zk_vals, red_raw, red, rows_raw, rows })
    }

    pub(crate) fn tail_items(&mut self, p: &Params, s: &Schedule, lay: &mut Layout) -> Result<TailWire<'a>, Refusal> {
        let big_m = s.tails.len();
        lay.tail_roots = self.at;
        let roots_raw = self.take(32 * big_m, "tail_roots")?;
        let n_ood = big_m.checked_mul(p.ood as usize).ok_or_else(|| sh("ood_ans"))?;
        lay.ood_ans = self.at;
        let (ood_raw, ood_ans) = self.es(n_ood, "ood_ans")?;
        lay.final_msg = self.at;
        let (final_raw, final_msg) = self.es(1usize << s.fm, "final_msg")?;
        lay.sc_tail = self.at;
        let (sct_raw, sct) = self.es(3 * (p.fold as usize * big_m + s.fm as usize), "sc_tail")?;
        Ok(TailWire { roots_raw, ood_raw, ood_ans, final_raw, final_msg, sct_raw, sct })
    }
}

/// T1 payload: `Params ++ u32 K ++` the T1 record of each commitment.
pub(crate) fn open_payload(p: &Params, cs: &[Commitment]) -> Vec<u8> {
    let mut open = Vec::new();
    for v in [p.rate0, p.rate_tail, p.fold, p.final_log, p.sec_bits, p.ood] {
        open.extend_from_slice(&v.to_le_bytes());
    }
    open.extend_from_slice(&records(cs));
    open
}

/// `u32 K ++` per commitment `root ++ u32 log_n ++ u32 log_m ++ u32 layer
/// ++ u32 oracle ++ u8 mode` (49 B): T1 after its 24 B of `Params`.
pub(crate) fn records(cs: &[Commitment]) -> Vec<u8> {
    let mut b = (cs.len() as u32).to_le_bytes().to_vec();
    for c in cs {
        b.extend_from_slice(&c.root);
        for v in [c.log_n, c.log_m, c.layer, c.oracle] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.push(c.mode);
    }
    b
}

/// What T1-T6 leave: the point `r`, `alpha`, and the claim `v = h~(r)`.
pub(crate) struct Prefix {
    pub r: Vec<E>,
    pub alpha: E,
    pub v: E,
}

/// `w[x][j] = sum over the slots of commitment x of coef gamma^i eq(a, r) lo_j` (the weights of the row-value check).
/// The slots add by field addition, which is exact and commutative: `par == false` is the plain loop (the 1-core form),
/// `par == true` sums per-chunk partial tables in a rayon pool (same `w`). Nothing here refuses.
///
/// Per slot the factors of `eq` that pair a constant offset bit with `r` are looked up in chunk tables of `eq_table(r)`
/// (built once per call), and the `lo` table is built only over the slot's own `log_size` variables, scaled by `hi`
/// from its first entry; the entries outside that block are exactly 0 and add nothing. Field arithmetic is exact, so
/// the sums equal [`slot_weights_ref`] (the plain per-bit form, kept as the reference and as the form for shapes
/// the tables do not cover); the tests compare the two.
pub(crate) fn slot_weights(
    cs: &[Commitment],
    r: &[E],
    stretch: &[u32],
    gpow: &[E],
    m: &[usize],
    slots: &[Wslot],
    par: bool,
) -> Vec<Vec<E>> {
    let zero_w = || -> Vec<Vec<E>> { m.iter().map(|&mx| vec![E::ZERO; mx]).collect() };
    // Chunk tables per commitment: chunk `k` of `eq_table(rx[CH k ..])`, for the positions `u = v - lm` of the
    // high variables `v in lm..log_n`. `None` for a shape the fast form does not cover.
    let tabs: Vec<Option<Vec<Vec<E>>>> = cs
        .iter()
        .enumerate()
        .map(|(x, c)| {
            let (lm, ln) = (c.log_m as usize, c.log_n as usize);
            let rx = r.get(*stretch.get(x)? as usize..)?;
            (lm <= ln && ln < 63 && lm <= 20 && m.get(x) == Some(&(1usize << lm)) && rx.len() >= ln - lm).then(|| {
                (0..ln - lm).step_by(WCH).map(|u| gf::eq_table(&rx[u..(u + WCH).min(ln - lm)])).collect()
            })
        })
        .collect();
    let add_slot = |w: &mut Vec<Vec<E>>, sl: &Wslot| {
        let c = &cs[sl.x];
        let (lm, ln, ls) = (c.log_m as usize, c.log_n as usize, sl.log_size as usize);
        let Some(tx) = tabs[sl.x].as_ref().filter(|_| sl.point.len() >= ls.min(ln.max(lm))) else {
            return add_slot_ref(cs, r, stretch, gpow, m, w, sl);
        };
        let rx = &r[stretch[sl.x] as usize..];
        let mut hi = sl.coef * gpow[sl.i];
        // the variables of the slot's own point
        for v in lm..ls.min(ln) {
            hi = hi * gf::eq1(sl.point[v], rx[v - lm]);
        }
        // the constant offset bits above `log_size`: `eq1(bit, x)` is `x` or `1 - x`
        let (mut u, u1) = (ls.max(lm) - lm, ln - lm);
        while u < u1 && u % WCH != 0 {
            let x = rx[u];
            hi = hi * if (sl.offset >> (lm + u)) & 1 == 1 { x } else { E::ONE - x };
            u += 1;
        }
        while u < u1 {
            let t = &tx[u / WCH];
            hi = hi * t[((sl.offset >> (lm + u)) as usize) & (t.len() - 1)];
            u += t.len().trailing_zeros() as usize;
        }
        // the low table over the slot's variables below `lm`, scaled by `hi`: `block[t] = hi lo[j0 + t]`
        let nb = ls.min(lm);
        let mut block = Vec::with_capacity(1usize << nb);
        block.push(hi);
        for &b in &sl.point[..nb] {
            let len = block.len();
            block.resize(2 * len, E::ZERO);
            for i in 0..len {
                let h = block[i] * b;
                block[len + i] = h;
                block[i] = block[i] - h;
            }
        }
        let j0 = if ls < lm { (((sl.offset >> ls) as usize) & ((1usize << (lm - ls)) - 1)) << ls } else { 0 };
        for (wj, bj) in w[sl.x][j0..j0 + block.len()].iter_mut().zip(block) {
            *wj = *wj + bj;
        }
    };
    if par {
        use rayon::prelude::*;
        slots
            .par_iter()
            .with_min_len(32)
            .fold(zero_w, |mut w, sl| {
                add_slot(&mut w, sl);
                w
            })
            .reduce(zero_w, |mut a, b| {
                for (ax, bx) in a.iter_mut().zip(b) {
                    for (x, y) in ax.iter_mut().zip(bx) {
                        *x = *x + y;
                    }
                }
                a
            })
    } else {
        let mut w = zero_w();
        for sl in slots {
            add_slot(&mut w, sl);
        }
        w
    }
}

/// Width (positions) of 1 chunk table of [`slot_weights`].
const WCH: usize = 9;

/// The reference form of 1 slot of [`slot_weights`]: `eq` bit by bit, the full `lo` table.
fn add_slot_ref(cs: &[Commitment], r: &[E], stretch: &[u32], gpow: &[E], m: &[usize], w: &mut [Vec<E>], sl: &Wslot) {
    let c = &cs[sl.x];
    let lm = c.log_m as usize;
    let rx = &r[stretch[sl.x] as usize..];
    let a = |v: usize| -> E {
        if v < sl.log_size as usize {
            sl.point[v]
        } else {
            E::from_base(F::reduce((sl.offset >> v) & 1))
        }
    };
    let mut hi = sl.coef * gpow[sl.i];
    for v in lm..c.log_n as usize {
        hi = hi * gf::eq1(a(v), rx[v - lm]);
    }
    let lo = gf::eq_table(&(0..lm).map(a).collect::<Vec<_>>());
    for j in 0..m[sl.x] {
        w[sl.x][j] = w[sl.x][j] + hi * lo[j];
    }
}

/// The plain loop over [`add_slot_ref`]: the reference of the tests.
#[cfg(test)]
pub(crate) fn slot_weights_ref(
    cs: &[Commitment],
    r: &[E],
    stretch: &[u32],
    gpow: &[E],
    m: &[usize],
    slots: &[Wslot],
) -> Vec<Vec<E>> {
    let mut w: Vec<Vec<E>> = m.iter().map(|&mx| vec![E::ZERO; mx]).collect();
    for sl in slots {
        add_slot_ref(cs, r, stretch, gpow, m, &mut w, sl);
    }
    w
}

/// T1-T6 with the checks V2 and V3 (10.7 steps 1-4).
#[allow(clippy::too_many_arguments)]
pub(crate) fn prefix_events<C: FsChain>(
    ch: &mut C,
    p: &Params,
    cs: &[Commitment],
    s: &Schedule,
    t2: &[u8],
    slots: &[Wslot],
    values: &[E],
    pw: &PrefixWire,
) -> Result<Prefix, Refusal> {
    let k = cs.len();
    let m: Vec<usize> = cs.iter().map(|c| 1usize << c.log_m).collect();
    let stretch: Vec<u32> = s.ell.iter().map(|&e| s.ell_max - e).collect();
    let ell_max = s.ell_max as usize;
    let tri = |v: &[E], i: usize| -> [E; 3] { [v[3 * i], v[3 * i + 1], v[3 * i + 2]] };

    // T1-T3.
    ch.absorb(OPEN, &open_payload(p, cs));
    ch.absorb(CLAIMS, t2);
    let gamma = challenge(ch, GAMMA);
    let mut gpow = Vec::with_capacity(values.len());
    let mut g = E::ONE;
    for _ in 0..values.len() {
        gpow.push(g);
        g = g * gamma;
    }

    // V2: the claim reduction (T4).
    let mut sigma = E::ZERO;
    for (v, gp) in values.iter().zip(&gpow) {
        sigma = sigma + *gp * *v;
    }
    let mut r = Vec::with_capacity(ell_max);
    for b in 0..ell_max {
        let sr = tri(&pw.red, b);
        if live(Site::ScReduce) && sr[0] + sr[1] != sigma {
            return refuse(Site::ScReduce, format!("round {b}"));
        }
        ch.absorb(RED_ROUND, &pw.red_raw[72 * b..72 * b + 72]);
        r.push(challenge(ch, RED_CH));
        sigma = gf::interp2(&sr, r[b]);
    }

    // V3: row values (T5).
    ch.absorb(ROW_VALS, pw.rows_raw);
    let kappa: Vec<E> = (0..k)
        .map(|x| r[..stretch[x] as usize].iter().fold(E::ONE, |a, &rb| a * (E::ONE - rb)))
        .collect();
    let mut row_off = Vec::with_capacity(k);
    let mut acc = 0;
    for &mx in &m {
        row_off.push(acc);
        acc += mx;
    }
    let w = slot_weights(cs, &r, &stretch, &gpow, &m, slots, rayon::current_num_threads() > 1 && slots.len() >= 64);
    let mut lhs = E::ZERO;
    for x in 0..k {
        let mut sx = E::ZERO;
        for j in 0..m[x] {
            sx = sx + pw.rows[row_off[x] + j] * w[x][j];
        }
        lhs = lhs + kappa[x] * sx;
    }
    if live(Site::RowVals) && lhs != sigma {
        return refuse(Site::RowVals, "sum kappa u w != sigma");
    }

    // T6: alpha over all rows, commitment-major; v = sum alpha^k kappa u_k.
    let alpha = challenge(ch, ALPHA);
    let mut v = E::ZERO;
    let mut a = E::ONE;
    for x in 0..k {
        for j in 0..m[x] {
            v = v + a * kappa[x] * pw.rows[row_off[x] + j];
            a = a * alpha;
        }
    }
    Ok(Prefix { r, alpha, v })
}

/// 1 base commitment that round 0 opens: its T1 record, row length, stretch,
/// cell width and the coefficient of each of its rows in the opened word.
pub(crate) struct BaseSrc<'a> {
    c: &'a Commitment,
    ell: u32,
    stretch: u32,
    cw: usize,
    coef: Vec<E>,
    domain: u32,
}

/// Base sources of 1 opening: row `k` (commitment-major) takes `scale
/// alpha^k`; `dom` gives the base tree domain of an oracle.
pub(crate) fn base_srcs<'a>(cs: &'a [Commitment], s: &Schedule, alpha: E, scale: E, dom: fn(u32) -> u32) -> Vec<BaseSrc<'a>> {
    let mut a = scale;
    cs.iter()
        .zip(&s.ell)
        .map(|(c, &ell)| {
            let coef = (0..1usize << c.log_m)
                .map(|_| {
                    let v = a;
                    a = a * alpha;
                    v
                })
                .collect();
            BaseSrc { c, ell, stretch: s.ell_max - ell, cw: cell_coords(c.mode, c.oracle), coef, domain: dom(c.oracle) }
        })
        .collect()
}

/// T7-T11 on the word `sum_src sum_j coef_j row_j` with the claim
/// `word~(r) = sigma` (10.7 V5-V8): `srcs` in wire order.
#[allow(clippy::too_many_arguments)]
pub(crate) fn rounds_t7_t11<C: FsChain>(
    ch: &mut C,
    p: &Params,
    s: &Schedule,
    srcs: &[BaseSrc],
    tw: &TailWire,
    tail_dom: fn(u32) -> u32,
    r: &[E],
    mut sigma: E,
    salted: bool,
    rd: &mut Reader,
    mut lay: Layout,
    mut rec: Option<&mut Layout>,
) -> Result<(), Refusal> {
    let k = srcs.len();
    let big_m = s.tails.len();
    let fold = p.fold as usize;
    let fm = s.fm as usize;
    let ood = p.ood as usize;
    let ell_max = s.ell_max as usize;
    let proof_len = rd.b.len();
    let tri = |v: &[E], i: usize| -> [E; 3] { [v[3 * i], v[3 * i + 1], v[3 * i + 2]] };
    let root_of = |i: usize| -> [u8; 32] { tw.roots_raw[32 * i..32 * i + 32].try_into().expect("32 B") };
    let draw_ood = |ch: &mut C, i: usize| -> Vec<E> {
        let z: Vec<E> = (0..ood).map(|_| challenge(ch, OOD)).collect();
        if ood > 0 {
            ch.absorb(OOD_ANS, &tw.ood_raw[24 * ood * i..24 * ood * (i + 1)]);
        }
        z
    };
    let mut terms: Vec<(E, Term)> = vec![(E::ONE, Term::Eq)];

    // V5: root of g_1 (or the final message) BEFORE the round-0 queries
    // (T7, T8), then the base openings.
    let mut ood_z: Vec<Vec<E>> = Vec::with_capacity(big_m);
    let red1 = rule(Rule::RootBeforeQueries);
    let mut q0: Vec<u64> = Vec::new();
    if !red1 {
        q0 = (0..s.t0).map(|_| ch.index(QUERY, 1u64 << s.base_log)).collect();
    }
    if big_m >= 1 {
        ch.absorb(ROOT, &root_of(0));
        ood_z.push(draw_ood(ch, 0));
    } else {
        ch.absorb(FINAL, tw.final_raw);
    }
    if red1 {
        q0 = (0..s.t0).map(|_| ch.index(QUERY, 1u64 << s.base_log)).collect();
    }
    drawn(0, q0.len());
    let salt = if salted { 32 } else { 0 };
    let u_sets: Vec<Vec<u64>> = srcs.iter().map(|b| sorted_set(&q0, b.stretch)).collect();
    let mut bodies: Vec<Vec<F>> = Vec::with_capacity(k);
    for (x, b) in srcs.iter().enumerate() {
        let m = b.coef.len();
        let dep = b.ell + p.rate0;
        let body_len = 8 * b.cw * m;
        let leaf = salt + body_len + 32 * dep as usize;
        lay.base_leaf.push(leaf);
        let mut at = Vec::with_capacity(u_sets[x].len());
        let mut body_all = Vec::with_capacity(u_sets[x].len() * b.cw * m);
        for &q in &u_sets[x] {
            at.push((q, rd.at));
            let l = rd.take(leaf, "base opening")?;
            let (sl, rest) = l.split_at(salt);
            let (body, path) = rest.split_at(body_len);
            for v in body.chunks_exact(8) {
                match F::from_canonical(u64::from_le_bytes(v.try_into().expect("8 B"))) {
                    Some(f) => body_all.push(f),
                    None => return refuse(Site::BaseOpen, format!("X{x} leaf {q}: value >= p")),
                }
            }
            let d = merkle::leaf_digest(b.domain, (salt > 0).then_some(sl), body);
            if live(Site::BaseOpen) && !merkle::path_ok(d, q, dep, path, &b.c.root) {
                return refuse(Site::BaseOpen, format!("X{x} leaf {q}: path"));
            }
        }
        lay.base.push(at);
        bodies.push(body_all);
    }

    // V6: round-0 values F0(q) = h^(y_q) from the columns (T9); a mode-7
    // mask column holds `E` values, `a_0` first.
    let f0: Vec<(F, E)> = q0
        .iter()
        .map(|&q| {
            let mut v = E::ZERO;
            for (x, b) in srcs.iter().enumerate() {
                let pos = u_sets[x].binary_search(&(q >> b.stretch)).expect("q in U_X");
                let w = b.cw * b.coef.len();
                let col = &bodies[x][pos * w..(pos + 1) * w];
                for (j, &a) in b.coef.iter().enumerate() {
                    v = v + match b.cw {
                        1 => a.mul_base(col[j]),
                        _ => a * E([col[3 * j], col[3 * j + 1], col[3 * j + 2]]),
                    };
                }
            }
            (gf::point(s.base_log, q), v)
        })
        .collect();
    lay.q0 = q0;
    if big_m == 0 {
        for (n, &(y, v)) in f0.iter().enumerate() {
            if live(Site::FinalQuery) && gf::univariate_at(&tw.final_msg, y) != tally(0, v) {
                return refuse(Site::FinalQuery, format!("round-0 query {n}"));
            }
        }
    } else {
        let g = challenge(ch, COMB);
        let mut gp = g;
        for o in 0..ood {
            terms.push((gp, Term::Pow { y: ood_z[0][o], v0: 0 }));
            sigma = sigma + gp * tw.ood_ans[o];
            gp = gp * g;
        }
        for &(y, v) in &f0 {
            terms.push((gp, Term::Pow { y: E::from_base(y), v0: 0 }));
            sigma = sigma + gp * tally(0, v);
            gp = gp * g;
        }
    }

    // V7: tail rounds (T10).
    let mut pt: Vec<E> = Vec::with_capacity(ell_max);
    let width = 1usize << fold;
    for i in 1..=big_m {
        let mut beta = Vec::with_capacity(fold);
        for j in 0..fold {
            let at = (i - 1) * fold + j;
            let sr = tri(&tw.sct, at);
            if live(Site::ScTail) && !g5_tail_off() && sr[0] + sr[1] != sigma {
                return refuse(Site::ScTail, format!("tail {i} round {j}"));
            }
            ch.absorb(SC_ROUND, &tw.sct_raw[72 * at..72 * at + 72]);
            beta.push(challenge(ch, SC_CH));
            sigma = gf::interp2(&sr, beta[j]);
        }
        pt.extend_from_slice(&beta);
        if i < big_m {
            ch.absorb(ROOT, &root_of(i));
            ood_z.push(draw_ood(ch, i));
        } else {
            ch.absorb(FINAL, tw.final_raw);
        }
        let leaf_log = s.tails[i - 1].1;
        let tqi: Vec<u64> = (0..s.t_tail).map(|_| ch.index(QUERY, 1u64 << leaf_log)).collect();
        drawn(i, tqi.len());
        let v_set = sorted_set(&tqi, 0);
        let leaf = salt + 24 * width + 32 * leaf_log as usize;
        lay.tail_leaf.push(leaf);
        let root = root_of(i - 1);
        let eqb = gf::eq_table(&beta);
        let mut phi_at = Vec::with_capacity(v_set.len());
        let mut at = Vec::with_capacity(v_set.len());
        for &q in &v_set {
            at.push((q, rd.at));
            let l = rd.take(leaf, "tail opening")?;
            let (sl, rest) = l.split_at(salt);
            let (body, path) = rest.split_at(24 * width);
            let mut phi = E::ZERO;
            for (t, c) in body.chunks_exact(24).enumerate() {
                match E::from_bytes(c) {
                    Some(e) => phi = phi + eqb[t] * e,
                    None => return refuse(Site::TailOpen, format!("g{i} leaf {q}: limb >= p")),
                }
            }
            let d = merkle::leaf_digest(tail_dom(i as u32), (salt > 0).then_some(sl), body);
            if live(Site::TailOpen) && !merkle::path_ok(d, q, leaf_log, path, &root) {
                return refuse(Site::TailOpen, format!("g{i} leaf {q}: path"));
            }
            phi_at.push(phi);
        }
        lay.tail.push(at);
        let vals: Vec<(F, E)> = tqi
            .iter()
            .map(|&q| (gf::point(leaf_log, q), phi_at[v_set.binary_search(&q).expect("q in V_i")]))
            .collect();
        lay.tq.push(tqi);
        if i == big_m {
            for (n, &(z, phi)) in vals.iter().enumerate() {
                if live(Site::FinalQuery) && gf::univariate_at(&tw.final_msg, z) != tally(i, phi) {
                    return refuse(Site::FinalQuery, format!("g{i} query {n}"));
                }
            }
        } else {
            let g = challenge(ch, COMB);
            let mut gp = g;
            let v0 = fold * i;
            for o in 0..ood {
                terms.push((gp, Term::Pow { y: ood_z[i][o], v0 }));
                sigma = sigma + gp * tw.ood_ans[i * ood + o];
                gp = gp * g;
            }
            for &(z, phi) in &vals {
                terms.push((gp, Term::Pow { y: E::from_base(z), v0 }));
                sigma = sigma + gp * tally(i, phi);
                gp = gp * g;
            }
        }
    }
    if let Some(rc) = rec.as_deref_mut() {
        *rc = lay.clone();
    }
    if rd.at != proof_len {
        return refuse(Site::Shape, format!("{} bytes left over", proof_len - rd.at));
    }

    // V8: final sum-check (T11) and final check.
    let mut rho = Vec::with_capacity(fm);
    for j in 0..fm {
        let at = fold * big_m + j;
        let sr = tri(&tw.sct, at);
        if live(Site::FinalSc) && sr[0] + sr[1] != sigma {
            return refuse(Site::FinalSc, format!("final round {j}"));
        }
        ch.absorb(SC_ROUND, &tw.sct_raw[72 * at..72 * at + 72]);
        rho.push(challenge(ch, SC_CH));
        sigma = gf::interp2(&sr, rho[j]);
    }
    pt.extend_from_slice(&rho);
    debug_assert_eq!(pt.len(), ell_max);
    let wsum = terms.iter().fold(E::ZERO, |acc, (c, t)| acc + *c * term_at(t, r, &pt));
    let fin = gf::mle(&tw.final_msg, &rho).expect("2^fm table");
    if live(Site::FinalCheck) && fin * wsum != sigma {
        return refuse(Site::FinalCheck, "mle(final, rho) * W(pt) != sigma");
    }
    Ok(())
}

#[cfg(test)]
mod slot_weights_tests {
    use super::*;

    fn xs(x: &mut u64) -> u64 {
        *x ^= *x << 13;
        *x ^= *x >> 7;
        *x ^= *x << 17;
        *x
    }

    fn rnd_e(x: &mut u64) -> E {
        E([F::reduce(xs(x)), F::reduce(xs(x)), F::reduce(xs(x))])
    }

    fn pool(n: usize) -> rayon::ThreadPool {
        rayon::ThreadPoolBuilder::new().num_threads(n).build().expect("pool")
    }

    /// The serial form and the pooled form give the same `w` for many slots over 3 commitments, at pool sizes 1, 2, 7 and 16,
    /// and the comparator is live: dropping 1 slot changes `w`.
    #[test]
    fn pooled_slot_weights_equal_the_serial_loop() {
        let mut x = 0x9E37_79B9_7F4A_7C15u64;
        let cs: Vec<Commitment> = [(11u32, 6u32), (9, 6), (8, 5)]
            .iter()
            .map(|&(log_n, log_m)| Commitment { root: [7; 32], log_n, log_m, layer: 0, oracle: 1, mode: 0 })
            .collect();
        let m: Vec<usize> = cs.iter().map(|c| 1usize << c.log_m).collect();
        let ell_max = 11usize;
        let stretch: Vec<u32> = vec![0, 2, 3];
        let r: Vec<E> = (0..ell_max).map(|_| rnd_e(&mut x)).collect();
        let n_slots = 700usize;
        let gpow: Vec<E> = (0..n_slots).map(|_| rnd_e(&mut x)).collect();
        let points: Vec<Vec<E>> = (0..n_slots).map(|_| (0..9).map(|_| rnd_e(&mut x)).collect()).collect();
        let slots: Vec<Wslot> = (0..n_slots)
            .map(|i| {
                let sx = i % 3;
                let log_size = (xs(&mut x) % 10) as u32;
                Wslot { x: sx, offset: xs(&mut x) & 0x7FF, log_size, point: &points[i][..log_size as usize], coef: rnd_e(&mut x), i }
            })
            .collect();
        let want = slot_weights_ref(&cs, &r, &stretch, &gpow, &m, &slots);
        assert_eq!(slot_weights(&cs, &r, &stretch, &gpow, &m, &slots, false), want, "fast serial form");
        assert!(want.iter().flatten().any(|v| *v != E::ZERO), "the fixture sums to zero everywhere");
        for threads in [1usize, 2, 7, 16] {
            let got = pool(threads).install(|| slot_weights(&cs, &r, &stretch, &gpow, &m, &slots, true));
            assert_eq!(got, want, "pooled form at {threads} threads");
        }
        let dropped = slot_weights(&cs, &r, &stretch, &gpow, &m, &slots[1..], false);
        assert_ne!(dropped, want, "comparator control: a dropped slot must change w");
    }

    /// The table form of `slot_weights` equals the per-bit reference for the production shapes of a layer (commitments
    /// `(log_n, log_m)` of 31/6, 21/3, 27/3 and 26/1, slot sizes from 0 to past `log_m`, offsets with random high bits)
    /// and for edge shapes (`log_size` above `log_n`, `log_m == log_n`, `log_m == 0`), serial and pooled; the
    /// comparator is live (a wrong offset bit changes `w`).
    #[test]
    fn table_slot_weights_equal_the_reference_on_production_shapes() {
        let mut x = 0xD1B5_4A32_D192_ED03u64;
        let shapes: [(u32, u32); 8] = [(31, 6), (21, 3), (27, 3), (26, 1), (12, 12), (9, 0), (40, 4), (10, 7)];
        let cs: Vec<Commitment> = shapes
            .iter()
            .map(|&(log_n, log_m)| Commitment { root: [7; 32], log_n, log_m, layer: 0, oracle: 1, mode: 0 })
            .collect();
        let m: Vec<usize> = cs.iter().map(|c| 1usize << c.log_m).collect();
        let stretch: Vec<u32> = (0..cs.len() as u32).map(|i| i % 3).collect();
        let r: Vec<E> = (0..46).map(|_| rnd_e(&mut x)).collect();
        let n_slots = 1500usize;
        let gpow: Vec<E> = (0..n_slots).map(|_| rnd_e(&mut x)).collect();
        let points: Vec<Vec<E>> = (0..n_slots).map(|_| (0..44).map(|_| rnd_e(&mut x)).collect()).collect();
        let slots: Vec<Wslot> = (0..n_slots)
            .map(|i| {
                let sx = i % cs.len();
                let log_size = (xs(&mut x) % 28) as u32;
                let offset = if i % 7 == 0 { 0 } else { xs(&mut x) & ((1u64 << cs[sx].log_n.min(62)) - 1) };
                Wslot { x: sx, offset, log_size, point: &points[i][..log_size as usize], coef: rnd_e(&mut x), i }
            })
            .collect();
        let want = slot_weights_ref(&cs, &r, &stretch, &gpow, &m, &slots);
        assert!(want.iter().flatten().any(|v| *v != E::ZERO), "the fixture sums to zero everywhere");
        assert_eq!(slot_weights(&cs, &r, &stretch, &gpow, &m, &slots, false), want, "serial");
        for threads in [1usize, 3, 16] {
            let got = pool(threads).install(|| slot_weights(&cs, &r, &stretch, &gpow, &m, &slots, true));
            assert_eq!(got, want, "pooled at {threads} threads");
        }
        let mut bad = slots.iter().map(|s| Wslot { x: s.x, offset: s.offset, log_size: s.log_size, point: s.point, coef: s.coef, i: s.i }).collect::<Vec<_>>();
        let k = bad.iter().position(|s| s.log_size + 1 < cs[s.x].log_n).expect("a slot with a constant top bit");
        bad[k].offset ^= 1u64 << (cs[bad[k].x].log_n - 1);
        assert_ne!(slot_weights(&cs, &r, &stretch, &gpow, &m, &bad, false), want, "comparator control");
    }
}
