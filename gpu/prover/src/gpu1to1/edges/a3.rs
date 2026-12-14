//! A3 edge set: the fraction-tree prover over a device tree (hooks H5,
//! H6, H6b). Two parts: the single sides of H5/H6 (`prove_ftree_side_at` over
//! `vals` and `num`, and the folded form) reuse the K4 leaf specs; the pair
//! path of `ftree_gkr_spec` (`:1604`) has its own spec, with a witness side
//! (`num = None`) and a padded table side (`pad_table_ext`: filler `table[0]`,
//! `m = 0`).
//! Oracle (signatures only): `prove_side_spec`, `prove_layer_spec`, `assemble_round_poly`.
#![allow(dead_code)]
use super::k4::{self, LeafKind, NumKind, TreeSpec};
use super::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairKind {
    /// `LeafBase::Base` columns (the call at `:1814`).
    BaseBase,
    /// `LeafBase::Ext` columns (the call at `:1991`).
    ExtExt,
}
/// Which tree has a zero denominator (`alpha` equal to a leaf value): the pair returns `Some(None)`,
/// decided before any transcript write, so the digest is unchanged.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZeroRoot {
    No,
    Witness,
    Table,
    Both,
}
/// The table-side numerator `m_pad` (the committed multiplicity column).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MPad {
    /// Counts on the real entries, zeros on the padding.
    RealCounts,
    /// All zero but one entry.
    AllZeroButOne,
    AllZero,
    PMinus1,
    /// Random on every entry (also the padding).
    Rand,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PairSpec {
    pub kind: PairKind,
    /// log2 of the witness leaf count.
    pub n_w: u32,
    /// log2 of the padded table leaf count.
    pub n_t: u32,
    /// Real table entries (`<= 2^n_t`); the rest is `pad_table_ext` filler.
    pub real_t: usize,
    pub m: MPad,
    pub zero_root: ZeroRoot,
    pub prefix: bool,
    pub seed: u64,
}

impl PairSpec {
    pub fn w_len(&self) -> usize {
        1 << self.n_w
    }
    pub fn t_len(&self) -> usize {
        1 << self.n_t
    }
    /// The real table as E (Base: lifted B values, distinct).
    pub fn table_e(&self) -> Vec<E> {
        let mut r = Sm64(self.seed ^ 0x7AB);
        let mut seen = std::collections::HashSet::new();
        let mut out = Vec::new();
        while out.len() < self.real_t {
            let v = match self.kind {
                PairKind::BaseBase => [r.next_b(), 0],
                PairKind::ExtExt => r.next_e(),
            };
            if seen.insert(v) {
                out.push(e_of(v));
            }
        }
        out
    }
    /// The padded table: filler `table[0]`.
    pub fn t_pad_e(&self) -> Vec<E> {
        let mut t = self.table_e();
        let f = t.first().copied().unwrap_or(e_of([0, 0]));
        t.resize(self.t_len(), f);
        t
    }
    /// The witness values: drawn from the table, except where `zero_root` says otherwise.
    pub fn witness_e(&self) -> Vec<E> {
        let t = self.table_e();
        let mut r = Sm64(self.seed ^ 0xA1);
        // `Table`: the witness never hits the last real entry, so alpha = that entry is a table-only zero
        let hi = if self.zero_root == ZeroRoot::Table { t.len() - 1 } else { t.len() };
        let mut w: Vec<E> = (0..self.w_len()).map(|_| t[r.below(hi as u64) as usize]).collect();
        match self.zero_root {
            ZeroRoot::Witness => {
                // a value outside the table
                let last = w.len() - 1;
                w[last] = self.outside_value();
            }
            ZeroRoot::Both => w[0] = t[0],
            _ => {}
        }
        w
    }
    fn outside_value(&self) -> E {
        let t = self.table_e();
        let mut r = Sm64(self.seed ^ 0x0u64 ^ 0xBAD);
        loop {
            let v = match self.kind {
                PairKind::BaseBase => e_of([r.next_b(), 0]),
                PairKind::ExtExt => e_of(r.next_e()),
            };
            if !t.contains(&v) {
                return v;
            }
        }
    }
    pub fn alpha(&self) -> E {
        let t = self.table_e();
        match self.zero_root {
            ZeroRoot::No => {
                let mut r = Sm64(self.seed ^ 0xA77);
                loop {
                    let a = e_of(r.next_e());
                    if !t.contains(&a) && !self.witness_e().contains(&a) {
                        return a;
                    }
                }
            }
            ZeroRoot::Witness => self.outside_value(),
            ZeroRoot::Table => t[t.len() - 1],
            ZeroRoot::Both => t[0],
        }
    }
    /// `m_pad`, `2^n_t` entries.
    pub fn m_pad(&self) -> Vec<B> {
        let (n, real) = (self.t_len(), self.real_t);
        match self.m {
            MPad::RealCounts => {
                let mut r = Sm64(self.seed ^ 0xC0);
                (0..n).map(|i| if i < real { b_of(r.below(5)) } else { b_of(0) }).collect()
            }
            MPad::AllZeroButOne => fill_b(Fill::OneAtLast, n, self.seed ^ 0x51),
            MPad::AllZero => fill_b(Fill::Zero, n, 0),
            MPad::PMinus1 => fill_b(Fill::PMinus1, n, 0),
            MPad::Rand => fill_b(Fill::Rand, n, self.seed ^ 0x52),
        }
    }
    /// Base columns of the `BaseBase` pair (the E columns hold `[v, 0]`).
    pub fn base_col(&self, e: &[E]) -> Vec<B> {
        e.iter().map(|x| x.c0).collect()
    }
    pub fn transcript(&self) -> crate::transcript::Transcript {
        prior_transcript(self.seed, usize::from(self.prefix))
    }
    /// `Some(None)`: the refusal of `:1619-1621` (`alpha` equals a leaf of either tree).
    pub fn expect_refusal(&self) -> bool {
        self.zero_root != ZeroRoot::No
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    /// H5/H6: one side over `vals` (Ext) or the folded form.
    Side(TreeSpec),
    /// H6b: both sides.
    Pair(PairSpec),
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub kind: Kind,
}

/// Witness sizes of the pair: the K4 `n` list, trimmed at the top (a pair
/// builds two trees).
pub const N_W: [u32; 8] = [1, 2, 3, 8, 12, 13, 14, 17];
/// Table sizes: 1, 2, 12, 13, with `n_w != n_t` in most cases.
pub const N_T: [u32; 4] = [1, 2, 12, 13];

pub fn cases() -> Vec<Case> {
    let mut out = Vec::new();
    // single sides (H5 Ext with num None/Some, H6 folded): the K4 specs of those leaf kinds
    for c in k4::cases() {
        let s = c.spec;
        if s.leaf == LeafKind::Base || s.n > 17 {
            continue;
        }
        let tag = if s.leaf == LeafKind::Ext { "side" } else { "side_folded" };
        out.push(Case { name: format!("a3/{tag}/{}", &c.name["k4/tree/".len()..]), class: tag_class(s.leaf), kind: Kind::Side(s) });
    }
    // the pair path
    let s = SEEDS[0];
    for kind in [PairKind::BaseBase, PairKind::ExtExt] {
        for &n_w in N_W.iter() {
            for &n_t in N_T.iter() {
                let real_full = 1usize << n_t;
                for (real_t, tag) in [(real_full, "full"), (real_full.saturating_sub(3).max(1), "pad3"), (1, "one")] {
                    if tag == "one" && n_t > 2 {
                        continue;
                    }
                    if tag == "pad3" && real_full < 4 {
                        continue;
                    }
                    if n_w >= 13 && n_t < 12 && tag != "full" {
                        continue;
                    }
                    for m in [MPad::RealCounts, MPad::AllZeroButOne, MPad::PMinus1, MPad::AllZero, MPad::Rand] {
                        if n_w >= 12 && !matches!(m, MPad::RealCounts | MPad::PMinus1) {
                            continue;
                        }
                        let spec = PairSpec { kind, n_w, n_t, real_t, m, zero_root: ZeroRoot::No, prefix: false, seed: s };
                        push_pair(&mut out, spec, tag);
                    }
                    // zero roots, and a prior transcript
                    if real_t >= 2 || tag == "one" {
                        for zr in [ZeroRoot::Witness, ZeroRoot::Table, ZeroRoot::Both] {
                            if zr == ZeroRoot::Table && real_t < 2 {
                                continue;
                            }
                            let spec = PairSpec { kind, n_w, n_t, real_t, m: MPad::RealCounts, zero_root: zr, prefix: false, seed: s };
                            push_pair(&mut out, spec, tag);
                        }
                    }
                    push_pair(&mut out, PairSpec { kind, n_w, n_t, real_t, m: MPad::RealCounts, zero_root: ZeroRoot::No, prefix: true, seed: s }, tag);
                }
            }
        }
    }
    out
}

fn tag_class(l: LeafKind) -> &'static str {
    if l == LeafKind::Ext { "side" } else { "side_folded" }
}

fn push_pair(out: &mut Vec<Case>, spec: PairSpec, tag: &str) {
    let name = format!(
        "a3/pair/{:?}/w{}/t{}/{tag}/{:?}/{:?}/pre{}",
        spec.kind, spec.n_w, spec.n_t, spec.m, spec.zero_root, spec.prefix as u8
    );
    if !out.iter().any(|c| c.name == name) {
        out.push(Case { name, class: "pair", kind: Kind::Pair(spec) });
    }
}

/// Box only: witness sides of 2^19..2^21 leaves and the k4 n = 24 sides.
pub fn big_cases() -> Vec<Case> {
    let mut out = Vec::new();
    let s = SEEDS[0];
    for kind in [PairKind::BaseBase, PairKind::ExtExt] {
        for &n_w in &[19u32, 20, 21] {
            for &n_t in &[13u32] {
                let spec = PairSpec { kind, n_w, n_t, real_t: (1 << n_t) - 3, m: MPad::RealCounts, zero_root: ZeroRoot::No, prefix: false, seed: s };
                push_pair(&mut out, spec, "pad3");
            }
        }
    }
    for c in k4::big_cases() {
        if c.spec.leaf != LeafKind::Base {
            out.push(Case { name: format!("a3/side24/{}", &c.name["k4/tree/".len()..]), class: "side", kind: Kind::Side(c.spec) });
        }
    }
    out
}

#[cfg(test)]
mod selftest {
    use super::*;
    use crate::logup_ftree::{Leaf, LeafBase};

    #[test]
    fn non_empty_deterministic_unique() {
        let c = cases();
        assert!(c.len() > 800, "{}", c.len());
        assert_eq!(c, cases());
        let names: Vec<String> = c.iter().map(|x| x.name.clone()).collect();
        assert!(first_dup(&names).is_none(), "{:?}", first_dup(&names));
        let b = big_cases();
        assert!(!b.is_empty() && first_dup(&b.iter().map(|x| x.name.clone()).collect::<Vec<_>>()).is_none());
        for k in ["side", "side_folded", "pair"] {
            assert!(c.iter().any(|x| x.class == k), "{k}");
        }
    }

    #[test]
    fn pair_axes() {
        let c = cases();
        let ps: Vec<&PairSpec> = c.iter().filter_map(|x| if let Kind::Pair(s) = &x.kind { Some(s) } else { None }).collect();
        for k in [PairKind::BaseBase, PairKind::ExtExt] {
            assert!(ps.iter().any(|s| s.kind == k));
        }
        for t in N_T {
            assert!(ps.iter().any(|s| s.n_t == t), "n_t {t}");
        }
        for w in N_W {
            assert!(ps.iter().any(|s| s.n_w == w), "n_w {w}");
        }
        assert!(ps.iter().filter(|s| s.n_w != s.n_t).count() > ps.iter().filter(|s| s.n_w == s.n_t).count(), "n_w != n_t in most cases");
        for z in [ZeroRoot::No, ZeroRoot::Witness, ZeroRoot::Table, ZeroRoot::Both] {
            assert!(ps.iter().any(|s| s.zero_root == z), "{z:?}");
        }
        for m in [MPad::RealCounts, MPad::AllZeroButOne, MPad::PMinus1, MPad::AllZero] {
            assert!(ps.iter().any(|s| s.m == m), "{m:?}");
        }
        assert!(ps.iter().any(|s| s.real_t < s.t_len()), "a padded table");
        assert!(ps.iter().any(|s| s.prefix));
        // m_pad and the padded table have the table length; the padding holds table[0] and m = 0
        let s = ps.iter().find(|s| s.real_t + 3 == s.t_len() && s.m == MPad::RealCounts && s.n_t == 12).unwrap();
        let (t, tp, m) = (s.table_e(), s.t_pad_e(), s.m_pad());
        assert_eq!((t.len(), tp.len(), m.len()), (s.real_t, s.t_len(), s.t_len()));
        assert!(tp[s.real_t..].iter().all(|x| *x == t[0]));
        assert!(m[s.real_t..].iter().all(|x| raw_b(*x) == 0));
        let mut d = t.clone();
        d.sort_by_key(|x| raw_e(*x));
        d.dedup();
        assert_eq!(d.len(), t.len(), "the real table has distinct values");
        // Base pairs are lifted base values
        let b = ps.iter().find(|s| s.kind == PairKind::BaseBase).unwrap();
        assert!(b.t_pad_e().iter().all(|x| raw_b(x.c1) == 0));
        assert_eq!(b.base_col(&b.t_pad_e()).len(), b.t_len());
    }

    #[test]
    fn zero_roots_match_the_pin_denominators() {
        let sg = |e: E| crate::spec_gl::to_s(e);
        for x in cases().iter().filter(|x| matches!(&x.kind, Kind::Pair(s) if s.n_w <= 8 && s.n_t <= 12)) {
            let Kind::Pair(s) = &x.kind else { continue };
            let (w, tp, a) = (s.witness_e(), s.t_pad_e(), s.alpha());
            assert_eq!((w.len(), tp.len()), (s.w_len(), s.t_len()), "{}", x.name);
            let m = s.m_pad();
            let lw = Leaf { base: LeafBase::Ext(&w), num: None, alpha: sg(a) };
            let lt = Leaf { base: LeafBase::Ext(&tp), num: Some(&m), alpha: sg(a) };
            let wz = (0..w.len()).any(|i| lw.q(i) == [0, 0]);
            let tz = (0..tp.len()).any(|i| lt.q(i) == [0, 0]);
            let want = match s.zero_root {
                ZeroRoot::No => (false, false),
                ZeroRoot::Witness => (true, false),
                ZeroRoot::Table => (false, true),
                ZeroRoot::Both => (true, true),
            };
            assert_eq!((wz, tz), want, "{}", x.name);
            assert_eq!(s.expect_refusal(), wz || tz);
        }
    }

    #[test]
    fn single_sides_cover_ext_and_folded() {
        let c = cases();
        let ks: Vec<&TreeSpec> = c.iter().filter_map(|x| if let Kind::Side(s) = &x.kind { Some(s) } else { None }).collect();
        assert!(ks.iter().any(|s| s.leaf == LeafKind::Ext && s.num == NumKind::None));
        assert!(ks.iter().any(|s| s.leaf == LeafKind::Ext && s.num == NumKind::Rand));
        assert!(ks.iter().any(|s| s.leaf == LeafKind::Folded));
        assert!(ks.iter().all(|s| s.leaf != LeafKind::Base && s.n >= 1));
    }
}
