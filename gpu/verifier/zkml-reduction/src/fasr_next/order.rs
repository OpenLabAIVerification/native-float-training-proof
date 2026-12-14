//! O-14 order guard (spec v1.2.1 2.4, 9.5 "roots required").
//!
//! [`OrderGuard`] wraps a chain, forwards every event, and records a fault
//! when a squeeze comes before the absorbs its tag requires. The layer
//! verifier wraps its chain in one and refuses at `TranscriptOrder` if the
//! guard saw a fault; a caller may also wrap the whole proof (P2 and P4) to
//! check that `rg/mu` follows every P2 root.

use super::field::B;
use super::fs::{FsChain, Tag};
use super::tags::*;
use std::collections::{HashMap, HashSet};

const C2P_CLAIMS: Tag = Tag::new(b"c2p/claims");
const C2P_GAMMA: Tag = Tag::new(b"c2p/gamma");

/// What the guard knows about the layer.
#[derive(Clone, Debug, Default)]
pub struct OrderRules {
    /// P2 is inside the guarded span: `rg/mu` needs these root ids,
    /// `global/code_tables` and (if `needs_denom`) `exp/denom`.
    pub p2: Option<Vec<u32>>,
    pub needs_denom: bool,
    /// Option (c): the `global/hfracs` payload the verifier derives; every
    /// absorb of the tag must equal it, and one must come before `rg/mu`.
    pub hfracs: Option<Vec<u8>>,
    /// `ls/root` frames before `ls/batch` (the separate-form cast roots).
    pub cast_ls_roots: usize,
    /// All `ls/root` frames before `ls/gamma`.
    pub all_ls_roots: usize,
    /// Exp blocks of the layer (`sc/claim_batch` follows all of them).
    pub nb: usize,
    /// Exp blocks per head (the `exp/batch` runs of one head).
    pub nbh: usize,
    /// The masked weight sum-checks run in the guarded span (statement
    /// version 4, private profile): `msc/root6` comes before every
    /// `msc/mu_t`, and `msc/eps` is squeezed right after its `msc/mu_t`.
    pub msc: bool,
}

/// The guarded chain: borrowed from the caller, or owned by the guard.
enum Inner<'a, F> {
    Ref(&'a mut F),
    Own(F),
}

impl<F> std::ops::Deref for Inner<'_, F> {
    type Target = F;
    fn deref(&self) -> &F {
        match self {
            Inner::Ref(r) => &**r,
            Inner::Own(f) => f,
        }
    }
}

impl<F> std::ops::DerefMut for Inner<'_, F> {
    fn deref_mut(&mut self) -> &mut F {
        match self {
            Inner::Ref(r) => &mut **r,
            Inner::Own(f) => f,
        }
    }
}

pub struct OrderGuard<'a, F: FsChain> {
    inner: Inner<'a, F>,
    rules: OrderRules,
    absorbs: HashMap<&'static [u8], usize>,
    squeezes: HashMap<&'static [u8], usize>,
    /// Maximal runs of squeezes under one tag: one per unit for the
    /// per-unit batches (`cast/batch`, `req/batch`, `exp/batch`).
    runs: HashMap<&'static [u8], usize>,
    ids: HashSet<u32>,
    hfracs_bad: bool,
    last: Option<(u8, &'static [u8])>,
    fault: Option<&'static [u8]>,
}

impl<'a, F: FsChain> OrderGuard<'a, F> {
    pub fn new(inner: &'a mut F, rules: OrderRules) -> Self {
        Self::with(Inner::Ref(inner), rules)
    }
    /// A guard that owns its chain (a caller that keeps the guard across
    /// calls holds no borrow of the chain).
    pub fn owned(inner: F, rules: OrderRules) -> Self {
        Self::with(Inner::Own(inner), rules)
    }
    fn with(inner: Inner<'a, F>, rules: OrderRules) -> Self {
        OrderGuard {
            inner,
            rules,
            absorbs: HashMap::new(),
            squeezes: HashMap::new(),
            runs: HashMap::new(),
            ids: HashSet::new(),
            hfracs_bad: false,
            last: None,
            fault: None,
        }
    }
    /// The first squeeze tag that came too early, if any.
    pub fn fault(&self) -> Option<&'static [u8]> {
        self.fault
    }
    fn a(&self, t: Tag) -> usize {
        self.absorbs.get(t.bytes()).copied().unwrap_or(0)
    }
    fn s(&self, t: Tag) -> usize {
        self.squeezes.get(t.bytes()).copied().unwrap_or(0)
    }
    fn runs(&self, t: Tag) -> usize {
        self.runs.get(t.bytes()).copied().unwrap_or(0)
    }
    /// The squeeze under `tag` continues a run (same unit).
    fn continues(&self, tag: Tag) -> bool {
        self.last == Some((0x5A, tag.bytes()))
    }
    /// Unit `k` (0-based, `k = runs`) of a per-unit batch needs exactly
    /// `k + 1` absorbs of each of its 2 frames: counted per unit, so a
    /// later unit that drops both frames is caught too.
    fn unit_ok(&self, tag: Tag, a: Tag, b: Tag) -> bool {
        let k = self.runs(tag) + 1;
        self.continues(tag) || (self.a(a) == k && self.a(b) == k)
    }
    fn after_absorb(&self, t: Tag) -> bool {
        self.last == Some((0xA5, t.bytes()))
    }
    /// P2 is complete (or not in the guarded span).
    fn p2_done(&self) -> bool {
        let r = &self.rules;
        match &r.p2 {
            Some(ids) => {
                ids.iter().all(|i| self.ids.contains(i))
                    && self.a(GLOBAL_CODE_TABLES) >= 1
                    && (!r.needs_denom || self.a(EXP_DENOM) >= 1)
                    && (r.hfracs.is_none() || (self.a(GLOBAL_HFRACS) >= 1 && !self.hfracs_bad))
            }
            None => true,
        }
    }
    /// Is a squeeze under `tag` allowed now? With P2 in the guarded span, no
    /// squeeze may come before P2 is complete.
    fn allowed(&self, tag: Tag) -> bool {
        let r = &self.rules;
        if !self.p2_done() {
            return false;
        }
        match tag.bytes() {
            b"ft/batch" => self.a(FT_ROOTS) >= 1,
            b"ft/layer" => self.after_absorb(FT_CHILDREN),
            b"sc/ch" => self.after_absorb(SC_ROUND),
            b"cast/batch" => self.unit_ok(CAST_BATCH, CAST_CLAIM, CAST_PARAMS),
            b"req/batch" => self.unit_ok(REQ_BATCH, REQ_CLAIM, REQ_PARAMS),
            b"sc/row_point" => self.a(EXP_SPLIT) >= 1 && self.a(EXP_SPLIT) == self.a(EXP_CLAIM),
            b"exp/batch" => {
                // Block k of head k / nbh: that head's claim and split only.
                let h = self.runs(EXP_BATCH) / r.nbh.max(1) + 1;
                self.continues(EXP_BATCH) || (self.a(EXP_CLAIM) == h && self.a(EXP_SPLIT) == h)
            }
            b"sc/claim_batch" => self.s(EXP_BATCH) == 6 * r.nb,
            b"ls/batch" => self.a(LS_ROOT) == r.cast_ls_roots,
            b"ls/gamma" => self.a(LS_ROOT) == r.all_ls_roots,
            b"ls/ip_batch" => self.s(LS_GAMMA) >= 1,
            b"msc/eps" if r.msc => self.after_absorb(MSC_MU_T),
            // d0 D20: the layer T2 (data, n_lin, linear claims) comes before gamma.
            b"c2p/gamma" if r.msc => self.a(C2P_CLAIMS) >= 1,
            _ => true,
        }
    }
    fn on_squeeze(&mut self, tag: Tag) {
        if self.fault.is_none() && !self.allowed(tag) {
            self.fault = Some(tag.bytes());
        }
        if !self.continues(tag) {
            *self.runs.entry(tag.bytes()).or_insert(0) += 1;
        }
        *self.squeezes.entry(tag.bytes()).or_insert(0) += 1;
        self.last = Some((0x5A, tag.bytes()));
    }
}

impl<F: FsChain> FsChain for OrderGuard<'_, F> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        if tag == GLOBAL_ROOT_TRACE && payload.len() >= 4 {
            let id = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
            self.ids.insert(id);
        }
        if tag == GLOBAL_HFRACS && self.rules.hfracs.as_deref().is_some_and(|h| h != payload) {
            self.hfracs_bad = true;
        }
        if self.rules.msc && tag == MSC_MU_T && self.a(MSC_ROOT6) == 0 && self.fault.is_none() {
            self.fault = Some(tag.bytes());
        }
        if self.rules.msc && tag == C2P_CLAIMS && self.s(C2P_GAMMA) >= 1 && self.fault.is_none() {
            self.fault = Some(tag.bytes());
        }
        *self.absorbs.entry(tag.bytes()).or_insert(0) += 1;
        self.last = Some((0xA5, tag.bytes()));
        self.inner.absorb(tag, payload);
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        self.on_squeeze(tag);
        self.inner.squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        self.on_squeeze(tag);
        self.inner.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.inner.digest()
    }
    fn tx_state(&self) -> Option<([u8; 32], u64)> {
        self.inner.tx_state()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fasr_next::fs::Blake3Chain;

    fn chain() -> Blake3Chain {
        Blake3Chain::new(b"order", 0, 0x474C0207, &[0u8; 32])
    }
    fn root(g: &mut impl FsChain, id: u32) {
        let mut b = id.to_le_bytes().to_vec();
        b.extend_from_slice(&[9u8; 32]);
        g.absorb(GLOBAL_ROOT_TRACE, &b);
    }

    #[test]
    fn rg_mu_needs_every_p2_root_and_the_denominators() {
        let rules = OrderRules {
            p2: Some(vec![1, 2]),
            needs_denom: true,
            ..Default::default()
        };
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, rules.clone());
        root(&mut g, 1);
        g.absorb(EXP_DENOM, b"d");
        g.absorb(GLOBAL_CODE_TABLES, b"t");
        g.squeeze_coords(RG_MU, 2);
        assert_eq!(g.fault(), Some(&b"rg/mu"[..]), "root 2 missing");
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, rules);
        root(&mut g, 1);
        root(&mut g, 2);
        g.absorb(EXP_DENOM, b"d");
        g.absorb(GLOBAL_CODE_TABLES, b"t");
        g.squeeze_coords(RG_MU, 2);
        assert_eq!(g.fault(), None);
    }

    #[test]
    fn rg_mu_needs_the_hfracs_under_option_c() {
        let rules = OrderRules {
            p2: Some(vec![1]),
            hfracs: Some(b"h".to_vec()),
            ..Default::default()
        };
        for with in [false, true] {
            let mut c = chain();
            let mut g = OrderGuard::new(&mut c, rules.clone());
            if with {
                g.absorb(GLOBAL_HFRACS, b"h");
            }
            root(&mut g, 1);
            g.absorb(GLOBAL_CODE_TABLES, b"t");
            g.squeeze_coords(RG_MU, 2);
            let want = if with { None } else { Some(&b"rg/mu"[..]) };
            assert_eq!(g.fault(), want, "hfracs absorbed: {with}");
        }
    }

    #[test]
    fn rg_mu_needs_the_derived_hfracs_payload() {
        let rules = OrderRules {
            p2: Some(vec![1]),
            hfracs: Some(b"h".to_vec()),
            ..Default::default()
        };
        for (pay, ok) in [(&b"h"[..], true), (&b"g"[..], false), (&b""[..], false)] {
            let mut c = chain();
            let mut g = OrderGuard::new(&mut c, rules.clone());
            g.absorb(GLOBAL_HFRACS, pay);
            root(&mut g, 1);
            g.absorb(GLOBAL_CODE_TABLES, b"t");
            g.squeeze_coords(RG_MU, 2);
            let want = if ok { None } else { Some(&b"rg/mu"[..]) };
            assert_eq!(g.fault(), want, "payload {pay:?}");
        }
    }

    #[test]
    fn ls_gamma_and_ls_batch_follow_the_ls1_forms() {
        let rules = OrderRules {
            cast_ls_roots: 1,
            all_ls_roots: 3,
            ..Default::default()
        };
        // beta after the cast root, before the pre-combined roots: ok.
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, rules.clone());
        g.absorb(LS_ROOT, &[1; 32]);
        g.squeeze_coords(LS_BATCH, 2);
        g.absorb(LS_ROOT, &[2; 32]);
        g.absorb(LS_ROOT, &[3; 32]);
        g.squeeze_coords(LS_GAMMA, 2);
        assert_eq!(g.fault(), None);
        // gamma before the Y_hi root.
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, rules.clone());
        g.absorb(LS_ROOT, &[1; 32]);
        g.squeeze_coords(LS_BATCH, 2);
        g.absorb(LS_ROOT, &[2; 32]);
        g.squeeze_coords(LS_GAMMA, 2);
        assert_eq!(g.fault(), Some(&b"ls/gamma"[..]));
        // beta after a pre-combined root (Y committed before its beta).
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, rules);
        g.absorb(LS_ROOT, &[1; 32]);
        g.absorb(LS_ROOT, &[2; 32]);
        g.squeeze_coords(LS_BATCH, 2);
        assert_eq!(g.fault(), Some(&b"ls/batch"[..]));
    }

    #[test]
    fn exp_challenges_need_the_claim_and_the_split() {
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, OrderRules::default());
        g.absorb(EXP_CLAIM, b"c");
        g.squeeze_coords(SC_ROW_POINT, 2);
        assert_eq!(g.fault(), Some(&b"sc/row_point"[..]));
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, OrderRules::default());
        g.absorb(EXP_CLAIM, b"c");
        g.absorb(EXP_SPLIT, b"s");
        g.squeeze_coords(SC_ROW_POINT, 2);
        g.squeeze_coords(EXP_BATCH, 2);
        g.absorb(SC_ROUND, b"r");
        g.squeeze_coords(SC_CH, 2);
        assert_eq!(g.fault(), None);
        g.squeeze_coords(SC_CH, 2);
        assert_eq!(
            g.fault(),
            Some(&b"sc/ch"[..]),
            "a round challenge per round"
        );
    }

    /// RT c1exit_code Y2: 3 casts; unit 2 (or 3) drops both its
    /// `cast/params` and `cast/claim` absorbs. Layer totals stay equal, so
    /// only a per-unit count sees it. Same for requant and exp heads.
    #[test]
    fn per_unit_rules_count_each_unit() {
        let unit = |g: &mut OrderGuard<'_, Blake3Chain>, p: Tag, c: Tag, b: Tag, drop: bool| {
            if !drop {
                g.absorb(p, b"p");
                g.absorb(c, b"c");
            }
            for _ in 0..3 {
                g.squeeze_coords(b, 2);
            }
            g.absorb(SC_ROUND, b"r");
            g.squeeze_coords(SC_CH, 2);
        };
        for (p, c, b) in [
            (CAST_PARAMS, CAST_CLAIM, CAST_BATCH),
            (REQ_PARAMS, REQ_CLAIM, REQ_BATCH),
        ] {
            for drop_at in [None, Some(1), Some(2)] {
                let mut ch = chain();
                let mut g = OrderGuard::new(&mut ch, OrderRules::default());
                for k in 0..3 {
                    unit(&mut g, p, c, b, drop_at == Some(k));
                }
                match drop_at {
                    None => assert_eq!(g.fault(), None),
                    Some(_) => assert_eq!(g.fault(), Some(b.bytes()), "{drop_at:?}"),
                }
            }
        }
        // Exp: 2 heads of 2 blocks; head 1 drops its claim and split.
        let rules = OrderRules {
            nbh: 2,
            nb: 4,
            ..Default::default()
        };
        for drop1 in [false, true] {
            let mut ch = chain();
            let mut g = OrderGuard::new(&mut ch, rules.clone());
            for h in 0..2 {
                if !(drop1 && h == 1) {
                    g.absorb(EXP_CLAIM, b"c");
                    g.absorb(EXP_SPLIT, b"s");
                }
                for _ in 0..2 {
                    for _ in 0..6 {
                        g.squeeze_coords(EXP_BATCH, 2);
                    }
                    g.absorb(SC_ROUND, b"r");
                    g.squeeze_coords(SC_CH, 2);
                }
            }
            let want = if drop1 { Some(&b"exp/batch"[..]) } else { None };
            assert_eq!(g.fault(), want, "head 1 dropped: {drop1}");
        }
        // A claim of the next head absorbed early is out of order too.
        let mut ch = chain();
        let mut g = OrderGuard::new(&mut ch, rules);
        for _ in 0..2 {
            g.absorb(EXP_CLAIM, b"c");
            g.absorb(EXP_SPLIT, b"s");
        }
        g.squeeze_coords(EXP_BATCH, 2);
        assert_eq!(g.fault(), Some(&b"exp/batch"[..]));
    }

    #[test]
    fn the_guard_forwards_every_event_unchanged() {
        let mut a = chain();
        let mut b = chain();
        {
            let mut g = OrderGuard::new(&mut b, OrderRules::default());
            g.absorb(FT_ROOTS, b"x");
            let _ = g.squeeze_coords(FT_BATCH, 2);
            let _ = g.index(LIGERO_QUERY, 342);
        }
        a.absorb(FT_ROOTS, b"x");
        let _ = a.squeeze_coords(FT_BATCH, 2);
        let _ = a.index(LIGERO_QUERY, 342);
        assert_eq!(a.digest(), b.digest());
    }

    fn msc_rules() -> OrderRules {
        OrderRules { msc: true, ..Default::default() }
    }

    #[test]
    fn msc_eps_before_its_mu_t_is_refused() {
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, msc_rules());
        g.absorb(MSC_ROOT6, &[1u8; 32]);
        g.squeeze_coords(MSC_EPS, 3);
        assert_eq!(g.fault(), Some(&b"msc/eps"[..]), "eps with no mu_t");
        // honest twin
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, msc_rules());
        g.absorb(MSC_ROOT6, &[1u8; 32]);
        g.absorb(MSC_MU_T, &[2u8; 24]);
        g.squeeze_coords(MSC_EPS, 3);
        assert_eq!(g.fault(), None);
        // a 2nd instance: eps right after ITS mu_t only
        g.absorb(MSC_MU_T, &[3u8; 24]);
        g.absorb(SC_ROUND, &[0u8; 48]);
        g.squeeze_coords(MSC_EPS, 3);
        assert_eq!(g.fault(), Some(&b"msc/eps"[..]), "eps after a round, not after mu_t");
    }

    #[test]
    fn msc_mu_t_before_the_root6_is_refused() {
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, msc_rules());
        g.absorb(MSC_MU_T, &[2u8; 24]);
        assert_eq!(g.fault(), Some(&b"msc/mu_t"[..]));
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, msc_rules());
        g.absorb(MSC_ROOT6, &[1u8; 32]);
        g.absorb(MSC_MU_T, &[2u8; 24]);
        assert_eq!(g.fault(), None, "honest twin");
        // the rules are off unless the span runs MSC
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, OrderRules::default());
        g.absorb(MSC_MU_T, &[2u8; 24]);
        g.squeeze_coords(MSC_EPS, 3);
        assert_eq!(g.fault(), None);
    }

    const CLAIMS: Tag = Tag::new(b"c2p/claims");
    const GAMMA: Tag = Tag::new(b"c2p/gamma");

    #[test]
    fn lin_claims_come_before_gamma_and_late_ones_are_refused() {
        // honest: T2 (with the linear claims) absorbed, then gamma
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, msc_rules());
        g.absorb(CLAIMS, b"t2");
        g.squeeze_coords(GAMMA, 3);
        assert_eq!(g.fault(), None, "honest control");
        // gamma with no T2 before it
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, msc_rules());
        g.squeeze_coords(GAMMA, 3);
        assert_eq!(g.fault(), Some(&b"c2p/gamma"[..]));
        // linear claims absorbed after gamma
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, msc_rules());
        g.absorb(CLAIMS, b"t2");
        g.squeeze_coords(GAMMA, 3);
        g.absorb(CLAIMS, b"late lin");
        assert_eq!(g.fault(), Some(&b"c2p/claims"[..]));
        // the rule is off unless the span runs MSC (kill)
        let mut c = chain();
        let mut g = OrderGuard::new(&mut c, OrderRules::default());
        g.absorb(CLAIMS, b"t2");
        g.squeeze_coords(GAMMA, 3);
        g.absorb(CLAIMS, b"late lin");
        assert_eq!(g.fault(), None, "kill");
    }
}
