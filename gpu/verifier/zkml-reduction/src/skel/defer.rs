//! Deferred layer openings, verifier side of the multi-layer path (spec
//! v1.4.3 11.7 (c), (d); statement version 4 only; v1.4.3-pending).
//!
//! * [`Schedule`]: the auditor-held `n_g` (DF-1), the groups in P4 order.
//! * [`DeferStore`] (H2): 1 entry per deferred layer, 2 copies that never
//!   meet (H4): [`DeferRec`] (the records the layer's own prefix passed to
//!   `c2p/open`, its `r_l`, `alpha_l`, `v_l`) builds E1 and the base roots;
//!   [`GuardRec`] (what `C_l`'s guard forwarded, H1) only feeds
//!   [`C2pGuard::expect_defer`] (H3).
//! * [`C2pGuard`]: the O-14 rules G1-G3 of a group end on `C_(l_b)`.
//! * [`verify_group_end_e`]: E1-E5 with the checks `DeferReduce` (round `i`)
//!   and `DeferFinal`. T7-T11 on `H` belong to the C2' verifier (RPCS-V).
//!
//! Field and challenges as the C2' verifier ([`gf`]): 1 `squeeze_coords(tag,
//! 3)` per GF(p^3) challenge, variable `i` of `r` is bit `i` of a table index.

use crate::fasr_next::c2p_verify::gf::{self, E, F};
use crate::fasr_next::field::canon;
use crate::fasr_next::fs::{FsChain, Tag};

pub const DEFER: Tag = Tag::new(b"c2p/defer");
pub const BETA: Tag = Tag::new(b"c2p/beta");
pub const DRED_ROUND: Tag = Tag::new(b"c2p/dred_round");
pub const DRED_CH: Tag = Tag::new(b"c2p/dred_ch");
pub const DVALS: Tag = Tag::new(b"c2p/dvals");
pub const DELTA: Tag = Tag::new(b"c2p/delta");

pub const SCHEDULE_DIFFERS: &str = "C2' schedule differs from the statement";
pub const SCHEDULE_HIDING: &str = "C2' schedule not allowed in a hiding mode";
pub const SECOND_OPENING: &str = "2nd opening of a commitment";

/// Bytes of `Params` at the head of a `c2p/open` payload (spec 9.4).
const PARAMS_LEN: usize = 24;
/// Modes with a group rule: 0 (open) and 7 (lemma H1-ZK-D).
const GROUP_MODES: [u8; 2] = [0, 7];

/// The C2' schedule of a proof (DF-1): `n_g` layers per group.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Schedule {
    pub layers: usize,
    pub n_g: usize,
}

impl Schedule {
    /// From the auditor-held statement; refused by name before any event.
    pub fn new(layers: usize, n_g: usize, mode: u8) -> Result<Self, String> {
        if n_g == 0 || layers == 0 || n_g > layers || layers % n_g != 0 {
            return Err(format!("{SCHEDULE_DIFFERS}: n_g {n_g} for {layers} layers"));
        }
        if n_g > 1 && !GROUP_MODES.contains(&mode) {
            return Err(format!("{SCHEDULE_HIDING}: n_g {n_g} in mode {mode}"));
        }
        Ok(Schedule { layers, n_g })
    }

    /// V-M1: the format-6 header must carry the statement's `n_g`.
    pub fn check_header(&self, n_g: u16) -> Result<(), String> {
        match usize::from(n_g) == self.n_g {
            true => Ok(()),
            false => Err(format!("{SCHEDULE_DIFFERS}: header n_g {n_g}, statement {}", self.n_g)),
        }
    }

    /// The group of layer `l`, ascending (group `k` holds `L-1-k n_g` down
    /// to `L-(k+1) n_g`).
    pub fn group(&self, l: usize) -> Vec<usize> {
        let k = (self.layers - 1 - l) / self.n_g;
        let lo = self.layers - (k + 1) * self.n_g;
        (lo..lo + self.n_g).collect()
    }

    /// The last layer of `l`'s group in P4 order (its smallest `l`).
    pub fn l_b(&self, l: usize) -> usize {
        self.group(l)[0]
    }
}

/// The 10.7 T1 record of 1 commitment (49 B).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct T1Rec {
    pub root: [u8; 32],
    pub log_n: u32,
    pub log_m: u32,
    pub layer: u32,
    pub oracle: u32,
    pub mode: u8,
}

impl T1Rec {
    pub fn bytes(&self) -> Vec<u8> {
        let mut b = self.root.to_vec();
        for v in [self.log_n, self.log_m, self.layer, self.oracle] {
            b.extend_from_slice(&v.to_le_bytes());
        }
        b.push(self.mode);
        b
    }
}

/// `u32 K ++` the K records: the `c2p/open` payload after `Params`.
fn records_block(t1: &[T1Rec]) -> Vec<u8> {
    let mut b = (t1.len() as u32).to_le_bytes().to_vec();
    t1.iter().for_each(|r| b.extend_from_slice(&r.bytes()));
    b
}

/// What the group end reads of a deferred layer (DF-8: all the verifier's
/// own): the records its prefix passed to `c2p/open`, `r_l`, `alpha_l`, `v_l`.
#[derive(Clone, Debug, PartialEq)]
pub struct DeferRec {
    pub layer: u32,
    pub t1: Vec<T1Rec>,
    pub r: Vec<E>,
    pub alpha: E,
    pub v: E,
}

/// The bytes `C_l`'s guard forwarded under `c2p/open` after `Params` (H1).
/// Only [`C2pGuard::open_record`] makes one; only `expect_defer` reads it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GuardRec(Vec<u8>);

/// The [`GuardRec`]s of 1 group, ascending `l` (opaque: H4).
#[derive(Debug)]
pub struct GuardRecs(Vec<GuardRec>);

/// H2: 1 entry per deferred layer, written once at its finish, freed at its
/// group end (V-M5).
pub struct DeferStore {
    e: Vec<Option<(DeferRec, GuardRec)>>,
    used: Vec<bool>,
}

impl DeferStore {
    pub fn new(layers: usize) -> Self {
        DeferStore { e: (0..layers).map(|_| None).collect(), used: vec![false; layers] }
    }

    /// Layer `l`'s entry at its finish; a 2nd write is a 2nd opening.
    pub fn put(&mut self, l: usize, rec: DeferRec, g: GuardRec) -> Result<(), String> {
        if l >= self.e.len() || rec.layer as usize != l {
            return Err(format!("{SCHEDULE_DIFFERS}: store entry {l} for layer {}", rec.layer));
        }
        if self.used[l] {
            return Err(format!("{SECOND_OPENING}: layer {l} deferred twice"));
        }
        self.used[l] = true;
        self.e[l] = Some((rec, g));
        Ok(())
    }

    /// Take (and free) the entries of 1 group, ascending `l`.
    pub fn take_group(&mut self, group: &[usize]) -> Result<(Vec<DeferRec>, GuardRecs), String> {
        if let Some(&l) = group.iter().find(|&&l| l >= self.e.len() || self.e[l].is_none()) {
            let why = match self.used.get(l) {
                Some(true) => SECOND_OPENING,
                _ => SCHEDULE_DIFFERS,
            };
            return Err(format!("{why}: layer {l} is not deferred at its group end"));
        }
        let (recs, g): (Vec<DeferRec>, Vec<GuardRec>) = group.iter().map(|&l| self.e[l].take().expect("checked")).unzip();
        Ok((recs, GuardRecs(g)))
    }

    /// Entries held (each about 0.8 KB at `K = 3`).
    pub fn held(&self) -> usize {
        self.e.iter().flatten().count()
    }
}

/// E1 (`c2p/defer`): `u32 n_g ++` per layer `u32 K ++` its records `++ r_l
/// ++ alpha_l ++ v_l`, from the store's [`DeferRec`]s only (DF-8, H4).
pub fn e1_payload(recs: &[DeferRec]) -> Vec<u8> {
    let mut b = (recs.len() as u32).to_le_bytes().to_vec();
    for r in recs {
        b.extend_from_slice(&records_block(&r.t1));
        for e in r.r.iter().chain([&r.alpha, &r.v]) {
            b.extend_from_slice(&e.to_bytes());
        }
    }
    b
}

/// The O-14 rules of a group end (G1-G3) and the store hook (H1, H3) on 1
/// chain. Transparent at `n_g = 1`: no group-end tag, no fault.
pub struct C2pGuard<F: FsChain> {
    inner: F,
    open: Option<Vec<u8>>,
    defers: Vec<Vec<u8>>,
    expect: Option<(u32, Vec<Vec<u8>>)>,
    last: Option<(bool, &'static [u8])>,
    dvals_ok: bool,
    beta_ok: bool,
    delta: bool,
    root_after_delta: bool,
    queried: bool,
    fault: Option<&'static [u8]>,
}

impl<F: FsChain> C2pGuard<F> {
    pub fn new(inner: F) -> Self {
        C2pGuard {
            inner,
            open: None,
            defers: Vec::new(),
            expect: None,
            last: None,
            dvals_ok: false,
            beta_ok: false,
            delta: false,
            root_after_delta: false,
            queried: false,
            fault: None,
        }
    }

    pub fn into_inner(self) -> F {
        self.inner
    }

    /// The first squeeze tag that came before what it requires.
    pub fn fault(&self) -> Option<&'static [u8]> {
        self.fault
    }

    /// H1: the bytes after `Params` of the last `c2p/open` forwarded.
    pub fn open_record(&self) -> Option<GuardRec> {
        self.open.clone().map(GuardRec)
    }

    /// H3: after `l_b`'s `c2p/alpha`, the other chains' records (ascending
    /// `l`) that `c2p/defer` must carry, layer by layer.
    pub fn expect_defer(&mut self, n_g: u32, g: GuardRecs) {
        self.expect = Some((n_g, g.0.into_iter().map(|x| x.0).collect()));
    }

    /// G1: 1 `c2p/defer` since the last `c2p/alpha` and, with the hook set,
    /// `u32 n_g` then each layer block starting with its record.
    fn g1(&self) -> bool {
        let [d] = self.defers.as_slice() else { return false };
        let Some((n_g, blocks)) = &self.expect else { return true };
        if d.len() < 4 || d[..4] != n_g.to_le_bytes() || blocks.len() != *n_g as usize || blocks.is_empty() {
            return false;
        }
        let fixed: usize = 4 + blocks.iter().map(Vec::len).sum::<usize>();
        let Some(rest) = d.len().checked_sub(fixed) else { return false };
        if rest % blocks.len() != 0 {
            return false;
        }
        let tail = rest / blocks.len();
        let mut at = 4;
        for b in blocks {
            if d.get(at..at + b.len()) != Some(b.as_slice()) {
                return false;
            }
            at += b.len() + tail;
        }
        at == d.len()
    }

    fn need(&mut self, tag: Tag, ok: bool) {
        if !ok && self.fault.is_none() {
            self.fault = Some(tag.bytes());
        }
    }

    fn on_squeeze(&mut self, tag: Tag) {
        match tag.bytes() {
            b"c2p/alpha" => self.defers.clear(),
            b"c2p/beta" => {
                self.beta_ok = self.g1();
                self.need(tag, self.beta_ok);
            }
            b"c2p/dred_ch" => self.need(tag, self.last == Some((true, DRED_ROUND.bytes()))),
            b"c2p/delta" => {
                self.need(tag, self.beta_ok && self.dvals_ok);
                self.delta = true;
            }
            b"c2p/query" | b"c2p/comb" if self.delta && !self.queried => {
                self.queried = true;
                self.need(tag, self.beta_ok && self.root_after_delta);
            }
            _ => {}
        }
        if tag.bytes() == DRED_CH.bytes() {
            self.dvals_ok = false;
        }
        self.last = Some((false, tag.bytes()));
    }
}

impl<F: FsChain> FsChain for C2pGuard<F> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        match tag.bytes() {
            b"c2p/open" if payload.len() >= PARAMS_LEN => self.open = Some(payload[PARAMS_LEN..].to_vec()),
            b"c2p/defer" => self.defers.push(payload.to_vec()),
            b"c2p/dvals" => self.dvals_ok = true,
            b"c2p/root" if self.delta => self.root_after_delta = true,
            _ => {}
        }
        self.last = Some((true, tag.bytes()));
        self.inner.absorb(tag, payload);
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<crate::fasr_next::field::B> {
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
}

/// A group-end check that refused.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum DeferSite {
    /// The `s0 + s1` check of end-reduction round `i`.
    DeferReduce(usize),
    /// The last round value against `sum_s beta^s eq(r_s, r*) w_s`.
    DeferFinal,
    /// Lengths: `ell_max` differs in the group, wire too short.
    Shape,
}

/// The group-end wire before the 10.7 items 3-8 (spec 11.7 (d) 7).
#[derive(Clone, Debug, PartialEq)]
pub struct GroupEndWire {
    pub rounds: Vec<[E; 3]>,
    pub w: Vec<E>,
}

impl GroupEndWire {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut b = Vec::new();
        self.rounds.iter().flatten().chain(&self.w).for_each(|e| b.extend_from_slice(&e.to_bytes()));
        b
    }

    /// `ell_max x 72 B` rounds, then `n_g x 24 B` values; returns the rest.
    pub fn parse(b: &[u8], ell: usize, n_g: usize) -> Option<(Self, &[u8])> {
        let n = 24 * (3 * ell + n_g);
        let es: Vec<E> = b.get(..n)?.chunks_exact(24).map(E::from_bytes).collect::<Option<_>>()?;
        let rounds = es[..3 * ell].chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
        Some((GroupEndWire { rounds, w: es[3 * ell..].to_vec() }, &b[n..]))
    }
}

/// What T7-T11 on `H = sum_s delta^s h_(l_s)` need from E1-E5.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupEndOut {
    pub r_star: Vec<E>,
    pub delta: E,
    /// `H~(r*) = sum_s delta^s w_s`.
    pub h_claim: E,
}

pub fn challenge(ch: &mut dyn FsChain, tag: Tag) -> E {
    let c = ch.squeeze_coords(tag, 3);
    let f = |i: usize| F::from_canonical(canon(c[i])).expect("canonical limb");
    E([f(0), f(1), f(2)])
}

fn eq(a: &[E], b: &[E]) -> E {
    a.iter().zip(b).fold(E::ONE, |acc, (&x, &y)| acc * gf::eq1(x, y))
}

/// Kill checks (test builds only): turn `DeferReduce` / `DeferFinal` off.
#[cfg(any(test, feature = "test-support"))]
pub mod kill {
    use std::cell::Cell;
    thread_local! {
        pub static REDUCE_OFF: Cell<bool> = const { Cell::new(false) };
        pub static FINAL_OFF: Cell<bool> = const { Cell::new(false) };
        /// F-ML13 kill twin: `beta`, `delta` powers in descending `l`.
        pub static DESCENDING: Cell<bool> = const { Cell::new(false) };
    }
}

fn live(s: &DeferSite) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    return match s {
        DeferSite::DeferReduce(_) => !kill::REDUCE_OFF.with(|c| c.get()),
        DeferSite::DeferFinal => !kill::FINAL_OFF.with(|c| c.get()),
        DeferSite::Shape => true,
    };
    #[cfg(not(any(test, feature = "test-support")))]
    {
        let _ = s;
        true
    }
}

fn descending() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    return kill::DESCENDING.with(|c| c.get());
    #[cfg(not(any(test, feature = "test-support")))]
    false
}

/// Powers `x^s` for `s` in ascending `l` (DF: `s` numbers the group from 0).
fn powers(x: E, n: usize) -> Vec<E> {
    let mut p: Vec<E> = std::iter::successors(Some(E::ONE), |&a| Some(a * x)).take(n).collect();
    if descending() {
        p.reverse();
    }
    p
}

/// E1-E5 of a group end on `C_(l_b)` (spec 11.7 (d) 3). `recs` ascending `l`
/// from the [`DeferStore`]; never from the proof (DF-8).
pub fn verify_group_end_e(ch: &mut dyn FsChain, recs: &[DeferRec], wire: &GroupEndWire) -> Result<GroupEndOut, DeferSite> {
    let n = recs.len();
    let ell = recs.first().map_or(0, |r| r.r.len());
    if n < 2 || recs.iter().any(|r| r.r.len() != ell) || wire.rounds.len() != ell || wire.w.len() != n {
        return Err(DeferSite::Shape);
    }
    ch.absorb(DEFER, &e1_payload(recs));
    let beta = powers(challenge(ch, BETA), n);
    let mut sigma = recs.iter().zip(&beta).fold(E::ZERO, |a, (r, b)| a + *b * r.v);
    let mut rs = Vec::with_capacity(ell);
    for (i, s) in wire.rounds.iter().enumerate() {
        let site = DeferSite::DeferReduce(i);
        if s[0] + s[1] != sigma && live(&site) {
            return Err(site);
        }
        let mut b = Vec::with_capacity(72);
        s.iter().for_each(|e| b.extend_from_slice(&e.to_bytes()));
        ch.absorb(DRED_ROUND, &b);
        let x = challenge(ch, DRED_CH);
        sigma = gf::interp2(s, x);
        rs.push(x);
    }
    let mut b = Vec::with_capacity(24 * n);
    wire.w.iter().for_each(|e| b.extend_from_slice(&e.to_bytes()));
    ch.absorb(DVALS, &b);
    let fin = recs.iter().zip(&beta).zip(&wire.w).fold(E::ZERO, |a, ((r, bp), w)| a + *bp * eq(&r.r, &rs) * *w);
    if fin != sigma && live(&DeferSite::DeferFinal) {
        return Err(DeferSite::DeferFinal);
    }
    let delta = challenge(ch, DELTA);
    let h_claim = powers(delta, n).iter().zip(&wire.w).fold(E::ZERO, |a, (d, w)| a + *d * *w);
    Ok(GroupEndOut { r_star: rs, delta, h_claim })
}

#[cfg(test)]
mod tests;
