//! Deferred layer openings (lemma P-DEFER, `RSND/p_defer.txt` 2-3, DF-1 to
//! DF-9; spec v1.4.1 10.7 as P-DEFER amends it).
//!
//! Per layer, T1-T6 as today ([`super::pcs::open_prefix`]); the layer keeps
//! the folded `h_l` (`2^ell` E values), its point `r_l` and its value `v_l`.
//! Per group of `|g|` consecutive layers (in P4 order), on the chain of the
//! group's last layer, right after its prefix:
//!
//! * E1 absorb `c2p/defer` (v1.4.3 9.4): `u32 n_g` then per layer of the group,
//!   ascending `l`: `u32 K ++` the `K` T1 records (49 B) `++ r_l ++ alpha_l ++
//!   v_l` (`r_l` has `ell` E coordinates).
//! * E2 squeeze `c2p/beta`.
//! * E3 `ell` rounds: absorb `c2p/dred_round` (`s(0), s(1), s(2)`), squeeze
//!   `c2p/dred_ch`: the sum-check of `sum_x sum_s beta^s eq(r_s, x) h_s(x) =
//!   sum_s beta^s v_s` (degree 2), ending at the point `r*`.
//! * E4 absorb `c2p/dvals`: `w_s = h_s~(r*)` ascending; final check
//!   `sum_s beta^s eq(r_s, r*) w_s`.
//! * E5 squeeze `c2p/delta`; `H = sum_s delta^s h_s`, claim `H~(r*) =
//!   sum_s delta^s w_s`.
//! * Then T7-T11 once on `H` over the base trees of every commitment of the
//!   group (`pcs::open_rest`), with the root of `g_1` before the round-0
//!   indices (RED-1).
//!
//! `|g| = 1` has no E1-E5: T7 follows T6 on `h_l`, so it equals this
//! reference's layer opening ([`open_single_end`]); a whole proof is not
//! byte-equal to a pre-v1.4.3 one (SB14 row 13, format-6 header). The chains are the caller's: DF-4
//! (the group end runs on the chain that absorbed every earlier prefix of
//! the group) is the sync rule of C4, not enforced here. Tail labels of a
//! group end with `|g| >= 2` take the labels of `l_b` at opening index 0 (DF-9,
//! mode 7: salts `(l_b, 0x100 + i, leaf)`, `tree_domain` `0xC2010000 | i`), the
//! labels of `l_b`'s own tail at `|g| = 1`; they are injective in the proof
//! because no other layer of the group runs a tail. A group of 2 or more runs in
//! mode 0 and mode 7 (lemma H1-ZK-D: `h_l` carries the layer's mask rows);
//! modes 1 and 3 refuse by name.

use super::merkle::Digest;
use super::params::{self, Params};
use super::pcs::*;
use crate::fasr_next::field::ChallengeField;
use crate::fasr_next::fs::{FsChain, Tag};
use crate::goldilocks::{eq_eval, eq_weights_serial};

pub const DEFER: Tag = Tag::new(b"c2p/defer");
pub const BETA: Tag = Tag::new(b"c2p/beta");
pub const DRED_ROUND: Tag = Tag::new(b"c2p/dred_round");
pub const DRED_CH: Tag = Tag::new(b"c2p/dred_ch");
pub const DVALS: Tag = Tag::new(b"c2p/dvals");
pub const DELTA: Tag = Tag::new(b"c2p/delta");
/// The 6 new tags of a group end.
pub const DEFER_TAGS: [Tag; 6] = [DEFER, BETA, DRED_ROUND, DRED_CH, DVALS, DELTA];

/// The refusal of a group of 2 or more in a mode no group lemma covers.
const MODE_REFUSAL: &str = "C2' schedule not allowed in a hiding mode";

fn group_mode_ok(mode: u8) -> bool {
    mode == MODE_OPEN || mode == MODE_H1K3E
}

/// The partition of `layers` layers into groups of `n_g` consecutive layers in
/// P4 order (`l = L-1 .. 0`; spec v1.4.3 11.7 (d) item 1): `n_g` divides `L`;
/// group `k` holds layers `L - 1 - k n_g` down to `L - (k + 1) n_g`, listed
/// ascending. `n_g = 1` is the per-layer opening, `n_g = L` full deferral. The
/// last layer of a group in P4 order is its smallest `l` (`l_b`, the chain of
/// the group end).
pub fn partition(layers: u32, n_g: u32) -> Result<Vec<Vec<u32>>, C2pError> {
    if layers == 0 || n_g == 0 || layers % n_g != 0 {
        return Err(C2pError::BadInput("C2' schedule differs from the statement"));
    }
    Ok((0..layers / n_g)
        .map(|k| {
            let hi = layers - k * n_g;
            (hi - n_g..hi).collect()
        })
        .collect())
}

/// Prover input of 1 layer of a group.
pub struct DeferLayer<'a, E> {
    pub layer: u32,
    pub coms: Vec<&'a Committed>,
    pub st: PrefixState<E>,
    /// The roots published at P2 and absorbed (the regeneration check).
    pub published: Vec<Digest>,
}

/// The group-end messages: E3, E4, then T7-T11.
#[derive(Clone, Debug, PartialEq)]
pub struct GroupEnd<E> {
    pub red: Vec<[E; 3]>,
    pub dvals: Vec<E>,
    pub rest: Rest<E>,
}

impl<E: ChallengeField> GroupEnd<E> {
    fn as_opening(&self) -> Opening<E> {
        Opening {
            zk_vals: vec![],
            sc_reduce: vec![],
            row_vals: vec![],
            tail_roots: self.rest.tail_roots.clone(),
            ood_ans: self.rest.ood_ans.clone(),
            final_msg: self.rest.final_msg.clone(),
            sc_tail: self.rest.sc_tail.clone(),
            base_open: self.rest.base_open.clone(),
            tail_open: self.rest.tail_open.clone(),
        }
    }
    /// Wire form: `ell` rounds of 3 E, `|g|` values, then the opening wire.
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut v = Vec::new();
        for s in &self.red {
            v.extend(ebytes(s));
        }
        v.extend(ebytes(&self.dvals));
        v.extend(self.as_opening().to_bytes());
        v
    }
    pub fn pruned_bytes(&self) -> usize {
        let o = self.as_opening();
        self.red.len() * 3 * 8 * E::DEGREE + self.dvals.len() * 8 * E::DEGREE + o.pruned_bytes()
    }
}

/// The T1 record of 1 commitment (49 B, as 10.7 T1 after `Params`).
fn t1_record(r: &CommitmentRef) -> Vec<u8> {
    let mut v = r.root.to_vec();
    for x in [r.shape.log_n, r.shape.log_m, r.cfg.layer, r.cfg.oracle] {
        v.extend_from_slice(&x.to_le_bytes());
    }
    v.push(r.cfg.mode());
    v
}

/// The `c2p/defer` payload (v1.4.3 9.4): `u32 n_g ++` per layer ascending:
/// `u32 K ++` the `K` T1 records `++ pt(ell_max) of r_l ++ alpha_l ++ v_l`.
pub(super) fn e1_payload<E: ChallengeField>(items: &[(Vec<CommitmentRef>, &[E], E, E)]) -> Vec<u8> {
    let mut buf = (items.len() as u32).to_le_bytes().to_vec();
    for (refs, r, alpha, v) in items {
        buf.extend_from_slice(&(refs.len() as u32).to_le_bytes());
        for x in refs {
            buf.extend(t1_record(x));
        }
        buf.extend(ebytes(r));
        buf.extend(ebytes(&[*alpha]));
        buf.extend(ebytes(&[*v]));
    }
    buf
}

fn ebytes<E: ChallengeField>(v: &[E]) -> Vec<u8> {
    let mut out = vec![0u8; v.len() * 8 * E::DEGREE];
    for (i, x) in v.iter().enumerate() {
        x.write_le(&mut out[i * 8 * E::DEGREE..(i + 1) * 8 * E::DEGREE]);
    }
    out
}

fn assert_roots(l: &DeferLayer<'_, impl ChallengeField>) -> Result<(), C2pError> {
    if l.coms.len() != l.published.len() || l.coms.iter().zip(&l.published).any(|(c, r)| c.root() != *r) {
        return Err(C2pError::BadInput("regenerated commitment differs from its root"));
    }
    Ok(())
}

/// `|g| = 1`: T7-T11 follow T6 on `h_l` (today's bytes). The root assert of
/// the layer-end fold runs first.
pub fn open_single_end<E: ChallengeField, F: FsChain>(
    l: DeferLayer<'_, E>,
    p: &Params,
    tr: &mut F,
) -> Result<Rest<E>, C2pError> {
    assert_roots(&l)?;
    let label = l.coms[0].cfg.layer;
    let sched = params::schedule(l.coms.iter().map(|c| c.shape.ell()).max().expect("coms"), p)?;
    Ok(open_rest(&l.coms, l.st.h.clone(), &l.st.r, &sched, label, p, tr))
}

/// The group end (`|g| >= 2`), prover side. `layers` ascending by `layer`.
pub fn open_group_end<E: ChallengeField, F: FsChain>(
    layers: &[DeferLayer<'_, E>],
    p: &Params,
    tr: &mut F,
) -> Result<GroupEnd<E>, C2pError> {
    let g = layers.len();
    if g < 2 {
        return Err(C2pError::BadInput("group of 1: no group end"));
    }
    if layers.windows(2).any(|w| w[0].layer >= w[1].layer) {
        return Err(C2pError::BadInput("group layers not ascending"));
    }
    if layers.iter().any(|l| l.coms.iter().any(|c| !group_mode_ok(c.cfg.mode()))) {
        return Err(C2pError::BadInput(MODE_REFUSAL));
    }
    for l in layers {
        assert_roots(l)?;
    }
    let ell = layers[0].st.r.len();
    if layers.iter().any(|l| l.st.r.len() != ell || l.st.h.len() != 1usize << ell) {
        return Err(C2pError::BadInput("shape"));
    }
    let flat: Vec<&Committed> = layers.iter().flat_map(|l| l.coms.iter().copied()).collect();
    let ell_max = flat.iter().map(|c| c.shape.ell()).max().expect("coms");
    let sched = params::schedule(ell_max, p)?;
    if sched.ell as usize != ell {
        return Err(C2pError::BadInput("shape"));
    }
    // E1, E2.
    let items: Vec<_> = layers
        .iter()
        .map(|l| (l.coms.iter().map(|c| c.public()).collect::<Vec<_>>(), &l.st.r[..], l.st.alpha, l.st.v))
        .collect();
    tr.absorb(DEFER, &e1_payload(&items));
    let beta = E::challenge(tr, BETA);
    let bp = powers(beta, g);
    // E3.
    let mut hs: Vec<Vec<E>> = layers.iter().map(|l| l.st.h.clone()).collect();
    let mut eqs: Vec<Vec<E>> = layers.iter().map(|l| eq_weights_serial(&l.st.r)).collect();
    let mut claim: E = layers.iter().zip(&bp).map(|(l, b)| *b * l.st.v).sum();
    let mut red = Vec::with_capacity(ell);
    let mut r_star = Vec::with_capacity(ell);
    for _ in 0..ell {
        let mut s = [E::zero(); 3];
        for (s_i, (h, e)) in hs.iter().zip(&eqs).enumerate() {
            let rp = round_poly(h, e);
            for t in 0..3 {
                s[t] += bp[s_i] * rp[t];
            }
        }
        debug_assert_eq!(s[0] + s[1], claim, "end reduction round");
        tr.absorb(DRED_ROUND, &ebytes(&s));
        let r = E::challenge(tr, DRED_CH);
        for (h, e) in hs.iter_mut().zip(eqs.iter_mut()) {
            fold_lowest(h, r);
            fold_lowest(e, r);
        }
        claim = interp3(&s, r);
        red.push(s);
        r_star.push(r);
    }
    // E4, E5.
    let dvals: Vec<E> = hs.iter().map(|h| h[0]).collect();
    tr.absorb(DVALS, &ebytes(&dvals));
    let delta = E::challenge(tr, DELTA);
    let dp = powers(delta, g);
    let mut big_h = vec![E::zero(); 1usize << ell];
    for (l, d) in layers.iter().zip(&dp) {
        for (a, b) in big_h.iter_mut().zip(&l.st.h) {
            *a += *d * *b;
        }
    }
    let rest = open_rest(&flat, big_h, &r_star, &sched, flat[0].cfg.layer, p, tr);
    Ok(GroupEnd { red, dvals, rest })
}

/// What the verifier holds of 1 layer of a group: its own T4 point, its own
/// T6 claim, its row coefficients and commitments (from `verify_prefix`).
pub struct DeferEntry<E> {
    pub layer: u32,
    pub refs: Vec<CommitmentRef>,
    pub r: Vec<E>,
    pub alpha: E,
    pub v: E,
    pub ap: Vec<E>,
}

/// The group end, verifier side. `expected_layers` is the auditor-held
/// partition entry (DF-1); entries come from the verifier's own prefixes
/// (DF-8).
pub fn verify_group_end<E: ChallengeField, F: FsChain>(
    expected_layers: &[u32],
    entries: &[DeferEntry<E>],
    p: &Params,
    ge: &GroupEnd<E>,
    tr: &mut F,
    log: &mut QueryLog,
) -> Result<(), C2pError> {
    let g = entries.len();
    if g < 2 || ge.dvals.len() != g || entries.iter().map(|e| e.layer).collect::<Vec<_>>() != expected_layers {
        return Err(C2pError::BadInput("C2' schedule differs from the statement"));
    }
    if entries.iter().any(|e| e.refs.iter().any(|r| !group_mode_ok(r.cfg.mode()))) {
        return Err(C2pError::BadInput(MODE_REFUSAL));
    }
    let flat: Vec<CommitmentRef> = entries.iter().flat_map(|e| e.refs.iter().copied()).collect();
    let ell = entries[0].r.len();
    let ell_max = flat.iter().map(|r| r.shape.ell()).max().expect("refs");
    let sched = params::schedule(ell_max, p)?;
    if sched.ell as usize != ell
        || entries.iter().any(|e| e.r.len() != ell)
        || ge.red.len() != ell
    {
        return Err(C2pError::Refused("shape"));
    }
    let items: Vec<_> = entries.iter().map(|e| (e.refs.clone(), &e.r[..], e.alpha, e.v)).collect();
    tr.absorb(DEFER, &e1_payload(&items));
    let beta = E::challenge(tr, BETA);
    let bp = powers(beta, g);
    let mut claim: E = entries.iter().zip(&bp).map(|(e, b)| *b * e.v).sum();
    let mut r_star = Vec::with_capacity(ell);
    for s in &ge.red {
        if s[0] + s[1] != claim {
            return Err(C2pError::Refused("dred_round"));
        }
        tr.absorb(DRED_ROUND, &ebytes(s));
        let r = E::challenge(tr, DRED_CH);
        claim = interp3(s, r);
        r_star.push(r);
    }
    tr.absorb(DVALS, &ebytes(&ge.dvals));
    let fin: E = entries.iter().zip(&bp).zip(&ge.dvals).map(|((e, b), w)| *b * eq_eval(&e.r, &r_star) * *w).sum();
    if fin != claim {
        return Err(C2pError::Refused("dred_final"));
    }
    let delta = E::challenge(tr, DELTA);
    let dp = powers(delta, g);
    let sigma: E = dp.iter().zip(&ge.dvals).map(|(d, w)| *d * *w).sum();
    let mut coefs = Vec::new();
    for (e, d) in entries.iter().zip(&dp) {
        coefs.extend(e.ap.iter().map(|a| *d * *a));
    }
    verify_rest(&flat, &sched, &coefs, sigma, &r_star, p, &ge.rest, flat[0].cfg.layer, tr, log)
}

fn powers<E: ChallengeField>(x: E, n: usize) -> Vec<E> {
    let mut v = Vec::with_capacity(n);
    let mut c = E::one();
    for _ in 0..n {
        v.push(c);
        c *= x;
    }
    v
}
