//! Exp (LogUp* wide-exp) tests: honest slices and forgeries that must be
//! refused. Each forgery prints one `FORGERY name: ...` line.

use super::*;
use crate::fasr_next::exp::{ExpLayer, block_subpoint, mask_mle};
use crate::fasr_next::field::P;
use crate::fasr_next::fs::{Blake3Chain, Event, KIND_ABSORB, RecordingChain, Tag};
use crate::fasr_next::order::OrderGuard;
use crate::fasr_next::site::{Site, clear_reject, last_reject, mutate};
use crate::goldilocks::Goldilocks2;
use ark_ff::Field;
use zkml_verifier::fasr_next::*;
type E = Goldilocks2;

/// The range split; `FASR_D2_PROD` set: production 24 (and qb 31, dmb 32).
fn rt_t() -> u32 {
    if prod() { crate::fasr_next::range::RT } else { 10 }
}
fn prod() -> bool {
    std::env::var_os("FASR_D2_PROD").is_some()
}
/// `FASR_D2_SHARD=i/n`: a long box census runs class `c` only if
/// `c % n == i` (every class runs in exactly one shard). Unset: all.
pub(super) fn in_shard(c: usize) -> bool {
    let Ok(v) = std::env::var("FASR_D2_SHARD") else {
        return true;
    };
    let (i, n) = v.split_once('/').expect("FASR_D2_SHARD=i/n");
    let (i, n): (usize, usize) = (i.parse().unwrap(), n.parse().unwrap());
    c % n == i
}
const LB_T: u32 = 4;
const HB_T: u32 = 2;
const SPAN_T: u32 = 5;
const FRAC_T: u32 = 3;

fn pts<C: ChallengeField>(seed: u64, n: usize) -> Vec<C> {
    (0..n as u64)
        .map(|i| {
            let a = seed
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_add(i.wrapping_mul(0xD1B5_4A32_D192_ED03));
            let c: Vec<B> = (0..C::DEGREE as u32)
                .map(|k| B::from(a.rotate_left(17 * k) % P))
                .collect();
            C::from_coords(&c).unwrap()
        })
        .collect()
}

fn chain_for(field_id: u32, policy: u8) -> Blake3Chain {
    Blake3Chain::new(b"fasr-d2-exp-test", policy, field_id, &[7u8; 32])
}

/// A small exp statement; `d` is filled by [`honest`].
pub(in crate::fasr_next::harness) fn ex_layer(heads: usize, log_s: usize, depth: usize) -> ExpLayer {
    ExpLayer {
        log_s,
        depth,
        lb: LB_T,
        hb: HB_T,
        span: SPAN_T,
        frac: FRAC_T,
        max_d: 1 << 20,
        tab: (0..1u64 << LB_T).map(|j| B::from(64 - 3 * j)).collect(),
        d: vec![Vec::new(); heads],
    }
}

fn rnd(seed: u64, k: u64) -> u64 {
    let x = seed
        .wrapping_add(k)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(29);
    x ^ (x >> 31)
}

/// Fill `ex.d` from a witness.
fn set_d(ex: &mut ExpLayer, ew: &ExpWitness) {
    let blocks = ex.blocks();
    ex.d = ew
        .heads
        .iter()
        .map(|hw| {
            blocks
                .iter()
                .zip(&hw.blocks)
                .map(|(&blk, bw)| {
                    let (nr, nc, _) = blk;
                    let e = exp_prove::block_e(blk, bw);
                    (0..1usize << nr)
                        .map(|r| (0..1usize << nc).map(|c| canon(e[(r << nc) + c])).sum())
                        .collect()
                })
                .collect()
        })
        .collect();
}

/// An honest witness: per row one attained column (`u = 0`, `att = 1`),
/// other unmasked `u` in `[0, OFF)`, masked `u` in `[OFF, 2 OFF)`.
pub(in crate::fasr_next::harness) fn honest(ex: &mut ExpLayer, seed: u64) -> ExpWitness {
    let off = 1u64 << ex.span;
    let mask = (1u64 << ex.lb) - 1;
    let mut heads = Vec::new();
    for h in 0..ex.heads() {
        let s = 1usize << ex.log_s;
        let smax: Vec<B> = (0..s)
            .map(|r| B::from(100 + rnd(seed, (h * 1000 + r) as u64) % 50))
            .collect();
        let mut blocks = Vec::new();
        for (nr, nc, row_lo) in ex.blocks() {
            let n = nr + nc;
            let mut bw = ExpBlockWit {
                lo: vec![0; 1 << n],
                hi: vec![0; 1 << n],
                att: vec![0; 1 << n],
                a: vec![B::from(0u64); 1 << n],
                bz: vec![B::from(0u64); 1 << n],
            };
            for r in 0..1usize << nr {
                let row = row_lo + r;
                let star = (rnd(seed, (h * 7919 + row) as u64) as usize) % (row + 1);
                for c in 0..1usize << nc {
                    let x = (r << nc) + c;
                    let k = (h * 100_000 + row * 100 + c) as u64;
                    let u = if c > row {
                        off + rnd(seed, k) % off
                    } else if c == star {
                        0
                    } else {
                        1 + rnd(seed, k) % (off - 1)
                    };
                    bw.lo[x] = u & mask;
                    bw.hi[x] = u >> ex.lb;
                    bw.att[x] = (c == star) as u64;
                    bw.a[x] = ex.tab[(u & mask) as usize];
                    bw.bz[x] = B::from((u >> ex.lb == 0) as u64);
                }
            }
            blocks.push(bw);
        }
        heads.push(ExpHeadWit { smax, blocks });
    }
    let ew = ExpWitness { heads };
    set_d(ex, &ew);
    ew
}

pub(in crate::fasr_next::harness) fn exp_claims<C: ChallengeField>(ex: &ExpLayer, ew: &ExpWitness) -> Vec<CastClaim<C>> {
    ew.heads
        .iter()
        .enumerate()
        .map(|(h, hw)| {
            let r_out = pts(300 + h as u64, 2 * ex.log_s);
            CastClaim {
                y: mle(&lift(&exp_prove::dense_e(ex, hw)), &r_out),
                r_out,
            }
        })
        .collect()
}

fn stmt(ex: ExpLayer, policy: u8) -> LayerStmt {
    LayerStmt {
        layer: 2,
        rt: rt_t(),
        policy,
        casts: Vec::new(),
        reqs: Vec::new(),
        exp: Some(ex),
        c2p: false,
        version: zkml_verifier::fasr_next::STMT_V2,
    }
}

/// R-g: the MLE at `rho` of the masked scaled block `score 2^-f - 2^26 mm`.
fn score_at<C: ChallengeField>(ex: &ExpLayer, ew: &ExpWitness, h: usize, b: usize, rho: &[C]) -> C {
    let blk = ex.blocks()[b];
    let (nr, nc, row_lo) = blk;
    let bw = &ew.heads[h].blocks[b];
    let off = (1u64 << ex.span) as i128;
    let mm = exp_prove::mask_col(blk);
    let col: Vec<C> = (0..1usize << (nr + nc))
        .map(|x| {
            let sm = ew.heads[h].smax[row_lo + (x >> nc)];
            let u = bw.lo[x] as i128 + ((bw.hi[x] as i128) << ex.lb);
            let m = canon(mm[x]) as i128;
            let raw = C::from_base(sm) - embed::<C>(u) + embed::<C>(off * m);
            raw * requant::pow2::<C>(-(ex.frac as i64)) - embed::<C>(m << 26)
        })
        .collect();
    mle(&col, rho)
}

thread_local! {
    /// A changed commitment: entry `.1` of message `.0` gets + 1 after the
    /// proof and before the verifier opens (the runners apply it).
    pub(super) static ORACLE_EDIT: std::cell::Cell<Option<(CommitId, usize)>> =
        const { std::cell::Cell::new(None) };
    /// The verifier's last absorb and squeeze tags before a refusal.
    static WHERE: std::cell::RefCell<String> = const { std::cell::RefCell::new(String::new()) };
    /// `exp/batch` squeezes before a refusal (6 per block reached).
    static N_BATCH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn last_tags(ev: &[Event]) -> String {
    let name = |k: u8| {
        ev.iter()
            .rev()
            .find(|e| e.kind == k)
            .map_or("-".into(), |e| String::from_utf8_lossy(e.tag).into_owned())
    };
    let n_sq = ev.iter().filter(|e| e.kind != KIND_ABSORB).count();
    format!(
        "last absorb {}, last squeeze {} (#{n_sq})",
        name(KIND_ABSORB),
        name(0x5A)
    )
}

type XTamper<'a, C> = &'a dyn Fn(&mut LayerProof<C>, &mut Vec<CastClaim<C>>, &mut LayerStmt);

/// Prove and verify a slice with exp heads; `Ok` checks the emitted score
/// claims against the witness and that both transcripts agree.
#[allow(clippy::too_many_arguments)]
fn run_x<C: ChallengeField>(
    st: &LayerStmt,
    wits: &[CastWitness],
    rws: &[ReqWitness],
    cwits_claims: &[CastClaim<C>],
    rclaims: &[CastClaim<C>],
    ew: &ExpWitness,
    cheat: Cheat,
    tamper: Option<XTamper<C>>,
) -> Result<(), Option<Site>> {
    let ex = st.exp.as_ref().unwrap();
    let mut ph = phase1_x(st, wits, rws, Some(ew));
    let mut eclaims = exp_claims::<C>(ex, ew);
    if let Some((h, add)) = cheat.exp_claim_add {
        eclaims[h].y += C::from(add);
    }
    let mut pch = chain_for(C::FIELD_ID, st.policy);
    if cheat.exp_order == ExpOrder::IndexRootLate {
        let ids = ph.exp_ids.clone();
        absorb_p2_skip(st, &ph, &ids, &mut pch);
    } else {
        absorb_p2(st, &ph, &mut pch);
    }
    let mut proof = prove_layer_x(
        st,
        &mut ph,
        wits,
        rws,
        Some(ew),
        cwits_claims,
        rclaims,
        &eclaims,
        cheat,
        &mut pch,
    );
    let (mut vcl, mut vst) = (eclaims.clone(), st.clone());
    if let Some(t) = tamper {
        t(&mut proof, &mut vcl, &mut vst);
    }
    apply_edit(&mut ph.oracle);
    let mut vch = RecordingChain::new(chain_for(C::FIELD_ID, vst.policy));
    absorb_p2(st, &ph, &mut vch);
    clear_reject();
    let r = verify_layer(
        &vst,
        cwits_claims,
        rclaims,
        &vcl,
        &proof,
        &mut vch,
        &mut ph.oracle,
    );
    match r {
        Some(out) => {
            let nb = ex.blocks().len();
            assert_eq!(out.scores.len(), ex.nb());
            for (k, sc) in out.scores.iter().enumerate() {
                let want = score_at(ex, ew, k / nb, k % nb, &sc.point);
                assert_eq!(sc.value, want, "score claim of block {k}");
            }
            assert_eq!(pch.digest(), vch.digest(), "transcripts agree");
            Ok(())
        }
        None => {
            WHERE.with(|w| *w.borrow_mut() = last_tags(&vch.events));
            let nb = vch.events.iter().filter(|e| e.tag == b"exp/batch").count();
            N_BATCH.with(|c| c.set(nb));
            Err(last_reject())
        }
    }
}

/// Apply [`ORACLE_EDIT`] (if set) to the prover's oracle.
pub(super) fn apply_edit(o: &mut Oracle) {
    if let Some((id, x)) = ORACLE_EDIT.with(|e| e.get()) {
        o.msgs.get_mut(&id).expect("an edited commitment exists").0[x] += B::from(1u64);
    }
}

/// What the prover half of [`run_e`] leaves for the verifier, so post-prove
/// message tampers and kills on the same honest witness share 1 proof.
struct ExpProved<'a, C: ChallengeField> {
    st: &'a LayerStmt,
    ew: &'a ExpWitness,
    cheat: Cheat,
    inner: Option<ExpInner<C>>,
    state: (u128, u8, u64),
    asked: u128,
}

struct ExpInner<C: ChallengeField> {
    ph: Phase1,
    eclaims: Vec<CastClaim<C>>,
    proof: LayerProof<C>,
    p_digest: [u8; 32],
    mark: (usize, usize),
}

fn run_e_prove<'a, C: ChallengeField>(
    st: &'a LayerStmt,
    ew: &'a ExpWitness,
    cheat: Cheat,
) -> ExpProved<'a, C> {
    let state = crate::fasr_next::site::mutation_state();
    crate::fasr_next::site::reset_on_asked();
    let inner = exp_prove_inner::<C>(st, ew, cheat);
    let asked = crate::fasr_next::site::on_asked();
    ExpProved {
        st,
        ew,
        cheat,
        inner: Some(inner),
        state,
        asked,
    }
}

fn exp_prove_inner<C: ChallengeField>(
    st: &LayerStmt,
    ew: &ExpWitness,
    cheat: Cheat,
) -> ExpInner<C> {
    let ex = st.exp.as_ref().unwrap();
    let mut ph = phase1_x(st, &[], &[], Some(ew));
    let mut eclaims = exp_claims::<C>(ex, ew);
    if let Some((h, add)) = cheat.exp_claim_add {
        eclaims[h].y += C::from(add);
    }
    let mut pch = chain_for(C::FIELD_ID, st.policy);
    if cheat.exp_order == ExpOrder::IndexRootLate {
        let ids = ph.exp_ids.clone();
        absorb_p2_skip(st, &ph, &ids, &mut pch);
    } else {
        absorb_p2(st, &ph, &mut pch);
    }
    let proof = prove_layer_x(
        st,
        &mut ph,
        &[],
        &[],
        Some(ew),
        &[],
        &[],
        &eclaims,
        cheat,
        &mut pch,
    );
    let (p_digest, mark) = (pch.digest(), (ph.oracle.log.len(), ph.oracle.claims.len()));
    ExpInner {
        ph,
        eclaims,
        proof,
        p_digest,
        mark,
    }
}

impl<C: ChallengeField> ExpProved<'_, C> {
    fn verify(&mut self, tamper: Option<XTamper<C>>) -> Result<(), Option<Site>> {
        let now = crate::fasr_next::site::mutation_state();
        let (t, a) = (self.state.1, self.state.2);
        let reuse = now.1 == t && now.2 == a && (now.0 ^ self.state.0) & self.asked == 0;
        if !reuse {
            self.inner = None;
            *self = run_e_prove(self.st, self.ew, self.cheat);
        }
        let (st, ew) = (self.st, self.ew);
        let ex = st.exp.as_ref().unwrap();
        let ExpInner {
            ph,
            eclaims,
            proof: proof0,
            p_digest,
            mark,
        } = self.inner.as_mut().expect("the prover half");
        ph.oracle.log.truncate(mark.0);
        ph.oracle.claims.truncate(mark.1);
        let mut proof = proof0.clone();
        let (mut vcl, mut vst) = (eclaims.clone(), st.clone());
        if let Some(t) = tamper {
            t(&mut proof, &mut vcl, &mut vst);
        }
        let edit = ORACLE_EDIT.with(|e| e.get());
        if let Some((id, x)) = edit {
            ph.oracle.msgs.get_mut(&id).expect("an edited commitment exists").0[x] += B::from(1u64);
        }
        let mut vch = RecordingChain::new(chain_for(C::FIELD_ID, vst.policy));
        absorb_p2(st, ph, &mut vch);
        clear_reject();
        let r = verify_layer(&vst, &[], &[], &vcl, &proof, &mut vch, &mut ph.oracle);
        if let Some((id, x)) = edit {
            ph.oracle.msgs.get_mut(&id).expect("an edited commitment exists").0[x] -= B::from(1u64);
        }
        match r {
            Some(out) => {
                let nb = ex.blocks().len();
                assert_eq!(out.scores.len(), ex.nb());
                for (k, sc) in out.scores.iter().enumerate() {
                    let want = score_at(ex, ew, k / nb, k % nb, &sc.point);
                    assert_eq!(sc.value, want, "score claim of block {k}");
                }
                assert_eq!(*p_digest, vch.digest(), "transcripts agree");
                Ok(())
            }
            None => {
                WHERE.with(|w| *w.borrow_mut() = last_tags(&vch.events));
                let nb = vch.events.iter().filter(|e| e.tag == b"exp/batch").count();
                N_BATCH.with(|c| c.set(nb));
                Err(last_reject())
            }
        }
    }
}

fn run_e<C: ChallengeField>(
    st: &LayerStmt,
    ew: &ExpWitness,
    cheat: Cheat,
    tamper: Option<XTamper<C>>,
) -> Result<(), Option<Site>> {
    run_e_prove::<C>(st, ew, cheat).verify(tamper)
}

fn report(name: &str, r: &Result<(), Option<Site>>) {
    match r {
        Ok(()) => println!("FORGERY {name}: ACCEPTED"),
        Err(s) => {
            let at = WHERE.with(|w| w.borrow().clone());
            println!("FORGERY {name}: REJECTED at {s:?} ({at})")
        }
    }
}

fn forge(
    name: &str,
    st: &LayerStmt,
    ew: &ExpWitness,
    cheat: Cheat,
    tamper: Option<XTamper<E>>,
) -> Result<(), Option<Site>> {
    // k = 3 first: the k = 2 run sets the refusal place the caller reads.
    let r3 = tamper
        .is_none()
        .then(|| run_e::<crate::fasr_next::field::gl3::Gl3>(st, ew, cheat, None));
    let r = run_e::<E>(st, ew, cheat, tamper);
    report(name, &r);
    if let Some(r3) = r3 {
        report(&format!("{name} (k = 3)"), &r3);
        assert_eq!(r3, r, "{name}: the k = 3 verdict equals k = 2");
    }
    r
}

/// The standard slice: 2 heads, `S = 8`, blocks `n_b = 4, 5`.
fn std_slice() -> (LayerStmt, ExpWitness) {
    let mut ex = ex_layer(2, 3, 1);
    let ew = honest(&mut ex, 11);
    (stmt(ex, 0), ew)
}

/// Re-derive `D` and the statement from a forged witness.
fn restate(st: &LayerStmt, ew: &ExpWitness) -> LayerStmt {
    let mut st = st.clone();
    set_d(st.exp.as_mut().unwrap(), ew);
    st
}

/// Was the last refusal in round 1 of the X7 `TabExp` DS?
/// Assert the refusal site and the verifier's last tags at the refusal.
/// At the production widths the event index `(#n)` moves (the range
/// trees are deeper); the tag pair must still match.
fn assert_refused(r: &Result<(), Option<Site>>, site: Site, at: &str, name: &str) {
    assert_eq!(*r, Err(Some(site)), "{name}");
    let got = WHERE.with(|w| w.borrow().clone());
    let pair = |s: &str| s.split(" (#").next().unwrap_or(s).to_string();
    if prod() {
        assert_eq!(pair(&got), pair(at), "{name}: refusal place");
    } else {
        assert_eq!(got, at, "{name}: refusal place");
    }
}

fn in_tab_ds() -> bool {
    WHERE.with(|w| {
        w.borrow()
            .starts_with("last absorb sc/round, last squeeze ls/ip_batch")
    })
}

/// The first unmasked position of block `b` of head 0 with `hi == want_hi`
/// and `att == 0`.
fn find_pos(st: &LayerStmt, ew: &ExpWitness, b: usize, want_hi: bool) -> usize {
    let blk = st.exp.as_ref().unwrap().blocks()[b];
    let mm = exp_prove::mask_col(blk);
    let bw = &ew.heads[0].blocks[b];
    (0..bw.lo.len())
        .find(|&x| canon(mm[x]) == 0 && (bw.hi[x] > 0) == want_hi && bw.att[x] == 0)
        .expect("a position of that kind")
}

#[test]
fn the_cover_and_the_public_mles_match_brute_force() {
    assert_eq!(
        crate::fasr_next::exp::cover(12, 3),
        vec![(9, 9, 0), (9, 10, 512), (10, 11, 1024), (11, 12, 2048)]
    );
    for blk in crate::fasr_next::exp::cover(4, 2) {
        let n = blk.0 + blk.1;
        let p: Vec<E> = pts(5, n);
        let want = mle(&lift::<E>(&exp_prove::mask_col(blk)), &p);
        assert_eq!(mask_mle(blk, &p), want, "mask {blk:?}");
    }
    // block_subpoint: the dense MLE is the sum of the weighted block MLEs.
    let (st, ew) = std_slice();
    let ex = st.exp.as_ref().unwrap();
    let pt: Vec<E> = pts(9, 2 * ex.log_s);
    let dense = mle(&lift::<E>(&exp_prove::dense_e(ex, &ew.heads[1])), &pt);
    let mut sum = E::from(0u64);
    for (&blk, bw) in ex.blocks().iter().zip(&ew.heads[1].blocks) {
        let (sub, w) = block_subpoint(ex.log_s, blk, &pt).unwrap();
        sum += w * mle(&lift::<E>(&exp_prove::block_e(blk, bw)), &sub);
    }
    assert_eq!(sum, dense);
}

#[test]
fn honest_exp_slices_are_accepted() {
    let (st, ew) = std_slice();
    assert_eq!(run_e::<E>(&st, &ew, Cheat::default(), None), Ok(()));
    // GF(p^3), one repetition.
    use crate::fasr_next::field::gl3::Gl3;
    assert_eq!(run_e::<Gl3>(&st, &ew, Cheat::default(), None), Ok(()));
    // A deeper cover: 3 blocks per head, one block at the TabExp depth.
    let mut ex = ex_layer(1, 4, 2);
    let ew = honest(&mut ex, 5);
    assert_eq!(ex.blocks(), vec![(2, 2, 0), (2, 3, 4), (3, 4, 8)]);
    assert_eq!(
        run_e::<E>(&stmt(ex, 0), &ew, Cheat::default(), None),
        Ok(())
    );
}

#[test]
fn the_cover_asserts_hold_from_one_to_sixteen_row_bits() {
    use crate::fasr_next::exp::cover;
    for ns in 1..=16usize {
        for depth in 0..=ns + 1 {
            let blocks = cover(ns, depth);
            let mut next = 0usize;
            for &(nr, nc, row_lo) in &blocks {
                assert_eq!(row_lo, next, "ns {ns} depth {depth}: rows in order");
                assert_eq!(row_lo % (1 << nr), 0, "ns {ns} depth {depth}");
                assert!(nc <= ns, "ns {ns} depth {depth}: nc <= ns");
                assert_eq!(1usize << nc, row_lo + (1 << nr), "ns {ns}");
                next = row_lo + (1 << nr);
            }
            assert_eq!(next, 1 << ns, "ns {ns} depth {depth}: rows cover S");
        }
    }
    assert_eq!(cover(1, 0), vec![(1, 1, 0)]);
    assert_eq!(cover(1, 3), vec![(1, 1, 0)]);
}

fn exp_slices_s2_honest<C: ChallengeField>(k_label: &str) {
    // S = 2: one block (nr, nc) = (1, 1) per head; H = 3 has a zero head.
    for (heads, depth) in [(1, 0), (2, 1), (3, 2)] {
        let mut ex = ex_layer(heads, 1, depth);
        let ew = honest(&mut ex, 41 + heads as u64);
        assert_eq!(ex.blocks(), vec![(1, 1, 0)]);
        let st = stmt(ex, 0);
        assert_eq!(st.exp.as_ref().unwrap().screen(), Some(()), "H {heads}");
        let r = run_e::<C>(&st, &ew, Cheat::default(), None);
        assert_eq!(r, Ok(()), "honest S = 2, H = {heads}{k_label}");
    }
}

#[test]
fn exp_slices_at_one_row_bit_accept_honest_k2() {
    exp_slices_s2_honest::<E>("");
}

#[test]
fn exp_slices_at_one_row_bit_accept_honest_k3() {
    use crate::fasr_next::field::gl3::Gl3;
    exp_slices_s2_honest::<Gl3>(", GF(p^3)");
}

#[test]
fn exp_slices_at_one_row_bit_refuse_cheats_and_messages() {
    let mut ex = ex_layer(2, 1, 0);
    let ew = honest(&mut ex, 43);
    let st = stmt(ex, 0);
    type T = Box<dyn Fn(&mut LayerProof<E>, &mut Vec<CastClaim<E>>, &mut LayerStmt)>;
    let one = E::from(1u64);
    fn ep(p: &mut LayerProof<E>) -> &mut crate::fasr_next::exp::ExpProof<E> {
        p.exp.as_mut().unwrap()
    }
    let cheats = [
        (
            "Y_hi[0] + 1",
            Cheat {
                exp_y_add: Some((0, 1, true)),
                ..Default::default()
            },
            Site::ExpLsIdentity,
        ),
        (
            "split v_0 + 1",
            Cheat {
                exp_split_add: Some((0, 0, 1)),
                ..Default::default()
            },
            Site::ExpSplit,
        ),
        (
            "claim v + 1",
            Cheat {
                exp_claim_add: Some((1, 1)),
                ..Default::default()
            },
            Site::ExpSplit,
        ),
    ];
    for (name, c, site) in cheats {
        let r = forge(&format!("exp S = 2: {name}"), &st, &ew, c, None);
        assert_eq!(r, Err(Some(site)), "{name}");
    }
    let cases: Vec<(&str, T, Site)> = vec![
        (
            "block final lo",
            Box::new(move |p, _, _| ep(p).heads[0].blocks[0].finals[0] += one),
            Site::ExpFinal,
        ),
        (
            "X0 smax final",
            Box::new(move |p, _, _| ep(p).epi.x0_final += one),
            Site::SmaxFinal,
        ),
        (
            "TabExp final",
            Box::new(move |p, _, _| ep(p).epi.tab_final += one),
            Site::ExpIpFinal,
        ),
        (
            "statement D_b[0] of head 1 + 1",
            Box::new(move |_, _, st| st.exp.as_mut().unwrap().d[1][0][0] += 1),
            Site::ScRoundSum,
        ),
        (
            "statement S = 1",
            Box::new(move |_, _, st| st.exp.as_mut().unwrap().log_s = 0),
            Site::Statement,
        ),
    ];
    // All 5 post-prove message tampers share 1 honest proof.
    let mut ep_hon = run_e_prove::<E>(&st, &ew, Cheat::default());
    for (name, t, site) in cases {
        let r = ep_hon.verify(Some(&*t));
        report(&format!("exp S = 2 message: {name}"), &r);
        assert_eq!(r, Err(Some(site)), "{name}");
    }
}

/// The proof's unit order of a slice (spec 9.7 R-f (1), the attention half
/// at `131adcb9`): the `x2` cast; per head `h` the requant, the exp head,
/// then the `q_roped` cast of head `h`; per KV group `g` the `k` cast, then
/// the `v` cast; then `n1_wide`; then the MLP-half casts in instance order.
/// Every composed test that runs units in the proof's order uses this one.
pub(super) fn rf1_order(st: &LayerStmt) -> Vec<Unit> {
    let kind = |i: usize| st.casts[i].p.kind;
    let inst = |i: usize| st.casts[i].p.instance as usize;
    let of = |k: u8| (0..st.casts.len()).filter(move |&i| kind(i) == k);
    let nx = st.exp.as_ref().map_or(0, |e| e.heads());
    let nh = nx.max(st.reqs.len());
    let mut v: Vec<Unit> = of(cast_kind::X2).map(Unit::Cast).collect();
    for h in 0..nh {
        if h < st.reqs.len() {
            v.push(Unit::Req(h));
        }
        if h < nx {
            v.push(Unit::Exp(h));
        }
        v.extend(of(cast_kind::Q_ROPED).filter(|&i| inst(i) == h).map(Unit::Cast));
    }
    v.extend(of(cast_kind::Q_ROPED).filter(|&i| inst(i) >= nh).map(Unit::Cast));
    let ng = of(cast_kind::K).chain(of(cast_kind::V)).map(|i| inst(i) + 1).max().unwrap_or(0);
    for g in 0..ng {
        v.extend(of(cast_kind::K).filter(|&i| inst(i) == g).map(Unit::Cast));
        v.extend(of(cast_kind::V).filter(|&i| inst(i) == g).map(Unit::Cast));
    }
    v.extend(of(cast_kind::N1_WIDE).map(Unit::Cast));
    let attn = [cast_kind::X2, cast_kind::Q_ROPED, cast_kind::K, cast_kind::V, cast_kind::N1_WIDE];
    v.extend((0..st.casts.len()).filter(|&i| !attn.contains(&kind(i))).map(Unit::Cast));
    let key = |u: &Unit| match *u {
        Unit::Cast(i) => (0, i),
        Unit::Exp(h) => (1, h),
        Unit::Req(h) => (2, h),
    };
    let (mut a, mut b) = (v.clone(), st.units());
    a.sort_by_key(key);
    b.sort_by_key(key);
    assert_eq!(a, b, "each unit once");
    v
}

/// A slice with 2 casts, 2 requant heads and 2 exp heads, and its claims.
#[allow(clippy::type_complexity)]
fn mixed_slice() -> (
    LayerStmt,
    Vec<CastWitness>,
    Vec<ReqWitness>,
    ExpWitness,
    Vec<CastClaim<E>>,
    Vec<CastClaim<E>>,
) {
    use crate::fasr_next::cast_exact::CastInst;
    let mut ex = ex_layer(2, 3, 1);
    let ew = honest(&mut ex, 23);
    let q = CastQuantizer {
        ty: TYPE_FP8,
        grid: GRID_PIERRE480,
        tie: TIE_AWAY,
        zero: ZERO_Z1,
        f: 22,
        saturable: 1,
    };
    let mk = |kind: u8, mode: u8| {
        CastInst::new(CastParams {
            kind,
            instance: 0,
            q,
            wide_frac: 24,
            w_mode: mode,
            n_vars: 4,
        })
        .unwrap()
    };
    let casts = vec![
        mk(cast_kind::N1_WIDE, WMODE_COMMITTED),
        mk(cast_kind::X3, WMODE_VIRTUAL),
    ];
    let reqs: Vec<ReqInst> = (0..2)
        .map(|h| ReqInst {
            p: ReqParams {
                head: h as u16,
                out_frac: 20,
                num_frac: 22,
                dmb: if prod() { REQ_DMB } else { 14 },
                qb: if prod() { REQ_QB } else { 13 },
                n_vars: 4,
                order: REQ_ORDER_AVN,
                form: REQ_FORM_H,
            },
            row_vars: 3,
            d: ex.d_rows(h),
        })
        .collect();
    let wits: Vec<CastWitness> = casts
        .iter()
        .map(|c| {
            let w: Vec<i128> = (0..16).map(|x| (x as i128 - 7) * 977).collect();
            let codes: Vec<usize> = w.iter().map(|&v| c.table.codes_of(v)[0]).collect();
            CastWitness {
                w: w.iter().map(|&v| embed_i128(v)).collect(),
                codes,
                leg_codes: None,
            }
        })
        .collect();
    let rws: Vec<ReqWitness> = reqs
        .iter()
        .map(|ri| {
            let z: Vec<i128> = (0..16).map(|x| (x as i128) * 37 - 300).collect();
            req_witness(ri, rt_t(), &z, &ri.d, &|_, z, d| honest_sigma_m(z, d))
        })
        .collect();
    let st = LayerStmt {
        layer: 2,
        rt: rt_t(),
        policy: 0,
        casts: casts.clone(),
        reqs: reqs.clone(),
        exp: Some(ex.clone()),
        c2p: false,
        version: zkml_verifier::fasr_next::STMT_V2,
    };
    let cclaims: Vec<CastClaim<E>> = casts
        .iter()
        .zip(&wits)
        .enumerate()
        .map(|(i, (c, w))| {
            let r_out = pts(100 + i as u64, c.n());
            let val: Vec<E> = w
                .codes
                .iter()
                .map(|&k| E::from_base(embed_i128(c.table.rows[k].val as i128)))
                .collect();
            let inv = E::from_base(B::from(1u64 << c.p.q.f)).inverse().unwrap();
            CastClaim {
                y: inv * mle(&val, &r_out),
                r_out,
            }
        })
        .collect();
    let rclaims: Vec<CastClaim<E>> = reqs
        .iter()
        .zip(&rws)
        .enumerate()
        .map(|(h, (ri, rw))| {
            let r_out = pts(200 + h as u64, ri.n());
            let two_s = pow2::<E>(rt_t() as i64);
            let q: Vec<E> = (0..16)
                .map(|x| {
                    let c = |k: usize| E::from_base(rw.cols[k][x]);
                    (E::from(1u64) - c(0) - c(0)) * (c(1) + two_s * c(2))
                })
                .collect();
            CastClaim {
                y: pow2::<E>(-(ri.p.out_frac as i64)) * mle(&q, &r_out),
                r_out,
            }
        })
        .collect();
    (st, wits, rws, ew, cclaims, rclaims)
}

/// Phase-1 ids at the production head count: 32 requant heads, 32 exp
/// heads of 4 blocks, `smax`, the code stacks and `M_R` all distinct, and
/// `l << 16 | pos` in table order; the harness commits under them.
#[test]
fn phase1_commitment_ids_are_injective_at_32_heads() {
    use crate::fasr_next::cast_exact::{CastInst, CommitId, commit_ids};
    use std::collections::HashSet;
    let ex = ex_layer(32, 12, 3);
    let mk = |kind: u8, inst: usize, n: u32, mode: u8| {
        let q = CastQuantizer {
            ty: TYPE_FP8,
            grid: GRID_PIERRE480,
            tie: TIE_AWAY,
            zero: ZERO_Z1,
            f: 12,
            saturable: 1,
        };
        let p = CastParams {
            kind,
            instance: inst as u16,
            q,
            wide_frac: 12,
            w_mode: mode,
            n_vars: n,
        };
        CastInst::new(p).unwrap()
    };
    let mut casts = vec![mk(cast_kind::N1_WIDE, 0, 23, WMODE_COMMITTED)];
    casts.extend((0..32).map(|h| mk(cast_kind::Q_ROPED, h, 18, WMODE_VIRTUAL)));
    casts.extend((0..8).map(|g| mk(cast_kind::K, g, 18, WMODE_VIRTUAL)));
    casts.extend((0..8).map(|g| mk(cast_kind::V, g, 18, WMODE_VIRTUAL)));
    let reqs: Vec<ReqInst> = (0..32)
        .map(|h| ReqInst {
            p: ReqParams {
                head: h as u16,
                out_frac: 20,
                num_frac: 22,
                dmb: REQ_DMB,
                qb: REQ_QB,
                n_vars: 18,
                order: REQ_ORDER_AVN,
                form: REQ_FORM_H,
            },
            row_vars: 12,
            d: vec![1; 1 << 12],
        })
        .collect();
    for layer in [0u16, 15] {
        let st = LayerStmt {
            layer,
            rt: crate::fasr_next::range::RT,
            policy: 0,
            casts: casts.clone(),
            reqs: reqs.clone(),
            exp: Some(ex.clone()),
            c2p: false,
            version: zkml_verifier::fasr_next::STMT_V2,
        };
        let ids = commit_ids(&st).unwrap();
        let by_id: HashSet<u32> = ids.iter().map(|x| x.1).collect();
        let by_kind: HashSet<CommitId> = ids.iter().map(|x| x.0).collect();
        assert_eq!(by_id.len(), ids.len(), "ids distinct");
        assert_eq!(by_kind.len(), ids.len(), "one id per commitment");
        let want = (0..ids.len() as u32).map(|p| (layer as u32) << 16 | p);
        assert!(ids.iter().map(|x| x.1).eq(want), "l << 16 | pos");
        let stacks = (0..st.casts.len())
            .filter(|&i| st.casts[i].stack_slots(st.rt) > 0)
            .count();
        let n = stacks + 32 * 4 + 1 + 32 + st.cast_depths().len() + 1;
        assert_eq!(ids.len(), n);
        let id = |k: CommitId| ids.iter().find(|x| x.0 == k).unwrap().1;
        let named = [
            id(CommitId::Req(30)),
            id(CommitId::Req(31)),
            id(CommitId::Smax),
            id(CommitId::Mr),
        ];
        assert_eq!(named.iter().collect::<HashSet<_>>().len(), 4, "{named:x?}");
        println!("IDS layer {layer}: {n} commitments, all distinct; req 30, 31, smax, M_R = {named:x?}");
    }
    let (st, wits, rws, ew, _, _) = mixed_slice();
    let ph = phase1_x(&st, &wits, &rws, Some(&ew));
    let want: Vec<u32> = commit_ids(&st).unwrap().iter().map(|x| x.1).collect();
    assert_eq!(ph.roots.iter().map(|r| r.0).collect::<Vec<_>>(), want);
    // The R-f (1) unit order of the 32-head statement (Q27 harness order).
    let st = LayerStmt {
        layer: 0,
        rt: crate::fasr_next::range::RT,
        policy: 0,
        casts,
        reqs,
        exp: Some(ex),
        c2p: false,
        version: zkml_verifier::fasr_next::STMT_V2,
    };
    let o = rf1_order(&st);
    use crate::fasr_next::cast_exact::Unit as U;
    for h in 0..32 {
        let at = o.iter().position(|u| *u == U::Req(h)).unwrap();
        assert_eq!(&o[at..at + 3], &[U::Req(h), U::Exp(h), U::Cast(1 + h)], "head {h}");
    }
    for g in 0..8 {
        let at = o.iter().position(|u| *u == U::Cast(33 + g)).unwrap();
        assert_eq!(o[at + 1], U::Cast(41 + g), "k then v, group {g}");
    }
    assert_eq!(o[96..].first(), Some(&U::Cast(33)), "KV groups after every head");
    assert_eq!(o.last(), Some(&U::Cast(0)), "n1_wide last");
}

#[test]
fn an_exp_slice_with_casts_and_requant_heads_is_accepted() {
    let (st, wits, rws, ew, cclaims, rclaims) = mixed_slice();
    let ex = st.exp.clone().unwrap();
    let r = run_x::<E>(
        &st,
        &wits,
        &rws,
        &cclaims,
        &rclaims,
        &ew,
        Cheat::default(),
        None,
    );
    assert_eq!(r, Ok(()));
    // The requant D must equal the exp D_b of the same head.
    let mut bad = st.clone();
    bad.reqs[1].d[0] += 1;
    let mut ph = phase1_x(&bad, &wits, &rws, Some(&ew));
    let mut vch = chain_for(E::FIELD_ID, 0);
    absorb_p2(&bad, &ph, &mut vch);
    let pr = {
        let mut pch = chain_for(E::FIELD_ID, 0);
        absorb_p2(&st, &ph, &mut pch);
        let ec = exp_claims::<E>(&ex, &ew);
        prove_layer_x(
            &st,
            &mut ph,
            &wits,
            &rws,
            Some(&ew),
            &cclaims,
            &rclaims,
            &ec,
            Cheat::default(),
            &mut pch,
        )
    };
    clear_reject();
    let ec = exp_claims::<E>(&ex, &ew);
    let r = verify_layer(&bad, &cclaims, &rclaims, &ec, &pr, &mut vch, &mut ph.oracle);
    assert!(r.is_none());
    assert_eq!(last_reject(), Some(Site::Statement));
}

#[test]
fn forgery_wrong_exp_value_is_refused() {
    let (st, ew) = std_slice();
    // A = TabExp[lo] + 1 at an unmasked hi = 0 position; D and v follow it.
    let mut fw = ew.clone();
    let x = find_pos(&st, &ew, 1, false);
    fw.heads[0].blocks[1].a[x] += B::from(1u64);
    let fst = restate(&st, &fw);
    let r = forge(
        "exp wrong value A = TabExp[lo] + 1",
        &fst,
        &fw,
        Cheat::default(),
        None,
    );
    assert_eq!(r, Err(Some(Site::ScRoundSum)));
    assert!(in_tab_ds(), "refused in round 1 of the TabExp DS");
    // Bz = 1 where hi > 0: an exp that must be 0 made nonzero.
    let mut fw = ew.clone();
    let x = find_pos(&st, &ew, 0, true);
    fw.heads[0].blocks[0].bz[x] = B::from(1u64);
    let fst = restate(&st, &fw);
    let r = forge(
        "exp wrong value Bz = 1 at hi > 0",
        &fst,
        &fw,
        Cheat::default(),
        None,
    );
    assert_eq!(r, Err(Some(Site::ExpHiZero)));
    // The same at GF(p^3).
    use crate::fasr_next::field::gl3::Gl3;
    let r = run_e::<Gl3>(&fst, &fw, Cheat::default(), None);
    report("exp wrong value Bz = 1 at hi > 0, GF(p^3)", &r);
    assert_eq!(r, Err(Some(Site::ExpHiZero)));
}

#[test]
fn forgery_wrong_index_is_refused() {
    let (st, ew) = std_slice();
    // lo = u >= 2^LB, hi = 0: the forger's e is TabExp[u mod 2^LB], not 0.
    let mut fw = ew.clone();
    let x = find_pos(&st, &ew, 1, true);
    let bw = &mut fw.heads[0].blocks[1];
    let u = bw.lo[x] + (bw.hi[x] << LB_T);
    bw.lo[x] = u;
    bw.hi[x] = 0;
    bw.a[x] = st.exp.as_ref().unwrap().tab[(u % (1 << LB_T)) as usize];
    bw.bz[x] = B::from(1u64);
    let fst = restate(&st, &fw);
    let r = forge("exp index lo >= 2^LB", &fst, &fw, Cheat::default(), None);
    assert_eq!(r, Err(Some(Site::ExpLsIdentity)));
    // hi = hi + 2^HB (outside Z0): the score claim moves by 2^(LB+HB).
    let mut fw = ew.clone();
    let x = find_pos(&st, &ew, 0, true);
    fw.heads[0].blocks[0].hi[x] += 1 << HB_T;
    let r = forge("exp index hi >= 2^HB", &st, &fw, Cheat::default(), None);
    assert_eq!(r, Err(Some(Site::ExpLsIdentity)));
    // lo + 1 inside the table with A kept: the score moves by 1.
    let mut fw = ew.clone();
    let x = find_pos(&st, &ew, 1, false);
    let bw = &mut fw.heads[0].blocks[1];
    assert!(bw.lo[x] + 1 < 1 << LB_T);
    bw.lo[x] += 1;
    let r = forge("exp index lo + 1, A kept", &st, &fw, Cheat::default(), None);
    assert_eq!(r, Err(Some(Site::ScRoundSum)));
    assert!(in_tab_ds(), "refused in round 1 of the TabExp DS");
}

fn pushforward_off_by_one(cases: &[(&str, Cheat)]) {
    let (st, ew) = std_slice();
    for &(name, c) in cases {
        let r = forge(&format!("exp pushforward {name}"), &st, &ew, c, None);
        assert_eq!(r, Err(Some(Site::ExpLsIdentity)), "{name}");
    }
}

#[test]
fn forgery_pushforward_off_by_one_lo_is_refused() {
    pushforward_off_by_one(&[
        (
            "Y_lo[3] + 1",
            Cheat {
                exp_y_add: Some((3, 1, false)),
                ..Default::default()
            },
        ),
        (
            "Y_lo from lo + 1",
            Cheat {
                exp_y_shift: true,
                ..Default::default()
            },
        ),
    ]);
}

#[test]
fn forgery_pushforward_off_by_one_hi_is_refused() {
    pushforward_off_by_one(&[
        (
            "Y_hi[0] + 1",
            Cheat {
                exp_y_add: Some((0, 1, true)),
                ..Default::default()
            },
        ),
        (
            "Y_hi[1] + 1",
            Cheat {
                exp_y_add: Some((1, 1, true)),
                ..Default::default()
            },
        ),
    ]);
}

#[test]
fn forgery_block_split_that_does_not_sum_is_refused() {
    let (st, ew) = std_slice();
    let c = Cheat {
        exp_split_add: Some((0, 0, 1)),
        ..Default::default()
    };
    let r = forge("exp split v_0 + 1 (sum off by 1)", &st, &ew, c, None);
    assert_eq!(r, Err(Some(Site::ExpSplit)));
    let c = Cheat {
        exp_split_add: Some((1, 1, 5)),
        exp_split_balance: true,
        ..Default::default()
    };
    let r = forge(
        "exp split v_1 + 5, v_0 - 5 (sums, parts wrong)",
        &st,
        &ew,
        c,
        None,
    );
    assert_eq!(r, Err(Some(Site::ScRoundSum)));
    // A claimed v + 1 with the honest split; the kill check shows the split
    // check is the only defence of v.
    let c = Cheat {
        exp_claim_add: Some((0, 1)),
        ..Default::default()
    };
    let r3 = run_e::<crate::fasr_next::field::gl3::Gl3>(&st, &ew, c, None);
    let mut ep = run_e_prove::<E>(&st, &ew, c);
    let r = ep.verify(None);
    report("exp claim v + 1, honest split", &r);
    report("exp claim v + 1, honest split (k = 3)", &r3);
    assert_eq!(r3, r, "exp claim v + 1, honest split: the k = 3 verdict equals k = 2");
    assert_eq!(r, Err(Some(Site::ExpSplit)));
    let _g = mutate(Site::ExpSplit);
    let r = ep.verify(None);
    println!("KILL exp split check off, claim v + 1: {r:?}");
    assert_eq!(r, Ok(()), "with the split check off, a false v passes");
}

#[test]
fn forgery_transcript_order_is_refused() {
    let (st, ew) = std_slice();
    // The challenges diverge, so the first round sum after the move fails.
    const BATCH: &str = "last absorb sc/round, last squeeze exp/batch (#16)";
    const FT: &str = "last absorb sc/round, last squeeze ft/batch (#107)";
    for (name, o, at) in [
        (
            "challenges before the block stack root",
            ExpOrder::IndexRootLate,
            BATCH,
        ),
        (
            "gamma_LS before the Y_lo, Y_hi roots",
            ExpOrder::GammaBeforeY,
            FT,
        ),
        (
            "row point before exp/split",
            ExpOrder::RowPointBeforeSplit,
            BATCH,
        ),
    ] {
        let c = Cheat {
            exp_order: o,
            ..Default::default()
        };
        let r = forge(&format!("exp order: {name}"), &st, &ew, c, None);
        assert_refused(&r, Site::ScRoundSum, at, name);
    }
}

#[test]
fn the_order_guard_refuses_a_challenge_before_the_index_root() {
    let (st, ew) = std_slice();
    let ex = st.exp.as_ref().unwrap();
    // Record the honest and the late-root prover transcripts, then replay
    // each into a guard that knows every P2 root id.
    let record = |late: bool| -> (Vec<Event>, Vec<u32>) {
        let mut ph = phase1_x(&st, &[], &[], Some(&ew));
        let ec = exp_claims::<E>(ex, &ew);
        let mut rc = RecordingChain::new(chain_for(E::FIELD_ID, 0));
        let cheat = Cheat {
            exp_order: if late {
                ExpOrder::IndexRootLate
            } else {
                ExpOrder::Spec
            },
            ..Default::default()
        };
        let ids = ph.exp_ids.clone();
        if late {
            absorb_p2_skip(&st, &ph, &ids, &mut rc);
        } else {
            absorb_p2(&st, &ph, &mut rc);
        }
        let _ = prove_layer_x(
            &st,
            &mut ph,
            &[],
            &[],
            Some(&ew),
            &[],
            &[],
            &ec,
            cheat,
            &mut rc,
        );
        (rc.events, ph.roots.iter().map(|r| r.0).collect())
    };
    for late in [false, true] {
        let (events, ids) = record(late);
        let mut c = chain_for(E::FIELD_ID, 0);
        let mut rules = order_rules(&st);
        rules.p2 = Some(ids);
        let mut g = OrderGuard::new(&mut c, rules);
        for ev in &events {
            let tag = Tag::new(ev.tag);
            if ev.kind == KIND_ABSORB {
                g.absorb(tag, &ev.bytes);
            } else {
                let _ = g.squeeze_coords(tag, (ev.bytes.len() / 8) as u32);
            }
        }
        let name = if late {
            "late index root"
        } else {
            "spec order"
        };
        println!(
            "GUARD {name}: fault = {:?}",
            g.fault().map(String::from_utf8_lossy)
        );
        assert_eq!(g.fault().is_some(), late, "{name}");
        if late {
            assert_eq!(g.fault(), Some(&b"rg/mu"[..]));
        }
    }
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[test]
fn the_tab_exp_digest_has_the_pd_row_10_bytes() {
    let t4: Vec<B> = (0..16u64).map(|j| B::from(64 - 3 * j)).collect();
    let t2: Vec<B> = [P - 1, 0, 1, 1 << 63].iter().map(|&v| B::from(v)).collect();
    for (lb, t) in [(LB_T, &t4), (2, &t2)] {
        let mut km = vec![0x01u8];
        km.extend_from_slice(&lb.to_le_bytes());
        for &v in t.iter() {
            km.extend_from_slice(&canon(v).to_le_bytes());
        }
        assert_eq!(km.len(), 5 + 8 * (1usize << lb));
        let ctx = "fasr-zkml 2026-11-06 spec-v1 public table";
        let d = crate::fasr_next::exp::tab_exp_digest(lb, t);
        assert_eq!(d, blake3::derive_key(ctx, &km));
        println!(
            "EXPKAT tab_exp_digest LB={lb} input={}: {}",
            hex(&km),
            hex(&d)
        );
    }
}

#[test]
fn exp_frames_have_the_documented_byte_layout() {
    let (st, ew) = std_slice();
    let ex = st.exp.as_ref().unwrap();
    let mut ph = phase1_x(&st, &[], &[], Some(&ew));
    let ec = exp_claims::<E>(ex, &ew);
    let mut rc = RecordingChain::new(chain_for(E::FIELD_ID, 0));
    absorb_p2(&st, &ph, &mut rc);
    let pr = prove_layer_x(
        &st,
        &mut ph,
        &[],
        &[],
        Some(&ew),
        &[],
        &[],
        &ec,
        Cheat::default(),
        &mut rc,
    );
    let ep = pr.exp.as_ref().unwrap();
    let ev = &rc.events;
    let e = 8 * E::DEGREE;
    let ab = |i: usize, tag: &[u8], bytes: &[u8]| {
        assert_eq!(ev[i].kind, KIND_ABSORB, "event {i}");
        assert_eq!(ev[i].tag, tag, "event {i}");
        assert_eq!(ev[i].bytes, bytes, "event {i}");
    };
    let sq = |i: usize, tag: &[u8]| {
        assert_ne!(ev[i].kind, KIND_ABSORB, "event {i}");
        assert_eq!(ev[i].tag, tag, "event {i}");
        assert_eq!(ev[i].bytes.len(), e, "event {i}: one E per squeeze");
    };
    for x in ev.iter() {
        let short = x.bytes.len() <= 160;
        let body = if short { hex(&x.bytes) } else { "..".into() };
        let t = String::from_utf8_lossy(x.tag);
        println!("EXPFRAME {:02x} {t} {} {body}", x.kind, x.bytes.len());
    }
    // P2: exp/denom = u16 layer, then D_b[r] as u64 LE in (h, b, r) order.
    let mut den = st.layer.to_le_bytes().to_vec();
    for &d in ex.d.iter().flatten().flatten() {
        den.extend_from_slice(&d.to_le_bytes());
    }
    assert_eq!(den.len(), 2 + 8 * ex.heads() * (1 << ex.log_s));
    let di = ev.iter().position(|x| x.tag == b"exp/denom").unwrap();
    ab(di, b"exp/denom", &den);
    // P4 body, per head: claim, split, then per block E2-E4 and 2 slot points.
    let mut i = ev.iter().position(|x| x.tag == b"exp/claim").unwrap();
    for (h, hp) in ep.heads.iter().enumerate() {
        let mut cb = ext_bytes(&ec[h].r_out);
        cb.extend_from_slice(&ext_bytes(&[ec[h].y]));
        assert_eq!(cb.len(), (2 * ex.log_s + 1) * e);
        ab(i, b"exp/claim", &cb);
        ab(i + 1, b"exp/split", &ext_bytes(&hp.split));
        i += 2;
        for (b, bp) in hp.blocks.iter().enumerate() {
            let (nr, nc, _) = ex.blocks()[b];
            for _ in 0..nr {
                sq(i, b"sc/row_point");
                i += 1;
            }
            for _ in 0..nr + nc {
                sq(i, b"sc/zc_point");
                i += 1;
            }
            for _ in 0..6 {
                sq(i, b"exp/batch");
                i += 1;
            }
            for r in &bp.rounds {
                assert_eq!(r.len(), crate::fasr_next::exp::EXP_DEGREE + 1);
                ab(i, b"sc/round", &ext_bytes(r));
                sq(i + 1, b"sc/ch");
                i += 2;
            }
            assert_eq!(bp.finals.len(), 6, "lo, hi, att, A, Bz, smax_b");
            ab(i, b"sc/finals", &ext_bytes(&bp.finals));
            sq(i + 1, b"sc/slot_point");
            sq(i + 2, b"sc/slot_point");
            i += 3;
        }
    }
    // Epilogue: X0 then the cast-free X2 and X3.
    let nb = ex.nb();
    for _ in 0..nb {
        sq(i, b"sc/claim_batch");
        i += 1;
    }
    for r in &ep.epi.x0_rounds {
        assert_eq!(r.len(), 3);
        ab(i, b"sc/round", &ext_bytes(r));
        sq(i + 1, b"sc/ch");
        i += 2;
    }
    ab(i, b"sc/finals", &ext_bytes(&[ep.epi.x0_final]));
    i += 1;
    for _ in 0..2 * nb {
        sq(i, b"ls/batch");
        i += 1;
    }
    ab(i, b"ls/root", &ep.epi.y_lo_root);
    ab(i + 1, b"ls/root", &ep.epi.y_hi_root);
    sq(i + 2, b"ls/gamma");
    sq(i + 3, b"ls/gamma");
    // X6: Y_lo, Y_hi slot values at zeta, k E each; X7 TabExp final, 1 E.
    let find = |tag: &[u8], bytes: Vec<u8>| {
        let n = ev
            .iter()
            .filter(|x| x.tag == tag && x.bytes == bytes)
            .count();
        assert_eq!(n, 1, "{}", String::from_utf8_lossy(tag));
    };
    for sv in [&ep.epi.y_lo_zeta, &ep.epi.y_hi_zeta] {
        assert_eq!(sv.len(), E::DEGREE);
        find(b"sc/slot_vals", ext_bytes(sv));
    }
    find(b"sc/finals", ext_bytes(&[ep.epi.tab_final]));
    find(b"sc/slot_vals", ext_bytes(&ep.epi.y_lo_rho));
    let last = ev.len() - 1;
    ab(last - 1, b"sc/slot_vals", &ext_bytes(&ep.epi.y_hi_zero));
    sq(last, b"sc/slot_point");
    println!(
        "EXPKAT std slice: {} events, chain digest {}",
        ev.len(),
        hex(&rc.digest())
    );
}

#[test]
fn forgery_weight_point_fixed_before_the_index_is_refused() {
    let (st, ew) = std_slice();
    let c = Cheat {
        exp_weight_zero: true,
        ..Default::default()
    };
    let r = forge(
        "exp O-11 weight point = zero point, not rho_b",
        &st,
        &ew,
        c,
        None,
    );
    assert_eq!(r, Err(Some(Site::ExpLeafP)));
}

#[test]
fn forgery_one_changed_transcript_message_is_refused() {
    let (st, ew) = std_slice();
    type T = Box<dyn Fn(&mut LayerProof<E>, &mut Vec<CastClaim<E>>, &mut LayerStmt)>;
    let one = E::from(1u64);
    fn ep(p: &mut LayerProof<E>) -> &mut crate::fasr_next::exp::ExpProof<E> {
        p.exp.as_mut().unwrap()
    }
    let cases: Vec<(&str, T)> = vec![
        (
            "exp/claim r_e[0] + 1",
            Box::new(move |_, cl, _| cl[1].r_out[0] += one),
        ),
        (
            "exp/split v_1 of head 1 + 1",
            Box::new(move |p, _, _| ep(p).heads[1].split[1] += one),
        ),
        (
            "block DS round 2 value 3",
            Box::new(move |p, _, _| ep(p).heads[0].blocks[1].rounds[2][3] += one),
        ),
        (
            "block final lo",
            Box::new(move |p, _, _| ep(p).heads[0].blocks[0].finals[0] += one),
        ),
        (
            "block final att",
            Box::new(move |p, _, _| ep(p).heads[1].blocks[0].finals[2] += one),
        ),
        (
            "block final smax_b",
            Box::new(move |p, _, _| ep(p).heads[1].blocks[1].finals[5] += one),
        ),
        (
            "X0 smax final",
            Box::new(move |p, _, _| ep(p).epi.x0_final += one),
        ),
        (
            "X0 round 0",
            Box::new(move |p, _, _| ep(p).epi.x0_rounds[0][1] += one),
        ),
        (
            "Y_lo root byte",
            Box::new(move |p, _, _| ep(p).epi.y_lo_root[5] ^= 1),
        ),
        (
            "Y_hi root byte",
            Box::new(move |p, _, _| ep(p).epi.y_hi_root[0] ^= 1),
        ),
        (
            "Y_lo slot value at zeta",
            Box::new(move |p, _, _| ep(p).epi.y_lo_zeta[1] += one),
        ),
        (
            "Y_hi slot value at zeta",
            Box::new(move |p, _, _| ep(p).epi.y_hi_zeta[0] += one),
        ),
        (
            "TabExp DS round",
            Box::new(move |p, _, _| ep(p).epi.tab_rounds[1][0] += one),
        ),
        (
            "TabExp final",
            Box::new(move |p, _, _| ep(p).epi.tab_final += one),
        ),
        (
            "Y_lo slot value at rho_T",
            Box::new(move |p, _, _| ep(p).epi.y_lo_rho[0] += one),
        ),
        (
            "Y_hi slot value at the zero point",
            Box::new(move |p, _, _| ep(p).epi.y_hi_zero[1] += one),
        ),
        (
            "an exp witness-tree root",
            Box::new(move |p, _, _| p.epilogue[1].roots[0][0] += one),
        ),
        (
            "statement D_b[0] of head 0 + 1",
            Box::new(move |_, _, st| st.exp.as_mut().unwrap().d[0][0][0] += 1),
        ),
    ];
    // The refusal site and place of each case, in the order of `cases`.
    let want: [(&str, Site, &str); 18] = [
        (
            "exp/claim r_e[0] + 1",
            Site::ScRoundSum,
            "last absorb sc/round, last squeeze exp/batch (#54)",
        ),
        (
            "exp/split v_1 of head 1 + 1",
            Site::ExpSplit,
            "last absorb exp/split, last squeeze sc/slot_point (#42)",
        ),
        (
            "block DS round 2 value 3",
            Site::ScRoundSum,
            "last absorb sc/round, last squeeze sc/ch (#38)",
        ),
        (
            "block final lo",
            Site::ExpFinal,
            "last absorb sc/finals, last squeeze sc/ch (#20)",
        ),
        (
            "block final att",
            Site::ExpFinal,
            "last absorb sc/finals, last squeeze sc/ch (#58)",
        ),
        (
            "block final smax_b",
            Site::ScRoundSum,
            "last absorb sc/round, last squeeze sc/claim_batch (#84)",
        ),
        (
            "X0 smax final",
            Site::SmaxFinal,
            "last absorb sc/finals, last squeeze sc/ch (#88)",
        ),
        (
            "X0 round 0",
            Site::ScRoundSum,
            "last absorb sc/round, last squeeze sc/claim_batch (#84)",
        ),
        (
            "Y_lo root byte",
            Site::ScRoundSum,
            "last absorb sc/round, last squeeze ft/batch (#107)",
        ),
        (
            "Y_hi root byte",
            Site::ScRoundSum,
            "last absorb sc/round, last squeeze ft/batch (#107)",
        ),
        (
            "Y_lo slot value at zeta",
            Site::ExpTabLeafP,
            "last absorb sc/slot_vals, last squeeze sc/slot_point (#202)",
        ),
        (
            "Y_hi slot value at zeta",
            Site::ExpTabLeafP,
            "last absorb sc/slot_vals, last squeeze ft/layer (#109)",
        ),
        (
            "TabExp DS round",
            Site::ScRoundSum,
            "last absorb sc/round, last squeeze sc/ch (#415)",
        ),
        (
            "TabExp final",
            Site::ExpIpFinal,
            "last absorb sc/finals, last squeeze sc/ch (#418)",
        ),
        (
            "Y_lo slot value at rho_T",
            Site::ExpIpSlotCombine,
            "last absorb sc/slot_vals, last squeeze sc/ch (#418)",
        ),
        (
            "Y_hi slot value at the zero point",
            Site::ExpHiZero,
            "last absorb sc/slot_vals, last squeeze sc/slot_point (#419)",
        ),
        (
            "an exp witness-tree root",
            Site::FtLayerRelation,
            "last absorb ft/children, last squeeze ft/batch (#130)",
        ),
        (
            "statement D_b[0] of head 0 + 1",
            Site::ScRoundSum,
            "last absorb sc/round, last squeeze exp/batch (#16)",
        ),
    ];
    assert_eq!(cases.len(), want.len());
    // All 18 post-prove message tampers share 1 honest proof of `(&st, &ew)`.
    let mut ep_hon = run_e_prove::<E>(&st, &ew, Cheat::default());
    for ((name, t), (wname, site, at)) in cases.into_iter().zip(want) {
        assert_eq!(name, wname);
        let r = ep_hon.verify(Some(&*t));
        report(&format!("exp message: {name}"), &r);
        assert_refused(&r, site, at, name);
    }
}

#[test]
fn the_exp_screen_refuses_bad_statements_before_any_challenge() {
    let (st, ew) = std_slice();
    let mut cases: Vec<(&str, LayerStmt, Site)> = Vec::new();
    let mut s = st.clone();
    s.exp.as_mut().unwrap().d[1][1][2] = 0;
    cases.push(("D = 0", s, Site::ReqDenom));
    let mut s = st.clone();
    s.exp.as_mut().unwrap().d[0][0][0] = (1 << 20) + 1;
    cases.push(("D > max_d", s, Site::ReqDenom));
    let mut s = st.clone();
    s.exp.as_mut().unwrap().max_d = (1 << 32) + 1;
    cases.push(("max_d > 2^32", s, Site::ReqDenom));
    let mut s = st.clone();
    s.exp.as_mut().unwrap().span = 6;
    cases.push(("LB + HB != span + 1", s, Site::Statement));
    let mut s = st.clone();
    {
        let ex = s.exp.as_mut().unwrap();
        ex.tab = ex.tab[..ex.tab.len() - 1].into();
    }
    cases.push(("TabExp short", s, Site::Statement));
    let mut s = st.clone();
    s.exp.as_mut().unwrap().d[0].pop();
    cases.push(("a head without its last block", s, Site::Statement));
    let ec = exp_claims::<E>(st.exp.as_ref().unwrap(), &ew);
    let mut ph = phase1_x(&st, &[], &[], Some(&ew));
    let pr = {
        let mut pch = chain_for(E::FIELD_ID, 0);
        absorb_p2(&st, &ph, &mut pch);
        prove_layer_x(&st, &mut ph, &[], &[], Some(&ew), &[], &[], &ec, Cheat::default(), &mut pch)
    };
    let mark = (ph.oracle.log.len(), ph.oracle.claims.len());
    for (name, s, site) in cases {
        ph.oracle.log.truncate(mark.0);
        ph.oracle.claims.truncate(mark.1);
        let mut vch = chain_for(E::FIELD_ID, 0);
        absorb_p2(&st, &ph, &mut vch);
        let before = vch.digest();
        clear_reject();
        let r = verify_layer(&s, &[], &[], &ec, &pr, &mut vch, &mut ph.oracle);
        println!("SCREEN {name}: {:?}", last_reject());
        assert!(r.is_none(), "{name}");
        assert_eq!(last_reject(), Some(site), "{name}");
        assert_eq!(vch.digest(), before, "{name}: no challenge drawn");
    }
}

#[test]
fn h7_exp_rows_match_the_production_table_and_small_hidden_slots_are_refused() {
    let ex = ExpLayer {
        log_s: 12,
        depth: 3,
        lb: 25,
        hb: 19,
        span: 43,
        frac: 21,
        max_d: 1 << 32,
        tab: Vec::new().into(),
        d: vec![Vec::new(); 32],
    };
    let st = stmt(ex, 0x07);
    let bs = st.slot_budgets(2, 2);
    let need = |id: CommitId, slot: usize| {
        let b = bs.iter().find(|b| b.id == id && b.slot == slot).unwrap();
        (b.n_s, b.m_s, b.d_s, b.need(2))
    };
    // Spec 1.4 H-7 table (arm B, k = 2, reps = 2).
    assert_eq!(need(CommitId::ExpBlock(0, 0), 0), (18, 6, 1, 156), "lo");
    assert_eq!(need(CommitId::ExpBlock(31, 0), 1), (18, 6, 1, 156), "hi");
    let b3 = |id: CommitId, slot: usize| {
        bs.iter()
            .find(|b| b.id == id && b.slot == slot)
            .unwrap()
            .need(3)
    };
    assert_eq!(b3(CommitId::ExpBlock(0, 0), 0), 234, "lo, k = 3");
    assert_eq!(b3(CommitId::Smax, 0), 489, "smax, k = 3");
    assert_eq!(b3(CommitId::YLo, 0), 168, "Y_lo, k = 3");
    assert_eq!(b3(CommitId::YHi, 0), 18, "Y_hi, k = 3");
    assert_eq!(need(CommitId::Smax, 0), (17, 129, 1, 326), "smax");
    assert_eq!(need(CommitId::YLo, 0), (25, 6, 1, 112), "Y_lo");
    assert_eq!(need(CommitId::YHi, 1), (19, 6, 0, 12), "Y_hi");
    assert!(bs.iter().all(|b| b.ok(2)), "every production slot passes");
    // The test shape hidden: Y_hi (n = 2) fails the budget.
    let (st, ew) = std_slice();
    let mut hid = st.clone();
    hid.policy = 0x07;
    let r = run_e::<E>(&hid, &ew, Cheat::default(), None);
    report("exp hidden run at LB = 4, HB = 2", &r);
    assert_eq!(r, Err(Some(Site::HidingBudget)));
}

#[test]
fn h7_charges_the_true_ds_degree_per_round() {
    use crate::fasr_next::cast_exact::{SlotBudget, verify_layer};
    use crate::fasr_next::field::gl3::Gl3;
    // GF(p^3), hidden: blocks n_b = 6, 7; LB = 6, HB = 4; 8 heads.
    let ex = ExpLayer {
        log_s: 4,
        depth: 1,
        lb: 6,
        hb: 4,
        span: 9,
        frac: FRAC_T,
        max_d: 1 << 20,
        tab: vec![B::from(1u64); 64].into(),
        d: vec![vec![vec![1; 8], vec![1; 8]]; 8],
    };
    assert_eq!(ex.blocks(), vec![(3, 3, 0), (3, 4, 8)]);
    let st = stmt(ex, 0x07);
    let bs = st.slot_budgets(3, 1);
    // Degree 2 per round (the v1.2.1 charge): every slot passes.
    let old = |b: &SlotBudget| SlotBudget {
        deg: 2 * b.d_s,
        ..*b
    };
    assert!(bs.iter().all(|b| old(b).ok(3)), "degree 2 passes");
    // The true exp degree 4: the n_b = 6 lo, hi and att slots fail.
    let bad: Vec<_> = bs
        .iter()
        .filter(|b| !b.ok(3))
        .map(|b| (b.id, b.slot))
        .collect();
    println!("H7 degree-4 refusals at GF(p^3): {bad:?}");
    assert_eq!(bad.len(), 8 * 3);
    assert!(
        bad.iter()
            .all(|(id, _)| matches!(id, CommitId::ExpBlock(_, 0)))
    );
    let lo = bs
        .iter()
        .find(|b| b.id == CommitId::ExpBlock(0, 0))
        .unwrap();
    assert_eq!(
        (lo.need(3), old(lo).need(3)),
        (84, 48),
        "3 (4 + 6 d) vs 2^6 = 64"
    );
    // The verifier refuses at the screen.
    let pr = LayerProof::<Gl3> {
        prologue: Vec::new(),
        casts: Vec::new(),
        reqs: Vec::new(),
        y_roots: Vec::new(),
        epilogue: Vec::new(),
        y_vals_zeta: Vec::new(),
        ip: Vec::new(),
        exp: None,
        stacks: Vec::new(),
    };
    let cl: Vec<CastClaim<Gl3>> = (0..8)
        .map(|h| CastClaim {
            r_out: pts(h, 8),
            y: Gl3::from(1u64),
        })
        .collect();
    let mut ch = chain_for(Gl3::FIELD_ID, 0x07);
    let mut oracle = Oracle::default();
    clear_reject();
    let r = verify_layer(&st, &[], &[], &cl, &pr, &mut ch, &mut oracle);
    assert!(r.is_none());
    assert_eq!(last_reject(), Some(Site::HidingBudget));
}

pub(in crate::fasr_next::harness) mod e3_classes;
// Composed-layer gates; under field_k3 they run at GF(p^3) (no KAT points).
mod full_layer;
mod staged;

/// R-201: a zero Smax placeholder root must not reach the transcript. The guard
/// accepts only the device path under C2' with no cheat; the first test fails
/// (no panic) if the guard is removed.
#[test]
#[should_panic(expected = "zero placeholder root must never reach")]
fn smax_placeholder_refused_without_c2p() {
    smax_placeholder_guard(true, false, true);
}

#[test]
#[should_panic(expected = "zero placeholder root must never reach")]
fn smax_placeholder_refused_on_host_path() {
    smax_placeholder_guard(false, true, true);
}

/// A1 F-5: the host Smax column refuses a head whose column is device-held
/// (ZKML_SMAXDEV) by name; without the assert in `smax_column` no panic.
#[test]
#[should_panic(expected = "Smax: the column is device-held")]
fn smax_column_refuses_a_device_held_head_gl3() {
    let mut ex = ex_layer(2, 3, 1);
    let mut ew = honest(&mut ex, 41);
    assert!(ew.heads.iter().all(|h| !h.smax.is_empty()), "control: the honest heads hold their smax");
    ew.heads[1].smax.clear();
    let _ = exp_prove::smax_column(&ex, &ew);
}

/// A1 F-5: the host head prover (E5 binder) refuses a device-held smax by name
/// at Gl3; without the assert in `prove_exp_head_hooked` no panic.
#[test]
#[should_panic(expected = "Smax: the column is device-held")]
fn prove_exp_head_refuses_a_device_held_head_gl3() {
    use crate::fasr_next::field::gl3::Gl3;
    let mut ex = ex_layer(2, 3, 1);
    let mut ew = honest(&mut ex, 43);
    ew.heads[0].smax.clear();
    let cl = exp_claims::<Gl3>(&ex, &ew);
    let mut ch = chain_for(Gl3::FIELD_ID, 0);
    let _ = exp_prove::prove_exp_head(&ex, 0, &ew.heads[0], &cl[0], Cheat::default(), &mut ch);
}

/// R-201: the absorb point refuses a zero Smax root whatever the path; the
/// control (honest roots) absorbs, so the check has a nonzero case to fail on.
fn smax_zero_ph() -> (LayerStmt, Phase1) {
    let (st, ew) = std_slice();
    let mut ph = phase1_x(&st, &[], &[], Some(&ew));
    let sid = crate::skel::p2_ids(&st).into_iter().find(|x| x.1 == CommitId::Smax).expect("Smax id").0;
    let n = ph.roots.iter().filter(|(id, r)| *id == sid && *r != [0u8; 32]).count();
    assert_eq!(n, 1, "control: honest Smax root is nonzero");
    for (id, r) in ph.roots.iter_mut() {
        if *id == sid {
            *r = [0u8; 32];
        }
    }
    (st, ph)
}

#[test]
#[should_panic(expected = "zero placeholder root must never reach")]
fn smax_zero_root_refused_at_harness_absorb() {
    let (st, ph) = smax_zero_ph();
    let mut ch = chain_for(E::FIELD_ID, 0);
    absorb_p2(&st, &ph, &mut ch);
}

#[test]
#[should_panic(expected = "zero placeholder root must never reach")]
fn smax_zero_root_refused_at_skel_absorb() {
    let (st, ph) = smax_zero_ph();
    let mut ch = chain_for(E::FIELD_ID, 0);
    crate::skel::absorb_p2(&st, &ph.roots, &mut ch);
}

#[test]
#[should_panic(expected = "zero placeholder root must never reach")]
fn smax_zero_root_refused_at_c2p_stand_in() {
    let (mut st, ph) = smax_zero_ph();
    st.c2p = true;
    let mut ch = chain_for(E::FIELD_ID, 0);
    absorb_p2(&st, &ph, &mut ch);
}

#[test]
fn smax_honest_root_absorbs_under_c2p() {
    let (mut st, ew) = std_slice();
    st.c2p = true;
    let ph = phase1_x(&st, &[], &[], Some(&ew));
    absorb_p2(&st, &ph, &mut chain_for(E::FIELD_ID, 0));
}

#[test]
fn smax_honest_root_absorbs() {
    let (st, ew) = std_slice();
    let ph = phase1_x(&st, &[], &[], Some(&ew));
    let mut ch = chain_for(E::FIELD_ID, 0);
    absorb_p2(&st, &ph, &mut ch);
    crate::skel::absorb_p2(&st, &ph.roots, &mut chain_for(E::FIELD_ID, 0));
}

#[test]
fn smax_placeholder_allowed_on_device_c2p() {
    smax_placeholder_guard(true, true, true);
}

#[test]
#[should_panic(expected = "zero placeholder root must never reach")]
fn smax_zero_main_root_refused_at_absorb_p2_c2p() {
    let (mut st, ew) = std_slice();
    st.c2p = true;
    let ph = phase1_x(&st, &[], &[], Some(&ew));
    let id = c2p_main_frame_id(st.layer).expect("C2' layer < 256");
    crate::skel::absorb_p2_c2p(&st, id, &[0u8; 32], 7, 3, &mut chain_for(E::FIELD_ID, 0));
    drop(ph);
}

#[test]
fn smax_honest_main_root_absorbs_at_absorb_p2_c2p() {
    let (mut st, ew) = std_slice();
    st.c2p = true;
    let ph = phase1_x(&st, &[], &[], Some(&ew));
    let root = c2p_main_root(&ph);
    assert_ne!(root, [0u8; 32], "control: honest main root is nonzero");
    let id = c2p_main_frame_id(st.layer).expect("C2' layer < 256");
    crate::skel::absorb_p2_c2p(&st, id, &root, 7, 3, &mut chain_for(E::FIELD_ID, 0));
}

/// F2 (R-201, verifier side): the 2 checked functions refuse a zero Smax
/// placeholder root by name and do not panic. Controls: honest roots, a zero
/// root at an id that is not Smax, and a statement with no exp unit all pass.
#[test]
fn smax_zero_root_is_a_named_refusal_for_the_verifier() {
    use crate::fasr_next::cast_exact::CommitId;
    use crate::skel::{p2_ids, zero_c2p_main_root_refusal, zero_smax_root_refusal, NAME_ZERO_SMAX_ROOT};
    let (st, ph) = smax_zero_ph();
    let e = zero_smax_root_refusal(&st, &ph.roots).expect_err("a zero Smax root in the per-stack roots");
    assert!(e.starts_with(NAME_ZERO_SMAX_ROOT), "{e}");
    let e = zero_c2p_main_root_refusal(&st, &[0u8; 32]).expect_err("a zero C2' main root");
    assert!(e.starts_with(NAME_ZERO_SMAX_ROOT), "{e}");
    let (hst, ew) = std_slice();
    let hph = phase1_x(&hst, &[], &[], Some(&ew));
    assert!(zero_smax_root_refusal(&hst, &hph.roots).is_ok(), "control: honest per-stack roots pass");
    assert!(zero_c2p_main_root_refusal(&hst, &[1u8; 32]).is_ok(), "control: a nonzero main root passes");
    let sid = p2_ids(&hst).into_iter().find(|x| x.1 == CommitId::Smax).map(|x| x.0).expect("the slice has an Smax id");
    let mut other = hph.roots.clone();
    let mut zeroed = 0usize;
    for (id, r) in other.iter_mut() {
        if *id != sid {
            *r = [0u8; 32];
            zeroed += 1;
        }
    }
    assert!(zeroed > 0, "the slice has a root that is not Smax");
    assert!(zero_smax_root_refusal(&hst, &other).is_ok(), "a zero root at another id is not the Smax placeholder");
    let mut nst = hst.clone();
    nst.exp = None;
    assert!(p2_ids(&nst).iter().all(|x| x.1 != CommitId::Smax), "control: no exp unit, no Smax id");
    assert!(zero_c2p_main_root_refusal(&nst, &[0u8; 32]).is_ok(), "no Smax column: a zero main root is not this refusal");
    assert!(zero_smax_root_refusal(&nst, &[(sid, [0u8; 32])]).is_ok(), "no Smax column: not this refusal");
}

/// F2: every verifier function that absorbs the P2 roots of a proof calls the
/// zero-root refusal earlier in its body: 5 sites by name. Control per site:
/// with the refusal call cut from the text, the same check fails.
#[test]
fn every_verifier_p2_absorb_follows_the_zero_root_refusal() {
    // Read at run time from the crate's own src (an include_str! with `..` is refused by tcb_scan).
    let src_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src");
    let skel = std::fs::read_to_string(src_dir.join("skel.rs")).expect("read src/skel.rs");
    let full = std::fs::read_to_string(src_dir.join("skel/full.rs")).expect("read src/skel/full.rs");
    let (skel, full) = (skel.as_str(), full.as_str());
    let site_ref = "zero_smax_root_refusal(&st, &site.roots)";
    let site_abs = "absorb_p2(&st, &site.roots, &mut ch)";
    let sites: [(&str, &str, &str, &str); 5] = [
        (skel, "pub fn verify_cast_site(", site_ref, site_abs),
        (skel, "pub fn verify_exp_site(", site_ref, site_abs),
        (skel, "pub fn verify_req_site(", site_ref, site_abs),
        (full, "pub fn v_p2(", "super::zero_c2p_main_root_refusal(&st, &c.main_root)", "super::absorb_p2_c2p(sr, id, &root, log_n, log_m, &mut g)"),
        (full, "pub fn v_p2(", "super::zero_smax_root_refusal(&st, &sec.roots)", "absorb_p2(sr, &sec.roots, &mut g)"),
    ];
    let guarded = |body: &str, refusal: &str, absorb: &str| match (body.find(refusal), body.find(absorb)) {
        (Some(a), Some(b)) => a < b,
        _ => false,
    };
    let mut seen = 0usize;
    for (src, head, refusal, absorb) in sites {
        let at = src.find(head).unwrap_or_else(|| panic!("{head} is gone"));
        let end = src[at..].find("\n}\n").unwrap_or_else(|| panic!("{head}: no body end"));
        let body = &src[at..at + end];
        assert!(guarded(body, refusal, absorb), "{head}: `{absorb}` has no `{refusal}` before it");
        assert!(!guarded(&body.replacen(refusal, "", 1), refusal, absorb), "{head}: the control passes with the refusal cut");
        seen += 1;
    }
    assert_eq!(seen, 5, "5 verifier sites");
}
