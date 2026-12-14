//! Group-end tests at toy size (ell 4): a test prover of E1-E5 (same author
//! as the verifier: the separate-author run is RPCS's reference, owed), the
//! guard and the store hook. Groups {1, 0}, {7, 6}, {15, 14} of 16 layers,
//! modes 0 (K = 3) and 7 (K = 4: the mask tree is a base opening).

use super::*;
use crate::fasr_next::c2p_verify::verify::tags as ct;
use crate::fasr_next::fs::Blake3Chain;

const ELL: usize = 4;
const FIELD_GF3: u32 = 0x474C_0307;

fn chain() -> Blake3Chain {
    Blake3Chain::new_versioned(4, b"d2m-defer", 0, FIELD_GF3, &[0u8; 32])
}

struct Rng(u64);
impl Rng {
    fn e(&mut self) -> E {
        let mut f = || {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            F::reduce(self.0)
        };
        E([f(), f(), f()])
    }
}

/// 1 deferred layer: its folded `h_l` and the verifier's record of it.
struct Lay {
    h: Vec<E>,
    rec: DeferRec,
}

fn t1(l: usize, mode: u8) -> Vec<T1Rec> {
    let k = if mode == 7 { 4 } else { 3 };
    (1..=k)
        .map(|o| T1Rec { root: [(16 * l + o) as u8; 32], log_n: 20, log_m: 6, layer: l as u32, oracle: o as u32, mode })
        .collect()
}

fn layers(group: &[usize], mode: u8, seed: u64) -> Vec<Lay> {
    let mut g = Rng(seed | 1);
    group
        .iter()
        .map(|&l| {
            let h: Vec<E> = (0..1 << ELL).map(|_| g.e()).collect();
            let r: Vec<E> = (0..ELL).map(|_| g.e()).collect();
            let v = gf::mle(&h, &r).unwrap();
            Lay { h, rec: DeferRec { layer: l as u32, t1: t1(l, mode), r, alpha: g.e(), v } }
        })
        .collect()
}

/// How the test prover lies.
#[derive(Clone, Copy, Default)]
struct Cheat {
    /// Add 1 to `(round, eval)` of the end reduction, honest continuation.
    round_add: Option<(usize, usize)>,
    /// Add 1 to `s2` of round 0 and keep `s0 + s1`.
    s2_add: bool,
    /// Add 1 to `w_s` for layer `s` of the group.
    w_add: Option<usize>,
    /// Move 2 `w` values (+1 on `s` 0, `-beta` on `s` 1) so `DeferFinal` holds.
    w_pair: bool,
    /// Fold `beta`, `delta` powers in descending `l`.
    descending: bool,
    /// Fold `H` (the `delta` powers) only in descending `l`.
    h_desc: bool,
    /// Send the `w` values in descending `l`.
    w_rev: bool,
}

/// E1-E5 prover on `ch` (the same events as the verifier).
fn prove(ch: &mut dyn FsChain, lay: &[Lay], c: Cheat) -> (GroupEndWire, E) {
    let recs: Vec<DeferRec> = lay.iter().map(|x| x.rec.clone()).collect();
    ch.absorb(DEFER, &e1_payload(&recs));
    let n = lay.len();
    let pw = |x: E, desc: bool| {
        let mut p: Vec<E> = std::iter::successors(Some(E::ONE), |&a| Some(a * x)).take(n).collect();
        if desc {
            p.reverse();
        }
        p
    };
    let beta = pw(challenge(ch, BETA), c.descending);
    let mut a: Vec<Vec<E>> = lay.iter().map(|x| x.h.clone()).collect();
    let mut b: Vec<Vec<E>> = lay.iter().map(|x| gf::eq_table(&x.rec.r)).collect();
    let mut rounds = Vec::new();
    let two = E::from_base(F::reduce(2));
    for i in 0..ELL {
        let mut s = [E::ZERO; 3];
        for k in 0..n {
            for j in 0..a[k].len() / 2 {
                let (a0, a1, b0, b1) = (a[k][2 * j], a[k][2 * j + 1], b[k][2 * j], b[k][2 * j + 1]);
                for (t, x) in [E::ZERO, E::ONE, two].into_iter().enumerate() {
                    s[t] = s[t] + beta[k] * (a0 + x * (a1 - a0)) * (b0 + x * (b1 - b0));
                }
            }
        }
        if c.round_add.is_some_and(|(r, _)| r == i) {
            let e = c.round_add.unwrap().1;
            s[e] = s[e] + E::ONE;
        }
        if c.s2_add && i == 0 {
            s[2] = s[2] + E::ONE;
        }
        let mut by = Vec::new();
        s.iter().for_each(|e| by.extend_from_slice(&e.to_bytes()));
        ch.absorb(DRED_ROUND, &by);
        let x = challenge(ch, DRED_CH);
        for k in 0..n {
            let h = a[k].len() / 2;
            a[k] = (0..h).map(|j| a[k][2 * j] + x * (a[k][2 * j + 1] - a[k][2 * j])).collect();
            b[k] = (0..h).map(|j| b[k][2 * j] + x * (b[k][2 * j + 1] - b[k][2 * j])).collect();
        }
        rounds.push(s);
    }
    let mut w: Vec<E> = a.iter().map(|t| t[0]).collect();
    if let Some(s) = c.w_add {
        w[s] = w[s] + E::ONE;
    }
    if c.w_rev {
        w.reverse();
    }
    if c.w_pair {
        // beta^0 eq_0 d0 + beta^1 eq_1 d1 = 0 with d0 = eq_1 beta, d1 = -eq_0.
        let e0 = b[0][0];
        let e1 = b[1][0];
        w[0] = w[0] + e1 * beta[1];
        w[1] = w[1] - e0 * beta[0];
    }
    let mut by = Vec::new();
    w.iter().for_each(|e| by.extend_from_slice(&e.to_bytes()));
    ch.absorb(DVALS, &by);
    let delta = pw(challenge(ch, DELTA), c.descending || c.h_desc);
    let h_claim = delta.iter().zip(&w).fold(E::ZERO, |acc, (d, x)| acc + *d * *x);
    (GroupEndWire { rounds, w }, h_claim)
}

/// The true `H~(r*)` for the ascending fold.
fn true_h(lay: &[Lay], r: &[E], delta: E) -> E {
    let mut p = E::ONE;
    let mut acc = E::ZERO;
    for x in lay {
        acc = acc + p * gf::mle(&x.h, r).unwrap();
        p = p * delta;
    }
    acc
}

fn recs(lay: &[Lay]) -> Vec<DeferRec> {
    lay.iter().map(|x| x.rec.clone()).collect()
}

const GROUPS: [[usize; 2]; 3] = [[0, 1], [6, 7], [14, 15]];

#[test]
fn the_tags_are_the_spec_names_and_the_guard_reads_the_c2p_tags() {
    for (t, n) in [(DEFER, "defer"), (BETA, "beta"), (DRED_ROUND, "dred_round"), (DRED_CH, "dred_ch"), (DVALS, "dvals"), (DELTA, "delta")] {
        assert_eq!(t.bytes(), format!("c2p/{n}").as_bytes());
    }
    for (t, n) in [(ct::OPEN, "open"), (ct::ALPHA, "alpha"), (ct::ROOT, "root"), (ct::QUERY, "query"), (ct::COMB, "comb")] {
        assert_eq!(t.bytes(), format!("c2p/{n}").as_bytes(), "the guard matches these bytes");
    }
}

#[test]
fn the_e1_payload_has_the_spec_byte_counts() {
    // Spec 9.4 c2p/defer: 799 B per layer at K = 3 and ell_max 25; 6,396 B at n_g = 8.
    let mut g = Rng(5);
    let mut rec = |l: usize, mode: u8| DeferRec { layer: l as u32, t1: t1(l, mode), r: (0..25).map(|_| g.e()).collect(), alpha: E::ONE, v: E::ZERO };
    let one = rec(3, 0);
    assert_eq!(e1_payload(std::slice::from_ref(&one)).len(), 4 + 799);
    let eight: Vec<DeferRec> = (0..8).map(|l| rec(l, 0)).collect();
    let b = e1_payload(&eight);
    assert_eq!(b.len(), 6_396);
    assert_eq!(&b[..4], &8u32.to_le_bytes());
    // Each layer block starts with u32 K ++ the records: the c2p/open payload after Params.
    let mut open = vec![9u8; 24];
    open.extend_from_slice(&records_block(&eight[0].t1));
    let mut gd = C2pGuard::new(chain());
    gd.absorb(ct::OPEN, &open);
    assert_eq!(gd.open_record().unwrap().0, b[4..4 + 4 + 3 * 49].to_vec());
    assert_eq!(e1_payload(&[rec(1, 7)]).len(), 4 + 4 + 4 * 49 + 24 * 27, "mode 7: K = 4");
}

#[test]
fn the_schedule_is_generic_in_n_g_and_refuses_by_name() {
    for n_g in [1, 2, 4, 8, 16] {
        let s = Schedule::new(16, n_g, 0).unwrap();
        let mut seen = vec![0; 16];
        for l in 0..16 {
            let g = s.group(l);
            assert_eq!(g.len(), n_g);
            assert!(g.contains(&l) && g.windows(2).all(|w| w[1] == w[0] + 1));
            assert_eq!(s.l_b(l), g[0], "l_b is the smallest l");
            seen[l] += 1;
        }
        assert!(seen.iter().all(|&c| c == 1));
        assert_eq!(s.group(15)[n_g - 1], 15, "group 0 holds the first P4 layers");
    }
    // F-ML9: n_g that does not divide L or is 0; n_g > 1 in modes 1 and 3.
    for (l, n) in [(16, 0), (16, 3), (16, 32), (6, 4)] {
        assert!(Schedule::new(l, n, 0).unwrap_err().starts_with(SCHEDULE_DIFFERS));
    }
    for m in [1, 3] {
        assert!(Schedule::new(16, 2, m).unwrap_err().starts_with(SCHEDULE_HIDING));
        assert!(Schedule::new(16, 1, m).is_ok(), "n_g = 1 in any mode");
    }
    assert!(Schedule::new(16, 2, 7).is_ok(), "mode 7 with groups (H1-ZK-D)");
    let s = Schedule::new(16, 1, 0).unwrap();
    assert!(s.check_header(1).is_ok());
    assert!(s.check_header(2).unwrap_err().starts_with(SCHEDULE_DIFFERS), "header 2 under statement 1");
    let s2 = Schedule::new(16, 2, 0).unwrap();
    assert!(s2.check_header(1).unwrap_err().starts_with(SCHEDULE_DIFFERS), "header 1 under statement 2");
}

#[test]
fn an_honest_group_end_passes_e1_to_e5_in_modes_0_and_7() {
    for mode in [0u8, 7] {
        for (gi, g) in GROUPS.iter().enumerate() {
            let lay = layers(g, mode, 11 + gi as u64);
            let (mut p, mut v) = (chain(), chain());
            let (wire, hc) = prove(&mut p, &lay, Cheat::default());
            let out = verify_group_end_e(&mut v, &recs(&lay), &wire).expect("honest");
            assert_eq!(p.digest(), v.digest(), "same events");
            assert_eq!(out.h_claim, hc);
            assert_eq!(out.h_claim, true_h(&lay, &out.r_star, out.delta), "H~(r*) is the claim T7-T11 test");
            let b = wire.to_bytes();
            assert_eq!(b.len(), ELL * 72 + 2 * 24);
            assert_eq!(GroupEndWire::parse(&b, ELL, 2).unwrap().0, wire);
        }
    }
    // n_g = 4 and 16: the end reduction is generic.
    for n in [4usize, 16] {
        let g: Vec<usize> = (0..n).collect();
        let lay = layers(&g, 0, 99 + n as u64);
        let (wire, _) = prove(&mut chain(), &lay, Cheat::default());
        assert!(verify_group_end_e(&mut chain(), &recs(&lay), &wire).is_ok(), "n_g {n}");
    }
}

#[test]
fn f_ml11_a_w_value_is_refused_at_defer_final_and_a_balanced_pair_moves_the_h_claim() {
    for mode in [0u8, 7] {
        for (gi, g) in GROUPS.iter().enumerate() {
            let lay = layers(g, mode, 21 + gi as u64);
            for s in 0..2 {
                let (wire, _) = prove(&mut chain(), &lay, Cheat { w_add: Some(s), ..Cheat::default() });
                assert_eq!(verify_group_end_e(&mut chain(), &recs(&lay), &wire), Err(DeferSite::DeferFinal), "layer {}", g[s]);
                // Kill: DeferFinal off, E1-E5 pass with a false H claim (T7-T11 owed).
                kill::FINAL_OFF.with(|c| c.set(true));
                let out = verify_group_end_e(&mut chain(), &recs(&lay), &wire);
                kill::FINAL_OFF.with(|c| c.set(false));
                let out = out.expect("DeferFinal off: the tamper goes on");
                assert_ne!(out.h_claim, true_h(&lay, &out.r_star, out.delta), "the false claim reaches T7-T11");
            }
            let (wire, _) = prove(&mut chain(), &lay, Cheat { w_pair: true, ..Cheat::default() });
            let out = verify_group_end_e(&mut chain(), &recs(&lay), &wire).expect("DeferFinal holds");
            assert_ne!(out.h_claim, true_h(&lay, &out.r_star, out.delta), "T7-T11 must refuse (ScTail / FinalCheck)");
        }
    }
}

#[test]
fn f_ml12_end_reduction_rounds_are_refused_at_defer_reduce_with_the_round() {
    for mode in [0u8, 7] {
        for (gi, g) in GROUPS.iter().enumerate() {
            let lay = layers(g, mode, 31 + gi as u64);
            let (wire, _) = prove(&mut chain(), &lay, Cheat { round_add: Some((0, 1)), ..Cheat::default() });
            assert_eq!(verify_group_end_e(&mut chain(), &recs(&lay), &wire), Err(DeferSite::DeferReduce(0)));
            let (wire, _) = prove(&mut chain(), &lay, Cheat { s2_add: true, ..Cheat::default() });
            assert_eq!(verify_group_end_e(&mut chain(), &recs(&lay), &wire), Err(DeferSite::DeferReduce(1)), "s2 + 1, honest continuation");
            // Kill: the round check off: with an honest continuation only the
            // last round sets the final value, so both reach ACCEPT here.
            kill::REDUCE_OFF.with(|c| c.set(true));
            let a = verify_group_end_e(&mut chain(), &recs(&lay), &wire);
            let (w0, _) = prove(&mut chain(), &lay, Cheat { round_add: Some((0, 1)), ..Cheat::default() });
            let b = verify_group_end_e(&mut chain(), &recs(&lay), &w0);
            kill::REDUCE_OFF.with(|c| c.set(false));
            for o in [a, b] {
                let o = o.expect("DeferReduce off: ACCEPT");
                assert_eq!(o.h_claim, true_h(&lay, &o.r_star, o.delta));
            }
            // The last round tampered: DeferReduce off goes on to DeferFinal.
            let (wl, _) = prove(&mut chain(), &lay, Cheat { round_add: Some((ELL - 1, 0)), ..Cheat::default() });
            assert_eq!(verify_group_end_e(&mut chain(), &recs(&lay), &wl), Err(DeferSite::DeferReduce(ELL - 1)));
            kill::REDUCE_OFF.with(|c| c.set(true));
            let o = verify_group_end_e(&mut chain(), &recs(&lay), &wl);
            kill::REDUCE_OFF.with(|c| c.set(false));
            assert_eq!(o, Err(DeferSite::DeferFinal));
        }
    }
}

#[test]
fn f_ml13_a_descending_fold_is_caught_and_the_shared_convention_is_load_bearing() {
    for (gi, g) in GROUPS.iter().enumerate() {
        let lay = layers(g, 0, 41 + gi as u64);
        // H folded in descending l, w honest: E1-E5 pass, the prover's H claim
        // is not the verifier's (T7-T11 refuse: ScTail or FinalCheck, owed).
        let (wire, hc) = prove(&mut chain(), &lay, Cheat { h_desc: true, ..Cheat::default() });
        let out = verify_group_end_e(&mut chain(), &recs(&lay), &wire).expect("E1-E5");
        assert_eq!(out.h_claim, true_h(&lay, &out.r_star, out.delta));
        assert_ne!(hc, out.h_claim, "group {g:?}");
        // The w values also in descending l: DeferFinal.
        let (wire, _) = prove(&mut chain(), &lay, Cheat { h_desc: true, w_rev: true, ..Cheat::default() });
        assert_eq!(verify_group_end_e(&mut chain(), &recs(&lay), &wire), Err(DeferSite::DeferFinal));
        // Descending beta and delta throughout: refused at round 0.
        let (wire, hc) = prove(&mut chain(), &lay, Cheat { descending: true, ..Cheat::default() });
        assert_eq!(verify_group_end_e(&mut chain(), &recs(&lay), &wire), Err(DeferSite::DeferReduce(0)));
        // Kill twin: a verifier that also uses descending l accepts it.
        kill::DESCENDING.with(|c| c.set(true));
        let out = verify_group_end_e(&mut chain(), &recs(&lay), &wire);
        kill::DESCENDING.with(|c| c.set(false));
        assert_eq!(out.expect("descending verifier").h_claim, hc);
    }
}

/// A guarded verifier chain for layer `l`: its prefix up to `c2p/alpha`,
/// with the `c2p/open` payload of its records.
fn prefix(g: &mut C2pGuard<Blake3Chain>, t1: &[T1Rec]) {
    let mut open = vec![0u8; 24];
    open.extend_from_slice(&records_block(t1));
    g.absorb(ct::OPEN, &open);
    let _ = challenge(g, ct::GAMMA);
    let _ = challenge(g, ct::ALPHA);
}

/// The chain of `l_b` after its prefix (the prover's twin of [`group_end`]).
fn pre(lay: &[Lay]) -> Blake3Chain {
    let mut g = C2pGuard::new(chain());
    prefix(&mut g, &lay[0].rec.t1);
    g.into_inner()
}

/// The guard's record of each layer of the group (H1), as the shipped
/// verifier stores it.
fn guard_recs(lay: &[Lay]) -> Vec<GuardRec> {
    lay.iter()
        .map(|x| {
            let mut g = C2pGuard::new(chain());
            prefix(&mut g, &x.rec.t1);
            g.open_record().unwrap()
        })
        .collect()
}

/// The group end on `C_(l_b)` through the guard: H3 fed with `hook`, then
/// E1-E5 from `recs`, then a tail root and the first round-0 query.
fn group_end(lay: &[Lay], recs: &[DeferRec], hook: Option<Vec<GuardRec>>, wire: &GroupEndWire) -> (Result<GroupEndOut, DeferSite>, Option<&'static [u8]>) {
    let mut g = C2pGuard::new(chain());
    prefix(&mut g, &lay[0].rec.t1);
    if let Some(h) = hook {
        g.expect_defer(lay.len() as u32, GuardRecs(h));
    }
    let out = verify_group_end_e(&mut g, recs, wire);
    if out.is_ok() {
        g.absorb(ct::ROOT, &[1u8; 32]);
        let _ = g.index(ct::QUERY, 1 << 10);
    }
    (out, g.fault())
}

#[test]
fn f8_and_f_ml14_the_store_hook_refuses_a_record_from_the_proof_at_c2p_beta() {
    for mode in [0u8, 7] {
        for (gi, g) in GROUPS.iter().enumerate() {
            let lay = layers(g, mode, 51 + gi as u64);
            let (wire, _) = prove(&mut pre(&lay), &lay, Cheat::default());
            let (out, f) = group_end(&lay, &recs(&lay), Some(guard_recs(&lay)), &wire);
            assert!(out.is_ok() && f.is_none(), "honest, hook fed from guard_rec");
            // F-ML14 / F8: layer g[1]'s record taken from the proof (root R').
            let mut bad = recs(&lay);
            bad[1].t1[0].root = [0xEE; 32];
            let lay_bad: Vec<Lay> = lay.iter().zip(&bad).map(|(x, r)| Lay { h: x.h.clone(), rec: r.clone() }).collect();
            let (wire_b, _) = prove(&mut pre(&lay), &lay_bad, Cheat::default());
            let (out, f) = group_end(&lay, &bad, Some(guard_recs(&lay)), &wire_b);
            assert!(out.is_ok(), "E1-E5 alone pass: the binding is DF-8 (base_open)");
            assert_eq!(f, Some(BETA.bytes()), "hook fed from guard_rec: TranscriptOrder at c2p/beta");
            let (_, f) = group_end(&lay, &bad, None, &wire_b);
            assert_eq!(f, None, "a per-chain guard passes it");
            // F8 wiring mutant: the hook fed from E1's copy passes it.
            let from_rec: Vec<GuardRec> = bad.iter().map(|r| GuardRec(records_block(&r.t1))).collect();
            let (_, f) = group_end(&lay, &bad, Some(from_rec), &wire_b);
            assert_eq!(f, None, "hook fed from rec compares a value with itself");
            // An E1 that leaves layer g[1] out.
            let (wire_1, _) = prove(&mut pre(&lay), &lay[..1], Cheat::default());
            let mut gd = C2pGuard::new(chain());
            prefix(&mut gd, &lay[0].rec.t1);
            gd.expect_defer(2, GuardRecs(guard_recs(&lay)));
            gd.absorb(DEFER, &e1_payload(&recs(&lay)[..1]));
            let _ = challenge(&mut gd, BETA);
            assert_eq!(gd.fault(), Some(BETA.bytes()), "a dropped layer: TranscriptOrder at c2p/beta");
            assert!(wire_1.w.len() == 1);
        }
    }
}

#[test]
fn f_ml8_and_g2_g3_squeezes_before_their_absorbs_are_refused() {
    let lay = layers(&[6, 7], 0, 61);
    // F-ML8: c2p/beta with no c2p/defer since c2p/alpha.
    let mut g = C2pGuard::new(chain());
    prefix(&mut g, &lay[0].rec.t1);
    let _ = challenge(&mut g, BETA);
    assert_eq!(g.fault(), Some(BETA.bytes()));
    // A c2p/defer before l_b's alpha does not count (exactly 1 since alpha).
    let mut g = C2pGuard::new(chain());
    g.absorb(DEFER, &e1_payload(&recs(&lay)));
    prefix(&mut g, &lay[0].rec.t1);
    let _ = challenge(&mut g, BETA);
    assert_eq!(g.fault(), Some(BETA.bytes()));
    // 2 c2p/defer.
    let mut g = C2pGuard::new(chain());
    prefix(&mut g, &lay[0].rec.t1);
    g.absorb(DEFER, &e1_payload(&recs(&lay)));
    g.absorb(DEFER, &e1_payload(&recs(&lay)));
    let _ = challenge(&mut g, BETA);
    assert_eq!(g.fault(), Some(BETA.bytes()));
    // G2: dred_ch with no dred_round; delta before dvals.
    let mut g = C2pGuard::new(chain());
    prefix(&mut g, &lay[0].rec.t1);
    g.absorb(DEFER, &e1_payload(&recs(&lay)));
    let _ = challenge(&mut g, BETA);
    let _ = challenge(&mut g, DRED_CH);
    assert_eq!(g.fault(), Some(DRED_CH.bytes()));
    let mut g = C2pGuard::new(chain());
    prefix(&mut g, &lay[0].rec.t1);
    g.absorb(DEFER, &e1_payload(&recs(&lay)));
    let _ = challenge(&mut g, BETA);
    g.absorb(DRED_ROUND, &[0u8; 72]);
    let _ = challenge(&mut g, DRED_CH);
    let _ = challenge(&mut g, DELTA);
    assert_eq!(g.fault(), Some(DELTA.bytes()));
    // G3: the first round-0 query after delta with no g_1 root.
    let (wire, _) = prove(&mut pre(&lay), &lay, Cheat::default());
    let mut g = C2pGuard::new(chain());
    prefix(&mut g, &lay[0].rec.t1);
    verify_group_end_e(&mut g, &recs(&lay), &wire).unwrap();
    let _ = g.index(ct::QUERY, 1 << 10);
    assert_eq!(g.fault(), Some(ct::QUERY.bytes()));
    // Kill: a guard not in the chain lets the mutant go on (no fault to read).
    let mut c = chain();
    let _ = challenge(&mut c, BETA);
    // n_g = 1: an ordinary opening passes the guard untouched.
    let mut g = C2pGuard::new(chain());
    prefix(&mut g, &lay[0].rec.t1);
    g.absorb(ct::ROOT, &[2u8; 32]);
    let _ = g.index(ct::QUERY, 1 << 10);
    let _ = challenge(&mut g, ct::COMB);
    assert_eq!(g.fault(), None);
}

#[test]
fn the_store_frees_each_group_and_refuses_a_2nd_opening() {
    let s = Schedule::new(16, 2, 7).unwrap();
    let mut st = DeferStore::new(16);
    let lay = layers(&[6, 7], 7, 71);
    let gr = guard_recs(&lay);
    for (x, g) in lay.iter().zip(gr.clone()).rev() {
        st.put(x.rec.layer as usize, x.rec.clone(), g).unwrap();
    }
    assert_eq!(st.held(), 2);
    // F-ML10: layer 7's prefix twice.
    assert!(st.put(7, lay[1].rec.clone(), gr[1].clone()).unwrap_err().starts_with(SECOND_OPENING));
    let (r, _) = st.take_group(&s.group(7)).unwrap();
    assert_eq!(r.iter().map(|x| x.layer).collect::<Vec<_>>(), vec![6, 7], "ascending l");
    assert_eq!(st.held(), 0, "freed at the group end (V-M5)");
    // Layer 7 in 2 group ends; a group end over a layer not deferred.
    assert!(st.take_group(&[6, 7]).unwrap_err().starts_with(SECOND_OPENING));
    assert!(st.take_group(&[4, 5]).unwrap_err().starts_with(SCHEDULE_DIFFERS));
    assert!(st.put(3, lay[0].rec.clone(), gr[0].clone()).unwrap_err().starts_with(SCHEDULE_DIFFERS), "record of layer 6 at 3");
}
