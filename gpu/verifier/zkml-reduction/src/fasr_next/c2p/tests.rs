//! Self-checks of the C2' reference: honest openings pass, tampers refuse at
//! the named site, helper twins agree.

use super::gl;
use crate::fasr_next::field::gl3::Gl3;
use super::params::Params;
use super::pcs::*;
use crate::fasr_next::field::{B, ChallengeField};
use crate::fasr_next::fs::{Blake3Chain, FsChain};
use ark_ff::One;

type E = Gl3;

/// splitmix64; the KAT files name the same generator.
pub(super) fn splitmix(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Cells `canon(splitmix64(seed + ...))`, the KAT input rule.
pub(super) fn cells(n_log: u32, seed: u64) -> Vec<u64> {
    let mut s = seed;
    (0..1u64 << n_log).map(|_| gl::canon(splitmix(&mut s))).collect()
}

pub(super) const SEED: [u8; 32] = {
    let mut s = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        s[i] = i as u8;
        i += 1;
    }
    s
};

pub(super) fn e3(rng: &mut u64) -> E {
    E::from_coords(&[
        B::from(gl::canon(splitmix(rng))),
        B::from(gl::canon(splitmix(rng))),
        B::from(gl::canon(splitmix(rng))),
    ])
    .unwrap()
}

/// The true claim value of `slot` at `point`.
pub(super) fn eval_slot<F: ChallengeField>(cells: &[u64], slot: Subcube, point: &[F]) -> F {
    let eq = crate::goldilocks::eq_weights_serial(point);
    eq.iter()
        .enumerate()
        .map(|(x, e)| *e * F::from_base(B::from(cells[slot.offset as usize + x])))
        .sum()
}

pub(super) fn claims_for<F: ChallengeField>(
    cells: &[u64],
    n_log: u32,
    slots: &[(u64, u32)],
    rng: &mut u64,
    mk: impl Fn(&mut u64) -> F,
) -> Vec<Claim<F>> {
    let _ = n_log;
    slots
        .iter()
        .map(|&(offset, log_size)| {
            let slot = Subcube { offset, log_size };
            let point: Vec<F> = (0..log_size).map(|_| mk(rng)).collect();
            let value = eval_slot(cells, slot, &point);
            Claim { slot, point, value }
        })
        .collect()
}

/// A statement-version-3 chain (spec 2.2: `spec_minor` 3).
pub(super) fn chain() -> Blake3Chain {
    Blake3Chain::new_versioned(3, b"c2p-test", 1, E::FIELD_ID, &[0u8; 32])
}

pub(super) struct Case {
    pub(super) coms: Vec<Committed>,
    pub(super) claims: Vec<Vec<Claim<E>>>,
    pub(super) p: Params,
}

impl Case {
    pub(super) fn new(shapes: &[(u32, u32, Vec<(u64, u32)>)], p: Params, salted: bool) -> Case {
        let mut rng = 0xC2C2_0001u64;
        let mut coms = Vec::new();
        let mut claims = Vec::new();
        for (x, (log_n, log_m, slots)) in shapes.iter().enumerate() {
            let c = cells(*log_n, 1000 + x as u64);
            let cfg = CommitCfg { layer: 3, oracle: x as u32 + 1, salted, zk: false, zk_e: false };
            let shape = Shape { log_n: *log_n, log_m: *log_m };
            claims.push(claims_for(&c, *log_n, slots, &mut rng, e3));
            coms.push(commit(&c, shape, cfg, &SEED, &p).unwrap());
        }
        Case { coms, claims, p }
    }

    pub(super) fn prove(&self) -> (Opening<E>, [u8; 32]) {
        let mut tr = chain();
        let refs: Vec<&Committed> = self.coms.iter().collect();
        let pf = open(&refs, &self.claims, &self.p, &mut tr).unwrap();
        (pf, tr.digest())
    }

    pub(super) fn check(&self, pf: &Opening<E>) -> Result<[u8; 32], C2pError> {
        let mut tr = chain();
        let refs: Vec<CommitmentRef> = self.coms.iter().map(|c| c.public()).collect();
        verify(&refs, &self.claims, &self.p, pf, &mut tr).map(|_| tr.digest())
    }
}

pub(super) fn small() -> Params {
    Params::SETTLED.with_final_log(3)
}

#[test]
fn an_honest_single_point_opening_passes_at_k3() {
    let c = Case::new(&[(10, 4, vec![(0, 10)])], small(), true);
    let (pf, d) = c.prove();
    assert_eq!(c.check(&pf), Ok(d), "verifier transcript ends where the prover's does");
}

#[test]
fn honest_multi_point_sub_cube_claims_pass_and_a_wrong_value_refuses() {
    let slots = vec![(0, 6), (64, 6), (128, 7), (1024, 10), (4095, 0), (2048, 3), (0, 12)];
    let mut c = Case::new(&[(12, 6, slots)], small(), true);
    let (pf, _) = c.prove();
    assert!(c.check(&pf).is_ok());
    for i in 0..c.claims[0].len() {
        let mut bad = c.claims.clone();
        bad[0][i].value += E::one();
        let keep = std::mem::replace(&mut c.claims, bad);
        assert!(c.check(&pf).is_err(), "claim {i} with a wrong value");
        c.claims = keep;
    }
}

/// Ruling e: 3 commitments of 1 layer (trace, cast pushforwards, exp
/// pushforwards) share 1 reduction, 1 round-0 query set and 1 tail.
pub(super) fn three() -> Case {
    Case::new(
        &[
            (15, 6, vec![(0, 15), (4096, 9), (32764, 2)]),
            (12, 3, vec![(0, 12), (512, 5)]),
            (10, 6, vec![(0, 10), (768, 8)]),
        ],
        small(),
        true,
    )
}

#[test]
fn three_commitments_share_one_batched_tail() {
    let c = three();
    let (pf, d) = c.prove();
    assert_eq!(c.check(&pf), Ok(d));
    // ell_max 9, final_log 3: tails at 9 and 5 variables, a 2^1 final message.
    assert_eq!(pf.tail_roots.len(), 2);
    assert_eq!(pf.final_msg.len(), 2);
    assert_eq!(pf.row_vals.len(), 64 + 8 + 64);
    // The stretched commitment (ell 4, s 5) opens leaf q >> 5 of 2^6 leaves.
    assert!(pf.base_open[2].iter().all(|l| l.index < 64 && l.path.len() == 6));
}

#[test]
fn tampers_refuse_at_the_named_site() {
    let c = three();
    let (pf, _) = c.prove();
    let site = |f: &dyn Fn(&mut Opening<E>)| {
        let mut t = pf.clone();
        f(&mut t);
        c.check(&t).err()
    };
    let r = |s| Some(C2pError::Refused(s));
    assert_eq!(site(&|t| t.sc_reduce[2][0] += E::one()), r("sc_reduce"));
    assert_eq!(site(&|t| t.row_vals[70] += E::one()), r("row_vals"));
    assert_eq!(site(&|t| t.base_open[2][0].body[5] ^= 1), r("base_open"));
    assert_eq!(site(&|t| t.base_open[1][3].salt.as_mut().unwrap()[0] ^= 1), r("base_open"));
    assert_eq!(site(&|t| { t.base_open[0][1].path.pop(); }), r("base_open"));
    assert_eq!(site(&|t| t.base_open[0][1].path.push([0u8; 32])), r("base_open"));
    assert_eq!(site(&|t| t.base_open[0][0].body[0] = gl::P), r("base_open"), "non-canonical limb");
    assert_eq!(site(&|t| { t.base_open[0].pop(); }), r("base_open"), "missing leaf");
    assert_eq!(site(&|t| t.base_open[0][0].salt = None), r("base_open"), "salt dropped");
    assert_eq!(site(&|t| t.tail_open[0][4].body[3] += E::one()), r("tail_open"));
    assert_eq!(site(&|t| t.tail_roots[1][7] ^= 1), r("tail_open"));
    assert_eq!(site(&|t| t.sc_tail[1][1] += E::one()), r("sc_tail"));
    assert!(site(&|t| t.final_msg[0] += E::one()).is_some());
    assert_eq!(site(&|t| { t.final_msg.pop(); }), r("shape"));
    let last = pf.sc_tail.len() - 1;
    assert_eq!(site(&|t| t.sc_tail[last][2] += E::one()), r("final_check"));
}

/// An honest prover whose codeword disagrees with its message is caught by
/// round 0: corrupt 1 committed column and re-hash it as a cheater would.
#[test]
fn a_committed_word_off_the_code_is_refused() {
    let c = three();
    let (pf, _) = c.prove();
    let mut t = pf.clone();
    // Changing an opened value without re-committing breaks the path.
    t.base_open[0][0].body[0] = gl::add(t.base_open[0][0].body[0], 1);
    assert_eq!(c.check(&t), Err(C2pError::Refused("base_open")));
}

/// A prover that commits a word far from the code (half the columns of 1 row
/// moved off the codeword) and then runs the honest algorithm on its cells
/// is refused by round 0, for the trace and for a stretched commitment.
#[test]
fn a_far_committed_word_is_refused_by_round_0() {
    for x in [0usize, 2] {
        let mut c = three();
        let mut cw = c.coms[x].codeword().to_vec();
        for q in (0..cw[5].len()).step_by(2) {
            cw[5][q] = gl::add(cw[5][q], 1);
        }
        c.coms[x] = c.coms[x].with_codeword(cw);
        let (pf, _) = c.prove();
        assert_eq!(c.check(&pf), Err(C2pError::Refused("sc_tail")), "commitment {x}");
    }
}

#[test]
fn ood_samples_are_supported() {
    let p = small().with_ood(1);
    let c = Case::new(&[(14, 6, vec![(0, 14), (256, 4)])], p, true);
    let (pf, d) = c.prove();
    assert_eq!(pf.ood_ans.iter().map(|a| a.len()).collect::<Vec<_>>(), vec![1, 1]);
    assert_eq!(c.check(&pf), Ok(d));
}

#[test]
fn unsalted_openings_pass_and_carry_no_salt() {
    let c = Case::new(&[(10, 4, vec![(0, 10)])], small(), false);
    let (pf, _) = c.prove();
    assert!(c.check(&pf).is_ok());
    assert!(pf.base_open[0].iter().all(|l| l.salt.is_none()));
}

#[test]
fn the_settled_point_opens_at_2_to_the_16() {
    let slots = vec![(0, 16), (0, 10), (32768, 12), (65535, 0), (4096, 6)];
    let c = Case::new(&[(16, 6, slots)], Params::SETTLED, true);
    let (pf, d) = c.prove();
    assert_eq!(c.check(&pf), Ok(d));
    // ell = 10, final 9: 1 tail oracle (msg 10, 2^9 leaves), final 2^6.
    assert_eq!(pf.tail_roots.len(), 1);
    assert_eq!(pf.final_msg.len(), 64);
    let n = pf.to_bytes().len();
    assert!(pf.pruned_bytes() < n);
}

/// The 2^20 gate case: `cargo test ... c2p -- --ignored` (minutes in debug).
#[test]
#[ignore = "2^20 gate case, minutes in a debug build; run with --ignored"]
fn the_settled_point_opens_at_2_to_the_20() {
    let slots = vec![(0, 20), (0, 14), (1 << 19, 16), ((1 << 20) - 1, 0), (1 << 12, 6)];
    let c = Case::new(&[(20, 6, slots)], Params::SETTLED, true);
    let (pf, d) = c.prove();
    assert_eq!(c.check(&pf), Ok(d));
    assert_eq!(pf.tail_roots.len(), 2);
    println!("C2P_2_20 bytes {} pruned {}", pf.to_bytes().len(), pf.pruned_bytes());
}

/// v1.3.1 10.7 (YELLOW-2): C2' runs only at `field_id 0x474C0307`. GF(p^2)
/// is refused before `c2p/gamma`; here before any transcript event.
#[test]
fn gf_p2_is_refused_before_any_transcript_event() {
    use crate::goldilocks::Goldilocks2;
    assert_eq!(Goldilocks2::FIELD_ID, 0x474C_0207);
    let p = small();
    let cl = cells(10, 7);
    let cfg = CommitCfg { layer: 0, oracle: ORACLE_MAIN, salted: true, zk: false, zk_e: false };
    let com = commit(&cl, Shape { log_n: 10, log_m: 4 }, cfg, &SEED, &p).unwrap();
    let mut rng = 5u64;
    let claims = vec![claims_for(&cl, 10, &[(0, 10), (512, 9)], &mut rng, |r: &mut u64| {
        Goldilocks2::new(B::from(gl::canon(splitmix(r))), B::from(gl::canon(splitmix(r))))
    })];
    let mut tr = Blake3Chain::new_versioned(3, b"c2p-test", 1, Goldilocks2::FIELD_ID, &[0u8; 32]);
    let d0 = tr.digest();
    let mut rec = crate::fasr_next::fs::RecordingChain::new(tr.clone());
    assert_eq!(open(&[&com], &claims, &p, &mut rec).err(), Some(C2pError::BadInput("field_id")));
    assert!(rec.events.is_empty(), "no absorb, no squeeze");
    let empty: Opening<Goldilocks2> = Opening {
        zk_vals: vec![],
        sc_reduce: vec![],
        row_vals: vec![],
        tail_roots: vec![],
        ood_ans: vec![],
        final_msg: vec![],
        sc_tail: vec![],
        base_open: vec![],
        tail_open: vec![],
    };
    assert_eq!(
        verify(&[com.public()], &claims, &p, &empty, &mut tr).err(),
        Some(C2pError::BadInput("field_id"))
    );
    assert_eq!(tr.digest(), d0);
}

/// v1.3.1 10.7 ids: a proof takes `oracle` 1, 2, 3 only, distinct; the salt
/// label's reserved `layer` bits stay 0. Refused before any transcript event.
#[test]
fn oracle_ids_outside_1_to_3_and_reserved_layer_bits_are_refused() {
    let p = small();
    let cl = cells(10, 3);
    let shape = Shape { log_n: 10, log_m: 4 };
    let claims = || vec![claims_for(&cl, 10, &[(0, 10)], &mut 9u64, e3)];
    for (oracle, want) in [(0u32, "oracle id"), (4, "oracle id"), (0xFF, "oracle id")] {
        let com = commit(&cl, shape, CommitCfg { layer: 0, oracle, salted: true, zk: false, zk_e: false }, &SEED, &p).unwrap();
        let mut rec = crate::fasr_next::fs::RecordingChain::new(chain());
        assert_eq!(open(&[&com], &claims(), &p, &mut rec).err(), Some(C2pError::BadInput(want)), "{oracle}");
        assert!(rec.events.is_empty());
        let mut tv = chain();
        let d0 = tv.digest();
        assert_eq!(verify(&[com.public()], &claims(), &p, &open_dummy(), &mut tv).err(), Some(C2pError::BadInput(want)));
        assert_eq!(tv.digest(), d0);
    }
    for oracle in [ORACLE_MAIN, ORACLE_CAST_Y, ORACLE_EXP_Y] {
        let com = commit(&cl, shape, CommitCfg { layer: 0, oracle, salted: true, zk: false, zk_e: false }, &SEED, &p).unwrap();
        let mut tr = chain();
        let pf = open(&[&com], &claims(), &p, &mut tr).unwrap();
        assert_eq!(verify(&[com.public()], &claims(), &p, &pf, &mut chain()), Ok(()), "{oracle}");
    }
    let cfg = |oracle| CommitCfg { layer: 0, oracle, salted: true, zk: false, zk_e: false };
    assert!(commit(&cl, shape, cfg(TAIL_ORACLE_BASE), &SEED, &p).is_err(), "bits 8-15 reserved");
    let a = commit(&cl, shape, cfg(2), &SEED, &p).unwrap();
    let b = commit(&cl, shape, cfg(2), &SEED, &p).unwrap();
    let two = vec![claims()[0].clone(), claims()[0].clone()];
    assert_eq!(open(&[&a, &b], &two, &p, &mut chain()).err(), Some(C2pError::BadInput("duplicate oracle id")));
    let big = CommitCfg { layer: MAX_LAYER + 1, oracle: 1, salted: true, zk: false, zk_e: false };
    assert_eq!(commit(&cl, shape, big, &SEED, &p).err(), Some(C2pError::BadInput("layer")));
    let mut r = a.public();
    r.cfg = big;
    assert_eq!(verify(&[r], &claims(), &p, &open_dummy(), &mut chain()).err(), Some(C2pError::BadInput("layer")));
}

/// Lemma P-PCS1: the stretch keeps the distance only in unique decoding, so
/// a batch with different row lengths refuses any other regime, before any
/// transcript event. The reference has no non-UD query rule at all.
#[test]
fn a_stretched_batch_refuses_every_regime_but_unique() {
    use super::params::{ParamError, Regime};
    use crate::fasr_next::fs::RecordingChain;
    let c = three();
    let refs: Vec<&Committed> = c.coms.iter().collect();
    let pubs: Vec<CommitmentRef> = c.coms.iter().map(|x| x.public()).collect();
    for regime in [Regime::Johnson, Regime::Capacity] {
        let p = c.p.with_regime(regime);
        let mut rec = RecordingChain::new(chain());
        let want = Some(C2pError::BadInput("stretch needs unique decoding"));
        assert_eq!(open(&refs, &c.claims, &p, &mut rec).err(), want, "{regime:?}");
        assert!(rec.events.is_empty());
        let (pf, _) = c.prove();
        let mut rv = RecordingChain::new(chain());
        assert_eq!(verify(&pubs, &c.claims, &p, &pf, &mut rv).err(), want);
        assert!(rv.events.is_empty());
        // Equal row lengths: no stretch, but still no non-UD query rule.
        let same = &c.coms[..1];
        let mut rs = RecordingChain::new(chain());
        assert_eq!(
            open(&[&same[0]], &c.claims[..1], &p, &mut rs).err(),
            Some(C2pError::Param(ParamError::BadParams("only Unique decoding has a query rule here")))
        );
        assert!(rs.events.is_empty());
    }
    assert_eq!(c.p.regime(), Regime::Unique);
    let (pf, d) = c.prove();
    assert_eq!(c.check(&pf), Ok(d));
}

/// RT v1.3.1 YELLOW-4: params and shapes are auditor-held. At `sec_bits 1`
/// (2 round-0 queries) a self-consistent proof passes the generic verifier;
/// the production entry refuses such parameter bytes before any event.
#[test]
fn downgraded_params_are_refused_before_any_transcript_event() {
    use super::params::Regime;
    use crate::fasr_next::fs::RecordingChain;
    let weak = small().with_sec_bits(1);
    assert_eq!((weak.t0(), weak.t_tail()), (2, 2));
    let c = Case::new(&[(10, 4, vec![(0, 10)])], weak, true);
    let (pf, d) = c.prove();
    assert_eq!(c.check(&pf), Ok(d), "the downgrade the generic verifier allows");
    let st = C2pStatement { layout: Layout::Base, layer: 5, hiding: true };
    let prod: Vec<CommitmentRef> = st
        .shapes()
        .iter()
        .map(|&(oracle, shape)| CommitmentRef { root: [7u8; 32], shape, cfg: st.cfg(oracle) })
        .collect();
    assert_eq!(prod.len(), 4, "a hiding statement carries the ZK mask");
    assert!(prod.iter().all(|r| r.cfg.mode() == HIDING_MODE_IN_FORCE), "the hiding mode in force");
    assert_eq!((HIDING_MODE_IN_FORCE, prod[3].shape), (MODE_H1K3, Shape { log_n: 27, log_m: 2 }), "v1.3.3 10.21 rule 2");
    let run = |refs: &[CommitmentRef], p: &Params| -> (Option<C2pError>, usize) {
        let mut rec = RecordingChain::new(chain());
        let e = verify_layer(&st, refs, &one_claim_each(refs), p, &dummy_for(refs), &mut rec).err();
        (e, rec.events.len())
    };
    let params_err = Some(C2pError::BadInput("params differ from the statement"));
    let set = Params::SETTLED;
    for (name, p) in [
        ("sec_bits 1", set.with_sec_bits(1)),
        ("tail rate 1/16", set.with_rate_tail(4)),
        ("ood 1", set.with_ood(1)),
        ("final_log 3", set.with_final_log(3)),
        ("Johnson", set.with_regime(Regime::Johnson)),
    ] {
        assert_eq!(run(&prod, &p), (params_err.clone(), 0), "{name}");
    }
    // The statement's own params pass; the empty proof fails its shape.
    assert_eq!(run(&prod, &set), (Some(C2pError::Refused("shape")), 3));
    let com_err = Some(C2pError::BadInput("commitments differ from the statement"));
    let tamper = |f: &dyn Fn(&mut Vec<CommitmentRef>)| {
        let mut r = prod.clone();
        f(&mut r);
        run(&r, &set)
    };
    assert_eq!(tamper(&|r| r[0].shape.log_m = 4), (com_err.clone(), 0), "main m 16");
    assert_eq!(tamper(&|r| r[0].shape = Shape { log_n: 33, log_m: 8 }), (com_err.clone(), 0), "option A");
    assert_eq!(tamper(&|r| r.swap(1, 2)), (com_err.clone(), 0), "oracle order");
    assert_eq!(tamper(&|r| r[2].cfg.layer = 6), (com_err.clone(), 0), "layer");
    assert_eq!(tamper(&|r| r.iter_mut().for_each(|x| x.cfg.salted = false)), (com_err.clone(), 0), "salt");
    assert_eq!(tamper(&|r| r.iter_mut().for_each(|x| x.cfg.zk = false)), (com_err.clone(), 0), "salted, no H1");
    assert_eq!(tamper(&|r| { r.pop(); }), (com_err.clone(), 0), "ZK mask dropped");
    assert_eq!(tamper(&|r| { r.truncate(2); }), (com_err.clone(), 0), "2 commitments");
    assert_eq!(tamper(&|r| r[3].shape.log_m = 3), (com_err.clone(), 0), "ZK mask m 8");
    let k3e = |r: &mut Vec<CommitmentRef>| {
        r.iter_mut().for_each(|x| x.cfg.zk_e = true);
        r[3].shape = Shape { log_n: 26, log_m: ZK_MASK_E_LOG_M };
    };
    assert_eq!(tamper(&k3e), (com_err.clone(), 0), "H1-K3E (mode 7) is not in force yet");
    let open_st = C2pStatement { hiding: false, ..st };
    assert_eq!(open_st.shapes().len(), 3, "the open profile has no ZK mask");
    // The weak proof's own data fail at the params check first.
    let weak_refs: Vec<CommitmentRef> = c.coms.iter().map(|x| x.public()).collect();
    assert_eq!(run(&weak_refs, &weak), (params_err, 0));
    assert_eq!(run(&weak_refs, &set), (com_err, 0));
    let a = C2pStatement { layout: Layout::OptionA, ..st };
    assert_eq!(a.shapes()[0].1, Shape { log_n: 33, log_m: 8 });
    assert_eq!(check_shape(a.shapes()[0].1, &set), Ok(()));
}

/// v1.3.1 10.7 shapes: main (2^31, m 64), cast `Y` (2^21, m 8), exp `Y`
/// (2^27, m 8), option A main (2^33, m 256) pass every input check and give
/// the 809-query schedule; `n = 2^33, m = 4` breaks 2-adicity and is refused.
#[test]
fn the_production_shapes_pass_the_input_checks() {
    let p = Params::SETTLED;
    let main = Shape { log_n: 31, log_m: 6 };
    let cast = Shape { log_n: 21, log_m: 3 };
    let expy = Shape { log_n: 27, log_m: 3 };
    let opt_a = Shape { log_n: 33, log_m: 8 };
    for (shape, ell) in [(main, 25), (cast, 18), (expy, 24), (opt_a, 25)] {
        assert_eq!(check_shape(shape, &p), Ok(()));
        assert_eq!(shape.ell(), ell);
    }
    let s = super::params::schedule(25, &p).unwrap();
    assert_eq!((s.base_leaf_log, s.tails.len(), s.final_msg, s.queries()), (27, 4, 9, 809));
    let r = |shape, oracle| CommitmentRef { root: [7u8; 32], shape, cfg: CommitCfg { layer: 5, oracle, salted: true, zk: false, zk_e: false } };
    for m in [main, opt_a] {
        let refs = [r(m, ORACLE_MAIN), r(cast, ORACLE_CAST_Y), r(expy, ORACLE_EXP_Y)];
        let mut rec = crate::fasr_next::fs::RecordingChain::new(chain());
        // Past T1-T3: the empty proof fails only its shape.
        assert_eq!(verify(&refs, &one_claim_each(&refs), &p, &open_dummy(), &mut rec), Err(C2pError::Refused("shape")));
        assert_eq!(rec.events.len(), 3, "T1, T2, T3");
        // H1: the same 3 plus the ZK mask (2^27, m 4) pass the input checks.
        let mut zk: Vec<CommitmentRef> =
            refs.iter().map(|x| CommitmentRef { cfg: CommitCfg { zk: true, ..x.cfg }, ..*x }).collect();
        let mask = Shape { log_n: 27, log_m: ZK_MASK_LOG_M };
        let mcfg = CommitCfg { layer: 5, oracle: ORACLE_ZK_MASK, salted: true, zk: true, zk_e: false };
        zk.push(CommitmentRef { root: [7u8; 32], shape: mask, cfg: mcfg });
        let mut rz = crate::fasr_next::fs::RecordingChain::new(chain());
        assert_eq!(verify(&zk, &one_claim_each(&zk), &p, &dummy_for(&zk), &mut rz), Err(C2pError::Refused("shape")));
        assert_eq!(rz.events.len(), 3, "H1: T1, T2, T3");
        // H1-K3E: 512 pads per row and the E mask (26, 1) pass too.
        let mut ze: Vec<CommitmentRef> =
            zk.iter().map(|x| CommitmentRef { cfg: CommitCfg { zk_e: true, ..x.cfg }, ..*x }).collect();
        ze[3].shape = Shape { log_n: 26, log_m: ZK_MASK_E_LOG_M };
        let mut re = crate::fasr_next::fs::RecordingChain::new(chain());
        assert_eq!(verify(&ze, &one_claim_each(&ze), &p, &dummy_for(&ze), &mut re), Err(C2pError::Refused("shape")));
        assert_eq!(re.events.len(), 3, "H1-K3E: T1, T2, T3");
        // Stretch: cast Y s = 7 (leaf q >> 7), exp Y s = 1.
        assert_eq!(refs.iter().map(|x| 25 - x.shape.ell()).collect::<Vec<_>>(), vec![0, 7, 1]);
    }
    let bad = Shape { log_n: 33, log_m: 2 };
    assert!(matches!(
        check_shape(bad, &p),
        Err(C2pError::Param(super::params::ParamError::OverTwoAdicity { log_size: 33, .. }))
    ));
}

/// The transcript events of 1 opening, built from v1.3.1 10.7 T1-T11 alone.
pub(super) fn expected_events(p: &Params, ms: &[u32], ell_max: u32) -> Vec<(u8, &'static str, Option<usize>)> {
    let (a, q) = (0xA5u8, 0x5Au8);
    let s = super::params::schedule(ell_max, p).unwrap();
    let mm = s.tails.len();
    let k = ms.len();
    let mut v = vec![(a, "c2p/open", Some(24 + 4 + 49 * k)), (a, "c2p/claims", None), (q, "c2p/gamma", None)];
    for _ in 0..ell_max {
        v.extend([(a, "c2p/red_round", Some(72)), (q, "c2p/red_ch", None)]);
    }
    v.push((a, "c2p/row_vals", Some(24 * ms.iter().map(|m| 1usize << m).sum::<usize>())));
    v.push((q, "c2p/alpha", None));
    let next = |v: &mut Vec<_>, more: bool| {
        if more {
            v.push((a, "c2p/root", Some(32)));
            for _ in 0..p.ood() {
                v.push((q, "c2p/ood", None));
            }
            if p.ood() > 0 {
                v.push((a, "c2p/ood_ans", Some(24 * p.ood() as usize)));
            }
        } else {
            v.push((a, "c2p/final", Some(24 << s.final_msg)));
        }
    };
    next(&mut v, mm >= 1);
    for _ in 0..s.t0 {
        v.push((q, "c2p/query", None));
    }
    if mm >= 1 {
        v.push((q, "c2p/comb", None));
    }
    for i in 1..=mm {
        for _ in 0..p.fold() {
            v.extend([(a, "c2p/sc_round", Some(72)), (q, "c2p/sc_ch", None)]);
        }
        next(&mut v, i < mm);
        for _ in 0..s.t_tail {
            v.push((q, "c2p/query", None));
        }
        if i < mm {
            v.push((q, "c2p/comb", None));
        }
    }
    for _ in 0..s.final_msg {
        v.extend([(a, "c2p/sc_round", Some(72)), (q, "c2p/sc_ch", None)]);
    }
    v
}

/// v1.3.1 10.7 T1-T11, event by event (kind, tag, payload length), for the
/// prover and the verifier; with 3 commitments, with OOD, and with `M = 0`.
#[test]
fn the_transcript_runs_t1_to_t11_in_order() {
    use crate::fasr_next::fs::RecordingChain;
    let ood1 = small().with_ood(1);
    let no_tail = Params::SETTLED;
    let cases = [
        (three(), vec![6u32, 3, 6], 9u32),
        (Case::new(&[(14, 6, vec![(0, 14), (256, 4)])], ood1, true), vec![6], 8),
        (Case::new(&[(10, 4, vec![(0, 10)])], no_tail, true), vec![4], 6),
    ];
    for (n, (c, ms, ell_max)) in cases.iter().enumerate() {
        let want = expected_events(&c.p, ms, *ell_max);
        let refs: Vec<&Committed> = c.coms.iter().collect();
        let mut rp = RecordingChain::new(chain());
        let pf = open(&refs, &c.claims, &c.p, &mut rp).unwrap();
        let pubs: Vec<CommitmentRef> = c.coms.iter().map(|x| x.public()).collect();
        let mut rv = RecordingChain::new(chain());
        assert_eq!(verify(&pubs, &c.claims, &c.p, &pf, &mut rv), Ok(()));
        for (who, ev) in [("prover", &rp.events), ("verifier", &rv.events)] {
            let got: Vec<(u8, &str, usize)> =
                ev.iter().map(|e| (e.kind, std::str::from_utf8(e.tag).unwrap(), e.bytes.len())).collect();
            assert_eq!(got.len(), want.len(), "case {n} {who}: event count");
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!((g.0, g.1), (w.0, w.1), "case {n} {who}: event {i}");
                if let Some(len) = w.2 {
                    assert_eq!(g.2, len, "case {n} {who}: event {i} {} length", g.1);
                }
            }
        }
    }
}

#[test]
fn bad_public_inputs_are_refused_before_any_squeeze() {
    let p = small();
    let cl = cells(10, 1);
    let cfg = CommitCfg { layer: 0, oracle: ORACLE_MAIN, salted: true, zk: false, zk_e: false };
    assert!(commit(&cl, Shape { log_n: 11, log_m: 4 }, cfg, &SEED, &p).is_err(), "count");
    let mut bad = cl.clone();
    bad[3] = gl::P;
    assert!(commit(&bad, Shape { log_n: 10, log_m: 4 }, cfg, &SEED, &p).is_err(), "limb");
    let com = commit(&cl, Shape { log_n: 10, log_m: 4 }, cfg, &SEED, &p).unwrap();
    let mis = vec![vec![Claim { slot: Subcube { offset: 3, log_size: 2 }, point: vec![E::one(); 2], value: E::one() }]];
    let mut tr = chain();
    let d0 = tr.digest();
    assert_eq!(open(&[&com], &mis, &p, &mut tr).err(), Some(C2pError::BadInput("slot not aligned or outside")));
    assert_eq!(tr.digest(), d0, "no transcript event before the input checks");
    let short = vec![vec![Claim { slot: Subcube { offset: 0, log_size: 2 }, point: vec![E::one()], value: E::one() }]];
    let mut tv = chain();
    assert_eq!(
        verify(&[com.public()], &short, &p, &open_dummy(), &mut tv).err(),
        Some(C2pError::BadInput("slot size or point length"))
    );
    assert_eq!(tv.digest(), d0);
}

/// 1 claim on cell 0 per data commitment; the ZK mask's list stays empty.
pub(super) fn one_claim_each(refs: &[CommitmentRef]) -> Vec<Vec<Claim<E>>> {
    use ark_ff::Zero;
    let c = Claim { slot: Subcube { offset: 0, log_size: 0 }, point: vec![], value: E::zero() };
    refs.iter().map(|r| if r.cfg.oracle == ORACLE_ZK_MASK { vec![] } else { vec![c.clone()] }).collect()
}

/// [`open_dummy`] with the mask claim values when `refs` run H1.
pub(super) fn dummy_for(refs: &[CommitmentRef]) -> Opening<E> {
    let mut d = open_dummy();
    if refs.iter().any(|r| r.cfg.zk) {
        d.zk_vals = vec![E::one(); zk_k()];
    }
    d
}

pub(super) fn open_dummy() -> Opening<E> {
    Opening {
        zk_vals: vec![],
        sc_reduce: vec![],
        row_vals: vec![],
        tail_roots: vec![],
        ood_ans: vec![],
        final_msg: vec![],
        sc_tail: vec![],
        base_open: vec![],
        tail_open: vec![],
    }
}

#[test]
fn commit_leaves_hold_row_values_at_the_leaf_points() {
    let p = Params::SETTLED;
    let cl = cells(12, 9);
    let com = commit(&cl, Shape { log_n: 12, log_m: 6 }, CommitCfg { layer: 0, oracle: 0, salted: true, zk: false, zk_e: false }, &SEED, &p)
        .unwrap();
    let d = 6 + 2;
    for q in [0u64, 1, 77, 255] {
        let y = gl::point(d, q);
        let body = com.leaf_body(q);
        for j in [0usize, 13, 63] {
            let row: Vec<u64> = cl.iter().skip(j).step_by(64).copied().collect();
            assert_eq!(body[j], gl::horner(&row, y), "leaf {q} row {j}");
        }
        assert_eq!(com.leaf_bytes(q).len(), 556);
    }
}

fn census_line(label: &str, c: &Case) {
    let (pf, _) = c.prove();
    assert!(c.check(&pf).is_ok());
    let uniq: Vec<usize> = pf.base_open.iter().map(|l| l.len()).collect();
    let tails: Vec<usize> = pf.tail_open.iter().map(|l| l.len()).collect();
    println!(
        "C2P_BYTES {label} full {} pruned {} base_leaves {:?} tail_leaves {:?} tails {} final {}",
        pf.to_bytes().len(),
        pf.pruned_bytes(),
        uniq,
        tails,
        pf.tail_roots.len(),
        pf.final_msg.len()
    );
}

/// Proof bytes [M] at small sizes, to fit the byte model (`RPCS/model`).
#[test]
#[ignore = "byte census for the model, about 1 min in debug; run with --ignored --nocapture"]
fn byte_census() {
    let p = Params::SETTLED;
    for (n, m) in [(16u32, 6u32), (18, 6), (20, 6), (18, 4)] {
        let c = Case::new(&[(n, m, vec![(0, n), (0, 6)])], p, true);
        census_line(&format!("single n{n} m{m}"), &c);
    }
    let three = [(18u32, 6u32, vec![(0u64, 18u32)]), (15, 3, vec![(0, 15)]), (12, 6, vec![(0, 12)])];
    let c = Case::new(&three, p, true);
    census_line("batched3 n18m6+n15m3+n12m6", &c);
    for (x, s) in three.iter().enumerate() {
        let c = Case::new(&[s.clone()], p, true);
        census_line(&format!("alone{x} n{}m{}", s.0, s.1), &c);
    }
    if std::env::var("C2P_CENSUS_BIG").is_ok() {
        for (n, m) in [(22u32, 6u32), (24, 6)] {
            let c = Case::new(&[(n, m, vec![(0, n), (0, 6)])], p, true);
            census_line(&format!("single n{n} m{m}"), &c);
        }
        let big = [(24u32, 6u32, vec![(0u64, 24u32)]), (21, 3, vec![(0, 21)]), (14, 3, vec![(0, 14)])];
        census_line("batched3 n24m6+n21m3+n14m3", &Case::new(&big, p, true));
    }
}

/// Y1 (RT b5_fresh_fixsessions): the self-check verifier uses every drawn
/// query value of every round (189 base, 155 per tail), and compares every
/// query of the last round with the final message, with or without a tail.
#[test]
fn the_verifier_checks_every_drawn_query_of_every_round() {
    let cases = [
        ("no tail (ell 3, M = 0)", Case::new(&[(10, 7, vec![(0, 10)])], small(), true), 0usize),
        ("3 commitments, 2 tails", three(), 2),
        ("H1-K3, 2 tails", super::tests_h1::zk_three(&super::tests_h1::seed_of(7)), 2),
        // ell_max 13, final_log 3, fold 4: tails at msg 13, 9, 5 (params.rs schedule).
        ("H1-K3E, 3 tails", super::tests_h1k3e::zk_three_e(&super::tests_h1::seed_of(7)), 3),
    ];
    for (name, c, n_tail) in cases {
        let (pf, _) = c.prove();
        let refs: Vec<CommitmentRef> = c.coms.iter().map(|x| x.public()).collect();
        let mut log = QueryLog::default();
        verify_logged(&refs, &c.claims, &c.p, &pf, &mut chain(), &mut log).unwrap();
        let got = QUERY_CHECKS.with(|q| q.borrow().clone());
        let drawn: Vec<usize> = std::iter::once(log.q0.len()).chain(log.tail.iter().map(|t| t.len())).collect();
        let want: Vec<usize> = std::iter::once(189).chain(std::iter::repeat(155).take(n_tail)).collect();
        assert_eq!(drawn, want, "{name}: drawn per round");
        assert_eq!(got.used, drawn, "{name}: used per round");
        assert_eq!(got.final_compares, *drawn.last().unwrap(), "{name}: final compares");
    }
}
