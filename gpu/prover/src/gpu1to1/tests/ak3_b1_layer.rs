// Version 4: the device layer (LayerPDev) with a form B1 mlp.h against the
// host-staged layer (harness LayerP on D1's B1 columns), byte for byte, and
// D2's verifier (verify_layer) on both. Child module of `ak3.rs`.
use super::*;
use zkml_reduction::cast_exact_ref::{CastSpec, b1 as d1, mlph as d1m};
use zkml_reduction::fasr_next::mlph::MlpH;

// The stacked FT needs depth >= 6 (E1): 64 blocks of 8 cells.
const NB: usize = 6;
const NH_V: u32 = (NB + NC) as u32;
const NC: usize = 3;
const H_AN: u32 = 37;
/// The largest `F - F_lo` the mlp.h spread screen admits at A_cap 2^27.
const SPREAD_MAX: u32 = 18;

/// `W` of 4 blocks of `2^NC` cells: block `b` has its maximum `top(f_b)` (2
/// equal maxima, so the first-maximum rule is live), signed by `neg[b]`.
fn wi_of(fb: &[u32], neg: &[bool], top: fn(u32) -> i128) -> Vec<i128> {
    wi_rot(fb, neg, top, 0)
}

/// [`wi_of`] with the cells of each block rotated by `rot` (the maxima move).
fn wi_rot(fb: &[u32], neg: &[bool], top: fn(u32) -> i128, rot: usize) -> Vec<i128> {
    let mut v = vec![0i128; fb.len() << NC];
    for (b, (&f, &n)) in fb.iter().zip(neg).enumerate() {
        let m = top(f);
        let s = if n { -1 } else { 1 };
        let cells = [m, m, 7, -(m / 3), 3, 0, -5, (1i128 << (f - 8)) + 1];
        for (i, c) in cells.iter().enumerate() {
            v[(b << NC) + ((i + rot) & ((1 << NC) - 1))] = if i < 2 { s * c } else { *c };
        }
    }
    v
}

struct Fx {
    st: LayerStmt,
    w: Vec<CastWitness>,
    sim: hz::B1Sim,
}

fn fixture(fb: &[u32], neg: &[bool], top: fn(u32) -> i128) -> Fx {
    fixture_rot(fb, neg, top, 0)
}

fn fixture_rot(fb: &[u32], neg: &[bool], top: fn(u32) -> i128, rot: usize) -> Fx {
    // The block pattern repeats over the 2^NB blocks.
    let fb: Vec<u32> = (0..1usize << NB).map(|b| fb[b % fb.len()]).collect();
    let neg: Vec<bool> = (0..1usize << NB).map(|b| neg[b % neg.len()]).collect();
    let (fb, neg) = (&fb[..], &neg[..]);
    let wit = d1::build(CastSpec::OCP448, NC, &wi_rot(fb, neg, top, rot)).expect("honest B1 witness");
    assert_eq!(wit.fb, fb, "D1's block fracs");
    let (f_lo, f) = (wit.cols.f_lo, wit.cols.f);
    let inst = CastInst::mlp_h_v4(0, NH_V, H_AN, f_lo, f, MlpH::for_b1(H_AN, NC as u32, f_lo, f).unwrap());
    let st = LayerStmt { layer: 3, rt: range::RT, policy: 0, casts: vec![inst], reqs: Vec::new(), exp: None, c2p: false, version: 4 };
    let w = CastWitness {
        w: wit.wi.iter().map(|&x| embed_i128(x)).collect(),
        codes: wit.idx.iter().map(|&i| i as usize).collect(),
        leg_codes: None,
    };
    let cc = d1m::cast_cols(CastSpec::OCP448, &wit);
    Fx { st, w: vec![w], sim: hz::B1Sim { cols: wit.cols.clone(), cc } }
}

fn go(f: &Fx, tamper: Option<Tamper>, dev: bool) -> Run {
    hz::set_b1_sim(Some(f.sim.clone()));
    run_x(&f.st, &f.w, &[], None, Cheat::default(), tamper, dev)
}

const NEG: [bool; 4] = [false, true, false, true];

fn cases() -> Vec<(&'static str, Fx)> {
    let t400: fn(u32) -> i128 = |f| 400i128 << f;
    vec![
        ("F_lo 10, F 12", fixture(&[10, 12, 12, 11], &NEG, t400)),
        ("F_lo = F = 10", fixture(&[10, 10, 10, 10], &NEG, t400)),
        ("F_lo 10, F 28 (spread 18, the edge)", fixture(&[10, 28, 12, 11], &NEG, t400)),
        ("F_lo = F = 53, max 448 2^f", fixture(&[53, 53, 53, 53], &NEG, |f| 448i128 << f)),
        ("F_lo 35, F 53 (spread 18, 3 limbs), max 448 2^f", fixture(&[35, 53, 44, 53], &NEG, |f| 448i128 << f)),
        ("F_lo = F = 30", fixture(&[30, 30, 30, 30], &NEG, t400)),
        ("F_lo 11, F 13, max 224 2^f + 1", fixture(&[11, 12, 12, 13], &[false, true, true, false], |f| (224i128 << f) + 1)),
    ]
}

#[cfg(feature = "cuda_kernels")]
fn run_b1_layer_cases(slice: &[(&'static str, Fx)], part: &str) {
    assert!(!slice.is_empty(), "empty B1 layer case slice ({part})");
    for (name, f) in slice {
        let h = go(f, None, false);
        assert_eq!(h.verdict, Ok(()), "{name}: host-staged layer must verify");
        let d = go(f, None, true);
        assert_eq!(d.verdict, Ok(()), "{name}: device layer must verify (D2 LayerV)");
        assert_eq!(d.bytes, h.bytes, "{name}: proof bytes device vs host-staged");
        assert_eq!(d.digest, h.digest, "{name}: transcript digest device vs host-staged");
        let spread = f.sim.cols.f - f.sim.cols.f_lo;
        assert!(spread <= SPREAD_MAX, "{name}: an honest case must meet the mlp.h spread screen");
        println!("AK3B1_LAYER {name}: ACCEPT, spread {spread}, bytes {} equal, digest equal", d.bytes.len());
    }
    println!("AK3B1_LAYER_PASS part={part} cases={}", slice.len());
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_b1_layer_device_equals_host_staged_and_verifies() {
    let all = cases();
    assert_eq!(all.len(), 7, "cases() count moved; update the 4+3 split");
    run_b1_layer_cases(&all[..4], "1of2");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_b1_layer_device_equals_host_staged_and_verifies_part2() {
    let all = cases();
    assert_eq!(all.len(), 7, "cases() count moved; update the 4+3 split");
    run_b1_layer_cases(&all[4..], "2of2");
}

/// A spread above the screen (F_lo 10, F 53: spread 43) is refused by name,
/// on the host-staged and on the device arm, at the same place.
#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_b1_layer_spread_over_bound_refused_by_name() {
    let f = fixture(&[10, 53, 12, 11], &NEG, |f| 400i128 << f);
    let spread = f.sim.cols.f - f.sim.cols.f_lo;
    assert!(spread > SPREAD_MAX, "the row needs a spread above the screen, got {spread}");
    let h = go(&f, None, false);
    let d = go(&f, None, true);
    assert_eq!(h.verdict, Err(Some(Site::MlpHSpread)), "host-staged arm: refusal by name");
    assert_eq!(d.verdict, Err(Some(Site::MlpHSpread)), "device arm: refusal by name");
    assert_eq!(tag_pair(&d.place), tag_pair(&h.place), "place device vs host-staged");
    println!("AK3B1_SPREAD_REFUSED spread {spread} > {SPREAD_MAX}: {:?} on both arms", d.verdict);
}

/// One honest proof of the B1 layer, kept for the post-prove tampers. Every
/// tamper of the test below edits only the proof, the claims or the statement
/// AFTER the prove ([`run_xt`] applies it between prove and verify), so the
/// prove runs once per arm and each tamper verifies on a fresh clone.
#[cfg(feature = "cuda_kernels")]
struct Proved {
    ph: Phase1,
    proof: LayerProof<C3>,
    claims: Vec<CastClaim<C3>>,
    bytes: Vec<u8>,
    digest: [u8; 32],
}

/// The prove half of [`run_xt`] for this layer (no requant heads, no exp, no
/// cheat): the same calls in the same order.
#[cfg(feature = "cuda_kernels")]
fn prove_once(f: &Fx, dev: bool) -> Proved {
    hz::set_b1_sim(Some(f.sim.clone()));
    let (st, wits) = (&f.st, &f.w);
    let mut ph = phase1_x(st, wits, &[], None);
    let claims = claims_for::<C3>(st, wits);
    let rclaims = req_claims_for::<C3>(st, &[]);
    let mut pch = chain_for(C3::FIELD_ID, st.policy);
    absorb_p2(st, &ph, &mut pch);
    let proof = if dev {
        let mut eng = Eng::new().expect("engine");
        let p = prove_layer_dev(&mut eng, st, &mut ph, wits, &[], None, &claims, &rclaims, &[], Cheat::default(), &mut pch).unwrap();
        eng.scrub_scratch().expect("proof end: scrub check (R-SC3)");
        p
    } else {
        prove_layer_x(st, &mut ph, wits, &[], None, &claims, &rclaims, &[], Cheat::default(), &mut pch)
    };
    let (bytes, digest) = (proof_bytes(&proof), pch.digest());
    Proved { ph, proof, claims, bytes, digest }
}

/// The tamper and verify half of [`run_xt`] on clones of a kept proof, the
/// claims and the statement; the verifier gets its own copy of the oracle.
#[cfg(feature = "cuda_kernels")]
fn verify_proved(p: &Proved, st: &LayerStmt, tamper: Option<Tamper>) -> Run {
    let (mut proof, mut vclaims, mut vst) = (p.proof.clone(), p.claims.clone(), st.clone());
    if let Some(t) = tamper {
        t(&mut proof, &mut vclaims, &mut vst);
    }
    let rclaims = req_claims_for::<C3>(st, &[]);
    let mut oracle = p.ph.oracle.clone();
    let mut vch = RecordingChain::new(chain_for(C3::FIELD_ID, vst.policy));
    absorb_p2(st, &p.ph, &mut vch);
    clear_reject();
    let (verdict, place) = match verify_layer(&vst, &vclaims, &rclaims, &[], &proof, &mut vch, &mut oracle) {
        Some(_) => {
            assert_eq!(vch.inner.digest(), p.digest, "prover and verifier transcripts agree");
            (Ok(()), String::new())
        }
        None => (Err(last_reject()), last_tags(&vch.events)),
    };
    Run { verdict, bytes: p.bytes.clone(), digest: p.digest, place }
}

/// Proof-level tampers at the B1 sites; the device proof must be refused at
/// the same site as the host-staged proof.
#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_b1_layer_tampers_refused_at_the_same_site() {
    let f = fixture(&[10, 12, 12, 11], &NEG, |f| 400i128 << f);
    let nat = f.st.casts[0].n_atoms(f.st.rt);
    assert_eq!(nat, 3 + f.st.casts[0].committed_limbs(f.st.rt) + 9);
    let mut ts: Vec<(String, Box<dyn Fn(&mut LayerProof<C3>, &mut Vec<CastClaim<C3>>, &mut LayerStmt)>)> = Vec::new();
    for k in 0..nat {
        ts.push((
            format!("final {k} + 1"),
            Box::new(move |p, _, _| p.casts[0].finals[k] += C3::from(1u64)),
        ));
    }
    for (j, v) in [(0usize, 0usize), (1, 1), (2, 2)] {
        ts.push((format!("round {j} value {v} + 1"), Box::new(move |p, _, _| p.casts[0].rounds[j][v] += C3::from(1u64))));
    }
    ts.push(("last round value 2 + 1".into(), Box::new(|p, _, _| {
        let r = p.casts[0].rounds.len() - 1;
        p.casts[0].rounds[r][2] += C3::from(1u64);
    })));
    ts.push(("claim y + 1".into(), Box::new(|_, c, _| c[0].y += C3::from(1u64))));
    ts.push(("statement F_lo + 1".into(), Box::new(|_, _, s| {
        let b = s.casts[0].b1.as_mut().unwrap();
        b.f_lo += 1;
    })));
    // 1 kept proof per arm. Guard (replaces the 2 x 18 repeat proves of the old
    // loop): a prove of each arm through the unchanged run_x path must give the
    // same bytes and digest as the kept proof, and its honest verdict must equal
    // the verdict of the cached verify path, before any tamper reuses the kept
    // proof. The repeat runs first, so 1 device prove is alive at a time.
    let (hg, dg) = (go(&f, None, false), go(&f, None, true));
    let (hp, dp) = (prove_once(&f, false), prove_once(&f, true));
    for (arm, again, kept) in [("host-staged", hg, &hp), ("device", dg, &dp)] {
        assert_eq!(again.verdict, Ok(()), "{arm}: the repeat prove must verify");
        assert_eq!(again.bytes, kept.bytes, "{arm}: proving twice must give identical proof bytes");
        assert_eq!(again.digest, kept.digest, "{arm}: proving twice must give the same transcript digest");
        let cached = verify_proved(kept, &f.st, None);
        assert_eq!(cached.verdict, Ok(()), "{arm}: the kept honest proof must verify through the cached path");
        // Control: a tamper that edits nothing is not refused, so a tamper below that edits nothing fails its assert.
        let noop = |_: &mut LayerProof<C3>, _: &mut Vec<CastClaim<C3>>, _: &mut LayerStmt| {};
        assert_eq!(verify_proved(kept, &f.st, Some(&noop)).verdict, Ok(()), "{arm}: a no-op tamper must verify");
        assert_eq!((cached.bytes, cached.digest, cached.place), (again.bytes, again.digest, again.place), "{arm}: cached path vs run_x");
    }
    assert_eq!(dp.bytes, hp.bytes, "honest proof bytes device vs host-staged");
    assert_eq!(ts.len(), nat + 6, "the tamper list: nat finals, 3 rounds, last round, claim y, statement F_lo");
    let (mut n_ok, mut n_site) = (0usize, 0usize);
    for (name, t) in &ts {
        let h = verify_proved(&hp, &f.st, Some(t.as_ref()));
        let d = verify_proved(&dp, &f.st, Some(t.as_ref()));
        assert!(h.verdict.is_err(), "{name}: host-staged tamper accepted");
        assert_eq!(d.verdict, h.verdict, "{name}: site device vs host-staged");
        assert_eq!(tag_pair(&d.place), tag_pair(&h.place), "{name}: place device vs host-staged");
        n_ok += 1;
        n_site += matches!(d.verdict, Err(Some(_))) as usize;
        println!("AK3B1_TAMPER {name}: REFUSED at {:?}", d.verdict);
    }
    assert_eq!((n_ok, n_site), (ts.len(), ts.len()), "every tamper refused at a named site");
    println!("AK3B1_TAMPER_PASS tampers={n_ok} with_site={n_site}");
}

/// Proof-level T-SC1: 2 weight sets of 1 public shape (same F_lo, F, so the
/// same limb count) give equal launch and memset lists (the AK3 engine's and
/// the B1 kernels'), equal proof lengths and equal transcript event shapes.
#[cfg(feature = "cuda_kernels")]
#[test]
fn ak3_b1_layer_tsc1_equal_launch_lists() {
    let sets = [
        fixture_rot(&[10, 12, 12, 11], &NEG, |f| 400i128 << f, 0),
        fixture_rot(&[12, 10, 11, 12], &[true, false, false, true], |f| 300i128 << f, 5),
    ];
    assert_eq!(sets[0].st.casts[0].b1, sets[1].st.casts[0].b1, "same public F_lo, F");
    assert_ne!(sets[0].w[0].w, sets[1].w[0].w, "the 2 weight sets must differ");
    let one = |f: &Fx| {
        hz::set_b1_sim(Some(f.sim.clone()));
        let (st, wits) = (&f.st, &f.w);
        let mut ph = phase1_x(st, wits, &[], None);
        let claims = claims_for::<C3>(st, wits);
        let mut pch = RecordingChain::new(chain_for(C3::FIELD_ID, st.policy));
        absorb_p2(st, &ph, &mut pch);
        engine::launch_log_start();
        crate::gpu1to1::ak3_b1::launch_log(true).expect("b1 log");
        let proof = {
            let mut eng = Eng::new().expect("engine");
            let p = prove_layer_dev(&mut eng, st, &mut ph, wits, &[], None, &claims, &[], &[], Cheat::default(), &mut pch).unwrap();
            eng.scrub_scratch().expect("scrub");
            p
        };
        let log = engine::launch_log_take();
        let blog = crate::gpu1to1::ak3_b1::launch_log_read().expect("b1 log read");
        crate::gpu1to1::ak3_b1::launch_log(false).expect("b1 log off");
        let mut vch = chain_for(C3::FIELD_ID, st.policy);
        absorb_p2(st, &ph, &mut vch);
        clear_reject();
        assert!(verify_layer(st, &claims, &[], &[], &proof, &mut vch, &mut ph.oracle).is_some(), "honest set refused");
        let ev: Vec<(u8, &'static [u8], usize)> = pch.events.iter().map(|e| (e.kind, e.tag, e.bytes.len())).collect();
        (log, blog, proof_bytes(&proof).len(), ev, (f.sim.cols.f, f.sim.cols.f_lo))
    };
    let (a, b) = (one(&sets[0]), one(&sets[1]));
    assert_eq!(a.4, b.4, "the 2 sets share F, F_lo (public)");
    assert!(a.0.len() > 20 && !a.1.is_empty(), "the logs are empty");
    assert_eq!(a.0, b.0, "T-SC1: AK3 launch and memset lists differ between the 2 weight sets");
    assert_eq!(a.1, b.1, "T-SC1: B1 kernel launch lists differ");
    assert_eq!((a.2, &a.3), (b.2, &b.3), "proof length or transcript event shapes differ");
    println!("AK3B1_LAYER_TSC1_PASS ak3_entries={} b1_launches={} proof_len={} events={}", a.0.len(), a.1.len() / 4, a.2, a.3.len());
}
