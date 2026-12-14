//! C2' single roots for the `Y` commitments (spec v1.3.2 10.7): oracle 2
//! holds every cast `Y` family, oracle 3 holds `Y_lo` then `Y_hi`; their
//! openings are column claims. Composed 1-layer runs: casts (fp8 and bf16),
//! requant heads and exp heads, each emitted claim met by its binder on the
//! chain. Forgeries assert the site, an honest twin and a kill (fasr-arith
//! 3.1); `FASR_D2_PROD` set runs the production widths (box gate).

use super::composed::{Binders, Mm, ProdProof, prove_prod, selector, verify_prod};
use super::*;
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::fs::Tag;
use crate::fasr_next::harness::exp_tests::e3_classes::block_truth;
use crate::fasr_next::harness::exp_tests::{ex_layer, exp_claims, honest};
use crate::fasr_next::site::{set_late_x1, set_late_x3};

/// A full layer: 2 fp8 casts, 1 bf16 cast, 2 requant heads, 2 exp heads.
pub(super) struct Full {
    pub st: LayerStmt,
    pub wits: Vec<CastWitness>,
    pub rws: Vec<ReqWitness>,
    pub ew: ExpWitness,
}

pub(super) fn full_layer() -> Full {
    let mut ex = ex_layer(2, 3, 1);
    let ew = honest(&mut ex, 23);
    let (a, b) = (sat22(), nonsat22());
    let c = inst(cast_kind::X3, 1, bf16q(22), WMODE_VIRTUAL);
    let wits = vec![
        wit(&a, &[5, -9, 1 << 33], &[]),
        wit(&b, &[126_976, -1], &[]),
        wit(&c, &[257, -256], &[]),
    ];
    let reqs: Vec<ReqInst> = (0..2)
        .map(|h| req_n(h as u16, NV, ex.log_s as u32, ex.d_rows(h)))
        .collect();
    let rws = reqs.iter().map(|ri| rwit(ri, &[], &[])).collect();
    let st = LayerStmt {
        reqs,
        exp: Some(ex),
        ..layer(vec![a, b, c])
    };
    Full { st, wits, rws, ew }
}

fn c2p_layer() -> Full {
    let mut f = full_layer();
    f.st.c2p = true;
    f
}

/// [`c2p_layer`] as layer 0: its main frame id is `C2P_MAIN_ID`, which is
/// what the harness P2 absorbs, so the guard of the split P2 API agrees.
fn c2p_layer0() -> Full {
    let mut f = c2p_layer();
    f.st.layer = 0;
    f
}

/// How the verifier reads P2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum P2 {
    /// The caller absorbs P2, then `verify_layer_hooked`.
    Table,
    /// `LayerV::p2` (O-14 guard on P2), `LayerP2::begin` at the first unit.
    /// `Some(true)`: both sides leave out the C2' main root; `Some(false)`:
    /// both absorb it after a challenge.
    Split(Option<bool>),
}

/// One composed run: the options of [`run_c2p`].
#[derive(Clone, Copy, Default)]
struct Opt {
    cheat: Cheat,
    forge: Option<C2pForge>,
    /// The verifier's order mutant: the X1 root after `ls/batch`.
    late_x1: bool,
    /// The verifier's order mutant: the X3 root after `ls/gamma`.
    late_x3: bool,
    p2: Option<P2>,
}

/// What one composed run gives.
pub(super) struct Out {
    pub r: Result<(), Option<Site>>,
    /// The prover's chain digest after the layer.
    pub digest: [u8; 32],
    /// Every per-id opening and every C2' claim the verifier asked.
    pub opens: Vec<OpenLog>,
    pub claims: Vec<(u8, ColSlot)>,
    pub y_roots: Vec<Root>,
    pub exp_roots: (Root, Root),
}

const D2X_HEAD: Tag = Tag::new(b"d2x/head");

type PTamper<'a, C> = Option<&'a dyn Fn(&mut LayerProof<C>)>;

/// Prove `f` (any witness, `o.cheat`, `o.forge`), then verify on the
/// composed layer: each C6 and Q5 claim meets its producer, each E5 claim
/// its block binder, on the chain. `Err(None)` = a binder refused.
fn run_o<C: ChallengeField>(f: &Full, o: Opt, tamper: PTamper<'_, C>) -> Out {
    count_proof();
    let (st, wits, rws, ew) = (&f.st, &f.wits[..], &f.rws[..], &f.ew);
    let ex = st.exp.as_ref().unwrap();
    let bind = Binders::<C>::of_witness(st, wits, rws);
    let prods: Vec<Vec<_>> = (0..ex.heads())
        .map(|h| {
            (0..ex.blocks().len())
                .map(|b| {
                    let (nr, nc, _) = ex.blocks()[b];
                    selector::<C>(nr + nc, nr, &block_truth(ex, ew, h, b), C::one())
                })
                .collect()
        })
        .collect();
    let mut cl = claims_for::<C>(st, wits);
    if let Some((i, d)) = o.cheat.ls1 {
        let inv = C::from_base(B::from(1u64 << st.casts[i].p.q.f))
            .inverse()
            .unwrap();
        cl[i].y += C::from(d) * inv;
    }
    let rcl = req_claims_for::<C>(st, rws);
    let ecl = exp_claims::<C>(ex, ew);
    let mut ph = phase1_x(st, wits, rws, Some(ew));
    ph.oracle.forge = o.forge;
    let main = c2p_main_frame_id(st.layer).unwrap();
    let (skip, late_main) = match o.p2 {
        Some(P2::Split(Some(true))) => (vec![main], false),
        Some(P2::Split(Some(false))) => (vec![main], true),
        _ => (Vec::new(), false),
    };
    let late_p2 = |ph: &Phase1, ch: &mut dyn FsChain| {
        if late_main {
            let mut ch = ch;
            let _: C = C::challenge(&mut ch, D2X_HEAD);
            absorb_root(main, &c2p_main_root(ph), &mut ch);
        }
    };
    let mut pch = chain_for(C::FIELD_ID, st.policy);
    absorb_p2_skip(st, &ph, &skip, &mut pch);
    late_p2(&ph, &mut pch);
    let mut proofs: Vec<ProdProof<C>> = Vec::new();
    let mut phook = |ev: BodyEvent<'_, C>, ch: &mut dyn FsChain| {
        let mut ch = ch;
        if let BodyEvent::ExpBlock(h, b, c) = ev {
            proofs.push(prove_prod(&prods[h][b], c, Mm::Honest, &mut ch));
        } else if let Some((p, c)) = bind.pick(&ev) {
            proofs.push(prove_prod(p, &c, Mm::Honest, &mut ch));
        }
    };
    let (w, r, e) = (&cl, &rcl, &ecl);
    let mut pr = prove_layer_hooked(
        st,
        &mut ph,
        wits,
        rws,
        Some(ew),
        w,
        r,
        e,
        o.cheat,
        &mut pch,
        &mut phook,
    );
    if let Some(t) = tamper {
        t(&mut pr);
    }
    let mut vch = chain_for(C::FIELD_ID, st.policy);
    let (mut k, mut bound) = (0usize, false);
    let mut vhook = |ev: BodyEvent<'_, C>, ch: &mut dyn FsChain| -> Option<()> {
        let _keep = crate::fasr_next::site::suspend();
        let mut ch = ch;
        let r = match ev {
            BodyEvent::ExpBlock(h, b, c) => verify_prod(&prods[h][b], c, proofs.get(k)?, &mut ch),
            _ => {
                let (p, c) = bind.pick(&ev)?;
                verify_prod(p, &c, proofs.get(k)?, &mut ch)
            }
        };
        k += 1;
        if let Err(e) = &r {
            println!("BINDER refused {ev:?}: {e}");
            bound = true;
        }
        r.ok()
    };
    set_late_x1(o.late_x1);
    set_late_x3(o.late_x3);
    clear_reject();
    let r = match o.p2.unwrap_or(P2::Table) {
        P2::Table => {
            absorb_p2(st, &ph, &mut vch);
            verify_layer_hooked(
                st,
                &cl,
                &rcl,
                &ecl,
                &pr,
                &mut vch,
                &mut ph.oracle,
                &mut vhook,
            )
        }
        P2::Split(_) => (|| {
            let mut lp2 = {
                let ph2 = &ph;
                let mut p2 = |ch: &mut dyn FsChain| {
                    let mut c = &mut *ch;
                    absorb_p2_skip(st, ph2, &skip, &mut c);
                };
                LayerV::<C, _>::p2(st, &mut vch, &mut p2)?
            };
            late_p2(&ph, lp2.chain());
            let mut v = lp2.begin(&pr)?;
            let pcs = &mut ph.oracle;
            for u in st.units() {
                match u {
                    Unit::Cast(i) => {
                        let c6 = v.cast(i, &cl[i], pcs)?;
                        vhook(BodyEvent::Cast(i, &c6), v.chain())?;
                    }
                    Unit::Req(h) => {
                        let q5 = v.req(h, &rcl[h], pcs)?;
                        vhook(BodyEvent::Req(h, &q5), v.chain())?;
                    }
                    Unit::Exp(h) => {
                        let mut blk = |b: usize, c: &EvalClaim<C>, ch: &mut dyn FsChain| {
                            vhook(BodyEvent::ExpBlock(h, b, c), ch)
                        };
                        v.exp_head(h, &ecl[h], pcs, &mut blk)?;
                    }
                }
            }
            v.finish(pcs)
        })(),
    };
    set_late_x1(false);
    set_late_x3(false);
    let r = match r {
        Some(_) => {
            assert_eq!(
                pch.digest(),
                vch.digest(),
                "prover and verifier transcripts agree"
            );
            Ok(())
        }
        None if bound => Err(None),
        None => Err(Some(last_reject().expect("a named slice refusal"))),
    };
    let ep = &pr.exp.as_ref().unwrap().epi;
    Out {
        r,
        digest: pch.digest(),
        opens: ph.oracle.log.clone(),
        claims: ph.oracle.claims.clone(),
        y_roots: pr.y_roots.clone(),
        exp_roots: (ep.y_lo_root, ep.y_hi_root),
    }
}

pub(super) fn run_c2p<C: ChallengeField>(f: &Full, cheat: Cheat) -> Out {
    run_o::<C>(
        f,
        Opt {
            cheat,
            ..Opt::default()
        },
        None,
    )
}

fn hex(d: &[u8; 32]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

fn verdict(r: &Result<(), Option<Site>>) -> String {
    match r {
        Ok(()) => "ACCEPTED".into(),
        Err(None) => "REJECTED at a binder".into(),
        Err(Some(s)) => format!("REJECTED at {s:?}"),
    }
}

/// Prover chain digests of [`full_layer`] at 655e5197, before the flag.
const BASE_K2: &str = "b0dfac66f09b9aeab54495fa42155cc4968cec6b74f6392961072a2c0dc58cdb";
const BASE_K3: &str = "83804d8d4270b6fa125619ecb4e6e4d855e7d5b8f56ec243f70cd278990fafca";
/// The same layer under `c2p` at k = 3 (harness oracle roots, not RPCS).
const C2P_K3: &str = "053f8be8a7238d0cb68e40aab910a93c7411d2ddb732e1a1b57ac044a820ea59";

/// Flag off: the transcript of the full layer equals the base digests
/// (D2 655e5197, before the flag existed), at k = 2 and k = 3.
#[test]
fn flag_off_layer_keeps_the_base_digest() {
    if prod() {
        return;
    }
    let f = full_layer();
    let o2 = run_c2p::<Goldilocks2>(&f, Cheat::default());
    let o3 = run_c2p::<Gl3>(&f, Cheat::default());
    println!("C2P flag off k = 2: {:?} digest {}", o2.r, hex(&o2.digest));
    println!("C2P flag off k = 3: {:?} digest {}", o3.r, hex(&o3.digest));
    assert_eq!(o2.r, Ok(()));
    assert_eq!(o3.r, Ok(()));
    assert_eq!(hex(&o2.digest), BASE_K2, "flag off moved a k = 2 byte");
    assert_eq!(hex(&o3.digest), BASE_K3, "flag off moved a k = 3 byte");
}

/// The honest C2' layer at k = 3: accepted; 1 root per `Y` commitment; no
/// per-id `Y` opening; 2 claims per cast `Y` column (`zeta`, X7) and 2 per
/// exp `Y` column, each on its statement slot. Returns the failures.
fn honest_c2p() -> Vec<String> {
    let f = c2p_layer();
    let st = &f.st;
    let o = run_c2p::<Gl3>(&f, Cheat::default());
    let mut fails = Vec::new();
    println!(
        "HONEST c2p full layer (k = 3): {} digest {}",
        verdict(&o.r),
        hex(&o.digest)
    );
    let n_y = |oc: u8| st.c2p_layout(oc, 3).len();
    let n2 = o.claims.iter().filter(|c| c.0 == C2P_CAST_Y).count();
    let n3 = o.claims.iter().filter(|c| c.0 == C2P_EXP_Y).count();
    let y_open = o
        .opens
        .iter()
        .filter(|x| c2p_oracle(x.0) != C2P_MAIN)
        .count();
    let on_slot = o
        .claims
        .iter()
        .all(|(oc, s)| st.c2p_layout(*oc, 3).contains(s));
    println!(
        "HONEST c2p claims: oracle 2 {n2} (want {}), oracle 3 {n3} (want {}), per-id Y openings {y_open}, \
         all on statement slots {on_slot}; X1 roots {} equal {}, X3 roots equal {}",
        2 * n_y(C2P_CAST_Y),
        2 * n_y(C2P_EXP_Y),
        o.y_roots.len(),
        o.y_roots.windows(2).all(|w| w[0] == w[1]),
        o.exp_roots.0 == o.exp_roots.1,
    );
    let checks = [
        ("honest accept", o.r == Ok(())),
        ("oracle 2 claims", n2 == 2 * n_y(C2P_CAST_Y)),
        ("oracle 3 claims", n3 == 2 * n_y(C2P_EXP_Y)),
        ("no per-id Y opening", y_open == 0),
        ("claims on statement slots", on_slot),
        (
            "1 X1 root",
            o.y_roots.len() == 2 && o.y_roots[0] == o.y_roots[1],
        ),
        ("1 X3 root", o.exp_roots.0 == o.exp_roots.1),
        ("transcript moved from flag off", hex(&o.digest) != BASE_K3),
        ("c2p digest pinned", prod() || hex(&o.digest) == C2P_K3),
    ];
    for (name, ok) in checks {
        if !ok {
            fails.push(name.to_string());
        }
    }
    // The split P2 API: the guard waits for the 1 main root.
    let (f0, o0) = {
        let f0 = c2p_layer0();
        let o0 = run_c2p::<Gl3>(&f0, Cheat::default());
        (f0, o0)
    };
    let s = run_o::<Gl3>(
        &f0,
        Opt {
            p2: Some(P2::Split(None)),
            ..Opt::default()
        },
        None,
    );
    println!("HONEST c2p split P2 API (k = 3, layer 0): {}", verdict(&s.r));
    if s.r != Ok(()) || s.digest != o0.digest {
        fails.push("split P2 API".into());
    }
    fails
}

/// The statement screen: C2' only at GF(p^3) and the open profile.
fn screen_c2p() -> Vec<String> {
    let mut fails = Vec::new();
    let f = c2p_layer();
    let r2 = run_c2p::<Goldilocks2>(&f, Cheat::default()).r;
    println!(
        "FORGERY c2p statement at k = 2: {} (expected: Statement)",
        verdict(&r2)
    );
    let mut h = c2p_layer();
    h.st.policy = 0x01;
    let rh = run_c2p::<Gl3>(&h, Cheat::default()).r;
    println!(
        "FORGERY c2p statement under hiding policy 0x01 (k = 3): {} (expected: Statement)",
        verdict(&rh)
    );
    // The split P2 API screens too (LayerV::p2 at k = 2).
    let sp = Opt {
        p2: Some(P2::Split(None)),
        ..Opt::default()
    };
    let rs = run_o::<Goldilocks2>(&f, sp, None).r;
    println!(
        "FORGERY c2p statement at k = 2 through the split P2 API: {} (expected: Statement)",
        verdict(&rs)
    );
    // Oracle 2 or 3 without claims: no cast family, or no exp head.
    let mut nc = c2p_layer();
    nc.st.casts.clear();
    nc.wits.clear();
    let rn = run_c2p::<Gl3>(&nc, Cheat::default()).r;
    println!(
        "FORGERY c2p statement with no cast family (oracle 2 empty, k = 3): {} (expected: Statement)",
        verdict(&rn)
    );
    let st = layer_r(vec![sat22()], vec![req4()], 0);
    let w = vec![wit(&sat22(), &[5], &[])];
    let rws = vec![rwit(&req4(), &req4_z(), &[])];
    count_proof();
    let (re, quiet) = screen_run::<Gl3>(&st, &w, &rws, &|_, _, s| s.c2p = true);
    println!(
        "FORGERY c2p statement with no exp head (oracle 3 empty, k = 3): refused at {re:?} (expected: Statement){}",
        if quiet { "" } else { " AFTER A CHALLENGE" }
    );
    for (name, r) in [
        ("k = 2", r2),
        ("hiding", rh),
        ("split P2 k = 2", rs),
        ("no cast family", rn),
        ("no exp head", if quiet { Err(re) } else { Ok(()) }),
    ] {
        if r != Err(Some(Site::Statement)) {
            fails.push(format!("screen {name}"));
        }
    }
    fails
}

/// One class at k = 3: the forgery refused at `site`, and with `site` off
/// (and the verifier mutant `kill_late`) accepted.
fn class(name: &str, o: Opt, site: Site, kill_late: bool) -> bool {
    let f = c2p_layer();
    let r = run_o::<Gl3>(&f, o, None).r;
    let ok = r == Err(Some(site));
    println!(
        "FORGERY c2p {name} (k = 3): {} (expected: {site:?}){}",
        verdict(&r),
        if ok { "" } else { " WRONG SITE" }
    );
    let kr = {
        let _off = mutate(site);
        let ko = Opt {
            late_x1: o.late_x1 || kill_late,
            ..o
        };
        run_o::<Gl3>(&f, ko, None).r
    };
    let okk = kr == Ok(());
    println!(
        "KILL c2p {name} (k = 3), {site:?} off{}: {} [{}]",
        if kill_late {
            " + verifier X1 root after ls/batch"
        } else {
            ""
        },
        if okk {
            "the layer accepts (the only defence)"
        } else {
            "UNEXPECTED"
        },
        verdict(&kr).replace("REJECTED", "refused")
    );
    ok && okk
}

fn cheat_of(f: &dyn Fn(&mut Cheat)) -> Cheat {
    let mut ch = Cheat::default();
    f(&mut ch);
    ch
}

/// The 6 forgery classes (i) to (iv), each run with its kill by [`class`].
fn class_cases() -> Vec<(&'static str, Opt, Site, bool)> {
    let c = cheat_of;
    vec![
        (
            "(i) oracle 2 packed in statement order: the fp8 family on the bf16 slots",
            Opt {
                forge: Some(C2pForge::Unsorted(C2P_CAST_Y)),
                ..Opt::default()
            },
            Site::YOpen,
            false,
        ),
        (
            "(ii) oracle 3: Y_hi coordinate 1 swapped with Y_lo coordinate 1 (first 2^HB cells)",
            Opt {
                forge: Some(C2pForge::Swap((CommitId::YHi, 1), (CommitId::YLo, 1))),
                ..Opt::default()
            },
            Site::ExpYOpen,
            false,
        ),
        (
            "(iii) X1 root after ls/batch on both sides (no lie)",
            Opt {
                cheat: c(&|ch| ch.ls1 = Some((1, 0))),
                late_x1: true,
                ..Opt::default()
            },
            Site::TranscriptOrder,
            false,
        ),
        (
            "(iii) X3 root after ls/gamma on both sides (no lie)",
            Opt {
                cheat: c(&|ch| ch.exp_order = ExpOrder::GammaBeforeY),
                late_x3: true,
                ..Opt::default()
            },
            Site::TranscriptOrder,
            false,
        ),
        (
            "(iv) oracle 2 claim values: fp8 Y1 coordinates 0, 1 at zeta sent as v0 + 5X, v1 - 5",
            Opt {
                cheat: c(&|ch| ch.c2p_val_shift = Some(C2P_CAST_Y)),
                ..Opt::default()
            },
            Site::YOpen,
            false,
        ),
        (
            "(iv) oracle 3 claim values: Y_lo coordinates 0, 1 at zeta sent as v0 + 5X, v1 - 5",
            Opt {
                cheat: c(&|ch| ch.c2p_val_shift = Some(C2P_EXP_Y)),
                ..Opt::default()
            },
            Site::ExpYOpen,
            false,
        ),
    ]
}

/// The class cases `lo..hi` of [`class_cases`] (2 proofs each: forgery, kill).
fn forgery_classes(lo: usize, hi: usize) -> Vec<String> {
    let mut fails = Vec::new();
    for (name, o, site, kl) in class_cases().into_iter().skip(lo).take(hi - lo) {
        if !class(name, o, site, kl) {
            fails.push(name.to_string());
        }
    }
    fails
}

/// (iii) LS-1 under C2' and the prover-only ls/gamma order (3 proofs).
fn forgery_ls1_and_x3_order() -> Vec<String> {
    let c = cheat_of;
    let mut fails = Vec::new();
    // (iii) LS-1 under C2': the prover draws ls/batch before committing
    // oracle 2 and meets a cast claim raised by 5 / 2^f through Y. The
    // verifier's X1 order refuses it; its order mutant accepts it.
    let f = c2p_layer();
    let ls1 = Opt {
        cheat: c(&|ch| ch.ls1 = Some((1, 5))),
        ..Opt::default()
    };
    let r = run_o::<Gl3>(&f, ls1, None).r;
    println!(
        "FORGERY c2p (iii) LS-1: ls/batch before the oracle-2 root, claim + 5 / 2^f met through Y (k = 3): {}",
        verdict(&r)
    );
    let kr = {
        let _off = mutate(Site::TranscriptOrder);
        run_o::<Gl3>(
            &f,
            Opt {
                late_x1: true,
                ..ls1
            },
            None,
        )
        .r
    };
    println!(
        "KILL c2p (iii) LS-1 vs the X1-after-ls/batch verifier, TranscriptOrder off (k = 3): {}",
        verdict(&kr)
    );
    if r != Err(Some(LS1_SITE)) || kr != Ok(()) {
        fails.push("(iii) LS-1".into());
    }
    // The prover alone draws ls/gamma before the oracle-3 root: the
    // transcripts fork at X3, so the first check after it refuses.
    let o3 = Opt {
        cheat: c(&|ch| ch.exp_order = ExpOrder::GammaBeforeY),
        ..Opt::default()
    };
    let r = run_o::<Gl3>(&f, o3, None).r;
    println!(
        "FORGERY c2p (iii) prover ls/gamma before the oracle-3 root (k = 3): {} (expected: ScRoundSum)",
        verdict(&r)
    );
    if r != Err(Some(Site::ScRoundSum)) {
        fails.push("(iii) X3 prover order".into());
    }
    fails
}

/// 2 different X1 roots, or Y_lo and Y_hi roots that differ: shape (2 proofs).
fn forgery_root_shape() -> Vec<String> {
    let mut fails = Vec::new();
    let f = c2p_layer();
    let t1 = |p: &mut LayerProof<Gl3>| p.y_roots[1][0] ^= 1;
    let t2 = |p: &mut LayerProof<Gl3>| p.exp.as_mut().unwrap().epi.y_hi_root[0] ^= 1;
    for (name, t) in [
        (
            "X1 roots differ between the fp8 and bf16 fields",
            &t1 as &dyn Fn(&mut LayerProof<Gl3>),
        ),
        ("X3 y_hi_root differs from y_lo_root", &t2),
    ] {
        let r = run_o::<Gl3>(&f, Opt::default(), Some(t)).r;
        println!(
            "FORGERY c2p {name} (k = 3): {} (expected: ProofShape)",
            verdict(&r)
        );
        if r != Err(Some(Site::ProofShape)) {
            fails.push(name.into());
        }
    }
    fails
}

/// The split P2 API: no main root, or the main root after a challenge (4 proofs).
fn forgery_split_p2() -> Vec<String> {
    let mut fails = Vec::new();
    let f0 = c2p_layer0();
    for (name, how) in [
        ("no C2' main root in P2", true),
        ("C2' main root after a challenge", false),
    ] {
        let o = Opt {
            p2: Some(P2::Split(Some(how))),
            ..Opt::default()
        };
        let r = run_o::<Gl3>(&f0, o, None).r;
        let kr = {
            let _off = mutate(Site::TranscriptOrder);
            run_o::<Gl3>(&f0, o, None).r
        };
        println!(
            "FORGERY c2p split P2: {name}, both sides (k = 3): {} (expected: TranscriptOrder)",
            verdict(&r)
        );
        println!(
            "KILL c2p split P2: {name}, TranscriptOrder off (k = 3): {}",
            verdict(&kr)
        );
        if r != Err(Some(Site::TranscriptOrder)) || kr != Ok(()) {
            fails.push(format!("split P2 {name}"));
        }
    }
    fails
}

/// The site that refuses the LS-1 forger under C2' (the first check after
/// the transcripts part at X2).
const LS1_SITE: Site = Site::ScRoundSum;

/// The proofs of the former single box test `c2p_full_layer_box`: 3 honest,
/// 5 screen, 21 forgery (28 `run_o` + 1 `screen_run`).
const FORMER_PROOFS: usize = 29;

/// The box units: name, body, proofs run. The 7 `c2p_box_*` tests and the
/// Mac test [`all_c2p`] both run exactly this table, so a case cannot be
/// dropped from the box without the count and the guard test failing.
type BoxUnit = (&'static str, fn() -> Vec<String>, usize);
const UNITS: &[BoxUnit] = &[
    ("honest_root_shape", honest_and_root_shape, 5),
    ("screen", screen_c2p, 5),
    ("classes_i_ii", || forgery_classes(0, 2), 4),
    ("classes_iii", || forgery_classes(2, 4), 4),
    ("classes_iv", || forgery_classes(4, 6), 4),
    ("ls1_x3_order", forgery_ls1_and_x3_order, 3),
    ("split_p2", forgery_split_p2, 4),
];

/// The honest twin (3 proofs) with the root-shape forgeries (2): the d2box
/// gate of a unit needs 1 FORGERY line, so the honest twin rides in a unit
/// that has some.
fn honest_and_root_shape() -> Vec<String> {
    let mut fails = honest_c2p();
    fails.extend(forgery_root_shape());
    fails
}

thread_local! {
    static PROOFS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn count_proof() {
    PROOFS.with(|c| c.set(c.get() + 1));
}

/// Runs the unit `name` of [`UNITS`] and checks its proof count.
fn run_unit(name: &str) -> Vec<String> {
    let (_, body, want) = *UNITS
        .iter()
        .find(|u| u.0 == name)
        .unwrap_or_else(|| panic!("no c2p box unit {name}"));
    let before = PROOFS.with(|c| c.get());
    let fails = body();
    let ran = PROOFS.with(|c| c.get()) - before;
    println!("C2P UNIT {name}: proofs {ran} (want {want}) fails {}", fails.len());
    assert_eq!(ran, want, "unit {name} ran a different number of proofs");
    fails
}

fn all_c2p() -> Vec<String> {
    let before = PROOFS.with(|c| c.get());
    let mut fails = Vec::new();
    for u in UNITS {
        fails.extend(run_unit(u.0));
    }
    assert_eq!(
        PROOFS.with(|c| c.get()) - before,
        FORMER_PROOFS,
        "the c2p units do not run the former 29 proofs"
    );
    println!("C2P RESULT prod={} fails={} {fails:?}", prod(), fails.len());
    fails
}

/// The C2' classes at the test widths (every Mac train).
#[test]
fn c2p_single_roots_accept_and_refuse_each_forgery_class() {
    if prod() {
        return;
    }
    let fails = all_c2p();
    assert!(fails.is_empty(), "{fails:?}");
}

/// The box split is the former `c2p_full_layer_box`, whole: 7 units, 29
/// proofs, the 6 classes covered once, and 1 `#[ignore]` box test per unit.
#[test]
fn the_c2p_box_units_are_the_former_single_box_test() {
    assert_eq!(UNITS.len(), 7);
    assert_eq!(UNITS.iter().map(|u| u.2).sum::<usize>(), FORMER_PROOFS);
    let mut names: Vec<&str> = UNITS.iter().map(|u| u.0).collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), UNITS.len(), "a unit name repeats");
    // The class ranges 0..2, 2..4, 4..6 tile the class table.
    assert_eq!(class_cases().len(), 6);
    let src = include_str!("c2p.rs");
    for (name, _, _) in UNITS {
        let ign = format!("#[ignore]\nfn c2p_box_{name}() {{\n    box_unit(\"{name}\");\n}}");
        assert_eq!(src.matches(&ign).count(), 1, "no box test for unit {name}");
    }
    assert_eq!(
        src.matches("\nfn c2p_box_").count(),
        UNITS.len(),
        "a c2p_box_* test is not in UNITS"
    );
}

/// Box test body: 1 unit at the production widths (`FASR_D2_PROD=1`, RT 24).
fn box_unit(name: &str) {
    let fails = run_unit(name);
    assert!(fails.is_empty(), "{fails:?}");
}

// The former `c2p_full_layer_box` (about 10 GB, 1,872 s), 1 test per unit.
#[test]
#[ignore]
fn c2p_box_honest_root_shape() {
    box_unit("honest_root_shape");
}

#[test]
#[ignore]
fn c2p_box_screen() {
    box_unit("screen");
}

#[test]
#[ignore]
fn c2p_box_classes_i_ii() {
    box_unit("classes_i_ii");
}

#[test]
#[ignore]
fn c2p_box_classes_iii() {
    box_unit("classes_iii");
}

#[test]
#[ignore]
fn c2p_box_classes_iv() {
    box_unit("classes_iv");
}

#[test]
#[ignore]
fn c2p_box_ls1_x3_order() {
    box_unit("ls1_x3_order");
}

#[test]
#[ignore]
fn c2p_box_split_p2() {
    box_unit("split_p2");
}
