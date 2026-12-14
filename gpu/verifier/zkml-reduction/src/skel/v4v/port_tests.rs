//! The port verifier's statement version 4 arm: claims in place of Ligero
//! openings (11.4 (g)) and the round form (b) of the port DS (11.9b (b)).
//! The honest embed gather is proved by a test prover written here from the
//! relation (no prover code of the port is read); every forgery asserts the
//! refusal and, where a claim could leak, that the sink holds none.

use super::tests::{f6_of, stmt};
use super::*;
use crate::embed_scatter::{gather_operand, public_onehot_eval, verify_embed_gather, EmbedGatherProof};
use crate::goldilocks::{challenge_goldilocks2, Ext as PE};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt};
use crate::matmul::EvalClaim;
use crate::resident::reduce::{verify_matmul_reduce_bt, MatmulBtReduceProof};
use crate::skel::v4port::{self, PortClaim, Site};
use crate::sumcheck_ext::{eval_ext_mle, SumcheckExtProof};
use ark_ff::{One, UniformRand, Zero};
use ark_std::test_rng;

const NS: usize = 2;
const NM: usize = 2;
const NV: usize = 3;

fn eq_vec(r: &[PE]) -> Vec<PE> {
    let mut t = vec![PE::one()];
    for &x in r {
        let mut n = Vec::with_capacity(t.len() * 2);
        n.extend(t.iter().map(|&e| e * (PE::one() - x)));
        n.extend(t.iter().map(|&e| e * x));
        t = n;
    }
    t
}

/// A product sum-check prover for `sum_j f(j) g(j)`, in form (a) (3 values
/// per round) or form (b) (`s(0)`, `s(2)`; `s(1)` slot 0).
fn prove_product(mut f: Vec<PE>, mut g: Vec<PE>, form_b: bool, t: &mut Transcript) -> (SumcheckExtProof, Vec<PE>, PE, PE) {
    let (mut rounds, mut point) = (Vec::new(), Vec::new());
    while f.len() > 1 {
        let (mut s0, mut s1, mut s2) = (PE::zero(), PE::zero(), PE::zero());
        for k in 0..f.len() / 2 {
            let (f0, f1, g0, g1) = (f[2 * k], f[2 * k + 1], g[2 * k], g[2 * k + 1]);
            s0 += f0 * g0;
            s1 += f1 * g1;
            s2 += (f1 + f1 - f0) * (g1 + g1 - g0);
        }
        if form_b {
            t.absorb_ext_slice(&[s0, s2]);
            rounds.push([s0, PE::zero(), s2]);
        } else {
            t.absorb_ext_slice(&[s0, s1, s2]);
            rounds.push([s0, s1, s2]);
        }
        let r = challenge_goldilocks2(t);
        point.push(r);
        f = (0..f.len() / 2).map(|k| f[2 * k] + r * (f[2 * k + 1] - f[2 * k])).collect();
        g = (0..g.len() / 2).map(|k| g[2 * k] + r * (g[2 * k + 1] - g[2 * k])).collect();
    }
    (SumcheckExtProof { round_polys: rounds }, point, f[0], g[0])
}

struct Gather {
    ids: Vec<usize>,
    x0_claim: EvalClaim<PE>,
    bt: MatmulBtReduceProof,
    transcript_seed: &'static [u8],
}

/// An honest embed gather at `(S, dm, V) = (4, 4, 8)`: `x0 = onehot(ids) E`.
fn gather(form_b: bool) -> Gather {
    let mut rng = test_rng();
    let ids: Vec<usize> = vec![3, 0, 7, 3];
    let emb: Vec<PE> = (0..(1usize << (NM + NV))).map(|_| PE::rand(&mut rng)).collect();
    let r_k: Vec<PE> = (0..NM).map(|_| PE::rand(&mut rng)).collect();
    let r_i: Vec<PE> = (0..NS).map(|_| PE::rand(&mut rng)).collect();
    let (eq_k, eq_i) = (eq_vec(&r_k), eq_vec(&r_i));
    let f = gather_operand(&ids, &eq_i, NV);
    let g: Vec<PE> = (0..1usize << NV)
        .map(|j| (0..1usize << NM).fold(PE::zero(), |a, k| a + eq_k[k] * emb[k * (1 << NV) + j]))
        .collect();
    let claim = f.iter().zip(&g).fold(PE::zero(), |a, (x, y)| a + *x * *y);
    let seed: &'static [u8] = b"v4v-embed-gather";
    let mut t = Transcript::new(seed);
    let (sc, point, a_final, b_final) = prove_product(f, g, form_b, &mut t);
    // relations the verifier will rely on: the one-hot final and the table
    let w_point: Vec<PE> = point.iter().chain(&r_k).copied().collect();
    assert_eq!(b_final, eval_ext_mle(&emb, &w_point), "test prover: E~(j, r_k)");
    let go_point: Vec<PE> = point.iter().chain(&r_i).copied().collect();
    assert_eq!(a_final, public_onehot_eval(&ids, NS, NV, &go_point), "test prover: onehot");
    Gather {
        ids,
        x0_claim: EvalClaim { point: r_k.into_iter().chain(r_i).collect(), value: claim },
        bt: MatmulBtReduceProof { sumcheck: sc, grad_out_final: a_final, w_final: b_final, mu_t: None },
        transcript_seed: seed,
    }
}

fn run_gather(g: &Gather, w_open: LigeroProofExt, ids: &[usize], bt: &MatmulBtReduceProof, root: [u8; 32]) -> bool {
    let pcs = LigeroPcs { queries: 8 };
    let c = LigeroCommitment::open(root);
    let proof = EmbedGatherProof::Public {
        bt: MatmulBtReduceProof { sumcheck: bt.sumcheck.clone(), grad_out_final: bt.grad_out_final, w_final: bt.w_final, mu_t: None },
        w_open,
    };
    let mut t = Transcript::new(g.transcript_seed);
    verify_embed_gather(&pcs, &c, ids, NS, NM, NV, &g.x0_claim, &mut t, &proof)
}

fn empty() -> LigeroProofExt {
    LigeroProofExt::from_wire_parts(Vec::new(), Vec::new())
}

fn at_v4<R>(f: impl FnOnce() -> R) -> R {
    v4port::force(Some(true));
    v4port::begin();
    let r = f();
    v4port::force(None);
    r
}

/// The honest gather at version 4: form (b) rounds, no Ligero, 1 claim on
/// the embedding slot at `[j_point || r_k]` with the table's value.
#[test]
fn embed_gather_at_version_4_emits_its_slot_claim() {
    let g = gather(true);
    let ok = at_v4(|| run_gather(&g, empty(), &g.ids, &g.bt, [0u8; 32]));
    let claims = v4port::end().expect("no refusal");
    assert!(ok, "honest version-4 gather ACCEPTS");
    assert_eq!(claims.len(), 1);
    let c = &claims[0];
    assert_eq!((c.site, c.layer, c.point.len(), c.value), (Site::Embed, None, NV + NM, g.bt.w_final));
    assert_eq!(Site::Embed.slot(None).as_deref(), Some("embedding"));
}

/// Forgeries at the arm, each with the honest twin above: the site and the
/// name are asserted and the sink holds no claim after a refusal of the DS.
#[test]
fn embed_gather_forgeries_at_version_4() {
    let g = gather(true);
    // 1. a port Ligero opening (any non-empty one): named, before any claim
    let ligero = LigeroProofExt::from_wire_parts(vec![PE::one()], Vec::new());
    let ok = at_v4(|| run_gather(&g, ligero, &g.ids, &g.bt, [0u8; 32]));
    let why = v4port::end().expect_err("refused");
    assert!(!ok && why.contains(zkml_verifier::statement_v14::NAME_PORT_LIGERO) && why.contains("opening at Embed"), "{why}");
    // 2. a port Ligero root (the commitment the statement handed over)
    let ok = at_v4(|| run_gather(&g, empty(), &g.ids, &g.bt, [1u8; 32]));
    let why = v4port::end().expect_err("refused");
    assert!(!ok && why.contains(zkml_verifier::statement_v14::NAME_PORT_LIGERO) && why.contains("root at Embed"), "{why}");
    // 3. a false round message s(0) + 1 in each round: the next round or the
    //    final product check refuses, and no claim is recorded
    for round in 0..NV {
        let mut bad = MatmulBtReduceProof { sumcheck: g.bt.sumcheck.clone(), grad_out_final: g.bt.grad_out_final, w_final: g.bt.w_final, mu_t: None };
        bad.sumcheck.round_polys[round][0] += PE::one();
        let ok = at_v4(|| run_gather(&g, empty(), &g.ids, &bad, [0u8; 32]));
        let claims = v4port::end().expect("the DS refuses before the sink");
        assert!(!ok && claims.is_empty(), "round {round}: s(0) + 1");
    }
    // 4. a false s(2), a false final
    let mut bad = MatmulBtReduceProof { sumcheck: g.bt.sumcheck.clone(), grad_out_final: g.bt.grad_out_final, w_final: g.bt.w_final, mu_t: None };
    bad.sumcheck.round_polys[0][2] += PE::one();
    let ok = at_v4(|| run_gather(&g, empty(), &g.ids, &bad, [0u8; 32]));
    assert!(!ok && v4port::end().unwrap().is_empty(), "round 0: s(2) + 1");
    let mut bad = MatmulBtReduceProof { sumcheck: g.bt.sumcheck.clone(), grad_out_final: g.bt.grad_out_final, w_final: g.bt.w_final + PE::one(), mu_t: None };
    let ok = at_v4(|| run_gather(&g, empty(), &g.ids, &bad, [0u8; 32]));
    assert!(!ok && v4port::end().unwrap().is_empty(), "w_final + 1");
    bad.w_final = g.bt.w_final;
    // 5. other ids than the statement's: the public one-hot final refuses
    let mut ids = g.ids.clone();
    ids[1] = 5;
    let ok = at_v4(|| run_gather(&g, empty(), &ids, &g.bt, [0u8; 32]));
    assert!(!ok && v4port::end().unwrap().is_empty(), "other prompt");
    // 6. no sink begun: refused by name, not accepted
    v4port::force(Some(true));
    let pcs = LigeroPcs { queries: 8 };
    let mut t = Transcript::new(b"x");
    let _ = v4port::end();
    let ok = v4port::open(&pcs, Site::Embed, &v4port::placeholder(), &[PE::zero(); 1], PE::zero(), &empty(), 1, &mut t);
    v4port::force(None);
    assert!(!ok);
    // 6b. a point of the wrong length; a layered site with no layer selected
    v4port::force(Some(true));
    v4port::begin();
    let pcs = LigeroPcs { queries: 8 };
    let mut t = Transcript::new(b"x");
    let ph = v4port::placeholder();
    assert!(!v4port::open(&pcs, Site::Embed, &ph, &[PE::zero(); 3], PE::zero(), &empty(), 4, &mut t));
    let why = v4port::end().expect_err("length refused");
    assert!(why.contains("3 coordinates, 4 variables"), "{why}");
    v4port::begin();
    assert!(!v4port::open(&pcs, Site::Gate, &ph, &[PE::zero(); 2], PE::zero(), &empty(), 2, &mut t));
    let why = v4port::end().expect_err("no layer");
    assert!(why.contains("no layer selected"), "{why}");
    v4port::begin();
    v4port::set_layer(3);
    assert!(v4port::open(&pcs, Site::Gate, &ph, &[PE::zero(); 2], PE::zero(), &empty(), 2, &mut t));
    assert_eq!(v4port::end().unwrap()[0].layer, Some(3), "honest twin: layer 3");
    v4port::force(None);
    // 7. a version-3 form (a) proof under a version-4 statement: its 3rd value
    //    per round changes what is absorbed, so the DS refuses
    let a = gather(false);
    let ok = at_v4(|| run_gather(&a, empty(), &a.ids, &a.bt, [0u8; 32]));
    assert!(!ok && v4port::end().unwrap().is_empty(), "form (a) proof under version 4");
}

/// The DS cores in both forms (honest accepts; form (b) under form (a) and
/// the reverse refuse). The version-3 form is unchanged.
#[test]
fn round_forms_a_and_b_are_each_refused_by_the_other() {
    for (prove_b, verify_b, want) in [(false, false, true), (true, true, true), (true, false, false), (false, true, false)] {
        let g = gather(prove_b);
        v4port::force(Some(verify_b));
        let mut t = Transcript::new(g.transcript_seed);
        let r = verify_matmul_reduce_bt(NS, NV, NM, &g.x0_claim, &mut t, &g.bt);
        v4port::force(None);
        assert_eq!(r.is_some(), want, "prove b {prove_b}, verify b {verify_b}");
    }
}

/// The wire: version 4 writes `s(0), s(2)` per round (2 of 3 values), reads
/// back `s(1) = 0`, and a cut message is an error, never a panic. Version 3
/// keeps its 3 values.
#[test]
fn round_messages_on_the_wire() {
    use crate::proof_wire::ProofWire;
    let g = gather(true);
    let sc = &g.bt.sumcheck;
    let w_e = 8 * crate::goldilocks::EXT_DEGREE;
    v4port::force(Some(true));
    let mut b = Vec::new();
    sc.put(&mut b);
    assert_eq!(b.len(), 8 + NV * 2 * w_e, "version 4: 2 values per round");
    let back = SumcheckExtProof::get(&mut zkml_verifier::wire::Reader::new(&b)).expect("round trip");
    assert_eq!(back.round_polys, sc.round_polys);
    for cut in [0, 7, 8, b.len() / 2, b.len() - 1] {
        assert!(SumcheckExtProof::get(&mut zkml_verifier::wire::Reader::new(&b[..cut])).is_err(), "cut at {cut}");
    }
    v4port::force(Some(false));
    let a = gather(false);
    let mut b3 = Vec::new();
    a.bt.sumcheck.put(&mut b3);
    assert_eq!(b3.len(), 8 + NV * 3 * w_e, "version 3: 3 values per round");
    let back = SumcheckExtProof::get(&mut zkml_verifier::wire::Reader::new(&b3)).expect("round trip");
    assert_eq!(back.round_polys, a.bt.sumcheck.round_polys);
    v4port::force(None);
}

fn site_claim(site: Site, layer: Option<u32>, n: usize, v: u64) -> PortClaim {
    PortClaim { site, layer, point: (0..n as u64).map(|i| PE::from(i + 3)).collect(), value: PE::from(v) }
}

/// The open-profile producers of 1 layer reach `Lambda` at the slots of the
/// layout, with the right number of variables (11.4 (b), (g)); a wrong
/// number is refused by the slot, a wrong layer by the name.
#[cfg(feature = "field_k3")]
#[test]
fn port_claims_reach_lambda_at_their_slots() {
    let st = stmt((1, 128, 1), 1, MODE_OPEN, None);
    let sec = put_f6(&f6_of(&st, vec![vec![]], [9; 32], [8; 32], None, vec![]));
    let new = || V4Verifier::new(st.clone(), &sec, Doors::Record).unwrap();
    let ok: Vec<PortClaim> = vec![
        site_claim(Site::Wq, Some(0), 22, 1),
        site_claim(Site::Wo, Some(0), 22, 2),
        site_claim(Site::Wk, Some(0), 20, 3),
        site_claim(Site::Wv, Some(0), 20, 4),
        site_claim(Site::Gate, Some(0), 24, 5),
        site_claim(Site::Up, Some(0), 24, 6),
        site_claim(Site::Down, Some(0), 24, 7),
        site_claim(Site::Unembed, None, 28, 8),
        site_claim(Site::X0, None, 18, 9),
        site_claim(Site::Embed, None, 28, 10),
    ];
    let mut v = new();
    v4port::feed(&mut v, &ok).expect("honest claims");
    let want_model: Vec<(u64, u32)> = ["wq_0", "wo_0", "wk_0", "wv_0", "gate_0", "up_0", "down_0", "unembedding", "embedding"]
        .iter()
        .map(|n| {
            let s = model_slots(1).into_iter().find(|s| &s.name == n).unwrap();
            (s.offset, s.log_size)
        })
        .collect();
    let got: Vec<(u64, u32)> = v.lambda().model.iter().map(|c| (c.offset, c.log_size)).collect();
    assert_eq!(got, want_model, "model claims, producer order");
    assert_eq!(v.lambda().boundary.len(), 1);
    assert_eq!((v.lambda().boundary[0].offset, v.lambda().boundary[0].log_size), (524_288, 18), "x0 at PE(1,128,1)");
    // each fault: the refusal names its slot, nothing is added
    let mut f = ok.clone();
    f[2].point.pop();
    let r = v4port::feed(&mut new(), &f).map_err(|e| e.why);
    assert!(r.unwrap_err().contains("slot wk_0: 19 coordinates, 20 variables"));
    let mut f = ok.clone();
    f[4] = site_claim(Site::Gate, Some(1), 24, 5);
    let r = v4port::feed(&mut new(), &f).map_err(|e| e.why);
    assert!(r.unwrap_err().contains("no slot gate_1 in the layout"));
    let mut f = ok.clone();
    f[0] = site_claim(Site::Wq, None, 22, 1);
    assert!(v4port::feed(&mut new(), &f).is_err(), "a layered site with no layer");
}

/// 16 layers: the open profile has 16 x 7 + 3 = 115 claims (map D1).
#[cfg(feature = "field_k3")]
#[test]
fn open_profile_has_115_port_claims_at_16_layers() {
    let l = 16u32;
    let mut cs = Vec::new();
    for layer in 0..l {
        for (s, n) in [(Site::Wq, 22), (Site::Wo, 22), (Site::Wk, 20), (Site::Wv, 20), (Site::Gate, 24), (Site::Up, 24), (Site::Down, 24)] {
            cs.push(site_claim(s, Some(layer), n, 1));
        }
    }
    cs.extend([site_claim(Site::Unembed, None, 28, 1), site_claim(Site::Embed, None, 28, 1), site_claim(Site::X0, None, 18, 1)]);
    let st = stmt((1, 128, 16), 2, MODE_OPEN, None);
    let sec = put_f6(&f6_of(&st, vec![vec![]; 16], [9; 32], [8; 32], None, vec![]));
    let mut v = V4Verifier::new(st, &sec, Doors::Record).unwrap();
    v4port::feed(&mut v, &cs).expect("115 honest claims");
    assert_eq!(cs.len(), 115);
    assert_eq!(v.lambda().model.len() + v.lambda().boundary.len(), 115);
}

/// The file route's door: files that are cut, padded or forged are refused
/// by name before any event and never panic.
#[test]
fn file_route_door_refuses_bad_files_by_name() {
    let st = stmt((1, 128, 1), 1, MODE_OPEN, None);
    let dir = std::env::temp_dir().join(format!("v4v_route_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut cases: Vec<(&str, Vec<u8>)> = vec![
        ("empty", vec![]),
        ("8 bytes", vec![0; 8]),
        ("15 bytes", vec![7; 15]),
        ("garbage", (0..300u32).map(|i| (i * 31 + 7) as u8).collect()),
    ];
    let mut magic = vec![0u8; 40];
    magic.extend_from_slice(&u64::MAX.to_le_bytes());
    magic.extend_from_slice(&crate::skel::MAGIC);
    cases.push(("forged section length", magic));
    let mut magic0 = vec![1u8; 40];
    magic0.extend_from_slice(&0u64.to_le_bytes());
    magic0.extend_from_slice(&crate::skel::MAGIC);
    cases.push(("empty section", magic0));
    for (what, bytes) in cases {
        let p = dir.join(format!("{}.zkp", what.replace(' ', "_")));
        std::fs::write(&p, &bytes).unwrap();
        let r = preflight_v4(p.to_str().unwrap(), &st.sv, st.design, None);
        let e = r.expect_err(what);
        println!("V4V route {what}: {}", e.line());
    }
    let missing = preflight_v4(dir.join("none.zkp").to_str().unwrap(), &st.sv, st.design, None);
    assert!(missing.is_err());
    std::fs::remove_dir_all(&dir).ok();
}

// ---- the attention fused head at version 4 (mutant N12)

use crate::resident::attn::sound::{eq_head_combine, n_head_vars, verify_fused_head_opening_at, FusedHeadOpening};
use crate::stark::attn::ext::{absorb_batch_finals, absorb_eval_claims, BatchNMultiProofExt};
use crate::hash_pcs::MultilinearPcsExt;
use crate::sumcheck_ext::BatchInstancesExtProof;

const FUSED_N: usize = 3;
const FUSED_M: usize = 4;
const FUSED_SEED: &[u8] = b"v4v-fused-head";

struct Fused {
    views: Vec<EvalClaim<PE>>,
    batch: BatchInstancesExtProof,
    /// `[r || rho]` and the fused value the verifier must hand to the sink.
    point: Vec<PE>,
    cells: Vec<PE>,
}

/// A test prover of the batched head opening written from the verifier's
/// transcript order (claims, alpha per head, sums, rounds, finals, rho). With
/// `root` the prover absorbs the commitment root first, as at version 3.
fn fused(form_b: bool, root: Option<[u8; 32]>) -> Fused {
    let mut rng = test_rng();
    let ws: Vec<Vec<PE>> = (0..FUSED_M).map(|_| (0..1usize << FUSED_N).map(|_| PE::rand(&mut rng)).collect()).collect();
    let pts: Vec<Vec<PE>> = (0..FUSED_M).map(|_| (0..FUSED_N).map(|_| PE::rand(&mut rng)).collect()).collect();
    let views: Vec<EvalClaim<PE>> =
        ws.iter().zip(&pts).map(|(w, p)| EvalClaim { point: p.clone(), value: eval_ext_mle(w, p) }).collect();
    let mut t = Transcript::new(FUSED_SEED);
    if let Some(r) = root {
        LigeroPcs { queries: 8 }.absorb_commitment_root(&LigeroCommitment::open(r), &mut t);
    }
    for v in &views {
        absorb_eval_claims(&mut t, std::slice::from_ref(v));
        let _alpha = challenge_goldilocks2(&mut t);
    }
    let targets: Vec<PE> = views.iter().map(|v| v.value).collect();
    t.absorb_ext_slice(&targets);
    let gamma = challenge_goldilocks2(&mut t);
    let mut pw = vec![PE::one()];
    for _ in 1..FUSED_M {
        pw.push(*pw.last().unwrap() * gamma);
    }
    let (mut f, mut g): (Vec<Vec<PE>>, Vec<Vec<PE>>) = (pts.iter().map(|p| eq_vec(p)).collect(), ws.clone());
    let (mut rounds, mut point) = (Vec::new(), Vec::new());
    for _ in 0..FUSED_N {
        let (mut s0, mut s1, mut s2) = (PE::zero(), PE::zero(), PE::zero());
        for h in 0..FUSED_M {
            for k in 0..f[h].len() / 2 {
                let (f0, f1, g0, g1) = (f[h][2 * k], f[h][2 * k + 1], g[h][2 * k], g[h][2 * k + 1]);
                s0 += pw[h] * f0 * g0;
                s1 += pw[h] * f1 * g1;
                s2 += pw[h] * (f1 + f1 - f0) * (g1 + g1 - g0);
            }
        }
        if form_b {
            t.absorb_ext_slice(&[s0, s2]);
            rounds.push([s0, PE::zero(), s2]);
        } else {
            t.absorb_ext_slice(&[s0, s1, s2]);
            rounds.push([s0, s1, s2]);
        }
        let r = challenge_goldilocks2(&mut t);
        point.push(r);
        for h in 0..FUSED_M {
            f[h] = (0..f[h].len() / 2).map(|k| f[h][2 * k] + r * (f[h][2 * k + 1] - f[h][2 * k])).collect();
            g[h] = (0..g[h].len() / 2).map(|k| g[h][2 * k] + r * (g[h][2 * k + 1] - g[h][2 * k])).collect();
        }
    }
    let (ff, gf): (Vec<PE>, Vec<PE>) = (f.iter().map(|v| v[0]).collect(), g.iter().map(|v| v[0]).collect());
    absorb_batch_finals(&mut t, &ff, &gf);
    point.extend((0..n_head_vars(FUSED_M)).map(|_| challenge_goldilocks2(&mut t)));
    Fused { views, batch: BatchInstancesExtProof { round_polys: rounds, f_finals: ff, g_finals: gf }, point, cells: ws.concat() }
}

fn run_fused(p: &Fused) -> bool {
    let pcs = LigeroPcs { queries: 8 };
    let proof = FusedHeadOpening {
        batch: BatchNMultiProofExt { batch: BatchInstancesExtProof { round_polys: p.batch.round_polys.clone(), f_finals: p.batch.f_finals.clone(), g_finals: p.batch.g_finals.clone() } },
        open: empty(),
    };
    let mut t = Transcript::new(FUSED_SEED);
    v4port::set_layer(0);
    verify_fused_head_opening_at(&pcs, Site::Wq, &[v4port::placeholder()], FUSED_N, &p.views, &mut t, &proof).is_some()
}

/// N12: at version 4 the fused head argument absorbs no commitment root (the
/// model root went in at `MR14`). The honest proof has no root event and is
/// accepted with 1 claim whose value is the MLE of the concatenated heads at
/// `[r || rho]`; a proof made in the version-3 order (root first) is refused,
/// so a verifier that absorbed the root at version 4 fails this test.
#[test]
fn attn_fused_head_at_version_4_absorbs_no_root() {
    let honest = fused(true, None);
    let ok = at_v4(|| run_fused(&honest));
    let claims = v4port::end().expect("no refusal");
    assert!(ok, "honest version-4 fused head ACCEPTS");
    assert_eq!(claims.len(), 1);
    let c = &claims[0];
    assert_eq!((c.site, c.layer), (Site::Wq, Some(0)));
    assert_eq!(c.point, honest.point);
    assert_eq!(c.point.len(), FUSED_N + n_head_vars(FUSED_M));
    assert_eq!(c.value, eval_ext_mle(&honest.cells, &honest.point), "value = MLE of the concatenation");
    let vals: Vec<PE> = (0..FUSED_M).map(|h| eval_ext_mle(&honest.cells[h << FUSED_N..(h + 1) << FUSED_N], &honest.point[..FUSED_N])).collect();
    assert_eq!(c.value, eq_head_combine(&honest.point[FUSED_N..], &vals));
    // the version-3 order (root absorbed first) under version 4
    let v3order = fused(true, Some([5u8; 32]));
    let ok = at_v4(|| run_fused(&v3order));
    let claims = v4port::end().expect("the sink has no named refusal");
    println!("V4V fused head, proof with a root absorb, at version 4: ok={ok}, claims={}", claims.len());
    assert!(!ok && claims.is_empty(), "a root absorb at version 4 is refused");
    // form (a) rounds under version 4
    let form_a = fused(false, None);
    assert!(!at_v4(|| run_fused(&form_a)), "form (a) is refused at version 4");
    let _ = v4port::end();
    // a false head value moves the claim: refused by the batching sum-check
    let mut bad = fused(true, None);
    bad.views[1].value += PE::one();
    assert!(!at_v4(|| run_fused(&bad)), "a false head claim is refused");
    let _ = v4port::end();
}

/// The verifier of record refuses a private-weights file by name (DEV only);
/// a test-support door and an open file pass the door.
#[test]
fn record_doors_refuse_a_private_weights_file_by_name() {
    use super::{dev_door, NAME_PRIVATE_DEV};
    use crate::fasr_next::c2p_verify::verify::MODE_H1K3E;
    for (file_private, pin) in [(true, MODE_H1K3E), (true, MODE_OPEN), (false, MODE_H1K3E)] {
        let e = dev_door(file_private, pin, Doors::Record).expect_err("private of record");
        assert_eq!((e.site, e.why.as_str()), (V4Site::Statement, NAME_PRIVATE_DEV));
    }
    assert!(dev_door(false, MODE_OPEN, Doors::Record).is_ok());
    assert!(dev_door(true, MODE_H1K3E, Doors::TestShapes).is_ok());
}

/// P-CLAIM-111 (2): the statement byte reaches the masked arm through v4v.
/// At 0xF4 the honest unit is accepted after `absorb_sb14` and closes; the
/// same unit under version-4 bytes is refused by name. 0xF4 needs `stmt_dev`.
#[cfg(all(feature = "field_k3", feature = "stmt_dev"))]
#[test]
fn honest_0xf4_unit_accepted_through_v4v_and_refused_under_v4_bytes() {
    use crate::resident::reduce::masked_port as mp;
    use crate::resident::reduce::masked_port::tests::{fresh_t, honest_hadamard};
    let drive = |ver: u8| {
        let mut st = stmt((1, 128, 1), 1, MODE_OPEN, None);
        st.sv.stmt_version = ver;
        let sec = put_f6(&f6_of(&st, vec![vec![]], [9; 32], [8; 32], None, vec![]));
        let mut v = V4Verifier::new(st, &sec, Doors::Record).expect("screen");
        let mut t = crate::transcript::Transcript::new(b"v4v-0xf4");
        v.absorb_sb14(&mut t).expect("sb14");
        v
    };
    let (n, claim, proof, sigma) = honest_hadamard();
    // 0xF4: SB14 byte 8 is the DEV byte and the switch is on
    let v = drive(zkml_verifier::fasr_next::STMT_DEV);
    assert_eq!(v.st.sb14()[8], zkml_verifier::fasr_next::STMT_DEV, "SB14[8] carries 0xF4");
    assert!(mp::statement(), "switch on after absorb_sb14");
    mp::take_closings();
    let out = crate::resident::reduce::verify_hadamard_reduce(n, &claim, &mut fresh_t(), &proof);
    assert!(out.is_some(), "honest unit accepted at 0xF4");
    let cl = mp::take_closings();
    assert_eq!(cl.len(), 1, "1 closing (1 unit checked)");
    assert_eq!(cl[0].sigma, sigma);
    // control: version-4 bytes, same unit, refused by name
    let v = drive(STMT_V14);
    assert_eq!(v.st.sb14()[8], STMT_V14);
    assert!(!mp::statement(), "switch off under v4 bytes");
    let r = mp::hadamard(n, &claim, &mut fresh_t(), &proof).map_err(|e| e.why);
    let why = r.expect_err("same unit refused under v4 bytes");
    assert_eq!(why, crate::resident::reduce::masked_arm::NAME_UNMASKED, "refused by name");
    assert!(crate::resident::reduce::verify_hadamard_reduce(n, &claim, &mut fresh_t(), &proof).is_none());
    assert!(mp::take_closings().is_empty(), "a refused unit leaves no closing");
    mp::set_statement(false);
}
