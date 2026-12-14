//! The private-profile glue of the port verifier at statement version 4
//! (spec 11.4 (c2), (g), 11.7 (b) E-9, E-17): the joined openings and the
//! multiplicity openings become `Lambda` claims, a port root or opening on the
//! wire is refused by name, the layer mask root is read iff mode 7, and the
//! masked gather DS reads back from its wire. Written from the spec.

use super::tests::{f6_of, stmt};
use super::*;
use crate::fasr_next::c2p_verify::gf::{E as GE, F as GF};
use crate::fasr_next::c2p_verify::verify::{MODE_H1K3E, MODE_OPEN, ORACLE_MASK};
use crate::fasr_next::field::ChallengeField;
use crate::goldilocks::Ext as PE;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt};
use crate::skel::v4drv;
use crate::skel::v4port::{self, open_joined, Joined, Site};
use ark_ff::{One, Zero};

fn pts(seed: u64, n: usize) -> Vec<GE> {
    (0..n as u64).map(|i| GE([GF::reduce(seed * 977 + 3 * i + 1), GF::reduce(seed + i * i + 5), GF::reduce(seed ^ (i + 11))])).collect()
}

fn pe(x: GE) -> PE {
    PE::read_le(&x.to_bytes()).unwrap()
}

/// A private PE(1, 128, 1) verifier installed as the driver.
fn install() {
    let st = stmt((1, 128, 1), 1, MODE_H1K3E, None);
    let sec = put_f6(&f6_of(&st, vec![vec![]], [0; 32], [8; 32], Some([6; 32]), vec![]));
    let v = V4Verifier::new(st, &sec, Doors::TestShapes).unwrap();
    v4port::force(Some(true));
    v4drv::install(v);
}

fn uninstall() -> Option<V4Verifier> {
    v4port::force(None);
    v4drv::take()
}

#[test]
fn joined_openings_at_version_4_become_lambda_linear_claims_and_refuse_port_bytes_by_name() {
    let pcs = LigeroPcs { queries: 8 };
    let empty = LigeroProofExt::from_wire_parts(Vec::new(), Vec::new());
    let (z_rs, z_lg, y) = (pts(1, 7 + 2 + 4), pts(2, 17 + 1 + 3), GE([GF::reduce(5), GF::reduce(6), GF::reduce(7)]));
    let p = |z: &[GE]| z.iter().map(|&x| pe(x)).collect::<Vec<_>>();
    install();
    let mut t = crate::transcript::Transcript::new(b"zkv2-private");
    let d0 = t.digest();
    assert!(open_joined(&pcs, Joined::RowScale, &v4port::placeholder(), &p(&z_rs), pe(y), &empty, z_rs.len(), &mut t));
    assert!(open_joined(&pcs, Joined::LogitRow, &v4port::placeholder(), &p(&z_lg), pe(y), &empty, z_lg.len(), &mut t));
    assert_eq!(t.digest(), d0, "a version-4 port opening makes no event on t");
    let v = uninstall().unwrap();
    let lin = &v.lambda().lin;
    assert_eq!(lin.len(), 2);
    assert_eq!(lin[0], cv::v4::rowscale_claim((1, 128, 1), &z_rs, y).unwrap(), "33-term form at L = 1: 3 terms, value y - c0");
    assert_eq!(lin[1], cv::v4::logit_claim((1, 128, 1), &z_lg, y).unwrap(), "5 terms, value y");
    // A root on the wire, then a non-empty opening: refused by name, Lambda untouched.
    let cases: [(&str, LigeroCommitment, LigeroProofExt); 2] = [
        ("root at RowScale", LigeroCommitment::open([1; 32]), LigeroProofExt::from_wire_parts(Vec::new(), Vec::new())),
        ("opening at RowScale", v4port::placeholder(), LigeroProofExt::from_wire_parts(vec![PE::one()], Vec::new())),
    ];
    for (what, c, op) in cases {
        install();
        assert!(!open_joined(&pcs, Joined::RowScale, &c, &p(&z_rs), pe(y), &op, z_rs.len(), &mut t), "{what}");
        let why = v4drv::refusal().map(|r| r.why).unwrap_or_default();
        println!("ZKV2 joined opening, {what}: {why}");
        assert_eq!(why, format!("{}: {what}", zkml_verifier::statement_v14::NAME_PORT_LIGERO));
        assert!(uninstall().unwrap().lambda().lin.is_empty(), "{what}: no claim");
    }
    // A joined point of another arity (the pad count is the layout's): refused, no claim.
    install();
    assert!(!open_joined(&pcs, Joined::RowScale, &v4port::placeholder(), &p(&z_rs[1..]), pe(y), &empty, z_rs.len() - 1, &mut t));
    assert!(v4drv::refusal().is_some());
    assert!(uninstall().unwrap().lambda().lin.is_empty());
}

#[test]
fn multiplicity_openings_are_single_claims_on_their_boundary_slots() {
    let pcs = LigeroPcs { queries: 8 };
    let empty = LigeroProofExt::from_wire_parts(Vec::new(), Vec::new());
    install();
    v4port::begin();
    // MSC in force: these are not weight sites, so a real claim is taken.
    msc_ds::begin((1, 128, 1)).unwrap();
    let mut t = crate::transcript::Transcript::new(b"zkv2-private");
    let (z19, z15a, z15b) = (pts(3, 19), pts(4, 15), pts(5, 15));
    let p = |z: &[GE]| z.iter().map(|&x| pe(x)).collect::<Vec<_>>();
    let one = PE::one();
    assert!(v4port::open(&pcs, Site::RowscaleMult, &v4port::placeholder(), &p(&z19), one, &empty, 19, &mut t));
    assert!(v4port::open(&pcs, Site::LimbMult, &v4port::placeholder(), &p(&z15a), one + one, &empty, 15, &mut t));
    assert!(v4port::open(&pcs, Site::LimbMult, &v4port::placeholder(), &p(&z15b), one + one + one, &empty, 15, &mut t));
    let claims = v4port::end().unwrap();
    assert_eq!(claims.len(), 3);
    let mut v = uninstall().unwrap();
    msc_ds::clear();
    v4port::feed(&mut v, &claims).unwrap();
    let b = &v.lambda().boundary;
    let slot = |n: &str| boundary_slots(128, 1).unwrap().into_iter().find(|s| s.name == n).unwrap();
    let (rm, lm) = (slot("rowscale_mult"), slot("logit_limb_mult"));
    assert_eq!(b.len(), 3);
    assert_eq!((b[0].offset, b[0].log_size, b[0].point.clone()), (rm.offset, 19, z19));
    assert_eq!((b[1].offset, b[1].log_size, b[2].offset), (lm.offset, 15, lm.offset));
    assert!(v.lambda().model.is_empty(), "no claim on the model oracle");
    // A root on the wire at a multiplicity site is refused by name.
    install();
    v4port::begin();
    assert!(!v4port::open(&pcs, Site::LimbMult, &LigeroCommitment::open([2; 32]), &p(&z15a), one, &empty, 15, &mut t));
    let why = v4port::end().unwrap_err();
    println!("ZKV2 multiplicity root on the wire: {why}");
    assert!(why.starts_with(zkml_verifier::statement_v14::NAME_PORT_LIGERO), "{why}");
    assert!(!v4port::root_ok("range FT multiplicities", &[3; 32]));
    let why = v4drv::refusal().map(|r| r.why).unwrap_or_default();
    assert_eq!(why, format!("{}: root at range FT multiplicities", zkml_verifier::statement_v14::NAME_PORT_LIGERO));
    uninstall();
}

#[test]
fn the_layer_mask_root_is_read_iff_mode_7_and_joins_the_layer_opening() {
    use crate::fasr_next::c2p_verify::{Commitment, Statement};
    use crate::skel::full::{get_full_v4_body_m, layer_mask, put_full_v4, C2pPart, FullSection};
    let st0 = Statement::settled_mode(0, MODE_OPEN, false);
    let cs0: Vec<Commitment> = st0
        .shapes
        .iter()
        .map(|s| Commitment { root: [s.oracle as u8; 32], log_n: s.log_n, log_m: s.log_m, layer: 0, oracle: s.oracle, mode: MODE_H1K3E })
        .collect();
    // Mode 7: the mask commitment of 10.21 is appended, root from the section.
    let (mut st, mut cs, mut cl) = (st0.clone(), cs0.clone(), vec![Vec::new(); cs0.len()]);
    st.mode = MODE_H1K3E;
    layer_mask(&mut st, &mut cs, &mut cl, Some([9; 32]), MODE_H1K3E).unwrap();
    let want = Statement::settled_mode(0, MODE_H1K3E, false);
    assert_eq!(st.shapes, want.shapes, "the mask shape of the settled mode-7 layer");
    let m = cs.last().unwrap();
    assert_eq!((m.oracle, m.root, m.mode, cl.len()), (ORACLE_MASK, [9; 32], MODE_H1K3E, 4));
    // Presence follows the mode, both ways, by name.
    let (mut a, mut b, mut c) = (st0.clone(), cs0.clone(), vec![Vec::new(); 3]);
    let e = layer_mask(&mut a, &mut b, &mut c, None, MODE_H1K3E).unwrap_err();
    assert!(e.starts_with(NAME_MASK_ROOT), "{e}");
    let e = layer_mask(&mut a, &mut b, &mut c, Some([9; 32]), MODE_OPEN).unwrap_err();
    assert!(e.starts_with(NAME_MASK_ROOT), "{e}");
    assert!(layer_mask(&mut a, &mut b, &mut c, None, MODE_OPEN).is_ok() && b.len() == 3);
    // The section reader: mask root right after main_root iff mode 7 (E-9).
    let sec = |mask: Option<[u8; 32]>| FullSection {
        roots: Vec::new(),
        denoms: vec![vec![vec![1, 2]]],
        hfracs: Vec::new(),
        proof: super::tests::empty_layer(),
        opens: Vec::new(),
        c2p: Some(C2pPart { main_root: [1; 32], mask_root: mask, vals: Vec::new(), opening: vec![5; 7] }),
    };
    for mask in [None, Some([9u8; 32])] {
        let mut w = Vec::new();
        put_full_v4(&mut w, &sec(mask));
        let mut r = zkml_verifier::wire::Reader::new(&w[4..]);
        let got = get_full_v4_body_m(&mut r, mask.is_some()).unwrap();
        assert_eq!((r.remaining(), got.c2p.unwrap().mask_root), (0, mask));
        // The other mode reads another layout: it never reads back the same section.
        let mut r = zkml_verifier::wire::Reader::new(&w[4..]);
        let other = get_full_v4_body_m(&mut r, mask.is_none());
        assert!(other.is_err() || r.remaining() != 0 || other.unwrap().c2p.unwrap().mask_root != mask);
    }
}

#[test]
fn the_masked_gather_ds_reads_back_from_its_wire() {
    use crate::proof_wire::ProofWire;
    use crate::resident::reduce::MatmulBtReduceProof;
    use crate::sumcheck_ext::SumcheckExtProof;
    let e = |k: u64| PE::from_base(crate::goldilocks::Goldilocks::from(k));
    let rounds = SumcheckExtProof { round_polys: vec![[e(1), PE::zero(), e(3)], [e(4), PE::zero(), e(6)]] };
    let masked = MatmulBtReduceProof { sumcheck: rounds.clone(), grad_out_final: e(7), w_final: PE::zero(), mu_t: Some(e(9)) };
    let open = MatmulBtReduceProof { sumcheck: rounds, grad_out_final: e(7), w_final: e(8), mu_t: None };
    v4port::force(Some(true));
    msc_ds::begin((1, 128, 1)).unwrap();
    let mut b = Vec::new();
    masked.put(&mut b);
    let mut r = zkml_verifier::wire::Reader::new(&b);
    let got = MatmulBtReduceProof::get(&mut r).unwrap();
    assert_eq!(r.remaining(), 0, "mu_t, the rounds, the activation final, nothing after");
    assert_eq!((got.mu_t, got.grad_out_final, got.w_final, got.sumcheck.round_polys), (masked.mu_t, e(7), PE::zero(), masked.sumcheck.round_polys.clone()));
    msc_ds::clear();
    v4port::force(None);
    let mut b = Vec::new();
    open.put(&mut b);
    let mut r = zkml_verifier::wire::Reader::new(&b);
    let got = MatmulBtReduceProof::get(&mut r).unwrap();
    assert_eq!((r.remaining(), got.mu_t, got.w_final), (0, None, e(8)), "the open layout is unchanged");
}

/// The tamper map of a real private file (box tool): `ZKV2_FILE` names it,
/// `ZKV2_SHAPE` is `S,L` (default 128,1). Prints `TAMPER <name> <offset>`.
#[test]
#[ignore]
fn private_file_tamper_map() {
    let Ok(path) = std::env::var("ZKV2_FILE") else { return };
    let sh = std::env::var("ZKV2_SHAPE").unwrap_or_else(|_| "128,1".into());
    let v: Vec<u32> = sh.split(',').map(|x| x.trim().parse().unwrap()).collect();
    v4port::force(Some(true));
    msc_ds::begin((1, v[0], v[1])).unwrap();
    let (map, missed) = crate::proof_wire::private_v4_tamper_map(&path).unwrap();
    for (n, o) in &map {
        println!("TAMPER {n} {o}");
    }
    for m in &missed {
        println!("MISSED {m}");
    }
    msc_ds::clear();
    v4port::force(None);
    assert!(!map.is_empty(), "no field located");
}

/// E-18 (b)(1), (5), (6): every root field and every opening of the private
/// arms is refused by its exact name (no in-process exception), and an FT
/// multiplicity seam with no registered site is refused at version 4.
#[test]
fn e18_form_c_fields_and_ft_sites_are_refused_by_name() {
    use crate::logup_ftree_verify::{
        verify_ftree_shared_with, verify_ftree_virtual_with, FTreeSharedTableProof, FTreeSideProof, FTreeVirtualProof,
        SharedBlockSides,
    };
    let pcs = LigeroPcs { queries: 8 };
    let empty = || LigeroProofExt::from_wire_parts(Vec::new(), Vec::new());
    let full = || LigeroProofExt::from_wire_parts(vec![PE::one()], Vec::new());
    let side = || FTreeSideProof { root_p: PE::one(), root_q: PE::one(), layers: Vec::new() };
    let name = zkml_verifier::statement_v14::NAME_PORT_LIGERO;
    let mut t = crate::transcript::Transcript::new(b"zkv2-private");
    // The 4 root sites (S1 and S2 screen through root_ok, S3 and S4 inside the seams).
    for site in ["row scales", "logit row"] {
        install();
        v4port::set_in_process(true);
        assert!(!v4port::root_ok(site, &[5; 32]), "{site}: no in-process exception");
        v4port::set_in_process(false);
        assert_eq!(v4drv::refusal().unwrap().why, format!("{name}: root at {site}"));
        uninstall();
    }
    let virt = |root: [u8; 32]| FTreeVirtualProof {
        m_comm: LigeroCommitment::open(root),
        wit: side(),
        tab: side(),
        m_at: PE::one(),
        m_at_proof: empty(),
    };
    let shared = |root: [u8; 32]| FTreeSharedTableProof {
        m_comm: LigeroCommitment::open(root),
        tab: [side(), side()],
        m_at: [PE::one(), PE::one()],
        m_at_proof: [empty(), empty()],
    };
    install();
    let r = verify_ftree_virtual_with(2, 2, &pcs, &mut t, &virt([6; 32]), true, Some(Site::RowscaleMult), |_| {}, |_, _, _| true);
    assert!(r.is_none());
    assert_eq!(v4drv::refusal().unwrap().why, format!("{name}: root at range FT multiplicities"));
    uninstall();
    let (s0, s1) = (side(), side());
    let sides = [SharedBlockSides([&s0, &s1])];
    install();
    let r = verify_ftree_shared_with(2, &[2], &sides, &shared([7; 32]), &pcs, &mut t, true, Some(Site::LimbMult), |_| {}, |_, _, _| true);
    assert!(r.is_none());
    assert_eq!(v4drv::refusal().unwrap().why, format!("{name}: root at shared FT multiplicities"));
    uninstall();
    // (6): a seam with no registered site at version 4.
    for which in ["virtual", "shared"] {
        install();
        let r = if which == "virtual" {
            verify_ftree_virtual_with(2, 2, &pcs, &mut t, &virt([0; 32]), true, None, |_| {}, |_, _, _| true).map(|_| ())
        } else {
            verify_ftree_shared_with(2, &[2], &sides, &shared([0; 32]), &pcs, &mut t, true, None, |_| {}, |_, _, _| true).map(|_| ())
        };
        assert!(r.is_none());
        assert_eq!(v4drv::refusal().unwrap().why, v4port::NAME_FT_FAMILY, "{which}");
        uninstall();
    }
    // The 5 openings: the 2 joined ones and the 3 multiplicity ones.
    let z = |n: usize| pts(8, n).into_iter().map(pe).collect::<Vec<_>>();
    for (which, n) in [(Joined::RowScale, 13), (Joined::LogitRow, 21)] {
        install();
        assert!(!open_joined(&pcs, which, &v4port::placeholder(), &z(n), PE::one(), &full(), n, &mut t));
        assert_eq!(v4drv::refusal().unwrap().why, format!("{name}: opening at {which:?}"));
        uninstall();
    }
    for (site, n) in [(Site::RowscaleMult, 19), (Site::LimbMult, 15)] {
        install();
        v4port::set_in_process(true);
        assert!(!v4port::open(&pcs, site, &LigeroCommitment::open([1; 32]), &z(n), PE::one(), &empty(), n, &mut t));
        v4port::set_in_process(false);
        assert_eq!(v4port::end().unwrap_err(), format!("{name}: root at {site:?}"), "no in-process exception");
        uninstall();
        install();
        assert!(!v4port::open(&pcs, site, &v4port::placeholder(), &z(n), PE::one(), &full(), n, &mut t));
        assert_eq!(v4port::end().unwrap_err(), format!("{name}: opening at {site:?}"));
        uninstall();
    }
}

/// E-18 (b)(4): the port's pad count must equal the E-12 table (4 for the
/// row scales at PE(1, 128, 1), 0 for the logit row), and only with the
/// statement's hiding bit does the port derive it.
#[test]
fn e18_pad_counts_follow_e12_and_the_statement_bit() {
    use crate::committed_logit_row::LogitRowDims;
    install();
    let rs = |hide| crate::committed_rowscale::n_pad_vars(7 + 2, 342, hide);
    assert!(v4drv::pad_check(Joined::RowScale, rs(true)).is_some(), "port {} with hide = true", rs(true));
    assert!(v4drv::pad_check(Joined::LogitRow, LogitRowDims::new(17, 1, 342, true).n_pad_vars).is_some());
    uninstall();
    install();
    // A placeholder bit (hide = false) gives another count: refused by name.
    assert_ne!(rs(false), rs(true));
    assert!(v4drv::pad_check(Joined::RowScale, rs(false)).is_none());
    assert!(v4drv::refusal().unwrap().why.starts_with(NAME_PAD_DIFFER));
    uninstall();
}

/// T-O3 at the private profile (E-18 T7): the schedule of 11.4 (g) after (c2)
/// matches the spec's counts (11.6 (h): 87 linear claims at PE(1, 128, 1),
/// 1,332 at PE(1, 4096, 16)), and a Lambda with 1 claim dropped is refused by
/// name before O_end, whichever producer lost it.
#[test]
fn private_claim_schedule_is_the_specs_and_a_dropped_claim_is_refused() {
    use crate::fasr_next::c2p_verify::{Claim, LinClaim, LinTerm};
    assert_eq!(v4drv::private_schedule(1, 32, 8), (0, 4, 87));
    assert_eq!(v4drv::private_schedule(16, 32, 8), (0, 4, 1332));
    let lin = |k: u64| LinClaim {
        terms: vec![LinTerm { oracle: ORACLE_BOUNDARY, offset: 16 * k, log_size: 4, point: pts(k, 4), coef: GE::ONE }],
        value: GE::ONE,
    };
    let single = |k: u64| Claim { offset: 1 << 19, log_size: 4, point: pts(100 + k, 4), value: GE::ONE };
    for drop in [None, Some("linear"), Some("single")] {
        install();
        v4drv::set_heads(32, 8);
        let n_lin = 87 - usize::from(drop == Some("linear"));
        let n_single = 4 - usize::from(drop == Some("single"));
        v4drv::with(|v| {
            (0..n_lin as u64).try_for_each(|k| v.lin_claim(lin(k)))?;
            (0..n_single as u64).try_for_each(|k| v.claim(ORACLE_BOUNDARY, single(k)))
        })
        .unwrap();
        let mut t = crate::transcript::Transcript::new(b"zkv2-private");
        assert!(v4drv::end(&mut t).is_none(), "no O_end wire in this test");
        let why = v4drv::refusal().unwrap().why;
        println!("ZKV2 T-O3 drop {drop:?}: {why}");
        assert_eq!(why.starts_with(NAME_COUNT_SCHED), drop.is_some(), "{drop:?}: {why}");
        uninstall();
    }
}

/// Diagnosis of a real private file (box tool): layer 0's attention split
/// values, `ZKV2_FILE`, `ZKV2_SHAPE` as in the tamper map.
#[test]
#[ignore]
fn private_file_attention_split_values() {
    let Ok(path) = std::env::var("ZKV2_FILE") else { return };
    let sh = std::env::var("ZKV2_SHAPE").unwrap_or_else(|_| "128,1".into());
    let v: Vec<u32> = sh.split(',').map(|x| x.trim().parse().unwrap()).collect();
    v4port::force(Some(true));
    msc_ds::begin((1, v[0], v[1])).unwrap();
    let (sec, end) = crate::skel::read_section_file(&path).unwrap();
    let _ = sec;
    let (_, sp) = crate::proof_wire::open_proof_file_bounded(&path, Some(end)).unwrap();
    for l in 0..sp.len() {
        let lp = sp.layer(l).unwrap();
        let a = &lp.attn;
        let sum = a.head_ats.iter().fold(PE::zero(), |s, &x| s + x);
        let zeros = a.head_ats.iter().filter(|x| x.is_zero()).count();
        println!("LAYER {l} attn_at {:?}", a.attn_at);
        println!("LAYER {l} sum_head_ats {:?} equal {} heads {} zero_heads {}", sum, sum == a.attn_at, a.head_ats.len(), zeros);
        println!("LAYER {l} m_at {:?}", lp.mlp.m_at);
        for (h, x) in a.head_ats.iter().enumerate().take(4) {
            println!("LAYER {l} head {h} {:?}", x);
        }
    }
    msc_ds::clear();
    v4port::force(None);
}

/// E-18 form C against form A (fresh check Y1): at version 4 the 4 root
/// sites absorb no root byte. Each site's transcript equals a hand-built one
/// without the root; the form-A transcript (32 zero bytes added) differs.
#[test]
fn e18_form_c_absorbs_no_root_byte_at_the_4_sites() {
    use crate::committed_rowscale::{absorb_row_scale_link, ROWSCALE_TAG};
    use crate::goldilocks::challenge_goldilocks2;
    use crate::logup_ftree_verify::{
        verify_ftree_shared_with, verify_ftree_virtual_with, FTreeSharedTableProof, FTreeSideProof, FTreeVirtualProof,
        SharedBlockSides,
    };
    use crate::resident::head::sound::{absorb_output_claim_fields, absorb_output_claim_root, OutputClaim};
    use crate::transcript::Transcript;
    let new = || Transcript::new(b"zkv2-e18-c");
    let zero = LigeroCommitment::with_hiding([0; 32], true);
    v4port::force(Some(true));
    // S1: TAG ++ u64 rows, no root.
    let (mut got, mut c, mut a) = (new(), new(), new());
    absorb_row_scale_link(&mut got, 128, &zero);
    c.absorb_bytes(ROWSCALE_TAG);
    c.absorb_u64s(&[128]);
    a.absorb_bytes(ROWSCALE_TAG);
    a.absorb_u64s(&[128]);
    a.absorb_bytes(&[0; 32]);
    assert_eq!(got.digest(), c.digest(), "S1 form C");
    assert_ne!(got.digest(), a.digest(), "S1 form A differs (positive control)");
    // S2: the fields, then nothing; the root form adds 32 bytes.
    let out = OutputClaim::single(127, 5);
    let (rf, mx) = (vec![crate::goldilocks::Goldilocks::from(3u64)], vec![crate::goldilocks::Goldilocks::from(9u64)]);
    let (mut got, mut a, mut a2) = (new(), new(), new());
    absorb_output_claim_fields(&mut got, &out, &rf, &mx);
    absorb_output_claim_root(&mut a, &out, &rf, &mx, &zero);
    absorb_output_claim_fields(&mut a2, &out, &rf, &mx);
    a2.absorb_bytes(&[0; 32]);
    assert_eq!(a.digest(), a2.digest(), "the root form is the fields plus 32 bytes");
    assert_ne!(got.digest(), a.digest(), "S2 form A differs (positive control)");
    // S3 and S4: the seam absorbs the table, no root, then squeezes alpha; a
    // zero root_q ends it right after that squeeze.
    let pcs = LigeroPcs { queries: 8 };
    let empty = || LigeroProofExt::from_wire_parts(Vec::new(), Vec::new());
    let side = |q: PE| FTreeSideProof { root_p: PE::one(), root_q: q, layers: Vec::new() };
    let tag = |t: &mut Transcript| t.absorb_bytes(b"zkv2-e18-table");
    let virt = FTreeVirtualProof {
        m_comm: LigeroCommitment::open([0; 32]),
        wit: side(PE::zero()),
        tab: side(PE::one()),
        m_at: PE::one(),
        m_at_proof: empty(),
    };
    let (mut got, mut c, mut a) = (new(), new(), new());
    assert!(verify_ftree_virtual_with(2, 2, &pcs, &mut got, &virt, true, Some(Site::RowscaleMult), tag, |_, _, _| true).is_none());
    tag(&mut c);
    challenge_goldilocks2(&mut c);
    tag(&mut a);
    a.absorb_bytes(&[0; 32]);
    challenge_goldilocks2(&mut a);
    assert_eq!(got.digest(), c.digest(), "S3 form C");
    assert_ne!(got.digest(), a.digest(), "S3 form A differs (positive control)");
    let shared = FTreeSharedTableProof {
        m_comm: LigeroCommitment::open([0; 32]),
        tab: [side(PE::zero()), side(PE::zero())],
        m_at: [PE::one(), PE::one()],
        m_at_proof: [empty(), empty()],
    };
    let (s0, s1) = (side(PE::one()), side(PE::one()));
    let sides = [SharedBlockSides([&s0, &s1])];
    let (mut got, mut c, mut a) = (new(), new(), new());
    assert!(verify_ftree_shared_with(2, &[2], &sides, &shared, &pcs, &mut got, true, Some(Site::LimbMult), tag, |_, _, _| true).is_none());
    tag(&mut c);
    challenge_goldilocks2(&mut c);
    tag(&mut a);
    a.absorb_bytes(&[0; 32]);
    challenge_goldilocks2(&mut a);
    assert_eq!(got.digest(), c.digest(), "S4 form C");
    assert_ne!(got.digest(), a.digest(), "S4 form A differs (positive control)");
    v4port::force(None);
}

/// E-18 T8 on the 3 mode-7 layouts (fresh check Y3): the statement sets
/// the hide bits, the port derives the E-12 pad counts from them, and a
/// hide = false derivation is refused by name where it differs.
#[test]
fn e18_t8_pad_counts_on_the_3_private_layouts() {
    use crate::committed_logit_row::LogitRowDims;
    use crate::committed_rowscale::{n_pad_vars, n_slot_vars};
    for (shape, want_rs) in [((1u32, 128u32, 1u32), 4usize), ((1, 128, 16), 0), ((1, 4096, 16), 0)] {
        let st = stmt(shape, 1, MODE_H1K3E, None);
        assert!(st.hiding.x0() && st.hiding.weights(), "{shape:?}: 0x07 sets X0 and WEIGHTS");
        let wires = vec![vec![]; shape.2 as usize];
        let sec = put_f6(&f6_of(&st, wires, [0; 32], [8; 32], Some([6; 32]), vec![]));
        let ls = shape.1.trailing_zeros() as usize;
        let rs = |hide| n_pad_vars(ls + n_slot_vars(shape.2 as usize), 342, hide);
        let lg = |hide| LogitRowDims::new(17, 1, 342, hide).n_pad_vars;
        assert_eq!((rs(st.hiding.x0()), lg(st.hiding.weights())), (want_rs, 0), "{shape:?}: E-12");
        let v = V4Verifier::new(st.clone(), &sec, Doors::TestShapes).unwrap();
        v4port::force(Some(true));
        v4drv::install(v);
        assert!(v4drv::pad_check(Joined::RowScale, rs(st.hiding.x0())).is_some(), "{shape:?}");
        assert!(v4drv::pad_check(Joined::LogitRow, lg(st.hiding.weights())).is_some(), "{shape:?}");
        if rs(false) != want_rs {
            assert!(v4drv::pad_check(Joined::RowScale, rs(false)).is_none());
            assert!(v4drv::refusal().unwrap().why.starts_with(NAME_PAD_DIFFER), "{shape:?}");
        }
        uninstall();
    }
}

/// T-O3 both ways (fresh check Y4): an extra claim and a claim moved
/// between the single and linear lists are refused by name too.
#[test]
fn private_claim_schedule_refuses_an_extra_or_a_moved_claim() {
    use crate::fasr_next::c2p_verify::{Claim, LinClaim, LinTerm};
    let lin = |k: u64| LinClaim {
        terms: vec![LinTerm { oracle: ORACLE_BOUNDARY, offset: 16 * k, log_size: 4, point: pts(k, 4), coef: GE::ONE }],
        value: GE::ONE,
    };
    let single = |k: u64| Claim { offset: 1 << 19, log_size: 4, point: pts(100 + k, 4), value: GE::ONE };
    for (what, n_lin, n_single) in [("extra linear", 88u64, 4u64), ("extra single", 87, 5), ("moved", 86, 5)] {
        install();
        v4drv::set_heads(32, 8);
        v4drv::with(|v| {
            (0..n_lin).try_for_each(|k| v.lin_claim(lin(k)))?;
            (0..n_single).try_for_each(|k| v.claim(ORACLE_BOUNDARY, single(k)))
        })
        .unwrap();
        let mut t = crate::transcript::Transcript::new(b"zkv2-private");
        assert!(v4drv::end(&mut t).is_none());
        let why = v4drv::refusal().unwrap().why;
        println!("ZKV2 T-O3 {what}: {why}");
        assert!(why.starts_with(NAME_COUNT_SCHED), "{what}: {why}");
        uninstall();
    }
}

/// The activation class at version 4 (2nd check focus): a private file whose
/// layer path is not the new-design path with mode 7 and MSC is refused by
/// name; below version 4 the old unnamed screen stands; the open case passes.
#[test]
fn activation_class_off_the_v4_private_path_is_refused_by_name() {
    use super::{activation_class, activation_class_at, v4_private_path, NAME_V4_PRIVATE_PATH};
    // The seam: every input explicit.
    let all = [true; 4];
    assert_eq!(activation_class_at(true, false, false, all), Err(None), "below v4: the old screen");
    assert_eq!(activation_class_at(true, false, true, all), Ok(()), "ACCEPT control: the v4 private path");
    assert_eq!(activation_class_at(true, true, true, [false; 4]), Ok(()), "the shared-alpha arm");
    assert_eq!(activation_class_at(false, false, true, [false; 4]), Ok(()), "open activations need nothing");
    for k in 0..4 {
        let mut p = all;
        p[k] = false;
        let why = activation_class_at(true, false, true, p).unwrap_err().expect("named");
        assert!(why.starts_with(NAME_V4_PRIVATE_PATH), "{why}");
        println!("ZKV2 activation class, part {k} off: {why}");
    }
    // The process wrapper: this test process has no MSC and no mode 7.
    v4port::force(Some(true));
    msc_ds::clear();
    assert!(!v4_private_path());
    assert!(activation_class(true, false).unwrap_err().expect("named").contains("MSC"));
    v4port::force(Some(false));
    assert_eq!(activation_class(true, false), Err(None));
    v4port::force(None);
}

/// A private-weights statement at version 4 without the ACTIVATIONS bit
/// (policy 0x03) never reaches the attention half: the statement screen
/// refuses the byte by name (the all-256 sweep is
/// tests::policy_byte_other_than_00_and_07_is_refused_by_name).
#[test]
fn private_weights_without_the_activations_bit_is_refused_at_the_entry() {
    let mut st = stmt((1, 128, 1), 1, MODE_H1K3E, None);
    st.hiding = zkml_verifier::sound_inference::HidingPolicy(0x03);
    let sec = put_f6(&f6_of(&st, vec![vec![]], [0; 32], [8; 32], Some([6; 32]), vec![]));
    let e = V4Verifier::new(st, &sec, Doors::TestShapes).err().expect("refused");
    println!("ZKV2 policy 0x03 at v4: {}", e.line());
    assert_eq!(e.site, V4Site::Statement);
    assert!(e.why.contains("hiding policy not allowed at statement version 4"), "{}", e.why);
}

/// T8 negative controls on the 3 private layouts (2nd check Y3): a pad count
/// off by 1 is refused by name everywhere, and the stand-in carries the bit.
#[test]
fn e18_t8_negative_controls_and_stand_in_bits() {
    for (shape, want_rs) in [((1u32, 128u32, 1u32), 4usize), ((1, 128, 16), 0), ((1, 4096, 16), 0)] {
        let st = stmt(shape, 1, MODE_H1K3E, None);
        let sec = put_f6(&f6_of(&st, vec![vec![]; shape.2 as usize], [0; 32], [8; 32], Some([6; 32]), vec![]));
        for (which, bad) in [(Joined::RowScale, want_rs + 1), (Joined::LogitRow, 1)] {
            let v = V4Verifier::new(st.clone(), &sec, Doors::TestShapes).unwrap();
            v4port::force(Some(true));
            v4drv::install(v);
            assert!(v4drv::pad_check(which, bad).is_none(), "{shape:?} {which:?}");
            assert!(v4drv::refusal().unwrap().why.starts_with(NAME_PAD_DIFFER));
            uninstall();
        }
        assert!(v4port::stand_in(st.hiding.x0()).hide && v4port::stand_in(st.hiding.weights()).hide, "{shape:?}");
    }
    assert!(!v4port::stand_in(false).hide && v4port::stand_in(false).root == [0; 32]);
}

/// The B1 stub at mlp.h binds every field: the exhibit join's final was the
/// one byte range the verifier never read (a flipped byte verified).
#[test]
fn b1_stub_refuses_every_nonzero_field() {
    use crate::resident::mlp::sound::{b1_stub_ok, HCommittedProof};
    use crate::resident::reduce::{BatchClaimsProof, CastReduceProof, RowscaleReduceProof};
    use crate::sumcheck_ext::SumcheckExtProof;
    let stub = || HCommittedProof {
        fracs: Vec::new(),
        exhibit: Vec::new(),
        odd: (0, 0, false, 0),
        exhibit_join: BatchClaimsProof { sumcheck: SumcheckExtProof { round_polys: Vec::new() }, f_final: PE::zero(), masked: None },
        down: RowscaleReduceProof::stub(),
        up: RowscaleReduceProof::stub(),
    };
    let skip = CastReduceProof::<crate::fp8::Fp8>::skipped();
    assert!(b1_stub_ok(&stub(), &skip), "the honest stub");
    let mut bad: Vec<(&str, HCommittedProof)> = Vec::new();
    let mut h = stub();
    h.exhibit_join.f_final = PE::one();
    bad.push(("exhibit_join.f_final", h));
    let mut h = stub();
    h.fracs = vec![1];
    bad.push(("fracs", h));
    let mut h = stub();
    h.odd.3 = 1;
    bad.push(("odd", h));
    let mut h = stub();
    h.down.u_final = PE::one();
    bad.push(("down.u_final", h));
    let mut h = stub();
    h.up.x_final = PE::one();
    bad.push(("up.x_final", h));
    let tail = || crate::resident::reduce::masked_port::MaskedPort { mu_t: PE::one(), rounds: Vec::new(), finals: Vec::new() };
    let mut h = stub();
    h.exhibit_join.masked = Some(tail());
    bad.push(("exhibit_join.masked", h));
    let mut h = stub();
    h.down.masked = Some(tail());
    bad.push(("down.masked", h));
    let mut h = stub();
    h.up.masked = Some(tail());
    bad.push(("up.masked", h));
    for (n, h) in &bad {
        assert!(!b1_stub_ok(h, &skip), "{n}: a nonzero stub field is refused");
    }
    assert_eq!(bad.len(), 8);
}

/// The test seam of the composed run (task 1b): bit k of the mask turns part k
/// off, and only off. Pure: no process state, so no other test is disturbed.
#[test]
fn parts_seam_turns_each_part_off() {
    use super::parts_off;
    for k in 0..4 {
        let p = parts_off(1 << k, [true; 4]);
        assert!(!p[k], "part {k}");
        assert_eq!(p.iter().filter(|&&x| x).count(), 3, "only part {k} goes off");
        assert_eq!(parts_off(1 << k, [false; 4]), [false; 4], "never turns a part on");
    }
    assert_eq!(parts_off(15, [true; 4]), [false; 4]);
    assert_eq!(parts_off(0, [true; 4]), [true; 4]);
}
