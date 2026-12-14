//! Non-wire statement and model-binding forgery tests for Lock (5) prep:
//! FS-1 (y-flip with sync_c mutant), FS-2/R07 (OrderGuard on self-consistent
//! late-P2 proofs with disabled-guard control), and CC-32 (v4 open model-root
//! binding vs mode-7 boundary). Zero wire or golden change.

use super::*;
use crate::fasr_next::c2p_verify::verify::{FIELD_GF3, MODE_H1K3E, MODE_OPEN};
use crate::fasr_next::cast_exact::{LayerProof, LayerStmt, LayerV, Unit, c2p_main_frame_id};
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag};
use crate::fasr_next::harness::exp_tests::exp_claims;
use crate::fasr_next::site::{Site, clear_reject, last_reject};
use crate::fasr_next::tags::GLOBAL_STATEMENT;
use crate::goldilocks::Goldilocks;
use crate::hash_pcs::LigeroCommitment;
use crate::resident::head::sound::{
    HeadDims, OutputClaim, absorb_output_claim, absorb_token_ids, response_argmax_is, seed_head_transcript,
};
use crate::skel::full::{C2pPart, FULL_LABEL, FullSection, param_digest, sync_c, sync_t};
use crate::skel::v4v::{
    Doors, F6, NAME_BOUNDARY_ROOT, NAME_NO_PIN, NAME_ROOT_ORDER, NAME_ROOTS_FIRST, NAME_RS_UNBOUND,
    NAME_WEIGHT_HASH, Refused, V4Site, V4Stmt, V4Verifier, put_f6,
};
use crate::transcript::Transcript;
use zkml_verifier::sound_inference::HidingPolicy;
use zkml_verifier::statement_v13::{
    GRID_OCP448, LD_C2P, LD_FULL, LayerDesign, StatementBlock13, StatementVersion, TIE_EVEN,
};
use zkml_verifier::statement_v14::{NAME_MODEL_ROOT, STMT_V14};

const PORT_LABEL: &[u8] = b"zkml/sound-inference/v1";

fn sb13_base(hidden: bool) -> StatementBlock13 {
    StatementBlock13 {
        fp8_grid: GRID_OCP448,
        fp8_tie: TIE_EVEN,
        rope_theta: 500_000.0,
        llama3: Some((32.0, 1.0, 4.0, 8192)),
        weights_sha256: if hidden { [0; 32] } else { [1; 32] },
        tokenizer_sha256: [2; 32],
        chat_template_sha256: [3; 32],
        date_string: b"26 Jul 2024".to_vec(),
        rope_table_digest: [4; 32],
        silu_table_digest: [5; 32],
    }
}

fn v4_stmt(version: u8, mode: u8, model_root: Option<[u8; 32]>, boundary_root: Option<[u8; 32]>) -> V4Stmt {
    let hidden = mode == MODE_H1K3E;
    V4Stmt {
        sv: StatementVersion {
            stmt_version: version,
            field_id: FIELD_GF3,
            sb13: Some(sb13_base(hidden)),
            n_g: Some(1),
        },
        design: Some(LayerDesign(LD_FULL | LD_C2P)),
        shape: (1, 128, 1),
        mode,
        hiding: HidingPolicy(if hidden { 0x07 } else { 0 }),
        token_ids: true,
        model_root,
        boundary_root,
        pins: None,
    }
}

fn empty_f6_bytes(st: &V4Stmt, model_root: [u8; 32], boundary_root: [u8; 32]) -> Vec<u8> {
    let lp = LayerProof {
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
    let entry = FullSection {
        roots: Vec::new(),
        denoms: vec![vec![vec![1, 2, 3]]],
        hfracs: Vec::new(),
        proof: lp,
        opens: Vec::new(),
        c2p: Some(C2pPart {
            main_root: [0; 32],
            mask_root: (st.mode == MODE_H1K3E).then_some([6; 32]),
            vals: Vec::new(),
            opening: Vec::new(),
        }),
    };
    put_f6(&F6 {
        n_g: st.n_g(),
        entries: vec![entry],
        model_root,
        boundary_root,
        mask_root: (st.mode == MODE_H1K3E).then_some([6; 32]),
        end_wire: Vec::new(),
    })
}

fn rs_vecs_open(s: u32, l: u32) -> (Vec<Goldilocks>, Vec<Vec<Goldilocks>>, Vec<Vec<Goldilocks>>) {
    let one = |slot: u32| -> Vec<Goldilocks> {
        (0..s)
            .map(|i| Goldilocks::from(u64::from(1 + (i * 7 + slot * 13) % 97)) * crate::wide::pow2::<Goldilocks>(-6))
            .collect()
    };
    (one(0), (0..l).map(|j| one(1 + 2 * j)).collect(), (0..l).map(|j| one(2 + 2 * j)).collect())
}

struct LayerFixture {
    st: LayerStmt,
    wits: Vec<CastWitness>,
    rws: Vec<ReqWitness>,
    ew: ExpWitness,
    cl: Vec<CastClaim<Gl3>>,
    rcl: Vec<CastClaim<Gl3>>,
    ecl: Vec<CastClaim<Gl3>>,
}

fn layer_fixture(c2p: bool) -> LayerFixture {
    let mut f = super::c2p::full_layer();
    f.st.layer = 0;
    f.st.c2p = c2p;
    let ex = f.st.exp.as_ref().expect("full_layer has exp");
    let cl = claims_for::<Gl3>(&f.st, &f.wits);
    let rcl = req_claims_for::<Gl3>(&f.st, &f.rws);
    let ecl = exp_claims::<Gl3>(ex, &f.ew);
    LayerFixture { st: f.st, wits: f.wits, rws: f.rws, ew: f.ew, cl, rcl, ecl }
}

fn run_layer_units<F: FsChain>(
    mut lv: LayerV<'_, Gl3, F>,
    lf: &LayerFixture,
    oracle: &mut Oracle,
) -> Option<()> {
    for u in lf.st.units() {
        match u {
            Unit::Cast(i) => {
                lv.cast(i, &lf.cl[i], oracle)?;
            }
            Unit::Req(h) => {
                lv.req(h, &lf.rcl[h], oracle)?;
            }
            Unit::Exp(h) => {
                let mut noop = |_: usize, _: &EvalClaim<Gl3>, _: &mut dyn FsChain| Some(());
                lv.exp_head(h, &lf.ecl[h], oracle, &mut noop)?;
            }
        }
    }
    lv.finish(oracle).map(|_| ())
}

fn seed_layer_chain(t: &Transcript, st: &LayerStmt, sb14: &[u8]) -> Blake3Chain {
    let pd = param_digest(&t.digest(), st);
    let mut c = Blake3Chain::new_versioned(u32::from(STMT_V14), FULL_LABEL, st.policy, Gl3::FIELD_ID, &pd);
    c.absorb(GLOBAL_STATEMENT, sb14);
    c
}

fn run_v4_prefix(st: &V4Stmt, sec: &[u8], doors: Doors) -> Result<(V4Verifier, Transcript), Refused> {
    let mut v = V4Verifier::new(st.clone(), sec, doors)?;
    let mut t = Transcript::new(PORT_LABEL);
    v.absorb_sb14(&mut t)?;
    v.absorb_mr14(&mut t)?;
    v.absorb_br14(&mut t)?;
    let (_, rows, layers) = st.shape;
    let (f, a, m) = if v.rs_open() {
        rs_vecs_open(rows, layers)
    } else {
        (Vec::new(), vec![Vec::new(); layers as usize], vec![Vec::new(); layers as usize])
    };
    v.absorb_rs14(&mut t, &f, &a, &m)?;
    v.challenge_ok()?;
    Ok((v, t))
}

/// FS-1 (a): changing only the claimed output `y` in the auditor-held statement
/// is refused by the head argmax tie and diverges `C_l` via `sync_c`, refusing
/// reuse of the honest v4 layer proof at GF(p^3). Positive control: omitting
/// `sync_c` allows the honest layer proof to verify under the flipped `y`.
#[test]
fn fs1_y_flip_refuses_head_and_diverges_layer_chain_with_sync_c_control() {
    let mr = [9u8; 32];
    let br = [8u8; 32];
    let v4 = v4_stmt(STMT_V14, MODE_OPEN, Some(mr), Some(br));
    let sec = empty_f6_bytes(&v4, mr, br);
    let (_, t_prefix) = run_v4_prefix(&v4, &sec, Doors::Record).expect("honest v4 prefix");
    let sb14 = v4.sb14();

    let lf = layer_fixture(true);
    let mut ph = phase1_x(&lf.st, &lf.wits, &lf.rws, Some(&lf.ew));

    // Small honest head statement: 4-token vocab, unique argmax at token 2.
    let dims = HeadDims { n_s_vars: 2, n_model_vars: 2, n_vocab_vars: 2 };
    let comm = LigeroCommitment::open([3u8; 32]);
    let ids = vec![0usize, 1, 2, 3];
    let rf_out = vec![Goldilocks::from(1u64)];
    let logit_rows: Vec<Goldilocks> = [10u64, 25, 90, 40].into_iter().map(Goldilocks::from).collect();
    let out_honest = OutputClaim::single(3, 2);
    let out_flipped = OutputClaim::single(3, 1);

    // Prover: P2 -> sync_t -> head absorb(out_honest) -> sync_c -> prove layer.
    let (_, mut t_p) = run_v4_prefix(&v4, &sec, Doors::Record).expect("prover v4 prefix");
    let mut c_p = seed_layer_chain(&t_p, &lf.st, &sb14);
    absorb_p2(&lf.st, &ph, &mut c_p);
    sync_t(&mut t_p, &c_p.digest());
    seed_head_transcript(&mut t_p, dims, &[&comm]);
    absorb_token_ids(&mut t_p, &ids);
    absorb_output_claim(&mut t_p, &out_honest, &rf_out, &logit_rows);
    sync_c(&mut c_p, &t_p);
    let mut nohook = |_: BodyEvent<'_, Gl3>, _: &mut dyn FsChain| {};
    let proof = prove_layer_hooked(
        &lf.st, &mut ph, &lf.wits, &lf.rws, Some(&lf.ew), &lf.cl, &lf.rcl, &lf.ecl, Cheat::default(), &mut c_p, &mut nohook,
    );

    let run_verifier = |out: &OutputClaim, do_sync_c: bool| -> (bool, [u8; 32], [u8; 32], Result<(), Option<Site>>) {
        let (_, mut t_v) = run_v4_prefix(&v4, &sec, Doors::Record).expect("verifier v4 prefix");
        let mut c_v = seed_layer_chain(&t_v, &lf.st, &sb14);
        let mut oracle = ph.oracle.clone();
        clear_reject();
        let mut lp2 = LayerV::<Gl3, _>::p2(&lf.st, &mut c_v, &mut |g| absorb_p2_skip(&lf.st, &ph, &[], g)).expect("P2");
        sync_t(&mut t_v, &lp2.chain().digest());
        seed_head_transcript(&mut t_v, dims, &[&comm]);
        absorb_token_ids(&mut t_v, &ids);
        absorb_output_claim(&mut t_v, out, &rf_out, &logit_rows);
        let head_ok = response_argmax_is(&logit_rows, &rf_out, 0, 0, out, dims.n_vocab_vars);
        let t_dig = t_v.digest();
        if do_sync_c {
            sync_c(lp2.chain(), &t_v);
        }
        let c_dig = lp2.chain().digest();
        let layer_res = (|| {
            let lv = lp2.begin(&proof)?;
            run_layer_units(lv, &lf, &mut oracle)
        })();
        let verdict = match layer_res {
            Some(()) => Ok(()),
            None => Err(last_reject()),
        };
        (head_ok, t_dig, c_dig, verdict)
    };

    // 1. Honest twin accepts both head and layer.
    let (h_ok, t_hon, c_hon, l_hon) = run_verifier(&out_honest, true);
    assert!(h_ok, "FS-1 honest head argmax must accept");
    assert_eq!(l_hon, Ok(()), "FS-1 honest layer proof must accept");

    // 2. y-flip forgery: head refuses, t and C_l diverge, layer refuses.
    let (h_flip, t_flip, c_flip, l_flip) = run_verifier(&out_flipped, true);
    assert!(!h_flip, "FS-1 y-flip must be refused by head argmax tie");
    assert_ne!(t_flip, t_hon, "FS-1 y-flip must move t digest");
    assert_ne!(c_flip, c_hon, "FS-1 y-flip must move C_l digest through sync_c");
    assert!(matches!(l_flip, Err(Some(_))), "FS-1 reused layer proof under flipped y must refuse by site: {l_flip:?}");

    // 3. Control (M-FS1): drop sync_c -> C_l ignores y and accepts reuse.
    let (_, t_ctl, c_ctl_hon, l_ctl_hon) = run_verifier(&out_honest, false);
    let (h_ctl_flip, t_ctl_flip, c_ctl_flip, l_ctl_flip) = run_verifier(&out_flipped, false);
    assert!(!h_ctl_flip && t_ctl != t_ctl_flip);
    assert_eq!(c_ctl_flip, c_ctl_hon, "CONTROL: without sync_c, C_l does not see y");
    assert_eq!(l_ctl_hon, l_ctl_flip, "CONTROL: without sync_c, flipped y matches honest layer verdict");
    // Build a no-sync_c proof; verify flipped y accepts when sync_c is omitted.
    let mut c_ns = seed_layer_chain(&t_prefix, &lf.st, &sb14);
    absorb_p2(&lf.st, &ph, &mut c_ns);
    let proof_ns = prove_layer_hooked(
        &lf.st, &mut ph, &lf.wits, &lf.rws, Some(&lf.ew), &lf.cl, &lf.rcl, &lf.ecl, Cheat::default(), &mut c_ns, &mut nohook,
    );
    let mut c_ns_v = seed_layer_chain(&t_prefix, &lf.st, &sb14);
    let mut orc_ns = ph.oracle.clone();
    let lp2_ns = LayerV::<Gl3, _>::p2(&lf.st, &mut c_ns_v, &mut |g| absorb_p2_skip(&lf.st, &ph, &[], g)).expect("P2");
    let lv_ns = lp2_ns.begin(&proof_ns).expect("CONTROL: no-sync_c prologue accepts");
    assert!(run_layer_units(lv_ns, &lf, &mut orc_ns).is_some(), "CONTROL: without sync_c the layer proof is y-independent");

    // 4. Wiring check: skel/full.rs calls sync_c before lp2.begin_shared.
    let full_src = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/skel/full.rs"))
        .expect("read skel/full.rs");
    let check_sync = |s: &str| {
        let Some(a) = s.find("sync_c(lp2.chain(), t);") else { return false };
        let Some(b) = s.find("lp2.begin_shared(") else { return false };
        a < b
    };
    assert!(check_sync(&full_src), "skel/full.rs must call sync_c(lp2.chain(), t) before lp2.begin_shared");
    let mut_src = full_src.replacen("sync_c(lp2.chain(), t);", "// sync_c removed", 1);
    assert!(!check_sync(&mut_src), "CONTROL: removed sync_c must fail wiring check");
    println!("LOCK5_FS1_PASS honest=ACCEPT y_flip_head=REFUSED y_flip_layer={l_flip:?} sync_c_control=CAUGHT");
}

/// FS-2 (a) / FPCOVER R07: a self-consistent malicious proof omitting a P2
/// root before the first squeeze `rg/mu` is refused at `Site::TranscriptOrder`
/// by `OrderGuard` (`LayerV::p2`); `LayerV::begin` accepts the same proof.
#[test]
fn fs2_r07_order_guard_refuses_late_p2_root_on_self_consistent_v4_proof_with_disabled_control() {
    let mut arms_tested = 0usize;
    let mut controls_accepted = 0usize;

    for c2p in [true, false] {
        let lf = layer_fixture(c2p);
        let mut ph_hon = phase1_x(&lf.st, &lf.wits, &lf.rws, Some(&lf.ew));
        let mut ph_bad = phase1_x(&lf.st, &lf.wits, &lf.rws, Some(&lf.ew));

        // 1. Honest twin passes LayerV::p2 -> begin -> units -> finish at Gl3.
        let mut pch = chain_for(Gl3::FIELD_ID, lf.st.policy);
        absorb_p2(&lf.st, &ph_hon, &mut pch);
        let mut nohook = |_: BodyEvent<'_, Gl3>, _: &mut dyn FsChain| {};
        let honest_pr = prove_layer_hooked(
            &lf.st, &mut ph_hon, &lf.wits, &lf.rws, Some(&lf.ew), &lf.cl, &lf.rcl, &lf.ecl, Cheat::default(), &mut pch, &mut nohook,
        );
        // 2. Late-root forgery: omit 1 required P2 root before rg/mu.
        let omitted_id = if c2p {
            c2p_main_frame_id(lf.st.layer).expect("C2' main id")
        } else {
            ph_bad.roots[0].0
        };
        let mut bad_pch = chain_for(Gl3::FIELD_ID, lf.st.policy);
        absorb_p2_skip(&lf.st, &ph_bad, &[omitted_id], &mut bad_pch);
        let forged_pr = prove_layer_hooked(
            &lf.st, &mut ph_bad, &lf.wits, &lf.rws, Some(&lf.ew), &lf.cl, &lf.rcl, &lf.ecl, Cheat::default(), &mut bad_pch, &mut nohook,
        );

        let verify_with_p2 = |ph: &Phase1, pr: &LayerProof<Gl3>, skip: &[u32]| -> Result<(), Option<Site>> {
            let mut vch = chain_for(Gl3::FIELD_ID, lf.st.policy);
            let mut orc = ph.oracle.clone();
            clear_reject();
            let out = (|| {
                let lp2 = LayerV::<Gl3, _>::p2(&lf.st, &mut vch, &mut |g| absorb_p2_skip(&lf.st, ph, skip, g))?;
                let lv = lp2.begin(pr)?;
                run_layer_units(lv, &lf, &mut orc)
            })();
            match out {
                Some(()) => Ok(()),
                None => Err(last_reject()),
            }
        };
        assert_eq!(verify_with_p2(&ph_hon, &honest_pr, &[]), Ok(()), "FS-2 honest arm c2p={c2p} must accept");

        // OrderGuard P2 active (LayerV::p2) refuses at TranscriptOrder.
        let guarded = verify_with_p2(&ph_bad, &forged_pr, &[omitted_id]);
        assert_eq!(
            guarded,
            Err(Some(Site::TranscriptOrder)),
            "FS-2/R07 late P2 root (c2p={c2p}, id={omitted_id}) must refuse at TranscriptOrder"
        );
        arms_tested += 1;

        // 3. Control: disable P2 OrderGuard (LayerV::begin); forgery accepts.
        let mut ctl_vch = chain_for(Gl3::FIELD_ID, lf.st.policy);
        absorb_p2_skip(&lf.st, &ph_bad, &[omitted_id], &mut ctl_vch);
        let mut ctl_orc = ph_bad.oracle.clone();
        clear_reject();
        let unguarded = (|| {
            let lv = LayerV::<Gl3, _>::begin(&lf.st, &forged_pr, &mut ctl_vch)?;
            run_layer_units(lv, &lf, &mut ctl_orc)
        })();
        assert!(
            unguarded.is_some(),
            "CONTROL (c2p={c2p}): with P2 OrderGuard disabled, self-consistent late-root proof must ACCEPT"
        );
        controls_accepted += 1;
    }

    // 4. Wiring check: skel/full.rs routes both P2 paths via p2_shared.
    let full_src = std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("src/skel/full.rs"))
        .expect("read skel/full.rs");
    let p2_sites = full_src.matches("LayerV::<E, SharedChain>::p2_shared(").count();
    assert_eq!(p2_sites, 2, "skel/full.rs v_p2 must guard both C2' and Smax P2 paths via LayerV::p2_shared");
    let cut = full_src.replacen("LayerV::<E, SharedChain>::p2_shared(", "LayerV::begin_unguarded(", 1);
    assert_ne!(cut.matches("LayerV::<E, SharedChain>::p2_shared(").count(), 2, "CONTROL: cut wiring must fail");
    assert_eq!((arms_tested, controls_accepted), (2, 2));
    println!("LOCK5_FS2_R07_PASS arms={arms_tested} guarded=TranscriptOrder unguarded_controls={controls_accepted}");
}

/// CC-32 non-wire model-binding boundary at statement version 4:
/// - Open mode (0): pins `model_root` and `boundary_root`, refuses swaps by
///   name (`NAME_MODEL_ROOT`, `NAME_BOUNDARY_ROOT`), requires `NAME_NO_PIN`.
/// - Private mode 7: refuses nonzero `weights_sha256` (`NAME_WEIGHT_HASH`),
///   accepts distinct `model_root` values under 1 statement (CC-32 boundary),
///   while `absorb_mr14` binds each proof's root into `t` and `C_l`.
#[test]
fn cc32_v4_model_root_binding_open_refuses_swap_and_mode7_boundary_documented() {
    let mr_a = [0x11u8; 32];
    let mr_b = [0x22u8; 32];
    let br_a = [0x33u8; 32];
    let br_b = [0x44u8; 32];

    // 1. Open v4: honest pinned model_root & boundary_root accepted.
    let st_open = v4_stmt(STMT_V14, MODE_OPEN, Some(mr_a), Some(br_a));
    let sec_a = empty_f6_bytes(&st_open, mr_a, br_a);
    let (_, t_open_a) = run_v4_prefix(&st_open, &sec_a, Doors::Record).expect("open honest must accept");

    // 2. Open v4 forgery: swapped model_root refused by NAME_MODEL_ROOT.
    let sec_swap_m = empty_f6_bytes(&st_open, mr_b, br_a);
    let err_m = V4Verifier::new(st_open.clone(), &sec_swap_m, Doors::Record)
        .err()
        .expect("open model_root swap must be refused");
    assert_eq!(err_m.site, V4Site::Statement);
    assert_eq!(err_m.why, NAME_MODEL_ROOT);

    // 3. Open v4 forgery: swapped boundary_root refused by NAME_BOUNDARY_ROOT.
    let sec_swap_b = empty_f6_bytes(&st_open, mr_a, br_b);
    let err_b = V4Verifier::new(st_open.clone(), &sec_swap_b, Doors::Record)
        .err()
        .expect("open boundary_root swap must be refused");
    assert_eq!(err_b.site, V4Site::Statement);
    assert_eq!(err_b.why, NAME_BOUNDARY_ROOT);

    // 4. Control: missing open pin -> NAME_NO_PIN; matching pin B moves t.
    let st_nopin = v4_stmt(STMT_V14, MODE_OPEN, None, Some(br_a));
    let err_np = V4Verifier::new(st_nopin, &sec_swap_m, Doors::Record)
        .err()
        .expect("open mode without model_root pin must refuse");
    assert_eq!(err_np.site, V4Site::Statement);
    assert_eq!(err_np.why, NAME_NO_PIN);
    let st_open_b = v4_stmt(STMT_V14, MODE_OPEN, Some(mr_b), Some(br_a));
    let (_, t_open_b) = run_v4_prefix(&st_open_b, &sec_swap_m, Doors::Record).expect("matching open pin B accepts");
    assert_ne!(t_open_a.digest(), t_open_b.digest(), "MR14 model_root must move t digest");

    // 5. Private mode 7: nonzero weights_sha256 refused by NAME_WEIGHT_HASH.
    let mut st_priv_bad = v4_stmt(STMT_V14, MODE_H1K3E, None, None);
    st_priv_bad.sv.sb13.as_mut().unwrap().weights_sha256 = [0xAA; 32];
    let sec_priv_a = empty_f6_bytes(&st_priv_bad, mr_a, br_a);
    let err_wh = V4Verifier::new(st_priv_bad, &sec_priv_a, Doors::Record)
        .err()
        .expect("nonzero weights_sha256 under private mode 7 must refuse");
    assert_eq!(err_wh.site, V4Site::Statement);
    assert_eq!(err_wh.why, NAME_WEIGHT_HASH);

    // 6. CC-32 boundary: mode 7 accepts roots A and B, MR14 moves t and C_l.
    let st_priv = v4_stmt(STMT_V14, MODE_H1K3E, None, None);
    let sec_pa = empty_f6_bytes(&st_priv, mr_a, br_a);
    let sec_pb = empty_f6_bytes(&st_priv, mr_b, br_a);
    let (_, mut t_pa) = run_v4_prefix(&st_priv, &sec_pa, Doors::Record).expect("mode 7 root A accepted");
    let (_, mut t_pb) = run_v4_prefix(&st_priv, &sec_pb, Doors::Record).expect("mode 7 root B accepted (CC-32 boundary)");
    let ch_a = t_pa.squeeze_coords::<Goldilocks>(3);
    let ch_b = t_pb.squeeze_coords::<Goldilocks>(3);
    assert_ne!(ch_a, ch_b, "mode 7 MR14 still binds each proof's own model_root into t challenges");
    let lf = layer_fixture(true);
    let mut ca = seed_layer_chain(&t_pa, &lf.st, &st_priv.sb14());
    let mut cb = seed_layer_chain(&t_pb, &lf.st, &st_priv.sb14());
    assert_ne!(
        ca.squeeze_coords(Tag::new(b"cc32/first"), 3),
        cb.squeeze_coords(Tag::new(b"cc32/first"), 3),
        "mode 7 MR14 moves C_l first challenge"
    );
    println!("LOCK5_CC32_PASS open_swap=REFUSED mode7_weight_hash=REFUSED mode7_mr14_bound=1");
}

/// V4Verifier order guards on `t`: early challenge or out-of-order roots
/// refuse at `V4Site::TranscriptOrder`.
#[test]
fn lock5_v4_mr14_br14_rs14_order_refusals_with_positive_control() {
    let mr = [7u8; 32];
    let br = [6u8; 32];
    let st = v4_stmt(STMT_V14, MODE_OPEN, Some(mr), Some(br));
    let sec = empty_f6_bytes(&st, mr, br);
    let (f, a, m) = rs_vecs_open(128, 1);

    // 1. challenge_ok before MR14 -> NAME_ROOTS_FIRST.
    let mut v1 = V4Verifier::new(st.clone(), &sec, Doors::Record).unwrap();
    let mut t1 = Transcript::new(PORT_LABEL);
    v1.absorb_sb14(&mut t1).unwrap();
    let e1 = v1.challenge_ok().unwrap_err();
    assert_eq!(e1.site, V4Site::TranscriptOrder);
    assert!(e1.why.starts_with(NAME_ROOTS_FIRST), "got: {}", e1.why);

    // 2. challenge_ok before RS14 (open) -> NAME_RS_UNBOUND.
    let mut v2 = V4Verifier::new(st.clone(), &sec, Doors::Record).unwrap();
    let mut t2 = Transcript::new(PORT_LABEL);
    v2.absorb_sb14(&mut t2).unwrap();
    v2.absorb_mr14(&mut t2).unwrap();
    v2.absorb_br14(&mut t2).unwrap();
    let e2 = v2.challenge_ok().unwrap_err();
    assert_eq!(e2.site, V4Site::TranscriptOrder);
    assert_eq!(e2.why, NAME_RS_UNBOUND);

    // 3. absorb_br14 before absorb_mr14 -> NAME_ROOT_ORDER.
    let mut v3 = V4Verifier::new(st.clone(), &sec, Doors::Record).unwrap();
    let mut t3 = Transcript::new(PORT_LABEL);
    v3.absorb_sb14(&mut t3).unwrap();
    let e3 = v3.absorb_br14(&mut t3).unwrap_err();
    assert_eq!(e3.site, V4Site::TranscriptOrder);
    assert!(e3.why.starts_with(NAME_ROOT_ORDER), "got: {}", e3.why);

    // 4. Control: honest order SB14 -> MR14 -> BR14 -> RS14 -> challenge_ok.
    v2.absorb_rs14(&mut t2, &f, &a, &m).unwrap();
    assert!(v2.challenge_ok().is_ok(), "honest SB14->MR14->BR14->RS14 order must accept");
    println!("LOCK5_ORDER_PASS early_refusals=3 honest_order=ACCEPT");
}
