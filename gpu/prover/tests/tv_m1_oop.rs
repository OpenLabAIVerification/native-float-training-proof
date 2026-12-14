//! Stage B.2 out-of-process gate, binary isolation check, and wire forgery
//! matrix for Llama Nano 8M (`TVBWDCH2`, `ZKML_STMT_DESIGN=full,c2p,bwd`,
//! `ZKML_M1_CHAIN=1`; author: Deepak Buddha).
//!
//! Pure-CPU tests run on `tv-build1` with:
//!   `cargo test --release --features cuda_kernels,field_k3,skel,stmt_dev --test tv_m1_oop`
//!
//! GPU-box end-to-end out-of-process CLI gate (runs on `tv-rp-sxm1` with a
//! checkpoint directory in `ZKML_TV_OOP_MODEL_DIR`):
//!   `cargo test --release --features cuda_kernels,field_k3,skel,stmt_dev --test tv_m1_oop -- --ignored --nocapture`
#![cfg(all(feature = "skel", feature = "field_k3"))]

use std::path::{Path, PathBuf};
use std::process::Command;

use zkml_proto::goldilocks::{lift, Ext as E, Goldilocks as B};
use zkml_proto::skel::v4::{dims_nano, EndLayout, EndSlot};
use zkml_reduction::fasr_next::c2p_verify::v4::{pe_shapes_opts, PeGeo, PeOpts};
use zkml_reduction::fasr_next::msc::ORACLE_BOUNDARY;
use zkml_reduction::skel::mask_slot::{bwd_space, BwdSpaceKind, MaskAudit, MaskDomain};
use zkml_reduction::skel::msc_prove::{schedule_ks_m1_exec_dims, SchedDims};
use zkml_reduction::skel::v4v::bwd::{ds_degs, ds_schedule, DsScales};
use zkml_reduction::skel::v4v::bwd_graph::{Graph, Step};
use zkml_reduction::skel::v4v::bwd_head::{ce_scale, LossMask};
use zkml_reduction::skel::v4v::bwd_layer::aux_schedule;
use zkml_reduction::tv::m1_bwd_chain::head_direct_values;
use zkml_reduction::tv::m1_bwd_section::{
    screen_chain_payload, M1BwdChainPayload, WireLayerBwd, WireMaskedUnit, WireRaisedWds,
    CHAIN_MAGIC,
};
use zkml_verifier::wire::WireError;

const PROVER_BIN: &str = env!("CARGO_BIN_EXE_zkml_prove_to_file");
const EXPECT_BIN: &str = env!("CARGO_BIN_EXE_zkml_expect_from_model");

/// Resolve the newest `zkml_verify_file` binary built in the same target profile
/// (either uplifted `<profile>/zkml_verify_file` or `<profile>/deps/zkml_verify_file-*`).
fn locate_verifier_bin() -> Option<PathBuf> {
    let prover = Path::new(PROVER_BIN);
    let profile_dir = prover.parent()?;
    let mut cands: Vec<PathBuf> = Vec::new();
    let uplifted = profile_dir.join("zkml_verify_file");
    if uplifted.is_file() {
        cands.push(uplifted);
    }
    let deps_dir = profile_dir.join("deps");
    if let Ok(rd) = std::fs::read_dir(&deps_dir) {
        for entry in rd.flatten() {
            let p = entry.path();
            let Some(name) = p.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if name.starts_with("zkml_verify_file-")
                && !name.ends_with(".d")
                && !name.ends_with(".rmeta")
                && p.is_file()
            {
                cands.push(p);
            }
        }
    }
    cands.sort_by_key(|p| {
        std::fs::metadata(p)
            .and_then(|m| m.modified())
            .ok()
    });
    cands.pop()
}

fn nano_geo(seq: u32, layers: u32) -> PeGeo {
    PeGeo::of_shape((1, seq, layers)).expect("nano PeGeo")
}

/// Build a schema-exact synthetic `M1BwdChainPayload` for Llama Nano 8M (`(1, 256, 8)`).
fn synthetic_nano_chain_payload(seed: u64) -> M1BwdChainPayload {
    let g = nano_geo(256, 8);
    let ce = ce_scale(&LossMask::Full, g.seq).expect("ce_scale");
    let mut st = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut next_e = || -> E {
        st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        lift(B::from((st >> 17) | 1))
    };

    let ds_units: Vec<WireMaskedUnit> = ds_schedule(&g, true)
        .iter()
        .map(|spec| {
            let (k, base, nf) = spec.kind.rounds(&g);
            let (degs, _) = ds_degs(k, base, nf);
            WireMaskedUnit {
                mu_t: next_e(),
                round_polys: degs.iter().map(|&d| (0..d).map(|_| next_e()).collect()).collect(),
                finals: (0..nf).map(|_| next_e()).collect(),
            }
        })
        .collect();

    let aux_units: Vec<WireMaskedUnit> = aux_schedule(&g, true)
        .iter()
        .map(|spec| WireMaskedUnit {
            mu_t: next_e(),
            round_polys: spec.degs.iter().map(|&d| (0..d).map(|_| next_e()).collect()).collect(),
            finals: (0..spec.finals).map(|_| next_e()).collect(),
        })
        .collect();

    let exec = schedule_ks_m1_exec_dims(&SchedDims {
        layers: g.layers,
        n_q_heads: 1 << g.q_heads_log,
        n_kv_heads: 1 << g.kv_heads_log,
        nm: g.n_model,
        nd: g.n_head_dim,
        nf: g.n_ff,
        nvocab: g.n_vocab,
    })
    .expect("exec schedule");
    let wds_bwd: Vec<WireRaisedWds> = exec
        .iter()
        .filter(|e| e.is_bwd)
        .map(|e| {
            let mut rounds: Vec<Vec<E>> = (0..e.k).map(|_| vec![next_e(), next_e()]).collect();
            if let Some(last) = rounds.last_mut() {
                last.push(next_e());
            }
            WireRaisedWds { mu_t: next_e(), rounds, a: next_e() }
        })
        .collect();

    let gr = Graph::new(&g, true).expect("chain graph");
    let layers: Vec<WireLayerBwd> = gr
        .layers
        .iter()
        .map(|(l, steps, _)| {
            let units = steps
                .iter()
                .filter_map(|s| match s {
                    Step::Unit(u) if u.fam == zkml_reduction::skel::v4v::bwd_graph::Fam::Port => {
                        let degs = u.degs();
                        Some(WireMaskedUnit {
                            mu_t: next_e(),
                            round_polys: degs.iter().map(|&d| (0..d).map(|_| next_e()).collect()).collect(),
                            finals: (0..u.nf).map(|_| next_e()).collect(),
                        })
                    }
                    _ => None,
                })
                .collect();
            WireLayerBwd { layer: *l, units }
        })
        .collect();

    let mut payload = M1BwdChainPayload {
        shape: (1, g.seq, g.layers),
        gains: true,
        loss_mask: LossMask::Full,
        ce_scale: ce,
        ds_scales: DsScales::default(),
        final_rf_frac: 0,
        layer_rf_fracs: vec![0; 2 * g.layers as usize],
        adamw_mr_next: None,
        ds_units,
        a_scat: next_e(),
        aux_units,
        head_direct: vec![next_e(); gr.head_claims.len()],
        wds_bwd,
        layers,
        head_tie: None,
    };
    if let Some(canon) = head_direct_values(&payload) {
        payload.head_direct = canon;
    }
    payload
}

fn o6_cells(l: &EndLayout) -> u64 {
    l.slots
        .iter()
        .filter(|s| s.oracle == ORACLE_BOUNDARY)
        .map(|s: &EndSlot| 1u64 << s.log_size)
        .sum()
}

/// Gate 1 (CPU): Stage B.2 `EndLayout` (`PeOpts::M1_BWD_CHAIN`) holds `130` Oracle-6
/// slots (`13,304,832` cells, `o6_msc_base = 4,718,592`, zero duplicate `onehot`), pins
/// `(26, 6)/(25, 3)` (the BR14 B3 region above the slots), and leaves Stage A (`M1_BWD`,
/// `(24, 3)`) and `FWD` untouched.
#[test]
fn stage_b2_layout_and_pin_parity() {
    let dims = dims_nano(256, 8);
    let fwd = EndLayout::pe_dims_registered_ex(&dims, false, false, false).expect("FWD layout");
    let stage_a = EndLayout::pe_dims_registered_ex(&dims, true, true, false).expect("M1_BWD layout");
    let stage_b2 = EndLayout::pe_dims_registered_ex(&dims, true, true, true).expect("M1_BWD_CHAIN layout");

    assert!(!fwd.is_chain());
    assert!(!stage_a.is_chain());
    assert!(stage_b2.is_chain());

    // Exact Oracle-6 slot counts and `msc` bases across all three modes.
    let n_o6 = |l: &EndLayout| l.slots.iter().filter(|s| s.oracle == ORACLE_BOUNDARY).count();
    assert_eq!(fwd.msc_base(), 524_288);
    assert_eq!(n_o6(&stage_a), 119);
    assert_eq!(stage_a.msc_base(), 2_621_440);
    assert_eq!(n_o6(&stage_b2), 130);
    assert_eq!(o6_cells(&stage_b2), 13_304_832);
    assert_eq!(stage_b2.msc_base(), 4_718_592);

    // Zero duplicate `onehot`, and all 11 Stage B.2 boundary slots are present.
    assert!(stage_b2.slot("onehot", ORACLE_BOUNDARY).is_none());
    for l in 1..=8u32 {
        assert!(stage_b2.slot(&format!("grad_x_{l}"), ORACLE_BOUNDARY).is_some());
    }
    for name in ["dlogits", "normed_final", "ce_probs"] {
        assert!(stage_b2.slot(name, ORACLE_BOUNDARY).is_some(), "missing {name}");
    }
    assert_eq!(stage_b2.model, (26, 6));
    assert_eq!(stage_b2.boundary, (25, 3));
    assert_eq!(stage_a.boundary, (24, 3));

    // `pe_shapes_opts` (used by `expect_v14::pins_opts`) agrees with the layouts.
    assert_eq!(pe_shapes_opts((1, 256, 8), PeOpts::M1_BWD_CHAIN), Some(((26, 6), (25, 3))));
    assert_eq!(pe_shapes_opts((1, 256, 8), PeOpts::M1_BWD), Some(((26, 6), (24, 3))));
    assert_eq!(pe_shapes_opts((1, 256, 8), PeOpts::FWD), Some(((26, 6), (20, 3))));
}

/// Gate 2 (CPU): `ChainPlan::build` and `MaskAudit` confirm `0` collisions across all
/// Stage B.2 `bwd_space` domains (`1024+l`, `1536+l`, `2048..=2053`), plus a positive
/// control proving duplicate draws fail loudly.
#[cfg(feature = "cuda_kernels")]
#[test]
fn stage_b2_chain_plan_and_mask_audit_zero_collisions() {
    let g = nano_geo(256, 8);
    let plan = zkml_proto::tv::bwd_engine::ChainPlan::build(&g, 4_718_592).expect("ChainPlan Nano");
    assert_eq!(plan.ds_blocks.len(), 142);
    assert_eq!(plan.aux_blocks.len(), 55);
    assert_eq!(plan.o6_blocks.len(), 198);
    assert!(plan.scatter_pad.is_some());
    assert_eq!(plan.pads.len(), 4);
    for l in 0..8u32 {
        assert_eq!(plan.layer_blocks[&l].len(), 67);
        assert!(plan.layer_scal_counts[&l] > 0);
    }
    assert!(plan.audit_draws > 2_000, "nonzero audited draws: {}", plan.audit_draws);

    // Verify all 8 `bwd_space` domain families are pairwise distinct.
    let mut spaces = std::collections::BTreeSet::new();
    for l in 0..8u32 {
        assert!(spaces.insert(bwd_space(BwdSpaceKind::LayerBlocks(l)).unwrap()));
        assert!(spaces.insert(bwd_space(BwdSpaceKind::LayerScalars(l)).unwrap()));
    }
    for k in [
        BwdSpaceKind::Head,
        BwdSpaceKind::Bridge,
        BwdSpaceKind::Gain,
        BwdSpaceKind::WdsBwd,
        BwdSpaceKind::DsBlocks,
        BwdSpaceKind::DsScalars,
    ] {
        assert!(spaces.insert(bwd_space(k).unwrap()));
    }
    assert_eq!(spaces.len(), 22);

    // Positive control: `MaskAudit` MUST refuse a colliding `(domain, space, instance)` draw.
    let mut audit = MaskAudit::default();
    let sp = bwd_space(BwdSpaceKind::WdsBwd).unwrap();
    audit.draw(MaskDomain::Sc, sp, 7).expect("first draw");
    assert!(
        audit.draw(MaskDomain::Sc, sp, 7).is_err(),
        "positive control: MaskAudit must refuse duplicate draw"
    );
}

/// Gate 3 (CPU): `M1BwdChainPayload` (`TVBWDCH2`) round-trip encode/decode +
/// `screen_chain_payload` + `6` wire-forgery / tamper controls.
#[test]
fn stage_b2_wire_roundtrip_and_forgery_matrix() {
    let p = synthetic_nano_chain_payload(42);
    assert_eq!(p.ds_units.len(), 142);
    assert_eq!(p.aux_units.len(), 55);
    assert_eq!(p.wds_bwd.len(), 105);
    assert_eq!(p.head_direct.len(), 18);
    assert_eq!(p.layers.len(), 8);
    assert!(p.layers.iter().all(|lb| lb.units.len() == 67));

    // Honest control: exact encode -> decode round-trip and screen pass.
    let bytes = p.encode();
    assert!(bytes.starts_with(&CHAIN_MAGIC), "TVBWDCH2 magic header");
    let dec = M1BwdChainPayload::decode(&bytes).expect("decode TVBWDCH2");
    assert_eq!(dec, p);
    assert_eq!(dec.encode(), bytes);
    screen_chain_payload((1, 256, 8), true, &dec, false).expect("honest screen_chain_payload");
    assert!(screen_chain_payload((1, 256, 8), true, &dec, true).is_err(), "a verifier needs the head tie");
    assert_eq!(head_direct_values(&dec).as_ref(), Some(&dec.head_direct));

    let mut caught = 0usize;

    // Control 1: bad magic header (`TVBWDCH2` flipped).
    let mut bad_magic = bytes.clone();
    bad_magic[7] ^= 0x01;
    assert_eq!(M1BwdChainPayload::decode(&bad_magic), Err(WireError::BadFraming));
    caught += 1;

    // Control 2: truncated payload.
    assert!(M1BwdChainPayload::decode(&bytes[..bytes.len() - 17]).is_err());
    caught += 1;

    // Control 3: trailing garbage byte.
    let mut extra = bytes.clone();
    extra.push(0xAA);
    assert_eq!(M1BwdChainPayload::decode(&extra), Err(WireError::TrailingBytes));
    caught += 1;

    // Control 4: tampered `ce_scale` (`n - 1`).
    let mut bad_ce = p.clone();
    bad_ce.ce_scale = zkml_reduction::skel::v4v::bwd_head::CeScale::of_count(bad_ce.ce_scale.n - 1).unwrap();
    assert!(screen_chain_payload((1, 256, 8), true, &bad_ce, false).is_err());
    caught += 1;

    // Control 5: dropped W-DS degree-3 raise on `unembed_t`.
    let mut bad_wds = p.clone();
    bad_wds.wds_bwd[0].rounds.last_mut().unwrap().pop();
    assert!(screen_chain_payload((1, 256, 8), true, &bad_wds, false).is_err());
    caught += 1;

    // Control 6: missing D-s unit or missing `head_direct` entry.
    let mut bad_ds = p.clone();
    bad_ds.ds_units.pop();
    assert!(screen_chain_payload((1, 256, 8), true, &bad_ds, false).is_err());
    let mut bad_hd = p.clone();
    bad_hd.head_direct.pop();
    assert!(screen_chain_payload((1, 256, 8), true, &bad_hd, false).is_err());
    caught += 1;

    assert_eq!(caught, 6, "all 6 wire forgery controls must be refused");
}

/// Inspect a binary via `ldd`, `nm`, and raw ASCII scan for forbidden symbols/libraries.
fn inspect_binary_for_markers(bin: &Path, markers: &[&str]) -> Vec<String> {
    let mut hits = Vec::new();
    if let Ok(out) = Command::new("ldd").arg(bin).output() {
        let s = String::from_utf8_lossy(&out.stdout);
        for &m in markers {
            if s.contains(m) {
                hits.push(format!("ldd:{m}"));
            }
        }
    }
    if let Ok(out) = Command::new("nm").args(["-C", "--defined-only"]).arg(bin).output() {
        let s = String::from_utf8_lossy(&out.stdout);
        for &m in markers {
            if s.contains(m) {
                hits.push(format!("nm-def:{m}"));
            }
        }
    }
    if let Ok(out) = Command::new("nm").args(["-u"]).arg(bin).output() {
        let s = String::from_utf8_lossy(&out.stdout);
        for &m in markers {
            if s.contains(m) {
                hits.push(format!("nm-undef:{m}"));
            }
        }
    }
    if let Ok(raw) = std::fs::read(bin) {
        for &m in markers {
            if raw.windows(m.len()).any(|w| w == m.as_bytes()) {
                hits.push(format!("bytes:{m}"));
            }
        }
    }
    hits.sort();
    hits.dedup();
    hits
}

/// Gate 4 (CPU): Out-of-process binary symbol-link isolation on `zkml_verify_file`.
///
/// Confirms `0` CUDA library links, `0` CUDA kernel symbols, and `0` `zkml_proto` prover
/// symbols in `zkml_verify_file`, with a positive control confirming `zkml_prove_to_file`
/// DOES carry those markers (preventing vacuous scans).
#[test]
fn verifier_binary_symbol_and_cuda_isolation() {
    let forbidden = [
        "libcudart",
        "libcuda.so",
        "libcublas",
        "zkml_1to1_k2_",
        "zkml_proto::tv::bwd_engine",
        "zkml_proto::gpu_pipeline",
    ];
    let prover_bin = Path::new(PROVER_BIN);
    assert!(prover_bin.is_file(), "prover binary missing at {}", prover_bin.display());

    // Positive control: `zkml_prove_to_file` MUST trip the forbidden marker scan.
    let prover_hits = inspect_binary_for_markers(prover_bin, &forbidden);
    assert!(
        !prover_hits.is_empty(),
        "positive control failed: prover binary {} matched 0 CUDA/prover markers",
        prover_bin.display()
    );

    // Check `zkml-verifier/Cargo.toml` and `zkml-reduction/Cargo.toml` never depend on `zkml_proto`.
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    for rel in ["../verifier/zkml-verifier/Cargo.toml", "../verifier/zkml-reduction/Cargo.toml"] {
        let txt = std::fs::read_to_string(root.join(rel)).expect("read Cargo.toml");
        for line in txt.lines() {
            let code = line.split('#').next().unwrap_or("");
            assert!(
                !code.contains("zkml-proto") && !code.contains("zkml_proto"),
                "{rel} non-comment line links prover crate: {code}"
            );
        }
    }

    // Main gate: inspect the real built `zkml_verify_file` binary when present in target dir.
    if let Some(verifier_bin) = locate_verifier_bin() {
        let hits = inspect_binary_for_markers(&verifier_bin, &forbidden);
        assert!(
            hits.is_empty(),
            "ISOLATION BREACH: {} carries forbidden CUDA/prover symbols: {hits:?}",
            verifier_bin.display()
        );
        eprintln!(
            "[OOP-GATE] symbol isolation PASS: {} (0/{} forbidden markers; positive control {} hit {})",
            verifier_bin.display(),
            forbidden.len(),
            prover_bin.display(),
            prover_hits.len()
        );
    } else {
        eprintln!(
            "[OOP-GATE] zkml_verify_file binary not yet built beside {}; Cargo.toml graph + positive control ({} hits) PASS",
            prover_bin.display(),
            prover_hits.len()
        );
    }
}

/// Locate the `TVBWDCH2` magic offset inside a serialized `.zkp` proof file.
fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// Gate 5 (GPU box, `#[ignore]`): End-to-end out-of-process CLI gate driving
/// `zkml_expect_from_model` -> `zkml_prove_to_file` -> `zkml_verify_file`
/// for Stage A (`TVBWDSEC`) and Stage B.2 (`TVBWDCH2`, `ZKML_M1_CHAIN=1`), plus
/// `6` out-of-process tamper / `BwdMutant` controls.
///
/// Requires `ZKML_TV_OOP_MODEL_DIR` pointing to a Llama Nano 8M model fixture directory
/// on a GPU box (for example `tv-rp-sxm1`).
#[test]
#[ignore]
fn gpu_oop_prove_and_verify_stage_b2_with_tamper_controls() {
    let model_dir = std::env::var("ZKML_TV_OOP_MODEL_DIR")
        .expect("set ZKML_TV_OOP_MODEL_DIR to a Llama Nano 8M fixture directory on GPU box");
    let verifier_bin = locate_verifier_bin()
        .expect("build `cargo build --release -p zkml-reduction --features field_k3,skel,stmt_dev --bin zkml_verify_file` first");

    let work = std::env::temp_dir().join(format!("tv_m1_oop_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).expect("create work dir");

    let run_pair = |tag: &str, chain: bool, extra_verify_env: &[(&str, &str)]| -> (PathBuf, PathBuf) {
        let exp_path = work.join(format!("{tag}.expect"));
        let zkp_path = work.join(format!("{tag}.zkp"));

        let mut cmd_e = Command::new(EXPECT_BIN);
        cmd_e
            .args(["--model-dir", &model_dir, "--out", exp_path.to_str().unwrap()])
            .env("ZKML_STMT_DESIGN", "full,c2p,bwd");
        if chain {
            cmd_e.env("ZKML_M1_CHAIN", "1");
        } else {
            cmd_e.env_remove("ZKML_M1_CHAIN");
        }
        let st_e = cmd_e.status().expect("spawn zkml_expect_from_model");
        assert!(st_e.success(), "{tag}: zkml_expect_from_model failed");

        let mut cmd_p = Command::new(PROVER_BIN);
        cmd_p
            .args(["--model-dir", &model_dir, "--out", zkp_path.to_str().unwrap()])
            .env("ZKML_STMT_DESIGN", "full,c2p,bwd");
        if chain {
            cmd_p.env("ZKML_M1_CHAIN", "1");
        } else {
            cmd_p.env_remove("ZKML_M1_CHAIN");
        }
        let st_p = cmd_p.status().expect("spawn zkml_prove_to_file");
        assert!(st_p.success(), "{tag}: zkml_prove_to_file failed");

        let mut cmd_v = Command::new(&verifier_bin);
        cmd_v.args([zkp_path.to_str().unwrap(), exp_path.to_str().unwrap()]);
        for &(k, v) in extra_verify_env {
            cmd_v.env(k, v);
        }
        let st_v = cmd_v.status().expect("spawn zkml_verify_file");
        assert!(st_v.success(), "{tag}: honest zkml_verify_file failed");
        (zkp_path, exp_path)
    };

    // 1. Stage A regression control (`ZKML_M1_CHAIN` unset -> `TVBWDSEC`).
    let (zkp_a, _exp_a) = run_pair("stage_a", false, &[]);
    let raw_a = std::fs::read(&zkp_a).expect("read stage_a.zkp");
    assert!(find_subslice(&raw_a, b"TVBWDSEC").is_some(), "Stage A must emit TVBWDSEC");

    // 2. Stage B.2 zero-waiver run (`ZKML_M1_CHAIN=1` -> `TVBWDCH2`).
    let (zkp_b2, exp_b2) = run_pair("stage_b2", true, &[]);
    let raw_b2 = std::fs::read(&zkp_b2).expect("read stage_b2.zkp");
    let magic_off = find_subslice(&raw_b2, &CHAIN_MAGIC).expect("Stage B.2 must emit TVBWDCH2");

    // 3. Six out-of-process tamper & mutant controls (all MUST fail verifier with nonzero exit).
    let mut refused = 0usize;

    // Control 1: flip 1 byte inside the `TVBWDCH2` payload body.
    let mut t1 = raw_b2.clone();
    t1[magic_off + 64] ^= 0x01;
    let p1 = work.join("tamper_body.zkp");
    std::fs::write(&p1, &t1).unwrap();
    assert!(!Command::new(&verifier_bin).args([p1.to_str().unwrap(), exp_b2.to_str().unwrap()]).status().unwrap().success());
    refused += 1;

    // Control 2: corrupt the `TVBWDCH2` magic header.
    let mut t2 = raw_b2.clone();
    t2[magic_off + 7] ^= 0x01;
    let p2 = work.join("tamper_magic.zkp");
    std::fs::write(&p2, &t2).unwrap();
    assert!(!Command::new(&verifier_bin).args([p2.to_str().unwrap(), exp_b2.to_str().unwrap()]).status().unwrap().success());
    refused += 1;

    // Control 3: truncate `.zkp` inside `TVBWDCH2`.
    let p3 = work.join("tamper_trunc.zkp");
    std::fs::write(&p3, &raw_b2[..magic_off + 32]).unwrap();
    assert!(!Command::new(&verifier_bin).args([p3.to_str().unwrap(), exp_b2.to_str().unwrap()]).status().unwrap().success());
    refused += 1;

    // Control 4: wrong `ZKML_BWD_STMT_PIN` digest (64 zero hex chars).
    let st4 = Command::new(&verifier_bin)
        .args([zkp_b2.to_str().unwrap(), exp_b2.to_str().unwrap()])
        .env("ZKML_BWD_STMT_PIN", "0000000000000000000000000000000000000000000000000000000000000000")
        .status()
        .unwrap();
    assert!(!st4.success(), "wrong statement pin must fail");
    refused += 1;

    // Control 5: cross-mode mismatch (Stage B.2 proof against Stage A expectation).
    let exp_a = work.join("stage_a.expect");
    let st5 = Command::new(&verifier_bin)
        .args([zkp_b2.to_str().unwrap(), exp_a.to_str().unwrap()])
        .status()
        .unwrap();
    assert!(!st5.success(), "Stage B.2 proof against Stage A expect must fail");
    refused += 1;

    // Control 6: `ZKML_BWD_MUTANT=drop_wds_raise` fails verifier zero-waiver check.
    let st6 = Command::new(&verifier_bin)
        .args([zkp_b2.to_str().unwrap(), exp_b2.to_str().unwrap()])
        .env("ZKML_BWD_MUTANT", "drop_wds_raise")
        .status()
        .unwrap();
    assert!(!st6.success(), "drop_wds_raise mutant must fail");
    refused += 1;

    assert_eq!(refused, 6, "all 6 out-of-process tamper controls must be refused");
    let _ = std::fs::remove_dir_all(&work);
}
