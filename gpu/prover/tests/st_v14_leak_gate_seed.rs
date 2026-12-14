//! D-14S (b): the `leak_gate_seed` hook. Same seed, same masks; other seed,
//! other masks; a default build carries no hook.

#[cfg(feature = "leak_gate_seed")]
#[test]
fn same_seed_same_masks_other_seed_differs() {
    use zkml_proto::c2p_gpu::GpuSeed;
    use zkml_proto::leak_gate_seed::{draws, set_override};
    let masks = |base: [u8; 32]| {
        set_override(Some(base));
        let s = GpuSeed::fresh().expect("seed");
        assert_eq!(draws(), 1, "one draw per fresh seed");
        let w = s.msc_masks(0, 6).expect("masks");
        s.wipe().ok();
        w
    };
    let (a, b) = ([7u8; 32], [8u8; 32]);
    let (w1, w2, w3) = (masks(a), masks(a), masks(b));
    assert_eq!(w1.len(), 54);
    assert!(w1.iter().any(|&x| x != 0), "masks are not all zero");
    assert_eq!(w1, w2, "same seed, byte-equal masks");
    assert_ne!(w1, w3, "control: another seed differs");
    set_override(None);
}

fn prover_bytes() -> Vec<u8> {
    std::fs::read(env!("CARGO_BIN_EXE_zkml_prove_to_file")).expect("read prover binary")
}

fn has(hay: &[u8], needle: &[u8]) -> bool {
    hay.windows(needle.len()).any(|w| w == needle)
}

#[test]
fn hook_is_in_the_feature_build_only() {
    let bin = prover_bytes();
    assert!(bin.len() > 1_000_000, "binary read");
    // Positive control: a string that every build has.
    assert!(has(&bin, b"ZKML_HIDE"), "control: the scan sees known strings");
    let hook = has(&bin, b"ZKML_LEAK_GATE_SEED");
    assert_eq!(hook, cfg!(feature = "leak_gate_seed"), "hook string present iff the feature is on");
    let sym = has(&bin, b"c2p_gpu_seed_leak_gate");
    assert_eq!(sym, cfg!(feature = "leak_gate_seed"), "hook symbol present iff the feature is on");
}

#[cfg(not(feature = "leak_gate_seed"))]
#[test]
fn default_build_draws_os_entropy() {
    use zkml_proto::c2p_gpu::GpuSeed;
    let masks = || {
        let s = GpuSeed::fresh().expect("seed");
        let w = s.msc_masks(0, 6).expect("masks");
        s.wipe().ok();
        w
    };
    let (a, b) = (masks(), masks());
    assert!(a.iter().any(|&x| x != 0), "masks are not all zero");
    assert_ne!(a, b, "two fresh OS seeds give different masks");
}

#[cfg(feature = "leak_gate_seed")]
const CKPT: &str = "/scratch/fasr/llama32-1b-instruct-seq4096.zkll";

// Env of the C1a composed row (INTG hrow8b.sh): masked DEV statement, 1x128x1.
#[cfg(feature = "leak_gate_seed")]
fn prove_cmd(seed_hex: &str, dev: bool, dir: &std::path::Path, out: &std::path::Path) -> std::process::Output {
    assert!(std::path::Path::new(CKPT).exists(), "checkpoint missing: {CKPT}");
    let seeds = dir.join("owner.seed");
    std::fs::write(&seeds, [0x5au8; 32]).expect("owner seed");
    let mut c = std::process::Command::new(env!("CARGO_BIN_EXE_zkml_prove_to_file"));
    c.arg(out)
        .env("ZKML_LEAK_GATE_SEED", seed_hex)
        .env("ZKML_STMT_VERSION", if dev { "dev" } else { "4" })
        .env("ZKML_STMT_NG", "1")
        .env("ZKML_STMT_MANIFEST", format!("{CKPT}.manifest"))
        .env("ZKML_STMT_DESIGN", "full,c2p")
        .env("ZKML_GPU_RESIDENT", "1")
        .env("ZKML_D_MODEL_VARS", "11").env("ZKML_D_FF_VARS", "13").env("ZKML_FF_VARS", "13")
        .env("ZKML_HEAD_VARS", "6").env("ZKML_Q_HEADS", "32").env("ZKML_KV_HEADS", "8")
        .env("ZKML_VOCAB_VARS", "17")
        .env("ZKML_SEQ_VARS", "7")
        .env("ZKML_LAYERS", "1")
        .env("ZKML_R_FRAC", "6")
        .env("ZKML_LLAMA_ZKLL", CKPT)
        .env("ZKML_CKPT", "1")
        .env("ZKML_PRIVACY_PROFILE", "private-weights")
        .env("ZKML_HIDE_SEEDS", &seeds)
        .env("ZKML_HIDE_LEDGER", dir.join("opens"));
    // The profile alone gives policy 0x00: the plain-v4 control names ZKML_HIDE.
    if !dev {
        c.env("ZKML_HIDE", "weights");
    }
    c.output().expect("run the prover binary")
}

#[cfg(feature = "leak_gate_seed")]
#[test]
fn plain_version_4_hiding_is_refused_by_name() {
    let d = std::env::temp_dir().join(format!("lgs_ctl_{}", std::process::id()));
    std::fs::create_dir_all(&d).expect("scratch dir");
    let o = prove_cmd(&"07".repeat(32), false, &d, &d.join("c.zkp"));
    let e = String::from_utf8_lossy(&o.stderr).to_string() + &String::from_utf8_lossy(&o.stdout);
    assert!(!o.status.success(), "plain version 4 must refuse a hiding proof");
    assert!(e.contains("hiding policy not allowed at statement version 4"), "refusal name: {e}");
    std::fs::remove_dir_all(&d).ok();
}
