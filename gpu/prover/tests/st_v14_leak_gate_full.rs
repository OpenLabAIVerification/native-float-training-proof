//! D-14S (b): full-proof same-seed byte gate. Own file so the quick itest of
//! `st_v14_leak_gate_seed` does not run it (it runs at the fix-set tip).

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
fn prove(seed_hex: &str, dir: &std::path::Path, out: &std::path::Path) -> Vec<u8> {
    let o = prove_cmd(seed_hex, true, dir, out);
    assert!(o.status.success(), "prove failed rc={:?}: {}", o.status.code(), String::from_utf8_lossy(&o.stderr));
    std::fs::read(out).expect("read proof")
}

#[cfg(feature = "leak_gate_seed")]
#[test]
fn full_proof_same_seed_byte_equal_other_seed_differs() {
    let d = std::env::temp_dir().join(format!("lgs_full_{}", std::process::id()));
    std::fs::create_dir_all(&d).expect("scratch dir");
    let (a, b) = ("07".repeat(32), "08".repeat(32));
    let p1 = prove(&a, &d, &d.join("p1.zkp"));
    let p2 = prove(&a, &d, &d.join("p2.zkp"));
    let p3 = prove(&b, &d, &d.join("p3.zkp"));
    assert!(p1.len() > 100_000, "proof read: {} bytes", p1.len());
    assert_eq!(p1, p2, "same seed, same W: byte-equal proofs");
    assert_ne!(p1, p3, "control: another seed gives another proof");
    std::fs::remove_dir_all(&d).ok();
}
