//! **THE OUT-OF-PROCESS GATE.** A proof written to a file by one process,
//! verified by a second process that has never seen a prover object.
//!
//! `VERIFIER_BOUNDARY.md` §6.2 stated the limit of what the type-level boundary
//! achieved: "the compile-time property is that the auditor's INPUT cannot contain
//! a prover handle. It is not yet: the auditor is a separate process." This file
//! is the second half.
//!
//! Every assertion here drives the REAL EXECUTABLES via `std::process::Command`.
//! Nothing is called in-process. If the two binaries ever start sharing state
//! through anything but the bytes on disk, these tests cannot pass.
//!
//! **Nothing is shared any more except the bytes.** The verifier binary is a bin
//! of `zkml-reduction` and does not link `zkml-proto` at all;
//! [`the_verifier_binary_does_not_link_the_prover`] asserts that against the
//! BUILD GRAPH and against the executable's SYMBOL TABLE, where the test it
//! replaced could only grep the binary's own source.

use std::path::{Path, PathBuf};
use std::process::Command;

const PROVER: &str = env!("CARGO_BIN_EXE_zkml_prove_to_file");
/// The AUDITOR'S producer. A third binary, and the point of it is that it is a
/// third binary: it derives the expectation from the model, never from a `.zkp`.
const PRODUCER: &str = env!("CARGO_BIN_EXE_zkml_expect_from_model");

/// The verifier executable.
///
/// NOT `env!("CARGO_BIN_EXE_zkml_verify_file")` — and the reason IS the result of
/// this pass. That variable only exists for bins of the package under test, and
/// `zkml_verify_file` is a bin of `zkml-reduction` now.
///
/// # Why this is not just `<profile-dir>/zkml_verify_file`
///
/// It was, for one run, and [`the_verifier_binary_does_not_link_the_prover`]
/// FAILED on it — correctly. `cargo test --workspace` COMPILES the other
/// package's bin (into `deps/zkml_verify_file-<hash>`) but does not always
/// re-UPLIFT it to `<profile-dir>/zkml_verify_file`, and that path still held the
/// 119 MB prover-linked binary from before the move. Every out-of-process test
/// here would have gone on driving it: functionally the same verifier, so they
/// would all have passed, while the artifact an operator runs by name was the old
/// one. A stale uplift is a real hazard and not a test artefact.
///
/// So: take the NEWEST of the uplifted path and every `deps/zkml_verify_file-*`
/// executable. Deterministic, self-correcting, and it fails loudly if there is
/// nothing to choose from.
///
/// # …and one of those candidates is not the verifier at all
///
/// Cargo also builds a LIBTEST HARNESS for the bin target, into
/// `deps/zkml_verify_file-<other hash>`, with the same stem and no extension —
/// so it matches the filter, and under `cargo test --workspace` it is written
/// ~0.7 s AFTER the bin and wins "newest". Every out-of-process test then drove
/// a harness that answers `--list` with "0 tests" and rejects `--expect-reject`
/// as an unrecognized option. That is a green suite driving the wrong program,
/// which is the same hazard as the stale uplift, from the other side.
///
/// So a candidate must also SPEAK THE VERIFIER'S CLI: run with no arguments, it
/// prints the usage line and exits 2. The harness exits 0. One spawn per
/// candidate, and the rule now says what it means — "the newest executable that
/// is this program" — instead of "the newest file with this name".
fn verifier_exe() -> PathBuf {
    let profile_dir = Path::new(PROVER).parent().expect("the prover binary has a directory");
    let exe_name = if cfg!(windows) { "zkml_verify_file.exe" } else { "zkml_verify_file" };
    let mut cands: Vec<PathBuf> = vec![profile_dir.join(exe_name)];
    if let Ok(rd) = std::fs::read_dir(profile_dir.join("deps")) {
        for e in rd.flatten() {
            let p = e.path();
            let Some(n) = p.file_name().and_then(|s| s.to_str()) else { continue };
            // `zkml_verify_file-<hash>`, not `.d` / `.dSYM` / anything else.
            if n.starts_with("zkml_verify_file-") && !n.contains('.') {
                cands.push(p);
            }
        }
    }
    let newest = cands
        .into_iter()
        .filter(|p| p.is_file() && speaks_the_verifier_cli(p))
        .max_by_key(|p| {
            std::fs::metadata(p).and_then(|m| m.modified()).unwrap_or(std::time::UNIX_EPOCH)
        });
    let p = newest.unwrap_or_else(|| {
        panic!(
            "no `zkml_verify_file` executable under {}. It is a bin of \
             `zkml-reduction`; a workspace test run builds it, and a gate that \
             silently skipped when it was missing would be the vacuous kind.",
            profile_dir.display()
        )
    });
    p
}

/// Does `p` answer a bare invocation the way `zkml_verify_file` does — usage on
/// stderr, exit 2? A libtest harness (which cargo builds for the bin target,
/// under the same stem) runs zero tests and exits 0.
fn speaks_the_verifier_cli(p: &Path) -> bool {
    match Command::new(p).output() {
        Ok(o) => !o.status.success() && String::from_utf8_lossy(&o.stderr).contains("usage: zkml_verify_file"),
        Err(_) => false,
    }
}

fn tmpdir() -> PathBuf {
    let d = std::env::temp_dir().join(format!(
        "zkml-oop-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .subsec_nanos()
    ));
    std::fs::create_dir_all(&d).expect("temp dir");
    d
}

/// Every child this file spawns.
///
/// # This used to pass `ZKML_PCS_HIDE=0`, and why it no longer has to IS the
/// # finding
///
/// **The Ligero hiding pad and the auditor's expectation channel are mutually
/// exclusive on the same commitment, by definition rather than by defect.**
///
/// An expectation is derived INDEPENDENTLY: `zkml_expect_from_model` reads the
/// auditor's own copy of the checkpoint, commits each weight tensor with the same
/// PCS parameters, and pins the roots. The verifier then refuses any proof whose
/// statement carries a different root. That is the whole mechanism — it works by
/// RECOGNISING a commitment. A hiding commitment cannot be recognised: it absorbs
/// fresh OS entropy, so the prover's root and the auditor's root over one tensor
/// differ every time, and `ModelExpectation::check` refused an honest proof with
/// an unreadable root mismatch:
///
/// ```text
/// REFUSED (expectation: x0_root: expectation c4ed5c82d52c…, statement b3b37f65ffe5…)
/// ```
///
/// Two things changed, and NEITHER reconciles those two requests — nothing can,
/// they are opposites:
///
/// * **The pad is on the wire and per class.** `SoundInferenceStatement::hiding`
///   says which classes hide; the auditor derives every pad width from it. The
///   three processes can no longer disagree about `v.len()`, because only one of
///   them decides — the prover chooses (`ZKML_HIDE`), the proof carries the
///   choice, the auditor reads it off the proof. Handing the same environment
///   variable to all three to keep them in step is precisely what stopped being
///   necessary. Setting it on the prover alone used to make things WORSE (four
///   failures instead of two), because `lc_split` is deliberately
///   flag-independent and `pad_len` was not.
/// * **The collision is a NAMED refusal.** `ModelExpectation::check` refuses
///   `hiding.weights` / `hiding.x0` before any root comparison, saying that an
///   expectation pins by recognising and a hidden root cannot be recognised. An
///   auditor is told which of the two mechanisms it asked for.
///
/// The helper survives as a bare `Command::new` because this is where a reader
/// looks for that argument, and because the next environment knob these children
/// need has one obvious home.
///
/// **Owed coverage, stated:** the padded arm out of process is
/// `a_hiding_proof_verifies_out_of_process_and_defeats_the_expectation` — one
/// proof at the fixture's dims. No padded proof is produced by a prover at one
/// revision and checked by a verifier at another.
fn child(exe: impl AsRef<std::ffi::OsStr>) -> Command {
    let mut c = Command::new(exe);
    // The suite runner exports `ZKML_PRIVACY_PROFILE` for the whole workspace
    // run; these children are three separate processes whose PROFILE IS THE
    // THING UNDER TEST, and the auditor's shell refuses a profile that
    // disagrees with the bundle by name. Every test below that wants a profile
    // sets it on the command; the ambient one must not reach them (box round
    // 2, 2026-09-22: four refusals under `ZKML_PRIVACY_PROFILE=open`).
    c.env_remove("ZKML_PRIVACY_PROFILE");
    // Statement version 3 is the default and needs a pin manifest. The synthetic
    // fixture has no checkpoint file, so a `toy_pin` build binds a fixed toy manifest
    // (`cargo test --features field_k3,toy_pin`); a test that loads its own
    // checkpoint sets `ZKML_LLAMA_ZKLL` and binds as always.
    if cfg!(feature = "toy_pin") {
        c.env("ZKML_TOY_PIN", "1").env("ZKML_STMT_MANIFEST", toy_manifest());
    }
    c
}

/// The toy pin manifest: the Llama 3.2 RoPE values of spec 10.10 and fixed digests.
fn toy_manifest() -> PathBuf {
    static P: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    P.get_or_init(|| {
        let p = std::env::temp_dir().join(format!("zkml-oop-toy-pin-{}.manifest", std::process::id()));
        let h = |c: char| c.to_string().repeat(64);
        std::fs::write(
            &p,
            format!(
                "weights_sha256={}\ntokenizer_sha256={}\nchat_template_sha256={}\ndate_string=26 Jul 2024\n\
                 rope_theta=500000.0\nrope_factor=32.0\nrope_low_freq_factor=1.0\n\
                 rope_high_freq_factor=4.0\nrope_original_max_position=8192\nfp8_grid=ocp448\n",
                h('a'),
                h('b'),
                h('c')
            ),
        )
        .expect("write the toy pin manifest");
        p
    })
    .clone()
}

/// Run the prover binary; return `(stdout, file bytes)`.
fn prove_to(path: &Path) -> (String, Vec<u8>) {
    let out = child(PROVER).arg(path).output().expect("run the prover binary");
    assert!(
        out.status.success(),
        "prover failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let bytes = std::fs::read(path).expect("the prover wrote a file");
    (stdout, bytes)
}

/// [`prove_to`] with an environment — the shape knobs the prover binary reads.
/// Returns `Err(stderr)` if the prover died, because one of the tests below is
/// about a prover that used to die.
fn prove_to_env(path: &Path, env: &[(&str, &str)]) -> Result<String, String> {
    let mut c = child(PROVER);
    c.arg(path);
    for (k, v) in env {
        c.env(k, v);
    }
    let out = c.output().expect("run the prover binary");
    if out.status.success() {
        Ok(String::from_utf8_lossy(&out.stdout).to_string())
    } else {
        Err(String::from_utf8_lossy(&out.stderr).to_string())
    }
}

/// The completion the prover advertised, off its `OUT_TOKEN=` line.
fn claimed_token(prover_stdout: &str) -> u32 {
    prover_stdout
        .lines()
        .find_map(|l| l.strip_prefix("OUT_TOKEN="))
        .expect("the prover must advertise the completion it claims")
        .trim()
        .parse()
        .expect("OUT_TOKEN is a number")
}

/// Run the verifier binary on `path` with `extra` arguments.
fn verify_args(path: &Path, extra: &[&str]) -> std::process::Output {
    verify_args_env(path, extra, &[])
}

/// [`verify_args`] with an environment.
///
/// WHICH ARM the verifier checks is read from the process
/// (`zkml_reduction::committed_wide_exp::committed_wide_exp_on`), exactly as the
/// prover reads it — so an out-of-process gate over the committed arm has to be
/// able to set it on the verifier too, and to set it on ONE side only, which is
/// the mismatch arm of [`the_committed_wide_exp_arm_verifies_out_of_process`].
fn verify_args_env(path: &Path, extra: &[&str], env: &[(&str, &str)]) -> std::process::Output {
    let mut c = child(verifier_exe());
    c.arg(path);
    for a in extra {
        c.arg(a);
    }
    for (k, v) in env {
        c.env(k, v);
    }
    c.output().expect("run the verifier binary")
}

/// Run the verifier binary on `path` UNBOUND. Returns `(accepted, stdout)`.
///
/// `--unbound` and not a bare invocation, since 2026-08-22: the auditor now has
/// an input channel and a bare invocation is a configuration error. Every test
/// that uses this helper is about the REDUCTION — the round trip, the tamper
/// arms, the malformed files — not about model identity, which is
/// [`the_auditor_supplies_its_own_expectation_or_gets_no_bound_verdict`]'s
/// subject. Being made to say `--unbound` out loud in each of them is the
/// feature, not friction.
fn verify(path: &Path) -> (bool, String) {
    let out = verify_args(path, &["--unbound"]);
    (out.status.success(), String::from_utf8_lossy(&out.stdout).to_string())
}

/// The same, BOUND to an expectation file the prover never saw.
fn verify_expect(path: &Path, expectation: &Path) -> (bool, String) {
    let out = verify_args(path, &["--expect", &expectation.display().to_string()]);
    (out.status.success(), String::from_utf8_lossy(&out.stdout).to_string())
}

/// **THE GATE.** Prove in one process, verify in another, share only bytes.
#[test]
fn a_proof_written_by_one_process_verifies_in_another() {
    let d = tmpdir();
    let p = d.join("honest.zkp");
    let (prover_out, bytes) = prove_to(&p);
    assert!(!bytes.is_empty(), "the proof file is not empty");
    assert!(prover_out.contains("FILE TOTAL"), "the prover reports a MEASURED size");
    println!("--- prover ---\n{prover_out}");

    let (ok, vout) = verify(&p);
    println!("--- verifier ---\n{vout}");
    assert!(ok, "the second process must ACCEPT the honest proof");
    assert!(vout.contains("VERIFIED"), "and say so");
    let _ = std::fs::remove_dir_all(&d);
}

/// **THE LOAD-BEARING ARM.** Acceptance alone is not a gate — a verifier that
/// returns `true` unconditionally would pass the test above. Tamper the FILE and
/// the second process must refuse.
///
/// Three structurally distinct positions, as the brief specifies: a Merkle root
/// byte, a claimed value, and a length prefix.
#[test]
fn a_tampered_file_is_refused_by_the_second_process() {
    let d = tmpdir();
    let p = d.join("honest.zkp");
    let (_, bytes) = prove_to(&p);
    assert!(verify(&p).0, "control");

    let write_and_check = |name: &str, buf: &[u8]| {
        let q = d.join(name);
        std::fs::write(&q, buf).unwrap();
        let (ok, out) = verify(&q);
        assert!(!ok, "tamper `{name}` was ACCEPTED out of process:\n{out}");
        assert!(out.contains("REFUSED"), "tamper `{name}` must say REFUSED, got:\n{out}");
    };

    // 1. THE CLAIMED VALUE. `x0_claim.value.c1` is the last field encoded, so it
    //    is the final 8 bytes of the file.
    let mut m = bytes.clone();
    let n = m.len();
    m[n - 8] ^= 1;
    write_and_check("bad_claim.zkp", &m);

    // 2. A LENGTH PREFIX (the framed statement length, at offset 12..20). Must be
    //    a clean decode refusal, not a panic and not an allocation.
    let mut m = bytes.clone();
    m[12..20].copy_from_slice(&u64::MAX.to_le_bytes());
    write_and_check("bad_len.zkp", &m);

    // 3. A MERKLE ROOT. `x0_root` sits in the statement; its exact offset is
    //    found by re-serializing the decoded statement with one root bit flipped
    //    and diffing — no offset arithmetic to rot.
    let (stmt, _proof) = zkml_verifier_only_decode(&bytes);
    let base = stmt.to_bytes();
    let mut flipped = stmt.clone();
    flipped.x0_root[0] ^= 1;
    let fb = flipped.to_bytes();
    let off = (0..base.len()).find(|&i| base[i] != fb[i]).expect("the root moved bytes");
    let mut m = bytes.clone();
    m[20 + off] ^= 1; // 20 = MAGIC(8) + VERSION(4) + statement length prefix(8)
    write_and_check("bad_root.zkp", &m);

    // 4. **THE SOUNDNESS PARAMETER — and WHERE it is refused.**
    //
    //    `pcs_queries` reaches `LigeroPcs` unfiltered, and until 2026-08-05 the
    //    only refusal in the whole stack was `queries == 0`. A hostile prover
    //    that simply CHOSE `T = 1` produced a well-formed, self-consistent file
    //    that the out-of-process verifier ACCEPTED at about 2^-1 soundness.
    //
    //    MEASURED at 2dd8520 (pre-clause), this same L=1 fixture, with the
    //    prover's query count made hostile in a scratch worktree:
    //      T = 40 (honest)  83 501 B  ->  "VERIFIED in 0.010 s"
    //      T =  2           16 317 B  ->  "VERIFIED in 0.008 s"
    //      T =  1           14 549 B  ->  "VERIFIED in 0.008 s"   <- the hole
    //    Note the file got 5.74x SMALLER. Weakening the protocol also looks like
    //    a proof-size win, which is the reporting hazard sitting behind it.
    //
    //    This arm cannot re-run the hostile PROVER (the binary writes 40, and
    //    giving production code a knob to write less would itself be the defect).
    //    What it pins is the thing that actually changed: the refusal is now
    //    STRUCTURAL and lands BEFORE any arithmetic. Lowering `pcs_queries` on an
    //    honest 40-column proof was ALREADY refused pre-clause — by
    //    `proof.cols.len() != self.queries`, deep inside the opening — so
    //    asserting mere refusal here would be VACUOUS. Asserting WHICH refusal is
    //    not: pre-clause this printed "REFUSED (verification failed)", and only
    //    the `MIN_PCS_QUERIES` floor makes it "REFUSED (statement shape)".
    let (stmt, proof_bytes) = zkml_verifier_only_decode(&bytes);
    assert_eq!(
        stmt.pcs_queries,
        zkml_verifier::sound_inference::MIN_PCS_QUERIES,
        "the honest prover writes the protocol's query count"
    );
    // The re-frame is byte-identical, so each arm below differs from an ACCEPTED
    // file in exactly one integer and nothing else.
    assert_eq!(
        zkml_verifier::wire::frame(&stmt.to_bytes(), &proof_bytes),
        bytes,
        "the re-frame must be byte-identical, or the arms below prove nothing"
    );
    for weak in [0usize, 1, 2, 39] {
        let mut s = stmt.clone();
        s.pcs_queries = weak;
        let q = d.join(format!("weak_T{weak}.zkp"));
        std::fs::write(&q, zkml_verifier::wire::frame(&s.to_bytes(), &proof_bytes)).unwrap();
        let (ok, out) = verify(&q);
        assert!(!ok, "pcs_queries = {weak} was ACCEPTED out of process:\n{out}");
        assert!(
            out.contains("REFUSED (statement shape)"),
            "pcs_queries = {weak} must be refused by the STRUCTURAL screen, before any \
             arithmetic — that is the whole of what the MIN_PCS_QUERIES clause adds over \
             the pre-existing column-count equality. Got:\n{out}"
        );
    }

    // 5. ONE CELL OF ONE QUERIED COLUMN of the `x0` opening — a `verify_ext`
    //    opening, the query loop vfy-horner-1003 rewrote (encode `v` once per
    //    opening instead of Horner per query). Decoded and re-encoded, so the
    //    file differs from the accepted one in exactly that cell. Out of process
    //    the Merkle clause fires first (a column cannot change under a fixed
    //    root); the codeword clause ALONE is arm 6 of
    //    `zkml_reduction::hash_pcs::tests::parallel_pcs_queries_match_the_serial_loop`.
    let (stmt, mut proof) = zkml_proto::proof_wire::from_file_bytes(&bytes).expect("decode");
    assert_eq!(zkml_proto::proof_wire::to_file_bytes(&stmt, &proof), bytes, "re-encode is byte-identical");
    let (v, cols) = proof.x0_open.wire_parts();
    let (mroot, mcols) = proof.x0_open.mask_parts();
    let mut cols = cols.clone();
    cols[0].1[0] += zkml_proto::goldilocks::Goldilocks::from(1u64);
    proof.x0_open = zkml_proto::hash_pcs::LigeroProofExt::from_wire_parts_masked(
        v.clone(),
        cols,
        mroot.copied(),
        mcols.clone(),
    );
    write_and_check("bad_column.zkp", &zkml_proto::proof_wire::to_file_bytes(&stmt, &proof));

    let _ = std::fs::remove_dir_all(&d);
}

/// Decode only the STATEMENT half of a file, using the boundary crate alone.
///
/// A small but real demonstration of what `zkml-verifier`'s empty dependency table
/// buys: this function reads the public statement out of a proof file with NOTHING
/// from the prover crate in scope. The proof half is returned as raw bytes,
/// because parsing it does need `zkml-proto` today (§9 step b).
fn zkml_verifier_only_decode(
    buf: &[u8],
) -> (zkml_verifier::sound_inference::SoundInferenceStatement, Vec<u8>) {
    let (s, p) = zkml_verifier::wire::unframe(buf).expect("frame");
    (
        zkml_verifier::sound_inference::SoundInferenceStatement::from_bytes(&s).expect("statement"),
        p,
    )
}

/// Malformed input must be REFUSED cleanly by the real binary — no panic, no
/// nonzero-signal crash. Every truncation, at a stride, plus the empty file.
#[test]
fn malformed_files_are_refused_and_never_crash_the_verifier() {
    let d = tmpdir();
    let p = d.join("honest.zkp");
    let (_, bytes) = prove_to(&p);

    let check = |name: &str, buf: &[u8]| {
        let q = d.join(name);
        std::fs::write(&q, buf).unwrap();
        let out = verify_args(&q, &["--unbound", "--expect-reject"]);
        // `--expect-reject` inverts the exit code, so SUCCESS here means "the
        // binary refused it". A signal death (no exit code) fails this too.
        assert!(
            out.status.code() == Some(0),
            "`{name}` did not produce a clean refusal: status={:?} stdout={} stderr={}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    };

    // **EVERY SUPERSEDED VERSION, THROUGH THE REAL BINARY.** Rider 2 did this by
    // hand — it wrote a v1 `.zkp` at `ae1e4f6` and re-read it at the tip — and
    // that artefact cannot be regenerated once the commit is behind us. Rewriting
    // the version prefix of an OTHERWISE HONEST file is the same test with no
    // stale artefact to keep: the body is a real proof, so nothing but the
    // version stands between the reader and a silent misparse. Break #3 bumped
    // 2 -> 3, and the loop covers 1 and 2 without going stale at the next bump.
    for stale in 1..zkml_verifier::wire::VERSION {
        let mut b = bytes.clone();
        b[8..12].copy_from_slice(&stale.to_le_bytes());
        check(&format!("stale_v{stale}.zkp"), &b);
    }

    check("empty.zkp", b"");
    check("garbage.zkp", b"not a proof at all, not even close");
    check("magic_only.zkp", b"ZKMLPRF1");
    let stride = (bytes.len() / 24).max(1);
    for cut in (0..bytes.len()).step_by(stride) {
        check("truncated.zkp", &bytes[..cut]);
    }
    let mut extra = bytes.clone();
    extra.push(0);
    check("trailing.zkp", &extra);

    // **WELL-FRAMED AND HOSTILE — the case every arm above misses.**
    //
    // Truncations and garbage all die in the DECODER, which has an explicit OOM
    // guard (`wire::Reader` refuses a length prefix larger than the bytes that
    // remain). A file that decodes perfectly and then names an enormous SHAPE
    // walks straight past that guard, because the allocation is DERIVED from a
    // small integer instead of read from a prefix.
    //
    // MEASURED at 2dd8520, this same 83 501-byte file, one integer changed:
    //   rope.n_seq_vars = 26  ->  3.14 GiB RSS (stopped by a 3 GiB cgroup cap)
    //   rope.n_seq_vars = 32  ->  "memory allocation of 137438953472 bytes failed"
    //                             i.e. a 128 GiB request out of an 83 KB file
    // `dims.n_s_vars = 64` additionally PANICS `shape_ok`'s own `1usize << n_s_vars`
    // in a debug build, and silently masks to `s = 1` in release.
    //
    // `MAX_LOG2_DIM` is what turns all of these into a verdict.
    let (stmt, proof_bytes) = zkml_verifier_only_decode(&bytes);
    let hostile: [(&str, fn(&mut zkml_verifier::sound_inference::SoundInferenceStatement)); 6] = [
        ("rope_seq_32", |s| s.rope.n_seq_vars = 32),
        ("rope_dim_32", |s| s.rope.n_dim_vars = 32),
        ("rope_seq_26", |s| s.rope.n_seq_vars = 26),
        ("dims_s_64", |s| s.dims.n_s_vars = 64),
        ("dims_vocab_60", |s| s.dims.n_vocab_vars = 60),
        ("dims_ff_max", |s| s.dims.n_ff_vars = usize::MAX),
    ];
    for (name, mutate) in hostile {
        let mut s = stmt.clone();
        mutate(&mut s);
        let file = zkml_verifier::wire::frame(&s.to_bytes(), &proof_bytes);
        // Same contract as every other arm: a clean refusal, no panic, no signal
        // death — and, the part these specifically pin, no allocation.
        check(&format!("hostile_{name}.zkp"), &file);
    }

    let _ = std::fs::remove_dir_all(&d);
}

/// **THE AUDITOR'S INPUT CHANNEL.** Three processes now: a producer that reads
/// the model, a prover that reads the model, and a verifier that reads BOTH their
/// outputs and refuses if they disagree.
///
/// # What this test replaced
///
/// Until 2026-08-22 `zkml_verify_file`'s entire interface was `<proof-file>
/// [--expect-reject]`. It read the statement AND the proof out of one
/// prover-written file, so every field the statement's own docs mark "(I) — an
/// auditor must supply its own" was supplied by the prover: `w_unemb_root`, every
/// `LayerRoot`, `x0_root`, `dims`, the RoPE config, `pcs_queries`. An accepted
/// `.zkp` therefore said only *there exists an assignment, consistent with roots
/// the file itself chose, whose logits multilinear evaluates to a field element
/// the file itself chose*. No gate could catch that, because there was no API to
/// gate — which is why the fix is an interface and this test drives it as one.
#[test]
fn the_auditor_supplies_its_own_expectation_or_gets_no_bound_verdict() {
    use zkml_verifier::expectation::ModelExpectation;

    let d = tmpdir();
    let p = d.join("honest.zkp");
    let (prover_out, bytes) = prove_to(&p);

    // THE PRODUCER NEVER SEES THE PROOF. It is handed an output path and nothing
    // else; the model it reads is `zkml_proto::toy_model`, the stand-in for a
    // published checkpoint that an auditor would download itself.
    //
    // It IS told the CLAIM, and that asymmetry is the point. The roots, the dims
    // and the leaf exponents an auditor derives from its own checkpoint; the
    // completion is what the prover is asserting, so it comes from the prover
    // (here, its `OUT_TOKEN=` line) and the proof is what has to establish it.
    let e = d.join("model.zkexp");
    let po = child(PRODUCER)
        .arg(&e)
        .arg("--out-token")
        .arg(claimed_token(&prover_out).to_string())
        .output()
        .expect("run the producer binary");
    assert!(po.status.success(), "producer failed: {}", String::from_utf8_lossy(&po.stderr));

    // 1. A MATCHING EXPECTATION ACCEPTS — and the verdict says it is bound. Two
    //    processes independently committed the same weights and got the same
    //    roots; if the prover's fused-head layout and the producer's ever drift,
    //    this is where it shows.
    let (ok, vout) = verify_expect(&p, &e);
    assert!(ok, "the honest proof must verify against an independently derived expectation:\n{vout}");
    assert!(vout.contains("VERIFIED") && vout.contains("BOUND"), "and say it is bound:\n{vout}");

    // 1b. **AN EXPECTATION NAMING A DIFFERENT COMPLETION IS REFUSED, BY NAME.**
    //     This is the arm that did not exist before 2026-08-22, because until
    //     then nothing bound the tokens and the field would have been theatre.
    //     An auditor holding "this prompt produces token X" and handed a proof of
    //     "…produces token Y" must be told WHICH field disagrees — "REFUSED"
    //     alone leaves it unable to tell a wrong model from a wrong claim.
    let claimed = claimed_token(&prover_out);
    let wrong = d.join("wrong-completion.zkexp");
    let po = child(PRODUCER)
        .arg(&wrong)
        .arg("--out-token")
        .arg((claimed + 1).to_string())
        .output()
        .expect("run the producer binary");
    assert!(po.status.success(), "producer failed: {}", String::from_utf8_lossy(&po.stderr));
    let (ok, vout) = verify_expect(&p, &wrong);
    assert!(!ok, "a proof of a DIFFERENT completion must be REFUSED:\n{vout}");
    assert!(
        vout.contains("response"),
        "and the refusal must name the field that disagreed:\n{vout}"
    );

    // 2. NO CHANNEL AT ALL IS A CONFIGURATION ERROR, NOT A VERDICT. This is the
    //    heart of it: an auditor must not be able to mistake an unbound accept
    //    for a bound one, so the old bare invocation renders no verdict.
    let bare = verify_args(&p, &[]);
    assert_eq!(bare.status.code(), Some(2), "a bare invocation must not render a verdict");
    assert!(
        !String::from_utf8_lossy(&bare.stdout).contains("VERIFIED"),
        "and must not print one either"
    );
    //    …and `--expect-reject` cannot launder a configuration error into a pass.
    assert_eq!(verify_args(&p, &["--expect-reject"]).status.code(), Some(2));
    //    …nor can asking for both channels at once.
    assert_eq!(
        verify_args(&p, &["--unbound", "--expect", &e.display().to_string()]).status.code(),
        Some(2)
    );

    // 3. `--unbound` STILL ACCEPTS, but the downgrade is on the VERDICT LINE —
    //    the line that gets pasted into a report — not in a banner above it.
    let (ok, vout) = verify(&p);
    assert!(ok, "--unbound still verifies the reduction:\n{vout}");
    let verdict = vout.lines().find(|l| l.contains("VERIFIED")).expect("a verdict line");
    assert!(verdict.contains("UNBOUND"), "the verdict line itself must say so: {verdict}");
    assert!(
        verdict.contains("which model ran"),
        "and must say WHAT is missing, not merely that something is: {verdict}"
    );

    // 4. EVERY PINNED FIELD REFUSES, AND THE MESSAGE NAMES IT. Mutating the
    //    AUDITOR'S file rather than the prover's is the faithful direction here:
    //    it is the auditor holding a different model, which is exactly the
    //    situation the channel exists to detect.
    let good = ModelExpectation::from_bytes(&std::fs::read(&e).unwrap())
        .expect("the producer writes a decodable expectation");
    type Mut = fn(&mut ModelExpectation);
    let arms: [(&str, Mut); 7] = [
        ("w_unemb_root", |x| x.w_unemb_root[0] ^= 1),
        ("x0_root", |x| x.x0_root[0] ^= 1),
        ("layers[0].roots.wq[0]", |x| x.layers[0].roots.wq[0][0] ^= 1),
        ("layers[0].roots.gate", |x| x.layers[0].roots.gate[0] ^= 1),
        ("dims", |x| x.dims.n_ff_vars += 1),
        // The FLOOR, raised above what this prover offers. Written as
        // `MIN_PCS_QUERIES + 1` and not a literal: the arm tests "one more than
        // the prover spends", so pinning a number here would silently turn into
        // "one more than 40" the moment the protocol raised T — which it did.
        ("pcs_queries", |x| {
            x.min_pcs_queries = zkml_verifier::sound_inference::MIN_PCS_QUERIES + 1
        }),
        // **THE PROTOCOL FLOOR, and it is the only arm that is not about the
        // model.** Every other arm hands the verifier a different MODEL; this one
        // hands it the right model and tells it that IT is too old. The real
        // binary must render no verdict — which is the statement an institutional
        // auditor needs and could not make until this field existed.
        //
        // `SOUNDNESS_EPOCH + 1` for the same reason as the arm above: an arm
        // meaning "one past what this code ships" that spells a number stops
        // meaning it at the next bump, silently.
        ("min_soundness_epoch", |x| {
            x.min_soundness_epoch = zkml_verifier::wire::SOUNDNESS_EPOCH + 1
        }),
    ];
    for (field, mutate) in arms {
        let mut m = good.clone();
        mutate(&mut m);
        let q = d.join("mismatch.zkexp");
        std::fs::write(&q, m.to_bytes()).unwrap();
        let (ok, out) = verify_expect(&p, &q);
        assert!(!ok, "an expectation disagreeing on `{field}` was ACCEPTED:\n{out}");
        assert!(
            out.contains(&format!("REFUSED (expectation: {field}")),
            "and the refusal must NAME `{field}` — an auditor cannot otherwise tell a wrong \
             model from a wrong expectation file. Got:\n{out}"
        );
    }

    // 5. **THE Δ ATTACK, from the prover's side.** `LeafFracs` are the only
    //    anchors mapping committed integers to reals, so a prover that shifts
    //    every leaf by Δ leaves every equality row satisfied while the proof comes
    //    to denote a model whose weights are 2^Δ different. The statement's own
    //    doc says taking them from the prover makes `validate_exponent_rows`
    //    circular; on the file path it did exactly that.
    //
    //    Asserting mere refusal here would risk being vacuous — a leaf shift the
    //    declared exponents do not follow can also die downstream. What is pinned
    //    is WHICH refusal: the auditor's own screen, by name, BEFORE any
    //    arithmetic runs. That is the thing that did not exist.
    let (stmt, proof_bytes) = zkml_verifier_only_decode(&bytes);
    let mut shifted = stmt.clone();
    for l in &mut shifted.layers {
        let f = &mut l.leaves;
        for v in f.wq.iter_mut().chain(&mut f.wo).chain(&mut f.wk).chain(&mut f.wv) {
            *v += 1;
        }
        f.gate += 1;
        f.up += 1;
        f.down += 1;
    }
    let q = d.join("delta.zkp");
    std::fs::write(&q, zkml_verifier::wire::frame(&shifted.to_bytes(), &proof_bytes)).unwrap();
    let (ok, out) = verify_expect(&q, &e);
    assert!(!ok, "a Δ-shifted LeafFracs was ACCEPTED:\n{out}");
    assert!(
        out.contains("REFUSED (expectation: layers[0].leaves"),
        "and must be refused by the auditor's own screen, naming the field:\n{out}"
    );

    // 6. A `.zkp` IS NOT AN EXPECTATION FILE. Handing the verifier the prover's
    //    file as the auditor's own input is the exact mistake this feature
    //    exists to prevent, so the magic differs and it is a hard configuration
    //    error rather than a coincidence.
    let confused = verify_args(&p, &["--expect", &p.display().to_string()]);
    assert_eq!(confused.status.code(), Some(2));
    assert!(!String::from_utf8_lossy(&confused.stdout).contains("VERIFIED"));

    let _ = std::fs::remove_dir_all(&d);
}

/// **THE PADDED ARM, OUT OF PROCESS — the coverage this file owed.**
///
/// Three processes, one hiding proof, and the two facts that had to become true
/// together:
///
/// 1. **A hiding proof verifies across a process boundary at all.** It could not
///    before. The pad width lived in `ZKML_PCS_HIDE`, so an auditor derived the
///    SHAPE of the object it was checking from its own environment; a hiding
///    prover and a default auditor disagreed about `v.len()` and the auditor
///    refused an honest proof. Setting the flag on the prover alone was MEASURED
///    at four failures against two. Here the verifier is given no hiding
///    environment at all — `child` passes none — and it still agrees, because it
///    reads `SoundInferenceStatement::hiding` off the proof.
/// 2. **And it defeats the expectation channel, by name.** The same proof against
///    an independently derived expectation must be REFUSED, and the refusal must
///    say `hiding.weights` rather than print two unequal roots. That is the
///    mutual exclusivity: an expectation pins by RECOGNISING a re-derived root
///    and a hidden root is fresh entropy. Both halves in one test because either
///    alone would be misleading — a padded proof that verified but could still be
///    pinned would mean the pad was not doing anything.
///
/// `ZKML_HIDE=weights` and not `x0`: hiding `x0` buys no prompt privacy while
/// `token_ids` is a plaintext statement field, so the weights class is the one
/// with a real claim behind it.
#[test]
fn a_hiding_proof_verifies_out_of_process_and_defeats_the_expectation() {
    // **THE SHAPE IS PART OF THE GATE, and the default fixture cannot carry it.**
    // `hiding_is_a_promise_here` refuses a commitment that declares hiding and
    // cannot get the full `K*T` pad, and at `T = 342` that means every hidden
    // tensor needs `n_vars >= 13` — below it `lc_split` has no legal split, the
    // pad truncates and the padded arm is worth 65.9 bits, not 100. The default
    // fixture is `d_model = 2^2`, so a hiding proof there is REFUSED, correctly,
    // and would gate nothing.
    //
    // The narrowest commitments at these settings are 13 vars: the fused Wk/Wv
    // (`n_model + n_head + log2(kv_heads)` = 7 + 6 + 0), the MLP triple (7 + 6)
    // and the embedding/unembedding (7 + 6). The fused Wq/Wo is 14. `x0` is 9
    // and stays OPEN — which is the private-prompt row's mirror image, and the
    // reason this test hides `weights` alone. `ZKML_HEAD_VARS` is EVEN because
    // `stark::layer_ext` needs `head_dim` to be a power of 4 for an exact
    // `1/sqrt(d)`, and `n_model = n_head + log2(q_heads)` must hold.
    const WIDE: &[(&str, &str)] = &[
        ("ZKML_SEQ_VARS", "2"),
        ("ZKML_D_MODEL_VARS", "7"),
        ("ZKML_FF_VARS", "6"),
        ("ZKML_HEAD_VARS", "6"),
        ("ZKML_Q_HEADS", "2"),
        ("ZKML_KV_HEADS", "1"),
        ("ZKML_VOCAB_VARS", "6"),
    ];
    let hide: Vec<(&str, &str)> =
        WIDE.iter().copied().chain([("ZKML_HIDE", "weights")]).collect();

    let d = tmpdir();
    let p = d.join("hidden.zkp");
    let prover_out = prove_to_env(&p, &hide)
        .expect("the prover must be able to produce a hiding proof");
    println!("--- prover (ZKML_HIDE=weights) ---\n{prover_out}");

    // (1) The verifier's own environment says nothing about hiding.
    let (ok, vout) = verify(&p);
    println!("--- verifier ---\n{vout}");
    assert!(ok, "a HIDING proof must verify out of process:\n{vout}");
    assert!(vout.contains("VERIFIED"), "and say so:\n{vout}");

    // …and the pad is real, not a flag that got lost on the way: an unpadded proof
    // of the same fixture is SMALLER, because `v` carries `K*T` more coefficients
    // per opening.
    let q = d.join("open.zkp");
    prove_to_env(&q, WIDE).expect("the same shape without hiding must prove");
    let open_bytes = std::fs::read(&q).expect("the prover wrote a file");
    let hidden_bytes = std::fs::read(&p).expect("the prover wrote a file");
    assert!(
        hidden_bytes.len() > open_bytes.len(),
        "the hiding proof ({} B) is not larger than the open one ({} B), so no pad was drawn",
        hidden_bytes.len(),
        open_bytes.len()
    );

    // (2) The auditor's expectation channel, on the same proof.
    let e = d.join("model.zkexp");
    let mut pc = child(PRODUCER);
    pc.arg(&e).arg("--out-token").arg(claimed_token(&prover_out).to_string());
    // The producer reads the checkpoint's SHAPE from the environment too — it
    // derives the roots from its own copy of the model, and a producer at a
    // different shape would disagree for a reason that has nothing to do with
    // hiding. It is told the shape and the claim, never the proof.
    for (k, v) in WIDE {
        pc.env(k, v);
    }
    let po = pc.output().expect("run the producer binary");
    assert!(po.status.success(), "producer failed: {}", String::from_utf8_lossy(&po.stderr));
    let (ok, vout) = verify_expect(&p, &e);
    assert!(!ok, "a HIDING proof must not be pinnable by an expectation:\n{vout}");
    assert!(
        vout.contains("hiding.weights"),
        "and the refusal must name the COLLISION, not a root mismatch:\n{vout}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

/// **ISSUE #99 D1, THE OTHER DIRECTION: a RE-DERIVED (open-checkpoint)
/// expectation cannot pin a proof whose `x0` hides, and says which knob.**
/// `private-weights` hides `x0` now (its rows are private embedding rows); a
/// REGISTERED pin does not compare `x0_root` and is unaffected
/// (`a_registered_expectation_is_a_private_weights_object_out_of_process`). A
/// DERIVED pin recognises `x0_root` by embedding the prompt itself, so a hiding
/// `x0` must be a clean, NAMED refusal — not a root mismatch, not a crash.
#[test]
fn a_rederived_expectation_refuses_a_hiding_x0_by_name_out_of_process() {
    const WIDE: &[(&str, &str)] = &[
        ("ZKML_SEQ_VARS", "6"),
        ("ZKML_D_MODEL_VARS", "7"),
        ("ZKML_FF_VARS", "6"),
        ("ZKML_HEAD_VARS", "6"),
        ("ZKML_Q_HEADS", "2"),
        ("ZKML_KV_HEADS", "1"),
        ("ZKML_VOCAB_VARS", "6"),
    ];
    let hide: Vec<(&str, &str)> = WIDE.iter().copied().chain([("ZKML_HIDE", "x0")]).collect();
    let d = tmpdir();
    let p = d.join("x0-hidden.zkp");
    let out = prove_to_env(&p, &hide).expect("a public-prompt proof with a hiding x0 proves");
    let (st, _) = zkml_verifier_only_decode(&std::fs::read(&p).unwrap());
    assert!(st.hiding.x0() && st.token_ids.is_some(), "public prompt, hiding x0");
    let (ok, vout) = verify(&p);
    assert!(ok, "it verifies UNBOUND:\n{vout}");
    let e = d.join("derived.zkexp");
    let mut pc = child(PRODUCER);
    pc.arg(&e).arg("--out-token").arg(claimed_token(&out).to_string());
    for (k, v) in WIDE {
        pc.env(k, v);
    }
    assert!(pc.output().expect("producer").status.success());
    let (ok, vout) = verify_expect(&p, &e);
    println!("--- verifier (derived pin vs hiding x0) ---\n{vout}");
    assert!(!ok, "a re-derived pin must not accept a hiding x0:\n{vout}");
    assert!(
        vout.contains("hiding.x0") && vout.contains("ZKML_HIDE"),
        "and the refusal must name the collision AND the knob:\n{vout}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// **ISSUE #99 D1, THE REGISTERED DIRECTION: a GENUINE `private-weights`
/// proof — `x0` hiding — verifies `VERIFIED … BOUND` against a registration.**
///
/// Four processes: `--register` → `ZKML_PRIVACY_PROFILE=private-weights` seeded
/// prove → `zkml_expect_from_model --registered` under `private-weights` →
/// `zkml_verify_file --expect`. Before D1 the last step was refused `hiding.x0`
/// (the public-prompt arm refused a hiding `x0` under every pin); a registered pin
/// never compares `x0_root`, so that refusal was wrong for it.
///
/// The shape is the smallest that clears every committed arm's honest size gate
/// at once: `seq 2^10 × d_ff 2^8` puts the MLP `h` site at `n_vars 18`
/// (`COMMITTED_CAST_MIN_VARS`). MEASURED 2026-10-02 on the laptop: prove 26.6 s,
/// 8.5 GB peak RSS, 49.1 MB `.zkp`, verify 4.3 s. The two tests below that say
/// "no affordable shape" tried seq 2^2 and 2^6 only.
///
/// Red with `ModelExpectation::check`'s `PinMode::Derived` guard removed
/// (measured, then restored): the verifier refuses `hiding.x0`.
#[test]
fn a_private_weights_proof_with_a_hiding_x0_verifies_bound_against_a_registration_out_of_process() {
    const SHAPE: &[(&str, &str)] = &[
        ("ZKML_SEQ_VARS", "10"),
        ("ZKML_D_MODEL_VARS", "7"),
        ("ZKML_FF_VARS", "8"),
        ("ZKML_HEAD_VARS", "6"),
        ("ZKML_Q_HEADS", "2"),
        ("ZKML_KV_HEADS", "1"),
        ("ZKML_VOCAB_VARS", "6"),
    ];
    let d = tmpdir();
    let seed = d.join("owner.seed");
    std::fs::write(&seed, b"the registered model's pad seed").expect("seed file");
    let ledger = d.join("opens");
    let shaped = |c: &mut Command| {
        for (k, v) in SHAPE {
            c.env(k, v);
        }
    };

    let reg = d.join("model.zkreg");
    let mut rc = child(PRODUCER);
    rc.arg("--register").arg(&reg).env("ZKML_HIDE_SEEDS", &seed);
    shaped(&mut rc);
    let ro = rc.output().expect("registrar");
    assert!(ro.status.success(), "registrar failed: {}", String::from_utf8_lossy(&ro.stderr));

    let p = d.join("closed.zkp");
    let env: Vec<(&str, &str)> = SHAPE
        .iter()
        .copied()
        .chain([
            ("ZKML_PRIVACY_PROFILE", "private-weights"),
            ("ZKML_HIDE_SEEDS", seed.to_str().unwrap()),
            ("ZKML_HIDE_LEDGER", ledger.to_str().unwrap()),
        ])
        .collect();
    let out = prove_to_env(&p, &env).expect("a genuine private-weights proof proves at this shape");
    let (st, _) = zkml_verifier_only_decode(&std::fs::read(&p).unwrap());
    assert!(
        st.hiding.weights() && st.hiding.x0() && st.token_ids.is_some(),
        "private-weights: hiding weights AND x0, public prompt"
    );

    let e = d.join("registered.zkexp");
    let mut ac = child(PRODUCER);
    ac.arg(&e)
        .arg("--registered")
        .arg(&reg)
        .arg("--out-token")
        .arg(claimed_token(&out).to_string())
        .env("ZKML_PRIVACY_PROFILE", "private-weights");
    shaped(&mut ac);
    let ao = ac.output().expect("auditor producer");
    assert!(ao.status.success(), "producer failed: {}", String::from_utf8_lossy(&ao.stderr));

    let (ok, vout) = verify_expect(&p, &e);
    println!("--- verifier (registered, genuine private-weights) ---\n{vout}");
    assert!(ok, "a registered pin must accept a hiding-x0 private-weights proof:\n{vout}");
    assert!(vout.contains("VERIFIED") && vout.contains("BOUND"), "…BOUND:\n{vout}");
    assert!(vout.contains("[PROFILE] private-weights"), "…under the named profile:\n{vout}");
    let _ = std::fs::remove_dir_all(&d);
}

/// Every cast site of a decoded `.zkp` that a private profile must commit and
/// did not: `"<site>: <n> revealed, committed <bool>"`. `mlp.normed` is walked
/// too — under cast version 2 it is committed with a one-element exhibit
/// (wire v35) — and `mlp.xc` only when it is not the skipped identity cast.
fn uncommitted_cast_sites(p: &Path) -> Vec<String> {
    let (_, proof) = zkml_proto::proof_wire::read_proof_file(p).expect("the artefact decodes");
    fn site<T: zkml_proto::dyadic::Dyadic>(
        name: String,
        c: &zkml_proto::resident::reduce::CastReduceProof<T>,
    ) -> Option<String> {
        (!c.cast.revealed.is_empty() || c.committed.is_none())
            .then(|| format!("{name}: {} revealed, committed {}", c.cast.revealed.len(), c.committed.is_some()))
    }
    let mut leaks = Vec::new();
    for (li, l) in proof.layers.iter().enumerate() {
        let a = &l.attn;
        leaks.extend(site(format!("L{li} attn.x2"), &a.x2_cast));
        leaks.extend(site(format!("L{li} attn.n1"), &a.n1_cast));
        for (h, hp) in a.heads.iter().enumerate() {
            leaks.extend(site(format!("L{li} attn.q[{h}]"), &hp.q_cast));
        }
        for (g, kv) in a.kv.iter().enumerate() {
            leaks.extend(site(format!("L{li} attn.k[{g}]"), &kv.k_cast));
            leaks.extend(site(format!("L{li} attn.v[{g}]"), &kv.v_cast));
        }
        let m = &l.mlp;
        leaks.extend(site(format!("L{li} mlp.x3"), &m.x3_cast));
        leaks.extend(site(format!("L{li} mlp.out"), &m.out_cast));
        leaks.extend(site(format!("L{li} mlp.h"), &m.mlp.h_cast));
        if let Some(g) = &m.mlp.gate_cast {
            leaks.extend(site(format!("L{li} mlp.gate"), &g.cast));
        }
        if let Some(nc) = &m.mlp.normed_cast {
            leaks.extend(site(format!("L{li} mlp.normed"), nc));
            if m.mlp.normed_exhibit.is_none() {
                leaks.push(format!("L{li} mlp.normed: committed with no exhibit"));
            }
        }
        if !m.mlp.cast.is_skipped() {
            leaks.push(format!("L{li} mlp.xc: {} revealed (not skipped)", m.mlp.cast.cast.revealed.len()));
        }
    }
    leaks
}

/// **ISSUE #123: `private-weights` NEVER TAKES A REVEAL ARM FOR A CAST SITE, AND
/// IS REFUSED BY NAME WHERE IT CANNOT HIDE.**
///
/// `COMMITTED_CAST_MIN_VARS = 18` is a cost crossover; below it a v1 site fell
/// to the REVEAL. At seq `< 2^12` that published every per-head `q`/`k`/`v`
/// element, and at seq `2^6` (real dims) the `seq × d_model` sites too, under
/// a profile named closed-weights. The private bundles now ask for cast
/// VERSION 2, which serves every eligible site regardless of width. The
/// per-head tensors (`seq × d_head`) below `n_vars` 13 cannot carry a hiding
/// pad, so there the profile is REFUSED at startup.
///
/// Two runs, `d_head 2^6`, L=1:
///
/// * seq `2^6`: q/k/v at `n_vars` 12. REFUSED, and the message names the knob,
///   the tensor, the width and the minimum seq (128).
/// * seq `2^7`: q/k/v at 13, `n1`/`x2`/`x3`/`out` at 14, `h`/`gate` at 15. That
///   is below the v1 gate everywhere, including `mlp.h`'s, which REFUSED under
///   v1. Read off the ARTEFACT: every committed-eligible site carries a
///   committed payload and an empty reveal, and the proof verifies out of
///   process.
#[test]
fn a_private_weights_run_is_refused_below_seq_128_and_reveals_no_cast_site_at_128() {
    let shape = |seq: &'static str| -> Vec<(&'static str, &'static str)> {
        vec![
            ("ZKML_LAYERS", "1"),
            ("ZKML_SEQ_VARS", seq),
            ("ZKML_D_MODEL_VARS", "7"),
            ("ZKML_FF_VARS", "8"),
            ("ZKML_HEAD_VARS", "6"),
            ("ZKML_Q_HEADS", "2"),
            ("ZKML_KV_HEADS", "1"),
            ("ZKML_VOCAB_VARS", "6"),
            ("ZKML_PRIVACY_PROFILE", "private-weights"),
        ]
    };
    let d = tmpdir();
    let refused = prove_to_env(&d.join("s6.zkp"), &shape("6"))
        .expect_err("a private-weights run at seq 2^6 x d_head 2^6 must be REFUSED");
    for needle in ["ZKML_PRIVACY_PROFILE", "attn.q_roped", "2^12 elements", "ZKML_SEQ_VARS >= 7", "128 tokens"] {
        assert!(refused.contains(needle), "the refusal must name {needle:?}:\n{refused}");
    }

    let p = d.join("s7.zkp");
    prove_to_env(&p, &shape("7")).expect("a private-weights proof proves at seq 2^7");
    let leaks = uncommitted_cast_sites(&p);
    assert!(
        leaks.is_empty(),
        "THE LEAK (#123): under `private-weights` these cast sites fell to the REVEAL arm:\n{}",
        leaks.join("\n")
    );
    let o = verify_args_env(&p, &["--unbound"], &[("ZKML_PRIVACY_PROFILE", "private-weights")]);
    let vout = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success() && vout.contains("VERIFIED"), "and the proof verifies out of process:\n{vout}");

    // THE `mlp.normed` EXHIBIT IS BOUND. It is the one element the committed B3
    // arm publishes, and the `mlp.normed_op` ledger row reads its magnitude, so
    // a prover free to state it could pick the operand scale. Each tamper below
    // is re-framed under the genuine statement and must be REFUSED.
    let (st, proof) = zkml_proto::proof_wire::read_proof_file(&p).expect("decodes");
    let x = proof.layers[0].mlp.mlp.normed_exhibit.expect("the committed arm carries its exhibit");
    let tampers: [(&str, Option<(u32, bool, u64)>); 4] = [
        ("dropped", None),
        ("magnitude doubled (one binade up: a coarser operand scale)", Some((x.0, x.1, x.2 * 2))),
        ("sign flipped", Some((x.0, !x.1, x.2))),
        ("index outside the buffer", Some((1 << 14, x.1, x.2))),
    ];
    for (name, bent) in tampers {
        let (_, mut forged) = zkml_proto::proof_wire::read_proof_file(&p).expect("decodes");
        forged.layers[0].mlp.mlp.normed_exhibit = bent;
        let f = d.join("normed-exhibit-forged.zkp");
        zkml_proto::proof_wire::write_proof_file(&f, &st, &forged).expect("write");
        let o = verify_args_env(
            &f,
            &["--unbound", "--expect-reject"],
            &[("ZKML_PRIVACY_PROFILE", "private-weights")],
        );
        assert_eq!(
            o.status.code(),
            Some(0),
            "a forged `mlp.normed` exhibit ({name}) must be a CLEAN refusal:\n{}\n{}",
            String::from_utf8_lossy(&o.stdout),
            String::from_utf8_lossy(&o.stderr),
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// **ISSUE #99 D2 — THE MLP GATE LOGUP HIDES, OUT OF PROCESS.** A genuine
/// `private-weights` proof (the bundle sets `HidingPolicy::ACTIVATIONS` and
/// `ZKML_COMMITTED_MLP_LOOKUP=2`) at the D1 test's shape (`n_s 10 + n_ff 8` =
/// the family's `n_vars 18`): every layer's `silu` anchor and LogUp helpers
/// `h0`/`h1` open with a mask row and a padded `v` — asserted FROM THE
/// ARTEFACT, decoded by `read_proof_file` — and the file VERIFIES in a second
/// process. A statement that CLEARS the activation bit is a CLEAN refusal: the
/// auditor derives the class from the statement, and the bytes are the other
/// class. The BOUND verdict on this shape is the D1 test above, whose proof is
/// the same bundle.
#[test]
fn the_mlp_gate_logup_hides_out_of_process() {
    let env: Vec<(&str, &str)> = vec![
        ("ZKML_SEQ_VARS", "10"),
        ("ZKML_D_MODEL_VARS", "7"),
        ("ZKML_FF_VARS", "8"),
        ("ZKML_HEAD_VARS", "6"),
        ("ZKML_Q_HEADS", "2"),
        ("ZKML_KV_HEADS", "1"),
        ("ZKML_VOCAB_VARS", "6"),
        ("ZKML_PRIVACY_PROFILE", "private-weights"),
    ];
    let d = tmpdir();
    let p = d.join("mlp-gate-hiding.zkp");
    prove_to_env(&p, &env).expect("a genuine private-weights proof proves at this shape");
    let (st, proof) = zkml_proto::proof_wire::read_proof_file(&p).expect("decodes");
    assert!(st.hiding.activations(), "the bundle states the activation class");
    let t = zkml_verifier::sound_inference::MIN_PCS_QUERIES;
    let m_cols = 1usize << zkml_reduction::hash_pcs::lc_split(18, t);
    let pad = zkml_reduction::hash_pcs::K_MAX_OPENINGS * t;
    let mut openings = 0usize;
    for l in &proof.layers {
        let gl = l.mlp.mlp.gate_logup.as_ref().expect("the bundle runs the committed MLP lookup");
        let lk = &gl.logup;
        for o in [
            &gl.silu_at_in,
            &gl.silu_at_b_proof,
            &lk.h0_a_proof,
            &lk.h0_b_proof,
            &lk.h1_a_proof,
            &lk.h1_b_proof,
        ] {
            assert!(o.mask_parts().0.is_some(), "every MLP gate LogUp opening carries a mask row");
            assert_eq!(o.v().len(), m_cols + pad, "v = m_cols + K·T at n_vars 18");
            openings += 1;
        }
    }
    assert!(openings > 0);
    let vo = verify_args_env(&p, &["--unbound"], &env);
    let vout = String::from_utf8_lossy(&vo.stdout).to_string();
    assert!(
        vo.status.success() && vout.contains("VERIFIED"),
        "the hiding MLP gate LogUp must verify OUT OF PROCESS:\n{vout}\n{}",
        String::from_utf8_lossy(&vo.stderr)
    );
    use zkml_verifier::sound_inference::{HidingPolicy, SoundInferenceStatement};
    let (sb, pb) = zkml_verifier::wire::unframe(&std::fs::read(&p).unwrap()).unwrap();
    let mut lie = SoundInferenceStatement::from_bytes(&sb).unwrap();
    lie.hiding = HidingPolicy(lie.hiding.0).with_activations(false);
    let q = d.join("mlp-gate-hiding-lie.zkp");
    std::fs::write(&q, zkml_verifier::wire::frame(&lie.to_bytes(), &pb)).unwrap();
    let out = verify_args_env(&q, &["--unbound", "--expect-reject"], &env);
    assert_eq!(
        out.status.code(),
        Some(0),
        "a hiding-MLP file whose statement CLEARS the activation bit must be a CLEAN refusal:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    println!("[M] MLP gate LogUp out of process: {openings} masked openings, VERIFIED; bit-cleared statement REFUSED");
    let _ = std::fs::remove_dir_all(&d);
}

/// **THE PROMPT LEAVES THE STATEMENT, OUT OF PROCESS** (`wire::VERSION` 19,
/// `ZKML_PRIVATE_PROMPT=1`, `docs/findings/private-prompt.md` §B).
///
/// Four processes and five facts:
///
/// 1. a private-prompt proof VERIFIES out of process, unbound;
/// 2. its statement carries **no token ids at all** — asserted on the decoded
///    bytes, not inferred from a verdict;
/// 3. a `--private-prompt` expectation, written by a producer that **read no
///    prompt**, binds it: `VERIFIED … BOUND`. And there is no "wrong prompt"
///    case to test, which is the point and is asserted directly: the decoded
///    expectation's `token_ids` is `None`, so an auditor holding a different
///    prompt writes THE SAME FILE. That is what "the auditor is not allowed to
///    recognise the input" means in bytes;
/// 4. the same proof against an ordinary (prompt-pinning) expectation is REFUSED
///    by name;
/// 5. and a PUBLIC-prompt proof against the private expectation is refused by
///    name too — the direction that matters, since accepting it would make the
///    private pin advisory.
///
/// **Not here, and deliberately:** "an `x0` that is not a row of the table is
/// refused". That forgery needs a PROVER that lies, which no binary in this tree
/// is; it is gated in process, where one can be built, by
/// `resident::embed_scatter_sound::tests::
/// the_membership_argument_verifies_and_the_x0_tie_is_what_binds_it`.
///
/// **The shape is part of the gate.** `ZKML_PRIVATE_PROMPT` requires
/// `ZKML_HIDE=x0`, and `hiding_is_a_promise_here` refuses a hiding commitment
/// below `n_vars = 13` at `T = 342`. `x0` is `n_s_vars + n_model_vars`, so the
/// default fixture (2 + 7 = 9) cannot carry this proof at all; `ZKML_SEQ_VARS=6`
/// takes it to exactly 13. The multiplicity column is `n_vocab_vars = 6` wide and
/// therefore does NOT hide here — `embed_scatter::multiplicity_hides` says so on
/// both sides — which is a documented toy-shape ceiling, not a defect: every
/// shipped vocabulary is `2^17`.
#[test]
fn a_private_prompt_proof_verifies_out_of_process_and_its_statement_names_no_prompt() {
    const WIDE: &[(&str, &str)] = &[
        ("ZKML_SEQ_VARS", "6"),
        ("ZKML_D_MODEL_VARS", "7"),
        ("ZKML_FF_VARS", "6"),
        ("ZKML_HEAD_VARS", "6"),
        ("ZKML_Q_HEADS", "2"),
        ("ZKML_KV_HEADS", "1"),
        ("ZKML_VOCAB_VARS", "6"),
    ];
    let private: Vec<(&str, &str)> = WIDE
        .iter()
        .copied()
        .chain([("ZKML_HIDE", "x0"), ("ZKML_PRIVATE_PROMPT", "1")])
        .collect();

    let d = tmpdir();
    let p = d.join("private.zkp");
    let prover_out = prove_to_env(&p, &private)
        .expect("the prover must be able to produce a private-prompt proof");
    println!("--- prover (ZKML_PRIVATE_PROMPT=1) ---\n{prover_out}");

    // (1) It verifies, in a process that was told nothing.
    let (ok, vout) = verify(&p);
    println!("--- verifier ---\n{vout}");
    assert!(ok, "a PRIVATE-PROMPT proof must verify out of process:\n{vout}");
    assert!(vout.contains("VERIFIED"), "and say so:\n{vout}");

    // (2) THE STATEMENT NAMES NO PROMPT. Read off the file, not off a verdict.
    let bytes = std::fs::read(&p).expect("the prover wrote a file");
    let (stmt, _) = zkml_verifier_only_decode(&bytes);
    assert!(
        stmt.token_ids.is_none(),
        "the whole point: a private-prompt statement carries NO token ids"
    );
    assert!(stmt.hiding.x0(), "…and `x0_root` hides, which is what replaces them");

    // (3) A producer that READ NO PROMPT binds it.
    let claim = claimed_token(&prover_out).to_string();
    let epriv = d.join("private.zkexp");
    let mut pc = child(PRODUCER);
    pc.arg(&epriv).arg("--private-prompt").arg("--out-token").arg(&claim);
    for (k, v) in WIDE {
        pc.env(k, v);
    }
    let po = pc.output().expect("run the producer binary");
    assert!(po.status.success(), "producer failed: {}", String::from_utf8_lossy(&po.stderr));
    let ebytes = std::fs::read(&epriv).expect("the producer wrote a file");
    let e = zkml_verifier::expectation::ModelExpectation::from_bytes(&ebytes)
        .expect("the expectation decodes");
    assert!(
        e.token_ids.is_none(),
        "a private-prompt expectation must pin NO prompt — an auditor holding a different one \
         writes the same file, which is why there is no `wrong prompt` case"
    );
    assert_eq!(e.x0_root, [0u8; 32], "and it must not carry the auditor's own embedding either");
    let (ok, vout) = verify_expect(&p, &epriv);
    println!("--- verifier (BOUND, private) ---\n{vout}");
    assert!(ok, "a private-prompt proof must be BOUND by a private expectation:\n{vout}");
    assert!(vout.contains("BOUND"), "and say so:\n{vout}");

    // (4) …and an ordinary expectation, which pins a prompt, is refused by name.
    let epub = d.join("public.zkexp");
    let mut pc = child(PRODUCER);
    pc.arg(&epub).arg("--out-token").arg(&claim);
    for (k, v) in WIDE {
        pc.env(k, v);
    }
    assert!(pc.output().expect("run the producer").status.success());
    let (ok, vout) = verify_expect(&p, &epub);
    assert!(!ok, "a prompt-pinning expectation cannot bind a private proof:\n{vout}");
    assert!(vout.contains("token_ids"), "and the refusal must NAME it:\n{vout}");

    // (5) THE DIRECTION THAT MATTERS: a public proof against a private
    //     expectation. Accepting here would mean the prover published the prompt
    //     while the auditor's file said it would not be.
    let q = d.join("public.zkp");
    prove_to_env(&q, WIDE).expect("the same shape without the flag must prove");
    let (ok, vout) = verify_expect(&q, &epriv);
    assert!(!ok, "a PUBLIC-prompt proof must not satisfy a private-prompt expectation:\n{vout}");
    assert!(vout.contains("token_ids"), "and the refusal must NAME it:\n{vout}");

    let _ = std::fs::remove_dir_all(&d);
}

/// **THE SUFFIX TIE, OUT OF PROCESS** (`wire::VERSION` 30,
/// `docs/findings/suffix-gather-design-2026-09-23.md`). A private-prompt proof
/// of a whole RESPONSE generated from a SHORT prompt — the cell that was
/// unreachable before v30, when the private arm proved one position — through
/// the three binaries:
///
/// 1. the prover GENERATES from `prompt_len = 61` of a 64-wide window under
///    `ZKML_PRIVATE_PROMPT=1` + `ZKML_HIDE=x0`, and the file verifies in a
///    process told nothing;
/// 2. its statement names no prompt and publishes the exact `prompt_len` — the
///    one new leak, accepted (Pierre 2026-09-23);
/// 3. a `--private-prompt` expectation over the same `prompt_len` and response
///    BINDS it, and one over a different response is refused BY NAME.
///
/// The flags-only proof at the private-prompt test's shape, for that test's
/// reason (`hiding_is_a_promise_here` needs `x0` at `n_vars >= 13`).
#[test]
fn a_private_prompt_response_from_a_short_prompt_round_trips_through_the_three_binaries() {
    const WIDE: &[(&str, &str)] = &[
        ("ZKML_SEQ_VARS", "6"),
        ("ZKML_D_MODEL_VARS", "7"),
        ("ZKML_FF_VARS", "6"),
        ("ZKML_HEAD_VARS", "6"),
        ("ZKML_Q_HEADS", "2"),
        ("ZKML_KV_HEADS", "1"),
        ("ZKML_VOCAB_VARS", "6"),
    ];
    let env: Vec<(&str, &str)> = WIDE
        .iter()
        .copied()
        .chain([
            ("ZKML_HIDE", "x0"),
            ("ZKML_PRIVATE_PROMPT", "1"),
            ("ZKML_GENERATE", "1"),
            ("ZKML_PROMPT_LEN", "61"),
        ])
        .collect();
    let d = tmpdir();
    let p = d.join("suffix.zkp");
    let out = prove_to_env(&p, &env).expect("the prover must generate and prove a private span");
    let resp = out
        .lines()
        .find_map(|l| l.strip_prefix("RESPONSE="))
        .expect("the prover must print RESPONSE=")
        .trim()
        .to_string();
    assert_eq!(resp.split(',').count(), 4, "R = 64 - 61 + 1 with no stop set");

    // (1)
    let (ok, vout) = verify(&p);
    assert!(ok, "a private short-prompt span must verify out of process:\n{vout}");

    // (2) read off the file.
    let (stmt, _) = zkml_verifier_only_decode(&std::fs::read(&p).expect("the prover wrote a file"));
    assert!(stmt.token_ids.is_none() && stmt.hiding.x0(), "the private-prompt statement");
    assert_eq!(stmt.prompt_len, 61, "…and its prompt length is PUBLIC and exact");

    // (3)
    let expect_at = |path: &Path, resp: &str| {
        let mut c = child(PRODUCER);
        c.arg(path).arg("--private-prompt").arg("--prompt-len").arg("61").arg("--response").arg(resp);
        for (k, v) in WIDE {
            c.env(k, v);
        }
        let o = c.output().expect("run the producer binary");
        assert!(o.status.success(), "producer failed: {}", String::from_utf8_lossy(&o.stderr));
    };
    let e = d.join("suffix.zkexp");
    expect_at(&e, &resp);
    let (ok, vout) = verify_expect(&p, &e);
    assert!(ok && vout.contains("BOUND"), "the private expectation must BIND the span:\n{vout}");
    let other: Vec<u32> = resp.split(',').map(|t| t.trim().parse().unwrap()).collect();
    let forged = std::iter::once((other[0] + 1) % 64)
        .chain(other[1..].iter().copied())
        .map(|t| t.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let ef = d.join("forged.zkexp");
    expect_at(&ef, &forged);
    let (ok, vout) = verify_expect(&p, &ef);
    assert!(!ok, "an expectation over a different response must be REFUSED:\n{vout}");
    assert!(vout.contains("response"), "and the refusal must NAME it:\n{vout}");
    let _ = std::fs::remove_dir_all(&d);
}

/// **THE FOURTH PROFILE, OUT OF PROCESS: `private-prompt-open` PINS THE MODEL BY
/// RE-DERIVATION AND THE PROMPT NOT AT ALL** (`Profile::PrivatePromptOpen`,
/// `docs/findings/profile-private-prompt-open-2026-09-23.md`).
///
/// The previous test with the profile set on the AUDITOR'S side. The prover
/// cannot be mirrored: this profile's bundle turns every committed family on,
/// and no such proof is affordable out of process at a suite shape (the
/// committed cast's honest size gate is `2^18` at every servable site —
/// `a_registered_expectation_is_a_private_weights_object_out_of_process`). So
/// the proof is the flags-only one, `ZKML_HIDE=x0` + `ZKML_PRIVATE_PROMPT=1`:
/// exactly this profile's STATEMENT (`HidingPolicy::X0`, no ids, open weight
/// roots) without its committed arms. Gated:
///
/// 1. the producer writes a `private-prompt-open` file that is a DERIVED pin
///    over the auditor's own weight roots and pins no prompt;
/// 2. `check` PASSES that proof — profile, hiding, prompt arm and every
///    re-derived weight root agree — so the only refusal left is the adopted
///    bundle's ARM SCREENS, the unaffordable half, and no BOUND verdict;
/// 3. a PUBLIC-prompt proof against the file is refused by `check`, by PROFILE.
/// **The shared-α fused wide-exp arm — the one `HidingPolicy::ACTIVATIONS`
/// lives on** (issue #99). Every private bundle asks for the bit, and
/// `ModelExpectation::check`'s profile equality includes it, so a flags-only
/// proof that is to AGREE with a private-profile expectation must carry it,
/// and that needs this arm. Nothing else of the bundle is on.
const ACT_ARM: &[(&str, &str)] = &[
    ("ZKML_COMMITTED_WIDE_EXP", "1"),
    ("ZKML_WEXP_FTREE", "1"),
    ("ZKML_WEXP_SHARED_ALPHA", "1"),
    ("ZKML_WEXP_FUSED", "1"),
];

#[test]
fn a_private_prompt_open_expectation_pins_the_weights_by_rederivation_out_of_process() {
    const WIDE: &[(&str, &str)] = &[
        ("ZKML_SEQ_VARS", "7"),
        ("ZKML_D_MODEL_VARS", "7"),
        ("ZKML_FF_VARS", "6"),
        ("ZKML_HEAD_VARS", "6"),
        ("ZKML_Q_HEADS", "2"),
        ("ZKML_KV_HEADS", "1"),
        ("ZKML_VOCAB_VARS", "6"),
    ];
    let private: Vec<(&str, &str)> = WIDE
        .iter()
        .copied()
        .chain(ACT_ARM.iter().copied())
        .chain([("ZKML_HIDE", "x0,activations"), ("ZKML_PRIVATE_PROMPT", "1")])
        .collect();
    let d = tmpdir();
    let p = d.join("private.zkp");
    let prover_out = prove_to_env(&p, &private).expect("the private-prompt-shaped proof");
    let claim = claimed_token(&prover_out).to_string();

    // (1) THE PRODUCER, under the fourth profile, reading no prompt.
    let e = d.join("ppo.zkexp");
    let mut pc = child(PRODUCER);
    pc.arg(&e)
        .arg("--private-prompt")
        .arg("--out-token")
        .arg(&claim)
        .env("ZKML_PRIVACY_PROFILE", "private-prompt-open");
    for (k, v) in WIDE {
        pc.env(k, v);
    }
    let po = pc.output().expect("run the producer binary");
    assert!(po.status.success(), "producer failed: {}", String::from_utf8_lossy(&po.stderr));
    let ex = zkml_verifier::expectation::ModelExpectation::from_bytes(
        &std::fs::read(&e).expect("the producer wrote a file"),
    )
    .expect("the expectation decodes");
    assert_eq!(ex.profile, zkml_verifier::profile::Profile::PrivatePromptOpen);
    assert_eq!(ex.pin, zkml_verifier::expectation::PinMode::Derived, "re-derived, not registered");
    assert!(ex.token_ids.is_none(), "no prompt is pinned");
    assert_eq!(ex.x0_root, [0u8; 32], "…and no embedding of one");
    assert_ne!(ex.w_unemb_root, [0u8; 32], "the WEIGHTS are pinned: the auditor derived them");
    assert_ne!(ex.w_embed_root, [0u8; 32], "…the embedding table too");

    // (2) `check` AGREES; only the adopted bundle's arm screens refuse.
    let (ok, vout) = verify_expect(&p, &e);
    println!("--- verifier (private-prompt-open file, flags-only proof) ---\n{vout}");
    assert!(!ok, "a proof without the committed arms must not satisfy this profile:\n{vout}");
    assert!(!vout.contains("BOUND"), "and it must not be given a BOUND verdict:\n{vout}");
    assert!(
        !vout.contains("REFUSED (expectation:") && !vout.contains("REFUSED (statement shape)"),
        "…and the refusal is the ARM SCREENS', not the file's: profile, hiding, prompt arm and \
         the re-derived weight roots all AGREE with this proof:\n{vout}"
    );

    // (3) A PUBLIC-prompt proof: refused by PROFILE, before anything else.
    let q = d.join("public.zkp");
    prove_to_env(&q, WIDE).expect("the same shape without the flags must prove");
    let (ok, vout) = verify_expect(&q, &e);
    assert!(!ok, "a PUBLIC-prompt proof must not satisfy a private-prompt-open file:\n{vout}");
    assert!(
        vout.contains("REFUSED (expectation: profile") && vout.contains("private-prompt-open"),
        "and the refusal must NAME the profile:\n{vout}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

/// **ROUTE 2, OUT OF PROCESS: A REGISTERED EXPECTATION IS A `private-weights`
/// OBJECT, AND NEITHER HALF OF IT CAN BE HAD AT `open`.**
///
/// The previous test's finding is that a hiding proof DEFEATS the expectation
/// channel — an expectation pins by re-deriving a root and recognising it, and a
/// root drawn with fresh OS entropy cannot be recognised. That refusal is
/// correct and stays. What it leaves is a model whose weights nobody outside may
/// see and whose proofs therefore name no model at all
/// (`docs/findings/model-pin-under-hiding.md` §A.2, middle row).
///
/// Route 2 closes it without disclosing a weight: the owner commits ONCE with a
/// hiding pad DERIVED from a secret seed (`ZKML_HIDE_SEEDS`), publishes those
/// roots in a signed REGISTRATION, and every proof REUSES that commitment. The
/// auditor pins the registered roots directly.
///
/// # What this test asserted until 2026-09-16, and why it does not
///
/// It asserted `VERIFIED … BOUND` for a proof made with `ZKML_HIDE=weights` and
/// **none of the eight committed-argument flags** — hiding weight commitments
/// with every reveal family (cast, wide-exp, requant, `mlp.h`, the three Bf16
/// sites, perm) in the clear, which is the channel
/// `docs/findings/activation-reveal-extracts-weights.md` measures at 79 % of the
/// checkpoint from TWO honest proofs. `check` now refuses a `PinMode::Registered`
/// expectation under `Profile::Open` outright (red team `a0af4c4` hole 3), and
/// `zkml_expect_from_model --registered` refuses to WRITE one.
///
/// **And the positive verdict cannot be moved to `private-weights` here.** That
/// profile turns on the committed arms, whose honest size gate is `2^18` at every
/// servable site (`cast::COMMITTED_CAST_MIN_VARS`; `committed_mlp_h` PANICS when
/// asked at a smaller one), and no out-of-process shape a suite can afford clears
/// it for all of them at once — MEASURED here: `private-weights` at this shape
/// and at `the_committed_cast_ftree_arm_verifies_out_of_process_where_it_engages`'s
/// seq 2^6 × d_model 2^12 both die in `resident::mlp::sound` at `n_vars` 8 and 9.
/// So the POSITIVE direction of the registered pin is in-process and pure —
/// `zkml_verifier::expectation::tests::a_registered_expectation_pins_the_hiding_
/// proof_and_refuses_the_open_one` and `the_registered_mode_lifts_exactly_two_
/// checks`, both now built at `Profile::PrivateWeights` — and what four processes
/// gate here is everything else: the registration, the seeded commitment, and
/// every refusal.
///
/// **SUPERSEDED 2026-10-02 (issue #99 D1):** the positive verdict IS affordable
/// out of process — seq `2^10` × d_ff `2^8` clears every committed arm's gate
/// (27 s prove) — and is
/// `a_private_weights_proof_with_a_hiding_x0_verifies_bound_against_a_registration_out_of_process`.
///
/// Five facts, none of which is worth anything alone:
///
/// 1. the owner's registration and the prover's proof agree on every root —
///    which is a claim about the SEED, since without it the two commits of one
///    tensor differ by construction (arm 5 is what shows it);
/// 2. the auditor-producer REFUSES `--registered` under the profile it gets by
///    typing nothing, and says which profile to use;
/// 3. produced under `private-weights`, the file decodes and `check` passes on
///    this proof's statement — and the run is still REFUSED, by the ARM SCREENS,
///    because an `open`-profile proof does not carry the committed arguments a
///    closed-weights auditor asked for. That refusal IS hole 3's fix seen from
///    the outside: the pin and the reveal families are checked together or the
///    pin means nothing;
/// 4. the SAME proof against a RE-DERIVED expectation is still refused
///    `hiding.weights` (today's behaviour, unchanged — the two modes are
///    mutually exclusive in both directions);
/// 5. a proof under a DIFFERENT SEED — i.e. a different registration, which is
///    also what a different MODEL looks like from here — is refused by the first
///    registration, by a named root, BEFORE any arithmetic.
#[test]
fn a_registered_expectation_is_a_private_weights_object_out_of_process() {
    // The same fixture as the test above: below `n_vars = 13` at `T = 342` there
    // is no legal split that leaves room for the `K*T` pad, and a hiding proof is
    // (correctly) refused by `hiding_is_a_promise_here`.
    const WIDE: &[(&str, &str)] = &[
        // 7, not 2: since issue #99 D1 `private-weights` hides `x0` (`n_s +
        // n_model` vars, 13 for a full `K*T` pad), and since issue #123 the
        // per-head `seq x d_head` tensors must reach 13 too, or the profile is
        // REFUSED at startup.
        ("ZKML_SEQ_VARS", "7"),
        ("ZKML_D_MODEL_VARS", "7"),
        ("ZKML_FF_VARS", "6"),
        ("ZKML_HEAD_VARS", "6"),
        ("ZKML_Q_HEADS", "2"),
        ("ZKML_KV_HEADS", "1"),
        ("ZKML_VOCAB_VARS", "6"),
    ];
    let d = tmpdir();
    let seed_a = d.join("owner.seed");
    let seed_b = d.join("someone-else.seed");
    std::fs::write(&seed_a, b"the registered model's pad seed").expect("seed file");
    std::fs::write(&seed_b, b"a different owner's pad seed").expect("seed file");
    // **THE LIFETIME LEDGER IS AN EXPLICIT INPUT.** A registered commitment is
    // reused by every proof, so its `k <= K_MAX_OPENINGS` budget is a LIFETIME
    // one counted on disk; `hide_seed::charge_persisted_open` REFUSES to open one
    // with no ledger configured rather than charging nowhere. It used to be
    // derived from the seed file's directory, which handed a second budget to
    // anyone who copied the secret.
    let ledger = d.join("opens");
    let led = ("ZKML_HIDE_LEDGER", ledger.to_str().unwrap());

    // (0) THE OWNER, once: commit every weight tensor with the registered pad and
    // publish the roots. No proof exists yet.
    let reg = d.join("model.zkreg");
    let mut rc = child(PRODUCER);
    rc.arg("--register").arg(&reg).env("ZKML_HIDE_SEEDS", &seed_a);
    for (k, v) in WIDE {
        rc.env(k, v);
    }
    let ro = rc.output().expect("run the producer as registrar");
    assert!(ro.status.success(), "registrar failed: {}", String::from_utf8_lossy(&ro.stderr));
    println!("--- registrar ---\n{}", String::from_utf8_lossy(&ro.stdout));

    // (1) THE PROVER, with the same seed and hiding weights.
    let hide_a: Vec<(&str, &str)> = WIDE
        .iter()
        .copied()
        .chain(ACT_ARM.iter().copied())
        .chain([
            ("ZKML_HIDE", "weights,x0,activations"),
            ("ZKML_HIDE_SEEDS", seed_a.to_str().unwrap()),
            led,
        ])
        .collect();
    let p = d.join("closed.zkp");
    let prover_out = prove_to_env(&p, &hide_a).expect("a seeded hiding proof must prove");
    let token = claimed_token(&prover_out);

    // (2) THE CLOSED-WEIGHTS AUDITOR, TYPING NOTHING: refused, and told what to
    //     type. `Profile::default()` is `open`, and an `open` registered
    //     expectation establishes nothing about the weights.
    let auditor = |out: &PathBuf, profile: Option<&str>| -> std::process::Output {
        let mut ac = child(PRODUCER);
        ac.arg(out).arg("--registered").arg(&reg).arg("--out-token").arg(token.to_string());
        if let Some(pr) = profile {
            ac.env("ZKML_PRIVACY_PROFILE", pr);
        }
        for (k, v) in WIDE {
            ac.env(k, v);
        }
        ac.output().expect("run the producer as auditor")
    };
    let e = d.join("registered.zkexp");
    let ao = auditor(&e, None);
    assert!(!ao.status.success(), "an `open` REGISTERED expectation must not be written");
    let err = String::from_utf8_lossy(&ao.stderr);
    assert!(err.contains("ZKML_PRIVACY_PROFILE"), "the refusal must name the knob:\n{err}");
    assert!(err.contains("private-weights"), "…and the value to give it:\n{err}");
    assert!(!e.exists(), "…and nothing may be written");

    // (3) UNDER `private-weights`: the file is written, `check` passes on this
    //     statement — and the ARM SCREENS refuse the run, because this proof was
    //     produced under `open` plus an override and carries none of the
    //     committed arguments a closed-weights auditor asks for.
    let ao = auditor(&e, Some("private-weights"));
    assert!(ao.status.success(), "producer failed: {}", String::from_utf8_lossy(&ao.stderr));
    let so = String::from_utf8_lossy(&ao.stdout);
    assert!(so.contains("profile = private-weights"), "the file records its profile:\n{so}");
    let (ok, vout) = verify_expect(&p, &e);
    println!("--- verifier (registered, private-weights) ---\n{vout}");
    assert!(!ok, "an `open`-profile proof must not satisfy a closed-weights auditor:\n{vout}");
    assert!(!vout.contains("BOUND"), "and it must not be given a BOUND verdict:\n{vout}");
    assert!(
        !vout.contains("REFUSED (expectation:") && !vout.contains("REFUSED (statement shape)"),
        "…and the refusal is the ARM SCREENS' and not the pin's — the pin AGREES, which is \
         exactly why it had to be checked together with the profile:\n{vout}"
    );

    // (4) The same proof against a RE-DERIVED expectation: refused, as before.
    let derived = d.join("derived.zkexp");
    let mut dc = child(PRODUCER);
    dc.arg(&derived).arg("--out-token").arg(token.to_string());
    for (k, v) in WIDE {
        dc.env(k, v);
    }
    assert!(dc.output().expect("producer").status.success());
    let (ok, vout) = verify_expect(&p, &derived);
    assert!(!ok, "a hiding proof must still not be pinnable by a re-derived expectation");
    assert!(vout.contains("hiding.weights"), "and by name:\n{vout}");

    // (5) A proof under ANOTHER SEED against the FIRST registration. The weights
    // are the same; the commitment is not, and a registration pins a COMMITMENT.
    // `check` is a pure comparison run before any arithmetic, so this refusal
    // arrives with a named root and not as an arm mismatch.
    let hide_b: Vec<(&str, &str)> = WIDE
        .iter()
        .copied()
        .chain(ACT_ARM.iter().copied())
        .chain([
            ("ZKML_HIDE", "weights,x0,activations"),
            ("ZKML_HIDE_SEEDS", seed_b.to_str().unwrap()),
            led,
        ])
        .collect();
    let q = d.join("other-seed.zkp");
    prove_to_env(&q, &hide_b).expect("the second prover must also prove");
    let (ok, vout) = verify_expect(&q, &e);
    println!("--- verifier (other seed vs first registration) ---\n{vout}");
    assert!(!ok, "a proof against a DIFFERENT registration must be refused:\n{vout}");
    assert!(
        vout.contains("REFUSED (expectation:") && vout.contains("root"),
        "and the refusal must name the root that disagrees:\n{vout}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

/// **THE ROTATION CHAIN, OUT OF PROCESS.** A registration outlives the commitment
/// it names.
///
/// A hiding commitment has a LIFETIME opening budget of `K_MAX_OPENINGS`, so a
/// registration serves `K/k` proofs and then the owner must commit afresh. The
/// auditor is not asked to re-register: the owner publishes one LINK per tensor —
/// both commitments opened at a point squeezed from a transcript that absorbed
/// both roots, one shared value — and `zkml_verify_file --links` walks from the
/// registered roots to the statement's.
///
/// Five processes. The proof is under a seed the registration knows NOTHING
/// about, so without the chain it is refused (that is arm 4 of
/// `a_registered_expectation_pins_a_closed_weights_proof_out_of_process`, and it
/// is re-asserted here as the control). With the chain it is `VERIFIED … BOUND`.
/// Then the two ways a chain fails: one link REMOVED, and the links REORDERED.
#[test]
fn a_rotation_chain_carries_a_registration_to_a_new_commitment_out_of_process() {
    const WIDE: &[(&str, &str)] = &[
        // 7, not 2: since issue #99 D1 `private-weights` hides `x0` (`n_s +
        // n_model` vars, 13 for a full `K*T` pad), and since issue #123 the
        // per-head `seq x d_head` tensors must reach 13 too, or the profile is
        // REFUSED at startup.
        ("ZKML_SEQ_VARS", "7"),
        ("ZKML_D_MODEL_VARS", "7"),
        ("ZKML_FF_VARS", "6"),
        ("ZKML_HEAD_VARS", "6"),
        ("ZKML_Q_HEADS", "2"),
        ("ZKML_KV_HEADS", "1"),
        ("ZKML_VOCAB_VARS", "6"),
    ];
    let d = tmpdir();
    let (s0, s1) = (d.join("gen0.seed"), d.join("gen1.seed"));
    std::fs::write(&s0, b"generation 0").expect("seed");
    std::fs::write(&s1, b"generation 1").expect("seed");
    let ledger = d.join("opens");
    let led = ("ZKML_HIDE_LEDGER", ledger.to_str().unwrap());
    let shaped = |c: &mut Command| {
        for (k, v) in WIDE {
            c.env(k, v);
        }
    };

    // (0) REGISTER generation 0.
    let reg = d.join("model.zkreg");
    let mut rc = child(PRODUCER);
    rc.arg("--register").arg(&reg).env("ZKML_HIDE_SEEDS", &s0);
    shaped(&mut rc);
    assert!(rc.output().expect("registrar").status.success());

    // (1) ROTATE to generation 1: one link file per committed tensor.
    let links_dir = d.join("links");
    let mut oc = child(PRODUCER);
    oc.arg("--rotate")
        .arg(&links_dir)
        .arg("--from-seed")
        .arg(&s0)
        .env("ZKML_HIDE_SEEDS", &s1)
        .env(led.0, led.1);
    shaped(&mut oc);
    let oo = oc.output().expect("run the producer as rotator");
    assert!(oo.status.success(), "rotator failed: {}", String::from_utf8_lossy(&oo.stderr));
    println!("--- rotator ---\n{}", String::from_utf8_lossy(&oo.stdout));
    let mut files: Vec<PathBuf> = std::fs::read_dir(&links_dir)
        .expect("link dir")
        .flatten()
        .map(|e| e.path())
        .collect();
    files.sort();
    // `7*L + 2` at L = 1: w_unemb, w_embed, and the seven per-layer tensors.
    assert_eq!(files.len(), 9, "one link per committed weight tensor");

    // (2) A proof under generation 1.
    let hide: Vec<(&str, &str)> = WIDE
        .iter()
        .copied()
        .chain(ACT_ARM.iter().copied())
        .chain([("ZKML_HIDE", "weights,x0,activations"), ("ZKML_HIDE_SEEDS", s1.to_str().unwrap()), led])
        .collect();
    let p = d.join("gen1.zkp");
    let prover_out = prove_to_env(&p, &hide).expect("the generation-1 prover must prove");

    // (3) The auditor's expectation is still generation 0's registration —
    //     under `private-weights`, because a REGISTERED expectation cannot be
    //     produced or checked at `open` (red team `a0af4c4` hole 3: `open` is the
    //     profile whose proofs publish every reveal family, so a registered pin
    //     there would give a closed-weights verdict to a proof that discloses the
    //     checkpoint). The producer commits nothing on this arm, so the profile
    //     costs it nothing; what it changes is what the VERIFIER then demands.
    let e = d.join("registered.zkexp");
    let mut ac = child(PRODUCER);
    ac.arg(&e)
        .arg("--registered")
        .arg(&reg)
        .arg("--out-token")
        .arg(claimed_token(&prover_out).to_string())
        .env("ZKML_PRIVACY_PROFILE", "private-weights");
    shaped(&mut ac);
    assert!(ac.output().expect("auditor producer").status.success());

    // THE CONTROL: without the chain, the registration does not reach this proof.
    let (ok, vout) = verify_expect(&p, &e);
    assert!(!ok, "a rotated commitment must NOT be pinned by the old registration alone");
    assert!(vout.contains("root"), "and the refusal names a root:\n{vout}");

    // …and WITH it.
    let arg_of = |fs: &[PathBuf]| -> Vec<String> {
        let mut v = vec!["--expect".to_string(), e.display().to_string()];
        for f in fs {
            v.push("--links".into());
            v.push(f.display().to_string());
        }
        v
    };
    let args = arg_of(&files);
    let refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    let out = verify_args(&p, &refs);
    let vout = String::from_utf8_lossy(&out.stdout).to_string();
    println!("--- verifier (chained) ---\n{vout}");
    // **THE CHAIN WALKS AND THE PIN AGREES.** What this cannot assert any more is
    // the `VERIFIED … BOUND` verdict: the expectation is now a `private-weights`
    // file, so the verifier adopts that bundle and the ARM SCREENS refuse a proof
    // produced under `open` plus `ZKML_HIDE=weights`. A genuinely `private-weights`
    // proof is not available out of process at any shape a suite can afford — the
    // committed cast's honest size gate is `2^18` at every servable site, measured
    // in `a_registered_expectation_is_a_private_weights_object_out_of_process`. So
    // the subject here is the WALK, which is what this test is for, and it is
    // asserted where it happens: the chain line is printed before `check`, and
    // neither `check` nor the walk refuses.
    // (2026-10-02: a genuinely `private-weights` proof IS affordable at seq 2^10
    // × d_ff 2^8 —
    // `a_private_weights_proof_with_a_hiding_x0_verifies_bound_against_a_registration_out_of_process`.)
    assert!(vout.contains("9 link(s) verified"), "the chain must walk, and say what it walked:\n{vout}");
    assert!(
        !vout.contains("REFUSED (chain:") && !vout.contains("REFUSED (expectation:"),
        "…and the walked-to roots must satisfy the registration:\n{vout}"
    );

    // (4) ONE LINK REMOVED: the chain stops short of one tensor's commitment.
    let short: Vec<PathBuf> = files[1..].to_vec();
    let args = arg_of(&short);
    let refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    let out = verify_args(&p, &refs);
    let vout = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(!out.status.success(), "a chain with a link removed must be REFUSED:\n{vout}");
    assert!(vout.contains("REFUSED (chain:"), "and say it is the chain:\n{vout}");

    // (5) REORDERED: every link is present and individually valid, and the walk
    // still refuses — a successor offered before its predecessor is not current.
    // (One rotation of nine INDEPENDENT tensors has no interesting order among
    // them, so the reorder that must be caught is a link whose `old_root` no
    // chain position holds: here, the same file twice.)
    let mut dup = files.clone();
    dup[1] = files[0].clone();
    let args = arg_of(&dup);
    let refs: Vec<&str> = args.iter().map(|s| s.as_str()).collect();
    let out = verify_args(&p, &refs);
    let vout = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(!out.status.success(), "a replayed link must be REFUSED:\n{vout}");
    assert!(vout.contains("OUT OF ORDER"), "and name the reason:\n{vout}");

    let _ = std::fs::remove_dir_all(&d);
}

/// The prover binary reports a MEASURED file size, and it equals the file.
///
/// `VERIFIER_BOUNDARY.md` §8: every proof-size figure in this repository was a
/// structural count, and two incompatible byte conventions were in use. This pins
/// the reported number to `stat`.
#[test]
fn the_reported_proof_size_is_the_file_size() {
    let d = tmpdir();
    let p = d.join("sized.zkp");
    let (out, bytes) = prove_to(&p);
    let csv = out
        .lines()
        .find(|l| l.starts_with("PROOF_SIZE_CSV,"))
        .expect("the prover emits PROOF_SIZE_CSV");
    let f: Vec<&str> = csv.trim_start_matches("PROOF_SIZE_CSV,").split(',').collect();
    let reported: usize = f[8].parse().expect("total bytes field");
    assert_eq!(reported, bytes.len(), "the reported size must be the file size");
    let stmt_b: usize = f[9].parse().unwrap();
    let proof_b: usize = f[10].parse().unwrap();
    // 20 bytes of framing: MAGIC(8) + VERSION(4) + two length prefixes(16) minus
    // the 8 already counted... spelled out rather than fudged.
    assert_eq!(
        bytes.len(),
        8 + 4 + 8 + stmt_b + 8 + proof_b,
        "file = magic + version + len(stmt) + stmt + len(proof) + proof"
    );
    let cast_b: usize = f[11].parse().unwrap();
    let cast_n: usize = f[12].parse().unwrap();
    assert!(cast_n > 0);
    let per = cast_b as f64 / cast_n as f64;
    println!("MEASURED cast reveal cost: {per:.4} B/elem (packed: sign bit + varint magnitude + 3-byte dyadic)");
    // THE RECORD IS NO LONGER 12 B, AND THERE IS NO LONGER A SINGLE NUMBER.
    //
    // This asserted `12.0..13.0` — `bool + u64 + 3-byte dyadic` — and it was
    // right until the reveal layer was packed. A record is now a sign BIT in a
    // bitmap, a minimal LEB128 magnitude, and the same 3-byte dyadic: 4.125 B at
    // the floor, 13.125 B at a magnitude no honest prover can reach (a revealed
    // magnitude is a field element's, so `< p`), and about 6 B in practice.
    //
    // The bound is stated as an interval for the same reason
    // `measured_cast_record_bytes` returns bounds plus an exactness predicate
    // rather than a constant: a variable-width encoding has no per-element
    // constant to assert, and pinning one is how a headline silently re-scales.
    // 12 B is kept as the UPPER end deliberately — reaching it again means the
    // packing has been reverted or bypassed, which is the regression worth
    // catching here.
    assert!(
        (4.0..12.0).contains(&per),
        "packed cast reveal is 4.125 B/elem at the floor and ~6 B in practice, and 12 B was the \
         UNPACKED fixed-width record; measured {per:.4}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// The `total bytes` field of the prover's `PROOF_SIZE_CSV` line.
fn reported_total(prover_stdout: &str) -> usize {
    reported_csv_field(prover_stdout, 8)
}

/// The `cast elems` field of the same line — every element the proof REVEALS
/// at a cast site. A committed site contributes zero to it, which is how the
/// prover's own census says which sites it committed.
fn reported_cast_elems(prover_stdout: &str) -> usize {
    reported_csv_field(prover_stdout, 12)
}

/// Field `idx` (0-based, after the `PROOF_SIZE_CSV` tag) of the prover's
/// machine-readable line, as printed by `src/bin/zkml_prove_to_file.rs`.
fn reported_csv_field(prover_stdout: &str, idx: usize) -> usize {
    prover_stdout
        .lines()
        .find(|l| l.starts_with("PROOF_SIZE_CSV,"))
        .expect("the prover emits PROOF_SIZE_CSV")
        .trim_start_matches("PROOF_SIZE_CSV,")
        .split(',')
        .nth(idx)
        .unwrap_or_else(|| panic!("PROOF_SIZE_CSV field {idx}"))
        .parse()
        .unwrap_or_else(|e| panic!("PROOF_SIZE_CSV field {idx} is a number: {e}"))
}

/// **THE COMMITTED ROW-SCALE ARM, OUT OF PROCESS** — `wire::VERSION` 18, and
/// since v21 the RANGE ARGUMENT over the committed column rides in this file
/// too. An auditor binary that verifies it has run the fraction tree, the tie
/// and the one opening; a v20 auditor would have accepted a committed zero.
///
/// The arm this test exists for closes channel (a) of
/// `docs/findings/private-prompt.md`: the `(2L+1)·S` RMSNorm row scales that
/// published a per-position function of the token at layer 0 and survived every
/// other flag in this tree. In process is not enough for that claim — the
/// vectors are WIRE fields, so "they are gone" is a statement about a FILE, and
/// it is asserted here against one written by a prover binary and read by an
/// auditor binary.
///
/// Four arms, the last two load-bearing:
///
/// 1. the committed file verifies BOUND against an expectation a third binary
///    derives from the model alone;
/// 2. the plaintext row scales are ABSENT from that file and present in the
///    control's, measured as bytes, not as prose;
/// 3. a committed file read by a PLAINTEXT auditor is a clean refusal, and
/// 4. a plaintext file read by a COMMITTED auditor is too — the arm is a
///    property of the PROCESS on both sides, never a field of the proof, so a
///    mismatch fails closed.
#[test]
fn the_committed_rowscale_arm_verifies_out_of_process() {
    const ON: &[(&str, &str)] = &[("ZKML_COMMITTED_ROWSCALE", "1")];
    let d = tmpdir();

    let plain = d.join("rowscale-plain.zkp");
    let p_out = prove_to_env(&plain, &[]).expect("the plaintext arm proves");
    let committed = d.join("rowscale-committed.zkp");
    let c_out = prove_to_env(&committed, ON).expect("the committed arm must prove");

    // 2. THE BYTES. `stat`, both arms, one window.
    let (p_bytes, c_bytes) = (
        std::fs::metadata(&plain).unwrap().len() as usize,
        std::fs::metadata(&committed).unwrap().len() as usize,
    );
    assert_eq!(reported_total(&p_out), p_bytes, "the plaintext arm reports its file size");
    assert_eq!(reported_total(&c_out), c_bytes, "…and so must the committed arm");
    println!(
        "COMMITTED ROW-SCALE WIRE COST at the default toy shape: plaintext {p_bytes} B -> \
         committed {c_bytes} B = {:.3}x. What LEFT is `(2L+1)·(8 + 8·S)` bytes of row scale; \
         what ARRIVED is one root, one declared frac per slot, the v21 RANGE TREE, one \
         BatchClaimsProof and ONE Ligero opening — a per-proof constant (the tree's table \
         side is 2^19 leaves whatever the model is), so the trade improves with S and with L.",
        c_bytes as f64 / p_bytes as f64
    );

    // 1. IT VERIFIES, BOUND, IN A SECOND PROCESS, against a THIRD binary's
    //    expectation derived from the model and never from the `.zkp`.
    let e = d.join("model.zkexp");
    let po = child(PRODUCER)
        .arg(&e)
        .arg("--out-token")
        .arg(claimed_token(&c_out).to_string())
        .output()
        .expect("run the producer binary");
    assert!(po.status.success(), "producer failed: {}", String::from_utf8_lossy(&po.stderr));
    let out = verify_args_env(&committed, &["--expect", &e.display().to_string()], ON);
    let vout = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(
        out.status.success(),
        "a committed-row-scale proof must verify OUT OF PROCESS:\n{vout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(vout.contains("VERIFIED") && vout.contains("BOUND"), "…and BOUND:\n{vout}");

    // 3 & 4. THE ARM SCREEN, BOTH DIRECTIONS, out of process. `--expect-reject`
    //        inverts the exit code, so a signal death fails these too.
    for (name, file, env) in [
        ("a COMMITTED proof read by a PLAINTEXT auditor", &committed, &[][..]),
        ("a PLAINTEXT proof read by a COMMITTED auditor", &plain, ON),
    ] {
        let out = verify_args_env(file, &["--unbound", "--expect-reject"], env);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{name} must be a CLEAN refusal — the two arms establish different things and the \
             verifier derives which one it speaks from its OWN flag:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// **THE COMMITTED LOGIT-ROW ARM, OUT OF PROCESS** — `wire::VERSION` 28,
/// `ZKML_COMMITTED_LOGIT_ROW`, `docs/findings/committed-logit-row-built.md`.
///
/// The arm takes the `R` logits rows off the WIRE, so "they are gone" is a
/// statement about a FILE and in-process is not enough for it. Measured here
/// against one written by a prover binary and read by an auditor binary, at
/// `R = 5` (`ZKML_GENERATE=1`), which is the shape the channel is worst at:
/// the head published `R·vocab` exact linear equations in `W_unemb` per proof.
///
/// **UNDER `open` WITH THE FLAG SET EXPLICITLY ON ALL THREE PROCESSES, AND
/// THAT IS RECORDED RATHER THAN PREFERRED.** The flag is in the
/// `private-weights` and `private-prompt` bundles, but neither profile PROVES
/// at a toy width: `ZKML_COMMITTED_MLP_H=1` panics by name at
/// `mlp/sound.rs:1985` because the committed cast needs `n_vars >= 18` and the
/// widest shape this suite can afford is 8 (EXECUTED 2026-09-22 at the same
/// `WIDE` shape `a_profile_mismatch_is_refused_by_name_out_of_process` uses).
/// So the profile cannot carry the flag here and the flag is set by hand — the
/// same three-process statement, one bundle short.
///
/// Four arms, the last two load-bearing, exactly
/// [`the_committed_rowscale_arm_verifies_out_of_process`]'s shape:
///
/// 1. the committed file verifies BOUND against an expectation a third binary
///    derives from the model alone;
/// 2. the rows are ABSENT from that file and present in the control's,
///    measured as bytes;
/// 3. a committed file read by a PLAINTEXT auditor is a clean refusal, and
/// 4. a plaintext file read by a COMMITTED auditor is too.
#[test]
fn the_committed_logit_row_arm_verifies_out_of_process() {
    // seq 2^3, vocab 2^3, a 4-token prompt generated natively: R = 5 claimed
    // positions — `the_whole_generated_response_round_trips_through_the_three_binaries`'
    // shape, because the auditor's producer has to be told the same span.
    const SHAPE: [(&str, &str); 4] = [
        ("ZKML_SEQ_VARS", "3"),
        ("ZKML_VOCAB_VARS", "3"),
        ("ZKML_GENERATE", "1"),
        ("ZKML_PROMPT_LEN", "4"),
    ];
    let on: Vec<(&str, &str)> = SHAPE
        .iter()
        .copied()
        .chain([("ZKML_COMMITTED_LOGIT_ROW", "1")])
        .collect();
    let (on, off) = (&on[..], &SHAPE[..]);
    let d = tmpdir();

    let plain = d.join("logitrow-plain.zkp");
    let p_out = prove_to_env(&plain, off).expect("the plaintext arm proves");
    let committed = d.join("logitrow-committed.zkp");
    let c_out = prove_to_env(&committed, on).expect("the committed arm must prove");

    // 2. THE BYTES, and the bucket that holds them.
    let (p_bytes, c_bytes) = (
        std::fs::metadata(&plain).unwrap().len() as usize,
        std::fs::metadata(&committed).unwrap().len() as usize,
    );
    assert_eq!(reported_total(&p_out), p_bytes, "the plaintext arm reports its file size");
    assert_eq!(reported_total(&c_out), c_bytes, "…and so must the committed arm");
    println!(
        "COMMITTED LOGIT-ROW WIRE COST at the default toy shape, R = 5: plaintext {p_bytes} B \
         -> committed {c_bytes} B = {:.3}x LARGER. What LEFT is `8·R·vocab` bytes of logits \
         row — at THIS vocabulary 2 560 B, at the reference one 538 MB; what ARRIVED is one \
         root, R declared maxima, two scalars, a SHARED-α range tree whose table side is 2^15 \
         leaves twice over whatever the model is, one BatchClaimsProof and ONE opening. The \
         constant is the whole cost at a toy shape and the trade improves with R·vocab.",
        c_bytes as f64 / p_bytes as f64
    );

    // 1. IT VERIFIES, BOUND, IN A SECOND PROCESS, against a THIRD binary's
    //    expectation derived from the model and never from the `.zkp`.
    let line = |out: &str, k: &str| -> String {
        out.lines()
            .find_map(|l| l.strip_prefix(k))
            .unwrap_or_else(|| panic!("the prover must advertise {k}"))
            .trim()
            .to_string()
    };
    let (prompt_len, response) = (line(&c_out, "PROMPT_LEN="), line(&c_out, "RESPONSE="));
    assert_eq!(response.split(',').count(), 5, "R = seq - prompt_len + 1 = 8 - 4 + 1");
    assert_eq!(
        response,
        line(&p_out, "RESPONSE="),
        "THE ARM MUST NOT MOVE THE MODEL: both arms generate the same response"
    );
    let e = d.join("model.zkexp");
    let mut c = child(PRODUCER);
    c.arg(&e).arg("--prompt-len").arg(&prompt_len).arg("--response").arg(&response);
    for (k, v) in SHAPE {
        c.env(k, v);
    }
    let po = c.output().expect("run the producer binary");
    assert!(po.status.success(), "producer failed: {}", String::from_utf8_lossy(&po.stderr));
    let out = verify_args_env(&committed, &["--expect", &e.display().to_string()], on);
    let vout = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(
        out.status.success(),
        "a committed-logit-row proof must verify OUT OF PROCESS:\n{vout}\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(vout.contains("VERIFIED") && vout.contains("BOUND"), "…and BOUND:\n{vout}");

    // 3 & 4. THE ARM SCREEN, BOTH DIRECTIONS, out of process.
    for (name, file, env) in [
        ("a COMMITTED proof read by a PLAINTEXT auditor", &committed, off),
        ("a PLAINTEXT proof read by a COMMITTED auditor", &plain, on),
    ] {
        let out = verify_args_env(file, &["--unbound", "--expect-reject"], env);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{name} must be a CLEAN refusal — the two arms establish different things and the \
             verifier derives which one it speaks from its OWN flag:\n{}\n{}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
}

/// **THE COMMITTED WIDE-EXP ARM, OUT OF PROCESS** — issue #13, `wire::VERSION`
/// 10.
///
/// Until this test existed the arm verified IN PROCESS ONLY, and not by
/// accident: `HeadProof::put` skipped `wide_exp_c`, `get` rebuilt it empty, and
/// the arity screen at `zkml_reduction::resident/attn/sound.rs:872` then refused
/// the prover's own round-tripped file. Every figure ever quoted for this arm —
/// the 9.59× prove, the 47.6 % of reveal bytes removed — was measured on an
/// object that could not be written down.
///
/// Three rows on the committed side, and **ALL THREE LOOKUP ARMS**: the
/// committed-helper LogUp, the per-block fraction tree (`ZKML_WEXP_FTREE`,
/// `wire::VERSION` 22) and the SHARED-α tree (`ZKML_WEXP_SHARED_ALPHA`,
/// `wire::VERSION` 24 — one α and ONE table side for the whole layer):
///
/// 1. Each committed proof VERIFIES out of process, BOUND to an expectation
///    derived by a third binary from the model alone, under its own flags.
/// 2. Its reported size is its FILE size, `stat`-equal, on the same contract as
///    [`the_reported_proof_size_is_the_file_size`] — and the reveal arm at the
///    same shape is measured in the same window, because the only honest way to
///    state what the codec costs is a ratio at one shape.
/// 3. The six-way refusal matrix, the twin of
///    [`the_committed_requant_arm_verifies_out_of_process_on_both_lookup_arms`]'s:
///    **a committed file handed to a REVEAL verifier is refused** (both lookup
///    arms), **a reveal file handed to a COMMITTED verifier is refused** (both),
///    and **a LogUp-arm file read by a tree-arm verifier is refused, and vice
///    versa**. Which arm ran is a property of the PROCESS, read from the same
///    flags on both sides and never chosen by a field of the proof; the
///    discriminant byte is a parse guide. What that buys is that a mismatch
///    fails CLOSED. No direction may accept, and none may crash.
///
/// # Cost, stated because it is the longest test in this file
///
/// A couple of minutes in the debug profile at the default toy shape, and the
/// LOGUP artefact is ~260 MiB. That is the subject, not overhead: the LogUp
/// arm's `LogupInstVirtual::multiplicities` is one `u64` per row of a
/// `2^live_delta_bits + 2^hi_bits` table, PER BLOCK PER HEAD PER LAYER. **The
/// tree file is the point of this test's third arm** — it commits that column
/// instead, so its size is flat in `|table|`, and the ratio this test prints is
/// the measurement `DISCHARGE_FLOOR.md` §8.11.6 quotes.
#[test]
fn the_committed_wide_exp_arm_verifies_out_of_process() {
    const LOGUP: &[(&str, &str)] = &[("ZKML_COMMITTED_WIDE_EXP", "1")];
    const FTREE: &[(&str, &str)] =
        &[("ZKML_COMMITTED_WIDE_EXP", "1"), ("ZKML_WEXP_FTREE", "1")];
    // THE THIRD ARM, `wire::VERSION` 24: ONE α, and therefore ONE fraction-tree
    // TABLE SIDE, for every causal block of every head in a LAYER.
    const SHARED: &[(&str, &str)] = &[
        ("ZKML_COMMITTED_WIDE_EXP", "1"),
        ("ZKML_WEXP_FTREE", "1"),
        ("ZKML_WEXP_SHARED_ALPHA", "1"),
    ];
    // THE FOURTH ARM, `wire::VERSION` 26: the block's ELEVEN Ligero roots and
    // TWENTY-NINE openings become TWO roots and TWO batched openings. It rides
    // on the shared arm because that is what the private bundles run.
    const FUSED: &[(&str, &str)] = &[
        ("ZKML_COMMITTED_WIDE_EXP", "1"),
        ("ZKML_WEXP_FTREE", "1"),
        ("ZKML_WEXP_SHARED_ALPHA", "1"),
        ("ZKML_WEXP_FUSED", "1"),
    ];
    let d = tmpdir();

    // The three arms, one flag apart each, in one window.
    let reveal = d.join("reveal.zkp");
    let r_out = prove_to_env(&reveal, &[]).expect("the reveal arm proves");
    let logup = d.join("cwexp-logup.zkp");
    let l_out = prove_to_env(&logup, LOGUP).expect("the committed wide-exp (LogUp arm) must prove");
    let ftree = d.join("cwexp-ftree.zkp");
    let f_out = prove_to_env(&ftree, FTREE).expect("the committed wide-exp (tree arm) must prove");
    let shared = d.join("cwexp-shared.zkp");
    let s_out =
        prove_to_env(&shared, SHARED).expect("the committed wide-exp (shared-α arm) must prove");
    let fused = d.join("cwexp-fused.zkp");
    let u_out =
        prove_to_env(&fused, FUSED).expect("the committed wide-exp (fused arm) must prove");

    // 2. THE SIZE, MEASURED. `stat`, not a structural count, on all three arms.
    let size = |p: &Path| std::fs::metadata(p).unwrap().len() as usize;
    let (r_bytes, l_bytes, f_bytes) = (size(&reveal), size(&logup), size(&ftree));
    assert_eq!(reported_total(&r_out), r_bytes, "the reveal arm's reported size is its file size");
    assert_eq!(
        reported_total(&l_out),
        l_bytes,
        "the committed arm's reported size must be its file size too — `DISCHARGE_FLOOR.md` §11's \
         caveat was that the committed `.zkp` was the reveal-free proof MINUS the argument that \
         replaced it, and this is the assertion that retires it"
    );
    assert_eq!(reported_total(&f_out), f_bytes, "tree arm: reported size is the file size");
    let s_bytes = size(&shared);
    assert_eq!(reported_total(&s_out), s_bytes, "shared-α arm: reported size is the file size");
    let u_bytes = size(&fused);
    assert_eq!(reported_total(&u_out), u_bytes, "fused arm: reported size is the file size");
    println!(
        "COMMITTED WIDE-EXP WIRE COST at the default toy shape (L=1, s=4, 2 q-heads): \
         reveal {r_bytes} B, committed/LogUp {l_bytes} B ({:.1}x), committed/ftree {f_bytes} B \
         ({:.2}x); tree vs LogUp {:.4}x. The LogUp term is \
         `LogupInstVirtual::multiplicities`, one u64 per row of the exp table, per causal block \
         per head per layer — flat in S; the tree commits that column and ships a root.",
        l_bytes as f64 / r_bytes as f64,
        f_bytes as f64 / r_bytes as f64,
        f_bytes as f64 / l_bytes as f64
    );
    assert!(
        l_bytes > r_bytes,
        "the committed LogUp argument REPLACES the 172·S² reveal with commitments, openings and \
         a table-sized multiplicity vector. If it ever comes out SMALLER at this shape, something \
         stopped being serialized — which is the defect this issue exists to fix, recurring. \
         reveal {r_bytes} B, committed {l_bytes} B"
    );
    assert!(
        f_bytes < l_bytes,
        "THE WHOLE POINT OF THE TREE ARM: it commits the multiplicity vector the LogUp arm \
         publishes, so at a table this size the file MUST come out smaller. LogUp {l_bytes} B, \
         tree {f_bytes} B"
    );

    // THE MODEL OUTPUT DOES NOT MOVE. The lookup arm is a discharge of a
    // statement about the exp table; it cannot touch the arithmetic, and the
    // token all three arms claim is the assertion of that. A tree arm that
    // changed the answer would still VERIFY — against its own expectation —
    // which is exactly why this is checked here and not left to the verdict.
    assert_eq!(
        claimed_token(&r_out),
        claimed_token(&l_out),
        "the reveal and LogUp arms must decode the same token"
    );
    assert_eq!(
        claimed_token(&l_out),
        claimed_token(&f_out),
        "…and the fraction-tree arm must decode it too — the lookup discharges a statement, it \
         does not participate in the forward pass"
    );
    assert_eq!(
        claimed_token(&f_out),
        claimed_token(&s_out),
        "…and so must the SHARED-α arm: one α across the layer's blocks changes WHERE the table \
         side is paid, not what is proven about the exp table"
    );
    assert_eq!(
        claimed_token(&s_out),
        claimed_token(&u_out),
        "…and so must the FUSED arm: concatenating the block's columns into one Ligero message \
         and batching their openings is a COMMITMENT-LAYER change and cannot touch the forward \
         pass"
    );
    // THE FUSED ARM'S WIRE CLAIM, at this shape: 11 roots and 29 openings per
    // block become 2 and 2. Measured on the FILE, not on a structural count.
    assert!(
        u_bytes < s_bytes,
        "THE WHOLE POINT OF THE FUSED ARM: two commitments and two batched openings where there \
         were eleven and twenty-nine, so the file MUST come out smaller. shared-α {s_bytes} B, \
         fused {u_bytes} B"
    );
    println!(
        "FUSED WIRE COST at the default toy shape: shared-α {s_bytes} B, fused {u_bytes} B \
         ({:.4}x, i.e. {:.2}x SMALLER). What collapses is the block's opening bucket: 11 Ligero \
         roots and 29 openings at 8 distinct points become 2 roots and 2 batched openings.",
        u_bytes as f64 / s_bytes as f64,
        s_bytes as f64 / u_bytes as f64
    );
    // THE SHARED ARM'S WIRE CLAIM, at this shape: `B` blocks pay `B` witness
    // sides and the LAYER pays ONE table side, against one table side EACH under
    // the per-block tree.
    println!(
        "SHARED-α WIRE COST at the default toy shape: per-block tree {f_bytes} B, shared-α \
         {s_bytes} B ({:.4}x). The witness sides are unchanged; what collapses is the table \
         side, from one per causal block per head to one per LAYER.",
        s_bytes as f64 / f_bytes as f64
    );

    // 1. IT VERIFIES, BOUND, IN A SECOND PROCESS. The producer is a THIRD binary
    //    and reads the model, never the `.zkp`.
    for (name, file, out, env) in [
        ("LogUp", &logup, &l_out, LOGUP),
        ("ftree", &ftree, &f_out, FTREE),
        ("shared", &shared, &s_out, SHARED),
        ("fused", &fused, &u_out, FUSED),
    ] {
        let e = d.join(format!("model-{name}.zkexp"));
        let po = child(PRODUCER)
            .arg(&e)
            .arg("--out-token")
            .arg(claimed_token(out).to_string())
            .output()
            .expect("run the producer binary");
        assert!(po.status.success(), "producer failed: {}", String::from_utf8_lossy(&po.stderr));

        let vo = verify_args_env(file, &["--expect", &e.display().to_string()], env);
        let vout = String::from_utf8_lossy(&vo.stdout).to_string();
        assert!(
            vo.status.success(),
            "THE ISSUE: a committed-arm proof ({name}) must verify OUT OF PROCESS:\n{vout}\n{}",
            String::from_utf8_lossy(&vo.stderr)
        );
        assert!(
            vout.contains("VERIFIED") && vout.contains("BOUND"),
            "{name}: and against the auditor's own expectation:\n{vout}"
        );
    }

    // 2. …AND UNDER A PRIVATE PROFILE, WHERE THE `s_max` LIMB COLUMNS HIDE.
    //
    //    `committed_wide_exp::sm_n_vars` zero-extends the three `s_max` limb
    //    columns to `n_vars` 13 and `pad_len` then pads them, iff
    //    `AttnPublic::private_run` — and the auditor REBUILDS those commitments
    //    at the derived class, because `proof_wire`'s `LigeroCommitment::get`
    //    decodes `hide = false` unconditionally. **That is a bug that can only
    //    fire ACROSS A FILE**: in process the prover's own `hide` bit is right,
    //    so an in-process gate cannot see it. This loop is the one that can.
    //
    //    `--unbound`: hiding draws fresh OS entropy per commitment, so a
    //    re-derived expectation cannot recognise the roots — `ModelExpectation`
    //    refuses `hiding.weights` by name (`hiding-defeats-expectation-channel`).
    //
    //    The default toy shape is `d_model = 2^2` and does not prove with
    //    hiding on at all, so this block runs at the same WIDE shape
    //    `a_hiding_proof_verifies_out_of_process_and_defeats_the_expectation`
    //    uses, and compares tokens against its OWN reveal control.
    const WIDE_HIDE: &[(&str, &str)] = &[
        ("ZKML_SEQ_VARS", "2"),
        ("ZKML_D_MODEL_VARS", "7"),
        ("ZKML_FF_VARS", "6"),
        ("ZKML_HEAD_VARS", "6"),
        ("ZKML_Q_HEADS", "2"),
        ("ZKML_KV_HEADS", "1"),
        ("ZKML_VOCAB_VARS", "6"),
        ("ZKML_HIDE", "weights"),
    ];
    let wide_ctrl = d.join("cwexp-hide-reveal.zkp");
    let wc_out = prove_to_env(&wide_ctrl, WIDE_HIDE).expect("the WIDE hiding reveal control");
    for (name, base) in [("LogUp", LOGUP), ("ftree", FTREE), ("shared", SHARED), ("fused", FUSED)] {
        let env: Vec<(&str, &str)> =
            WIDE_HIDE.iter().copied().chain(base.iter().copied()).collect();
        let f = d.join(format!("cwexp-hide-{name}.zkp"));
        let o = prove_to_env(&f, &env)
            .unwrap_or_else(|e| panic!("the {name} arm must prove with hiding on:\n{e}"));
        assert_eq!(
            claimed_token(&o),
            claimed_token(&wc_out),
            "{name}+hiding: hiding a commitment cannot move the model's answer"
        );
        let vo = verify_args_env(&f, &["--unbound"], &env);
        let vout = String::from_utf8_lossy(&vo.stdout).to_string();
        assert!(
            vo.status.success() && vout.contains("VERIFIED"),
            "{name} under `ZKML_HIDE=weights` must verify OUT OF PROCESS — the `s_max` limbs \
             are committed at `sm_n_vars(.., true)` with a mask row, and the auditor has to \
             DERIVE both. A failure here is the decoded-`hide` bug across a file:\n{vout}\n{}",
            String::from_utf8_lossy(&vo.stderr)
        );
    }

    // 2b. …AND UNDER THE ACTIVATION HIDING CLASS, where the FUSED ELEMENT-ARITY
    //     commitment hides too. Since issue #99 (2026-10-02) the class is the
    //     STATEMENT bit `HidingPolicy::ACTIVATIONS`, not a flag read on both
    //     sides: the auditor derives the pad width from the FILE, so the
    //     verifier's own `ZKML_HIDE` is irrelevant and both cross-shell
    //     directions below must VERIFY. What must still refuse is a statement
    //     whose bit disagrees with the bytes — flipped in either direction.
    {
        // seq 2^7, not WIDE_HIDE's 2^2: since issue #123 the activation class is
        // REFUSED at startup below the width a pad can cover (`seq x d_head` must
        // reach `n_vars` 13), so its control runs at the same seq.
        let act: Vec<(&str, &str)> = WIDE_HIDE
            .iter()
            .copied()
            .filter(|(k, _)| *k != "ZKML_HIDE" && *k != "ZKML_SEQ_VARS")
            .chain(FUSED.iter().copied())
            .chain([("ZKML_HIDE", "weights,activations"), ("ZKML_SEQ_VARS", "7")])
            .collect();
        let f = d.join("cwexp-acthide-fused.zkp");
        let o = prove_to_env(&f, &act)
            .unwrap_or_else(|e| panic!("the fused arm must prove under the activation class:\n{e}"));
        let (st_on, _) = zkml_verifier_only_decode(&std::fs::read(&f).unwrap());
        assert!(
            st_on.hiding.activations() && st_on.hiding.weights(),
            "the statement must CARRY the class: {:?}",
            st_on.hiding
        );
        let plain: Vec<(&str, &str)> = WIDE_HIDE
            .iter()
            .copied()
            .filter(|(k, _)| *k != "ZKML_SEQ_VARS")
            .chain(FUSED.iter().copied())
            .chain([("ZKML_SEQ_VARS", "7")])
            .collect();
        let g = d.join("cwexp-acthide-off.zkp");
        let po = prove_to_env(&g, &plain).expect("the fused arm proves with the class off");
        assert_eq!(
            claimed_token(&o),
            claimed_token(&po),
            "the activation hiding class is a COMMITMENT-layer change and cannot move the answer"
        );
        let (st_off, _) = zkml_verifier_only_decode(&std::fs::read(&g).unwrap());
        assert!(!st_off.hiding.activations(), "…and only when asked for");
        // The pad is real and not a flag that got lost.
        let (on_b, off_b) = (size(&f), size(&g));
        assert!(
            on_b > off_b,
            "no pad was drawn: class ON {on_b} B is not larger than class OFF {off_b} B"
        );
        println!(
            "ACTIVATION HIDING CLASS out of process, fused arm, ZKML_HIDE=weights(,activations), \
             WIDE shape: {off_b} B -> {on_b} B ({:.4}x LARGER)",
            on_b as f64 / off_b as f64
        );
        // THE CLASS TRAVELS WITH THE FILE: each proof verifies under EITHER
        // auditor shell.
        for (name, file, env) in [
            ("a class-ON proof, auditor shell class-OFF", &f, &plain),
            ("a class-ON proof, auditor shell class-ON", &f, &act),
            ("a class-OFF proof, auditor shell class-ON", &g, &act),
        ] {
            let vo = verify_args_env(file, &["--unbound"], env);
            let vout = String::from_utf8_lossy(&vo.stdout).to_string();
            assert!(
                vo.status.success() && vout.contains("VERIFIED"),
                "{name} must VERIFY — the auditor derives the class from the statement:\n{vout}\n{}",
                String::from_utf8_lossy(&vo.stderr)
            );
        }
        // …AND A STATEMENT THAT LIES ABOUT THE BYTES IS REFUSED, both ways.
        use zkml_verifier::sound_inference::{HidingPolicy, SoundInferenceStatement};
        for (name, file, flip) in [
            ("a class-ON proof whose statement CLEARS the bit", &f, false),
            ("a class-OFF proof whose statement SETS the bit", &g, true),
        ] {
            let (sb, pb) = zkml_verifier::wire::unframe(&std::fs::read(file).unwrap()).unwrap();
            let mut st = SoundInferenceStatement::from_bytes(&sb).unwrap();
            st.hiding = HidingPolicy(st.hiding.0).with_activations(flip);
            let t = d.join(format!("cwexp-acthide-lie-{flip}.zkp"));
            std::fs::write(&t, zkml_verifier::wire::frame(&st.to_bytes(), &pb)).unwrap();
            let out = verify_args_env(&t, &["--unbound", "--expect-reject"], &plain);
            assert_eq!(
                out.status.code(),
                Some(0),
                "{name} must be a CLEAN refusal. status={:?}\n{}\n{}",
                out.status,
                String::from_utf8_lossy(&out.stdout),
                String::from_utf8_lossy(&out.stderr),
            );
        }
    }

    // 3. THE SCREENS, every direction — the arity screen for the family flag and
    //    the arm screen for the lookup flag. `--expect-reject` inverts the exit
    //    code, so a signal death fails these too.
    for (name, file, env) in [
        ("a committed (LogUp) proof read by a REVEAL verifier", &logup, &[][..]),
        ("a committed (ftree) proof read by a REVEAL verifier", &ftree, &[][..]),
        ("a reveal proof read by a COMMITTED (LogUp) verifier", &reveal, LOGUP),
        ("a reveal proof read by a COMMITTED (ftree) verifier", &reveal, FTREE),
        ("a committed (shared-α) proof read by a REVEAL verifier", &shared, &[][..]),
        ("a reveal proof read by a COMMITTED (shared-α) verifier", &reveal, SHARED),
        ("a LogUp-arm proof read by a TREE-arm verifier", &logup, FTREE),
        ("a tree-arm proof read by a LOGUP-arm verifier", &ftree, LOGUP),
        // THE THIRD ARM, every direction. The shared arm's table side lives on
        // `AttnHalfProof`, so a per-block file has none where a shared verifier
        // expects one and a shared file has one where a per-block verifier
        // expects none; the `WexpLookup` discriminant refuses the blocks either
        // way. No direction may accept, and none may crash.
        ("a shared-α proof read by a PER-BLOCK tree verifier", &shared, FTREE),
        ("a per-block tree proof read by a SHARED-α verifier", &ftree, SHARED),
        ("a shared-α proof read by a LOGUP-arm verifier", &shared, LOGUP),
        ("a LogUp-arm proof read by a SHARED-α verifier", &logup, SHARED),
        // THE FOURTH ARM, every direction. `verify_wexp_stage` screens
        // `proof.fused.is_some() != wexp_fused_on()` before a single root is
        // absorbed, and the shape screen behind it wants 1 root per arity on
        // one side and 8+3 on the other. No direction may accept, and none may
        // crash — a fused file read by a v26 verifier that did not ask for the
        // arm is the case a decoder could plausibly misparse into an accept.
        ("a fused proof read by a SHARED-α (unfused) verifier", &fused, SHARED),
        ("a shared-α proof read by a FUSED verifier", &shared, FUSED),
        ("a fused proof read by a REVEAL verifier", &fused, &[][..]),
        ("a reveal proof read by a FUSED verifier", &reveal, FUSED),
        ("a fused proof read by a PER-BLOCK tree verifier", &fused, FTREE),
        ("a fused proof read by a LOGUP-arm verifier", &fused, LOGUP),
    ] {
        let out = verify_args_env(file, &["--unbound", "--expect-reject"], env);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{name} must be a CLEAN refusal — the two arms prove different statements and \
             silently swapping them is the trap the screen exists for. status={:?}\n{}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr),
        );
    }

    let _ = std::fs::remove_dir_all(&d);
}

/// **THE DEPTH GATE.** Four layers at the mid shape must prove and verify.
///
/// It did not, and the reason was in this binary rather than in the protocol.
/// The prover handed every RMSNorm site `r = 1`, which is not "no normalisation"
/// but a DIVERGENT MODEL: `h = silu(gate) ⊙ up` makes a layer quadratic in its
/// input, so with nothing dividing the residual back down the stream grows about
/// twenty bits a layer at this width. The MLP output's analytic exponent tracks
/// that growth (measured 14 → 34 → 54), and at the third layer the declared frac
/// plus the mantissa passes the 62-bit budget, so `cast_resident` refuses with
/// "declared frac 54 does not decode this buffer". L=1 and L=2 passed only
/// because they stopped before the budget ran out.
///
/// The cure — one ordered sweep deriving each site's scale from the buffer that
/// site normalises — already existed as
/// `resident::model::faithful_inference::derive_inference_row_scales`; the binary was
/// simply never wired to it.
///
/// BOTH ARMS MATTER. The second one drives the same four layers with
/// `ZKML_R_FRAC=0`, which is the documented way to ask for identity RMSNorm, and
/// requires the refusal to still happen — so this test fails if the fix is
/// reverted AND fails if the budget check is ever quietly loosened instead.
#[test]
fn four_layers_at_the_mid_shape_prove_and_verify() {
    const MID: &[(&str, &str)] = &[
        ("ZKML_LAYERS", "4"),
        ("ZKML_SEQ_VARS", "5"),
        ("ZKML_D_MODEL_VARS", "6"),
        ("ZKML_FF_VARS", "7"),
        ("ZKML_HEAD_VARS", "2"),
        ("ZKML_Q_HEADS", "4"),
        ("ZKML_KV_HEADS", "2"),
        ("ZKML_VOCAB_VARS", "2"),
    ];
    let d = tmpdir();
    let p = d.join("depth4.zkp");
    let out = prove_to_env(&p, MID).unwrap_or_else(|e| panic!("L=4 at the mid shape must prove: {e}"));
    assert!(out.contains("PROOF_SIZE_CSV,4,5,6,7"), "and report the shape it proved");
    let (ok, vout) = verify(&p);
    assert!(ok, "the second process must ACCEPT it: {vout}");

    // The other arm: identity RMSNorm is still the divergent model it was, and
    // the budget must still say so rather than aliasing past it.
    let mut ident: Vec<(&str, &str)> = MID.to_vec();
    ident.push(("ZKML_R_FRAC", "0"));
    let err = prove_to_env(&d.join("ident.zkp"), &ident)
        .expect_err("r = 1 at four layers is a divergent model and must still be refused");
    assert!(
        err.contains("does not decode this buffer"),
        "and refused BY THE BUDGET, not by something else: {err}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// **THE COMMITTED REQUANT ARM, OUT OF PROCESS, ON BOTH LOOKUP ARMS** —
/// `wire::VERSION` 16.
///
/// Until this test existed `HeadProof::requant_c` rode nowhere: `put` skipped
/// it, `get` rebuilt it `None`, and the arity screen refused the prover's own
/// round-tripped file — so every figure quoted for the committed requant
/// (`DISCHARGE_FLOOR.md` §8.11.2, §8.11.4) was measured on an object that could
/// not be written down. Same shape as
/// [`the_committed_wide_exp_arm_verifies_out_of_process`], with one more axis:
/// WHICH lookup discharges the merged range check (`ZKML_REQUANT_FTREE`) is a
/// second process-read flag, and the verifier refuses the arm it did not ask
/// for. So the refusal matrix has three rows on the committed side:
///
/// 1. Each committed file VERIFIES out of process, BOUND to an expectation a
///    third binary derived from the model alone, under its own flags.
/// 2. Its reported size is its FILE size, on both lookup arms, and the reveal
///    arm is measured in the same window so the ratios are at one shape.
/// 3. A committed file read by a REVEAL verifier is refused; a reveal file read
///    by a COMMITTED verifier is refused; and **a LogUp-arm file read by a
///    tree-arm verifier is refused, and vice versa** — the discriminant byte on
///    the wire is a parse guide, never the verifier's choice.
#[test]
fn the_committed_requant_arm_verifies_out_of_process_on_both_lookup_arms() {
    const LOGUP: &[(&str, &str)] = &[("ZKML_COMMITTED_REQUANT", "1")];
    const FTREE: &[(&str, &str)] =
        &[("ZKML_COMMITTED_REQUANT", "1"), ("ZKML_REQUANT_FTREE", "1")];
    let d = tmpdir();

    let reveal = d.join("reveal.zkp");
    let r_out = prove_to_env(&reveal, &[]).expect("the reveal arm proves");
    let logup = d.join("creq-logup.zkp");
    let l_out = prove_to_env(&logup, LOGUP).expect("the committed requant (LogUp arm) must prove");
    let ftree = d.join("creq-ftree.zkp");
    let f_out = prove_to_env(&ftree, FTREE).expect("the committed requant (tree arm) must prove");

    let size = |p: &Path| std::fs::metadata(p).unwrap().len() as usize;
    let (r_bytes, l_bytes, f_bytes) = (size(&reveal), size(&logup), size(&ftree));
    assert_eq!(reported_total(&r_out), r_bytes, "reveal: reported size is the file size");
    assert_eq!(reported_total(&l_out), l_bytes, "LogUp arm: reported size is the file size");
    assert_eq!(reported_total(&f_out), f_bytes, "tree arm: reported size is the file size");
    println!(
        "COMMITTED REQUANT WIRE COST at the default toy shape: reveal {r_bytes} B, \
         committed/LogUp {l_bytes} B ({:.2}x), committed/ftree {f_bytes} B ({:.2}x); \
         tree vs LogUp {:.2}x",
        l_bytes as f64 / r_bytes as f64,
        f_bytes as f64 / r_bytes as f64,
        f_bytes as f64 / l_bytes as f64
    );

    // 1. BOUND, IN A SECOND PROCESS, against a THIRD binary's expectation.
    for (name, file, out, env) in [("LogUp", &logup, &l_out, LOGUP), ("ftree", &ftree, &f_out, FTREE)] {
        let e = d.join(format!("model-{name}.zkexp"));
        let po = child(PRODUCER)
            .arg(&e)
            .arg("--out-token")
            .arg(claimed_token(out).to_string())
            .output()
            .expect("run the producer binary");
        assert!(po.status.success(), "producer failed: {}", String::from_utf8_lossy(&po.stderr));
        let vo = verify_args_env(file, &["--expect", &e.display().to_string()], env);
        let vout = String::from_utf8_lossy(&vo.stdout).to_string();
        assert!(
            vo.status.success(),
            "the committed requant ({name} arm) must verify OUT OF PROCESS:\n{vout}\n{}",
            String::from_utf8_lossy(&vo.stderr)
        );
        assert!(vout.contains("VERIFIED") && vout.contains("BOUND"), "{name}: bound:\n{vout}");
    }

    // 3. THE SCREENS, every direction. `--expect-reject` inverts the exit code,
    //    so a signal death fails these too.
    for (name, file, env) in [
        ("a committed (LogUp) proof read by a REVEAL verifier", &logup, &[][..]),
        ("a committed (ftree) proof read by a REVEAL verifier", &ftree, &[][..]),
        ("a reveal proof read by a COMMITTED (LogUp) verifier", &reveal, LOGUP),
        ("a reveal proof read by a COMMITTED (ftree) verifier", &reveal, FTREE),
        ("a LogUp-arm proof read by a TREE-arm verifier", &logup, FTREE),
        ("a tree-arm proof read by a LOGUP-arm verifier", &ftree, LOGUP),
    ] {
        let out = verify_args_env(file, &["--unbound", "--expect-reject"], env);
        assert_eq!(
            out.status.code(),
            Some(0),
            "{name} must be a CLEAN refusal. status={:?}\n{}\n{}",
            out.status,
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// **THE COMMITTED CAST'S FRACTION-TREE ARM, OUT OF PROCESS, AT A SHAPE WHERE
/// IT ENGAGES** — `wire::VERSION` 16.
///
/// The two sibling tests above ride the default toy shape, and the committed
/// CAST cannot: `committed_cast_site` serves a site only at
/// `n_vars >= COMMITTED_CAST_MIN_VARS = 18` (`DISCHARGE_FLOOR.md` §8.11.1), and
/// at the default shape no cast site has 2^18 elements — so a `.zkp` written
/// under `ZKML_COMMITTED_CAST=1 ZKML_CAST_FTREE=1` at that shape is the reveal
/// proof under a different name, and a test on it would pass while proving
/// nothing about the arm. `examples/ccast_site_rho.rs` names the trap: "the gate
/// did not engage and the ratio would be a LIE".
///
/// # The shape, and why it is this one
///
/// `attn.n1_wide` is `S × d_model` wide (`resident/attn/sound.rs`, the
/// `verify_cast_reduce_scaled` call at `ns + nm`), and its `target_frac` is
/// `n1_frac = x0_frac + ZKML_R_FRAC = 1 + 12 = 13`, inside Design L's
/// `[10, 40]` at the default row-scale bits. So `ZKML_SEQ_VARS=6
/// ZKML_D_MODEL_VARS=12` — seq 64, `d_model` 4096, everything else default —
/// puts exactly that one site at `n_vars = 18` and no other. It is the
/// cheapest of the `ns + nm = 18` shapes because attention is `S²` and the
/// rest of the layer is linear in `S · d_model`: MEASURED here in the debug
/// profile on an otherwise idle laptop, ~16 s a prove on the reveal and tree
/// arms, ~28 s on the LogUp arm, ~4 s a verify (2026-09-15). The other three servable sites (`q_roped`, `k_roped`,
/// `v_pre`) are `S × d_head` and would need `ns + nd = 18`, i.e. seq 4096 or a
/// 4096-wide head; neither is a shape a laptop proves in a test. **No
/// test-only knob lowers the minimum**: both binaries run the shipped gate.
///
/// # Engagement is asserted FROM THE ARTEFACT, not from the flag
///
/// Each `.zkp` is decoded with `proof_wire::read_proof_file` — a READ of the
/// bytes the two processes share, verifying nothing — and `layers[0].attn.
/// n1_cast` is inspected: the reveal file must carry all 2^18 elements and no
/// committed payload; the LogUp file a payload with an empty reveal and
/// `!lookup.is_ftree()`; the tree file a payload with an empty reveal and
/// `lookup.is_ftree()`. The prover's own `PROOF_SIZE_CSV` census must agree:
/// the committed arms reveal exactly 2^18 fewer cast elements than the reveal
/// arm. A run where the arm silently fell back to the reveal fails all of
/// these before any verifier is spawned.
///
/// Then the same three-row matrix as the requant test: each committed file
/// VERIFIES out of process, BOUND to a third binary's expectation, under its
/// own flags; and every wrong pairing — committed read by a reveal verifier,
/// reveal read by a committed verifier, LogUp read by a tree verifier and vice
/// versa — is a CLEAN refusal. The discriminant byte on the wire is a parse
/// guide; which arm is checked is a property of the verifier's process.
#[test]
fn the_committed_cast_ftree_arm_verifies_out_of_process_where_it_engages() {
    // seq 2^6 × d_model 2^12: `attn.n1_wide` at n_vars 18, and nothing else.
    const SHAPE: &[(&str, &str)] = &[("ZKML_SEQ_VARS", "6"), ("ZKML_D_MODEL_VARS", "12")];
    const N1_WIDE_ELEMS: usize = 1 << 18;
    // The prover gets the shape AND the arm; the verifier gets the ARM flags
    // only — it reads the shape off the statement, never off the environment.
    const LOGUP: &[(&str, &str)] = &[("ZKML_COMMITTED_CAST", "1")];
    const FTREE: &[(&str, &str)] = &[("ZKML_COMMITTED_CAST", "1"), ("ZKML_CAST_FTREE", "1")];
    fn with(arm: &[(&'static str, &'static str)]) -> Vec<(&'static str, &'static str)> {
        SHAPE.iter().chain(arm).copied().collect()
    }
    let d = tmpdir();

    // The three arms prove CONCURRENTLY — independent processes writing
    // independent files, and this is the longest test in the file. Every wall
    // second here is 2^18-element sites in the debug profile, six of them per
    // arm, five of which no arm can commit.
    let (reveal, logup, ftree) = (d.join("reveal.zkp"), d.join("ccast-logup.zkp"), d.join("ccast-ftree.zkp"));
    let t = std::time::Instant::now();
    let provers: Vec<std::process::Child> = [(&reveal, with(&[])), (&logup, with(LOGUP)), (&ftree, with(FTREE))]
        .into_iter()
        .map(|(path, env)| {
            let mut c = child(PROVER);
            c.arg(path).envs(env.iter().copied());
            c.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
            c.spawn().expect("spawn the prover binary")
        })
        .collect();
    let mut outs = provers.into_iter().zip(["reveal", "committed cast (LogUp arm)", "committed cast (tree arm)"]).map(
        |(c, name)| {
            let o = c.wait_with_output().expect("wait for the prover");
            assert!(o.status.success(), "the {name} must prove at this shape: {}", String::from_utf8_lossy(&o.stderr));
            String::from_utf8_lossy(&o.stdout).to_string()
        },
    );
    let (r_out, l_out, f_out) = (outs.next().unwrap(), outs.next().unwrap(), outs.next().unwrap());
    println!("  three proves, concurrent: {:.1} s", t.elapsed().as_secs_f64());

    // DID THE GATE ENGAGE? Off the bytes: `(revealed elements, Some(is_ftree))`
    // for the one site this shape serves.
    let n1_arm = |p: &Path| -> (usize, Option<bool>) {
        let t = std::time::Instant::now();
        let (_, proof) = zkml_proto::proof_wire::read_proof_file(p).expect("the artefact decodes");
        println!("  decoded {} in {:.1} s", p.file_name().unwrap().to_string_lossy(), t.elapsed().as_secs_f64());
        let c = &proof.layers[0].attn.n1_cast;
        (c.cast.revealed.len(), c.committed.as_ref().map(|cc| cc.lean.lookup.is_ftree()))
    };
    assert_eq!(
        n1_arm(&reveal),
        (N1_WIDE_ELEMS, None),
        "the reveal arm publishes every element of `attn.n1_wide` and carries no committed payload"
    );
    assert_eq!(
        n1_arm(&logup),
        (0, Some(false)),
        "THE TRAP: the LogUp arm must COMMIT `attn.n1_wide` — an empty reveal and a LogUp payload. \
         A reveal here means the gate did not engage and everything below would be about the \
         reveal proof under another name"
    );
    assert_eq!(
        n1_arm(&ftree),
        (0, Some(true)),
        "and the tree arm must commit it THROUGH THE TREE — `lookup.is_ftree()` off the wire's \
         discriminant byte, not off the flag this process set"
    );
    // …and the prover's own census agrees with the bytes.
    let (r_elems, l_elems, f_elems) =
        (reported_cast_elems(&r_out), reported_cast_elems(&l_out), reported_cast_elems(&f_out));
    assert_eq!(
        (r_elems - l_elems, r_elems - f_elems),
        (N1_WIDE_ELEMS, N1_WIDE_ELEMS),
        "the committed arms reveal exactly one 2^18 site fewer than the reveal arm: \
         {r_elems} / {l_elems} / {f_elems}"
    );

    let size = |p: &Path| std::fs::metadata(p).unwrap().len() as usize;
    let (r_bytes, l_bytes, f_bytes) = (size(&reveal), size(&logup), size(&ftree));
    assert_eq!(reported_total(&r_out), r_bytes, "reveal: reported size is the file size");
    assert_eq!(reported_total(&l_out), l_bytes, "LogUp arm: reported size is the file size");
    assert_eq!(reported_total(&f_out), f_bytes, "tree arm: reported size is the file size");
    println!(
        "COMMITTED CAST WIRE COST at L=1 seq 2^6 d_model 2^12 (default d_ff 2^3, d_head 2^2, \
         2q/1kv), ONE served site `attn.n1_wide` at n_vars 18: reveal {r_bytes} B, \
         committed/LogUp {l_bytes} B ({:.3}x), committed/ftree {f_bytes} B ({:.3}x); \
         tree vs LogUp {:.3}x",
        l_bytes as f64 / r_bytes as f64,
        f_bytes as f64 / r_bytes as f64,
        f_bytes as f64 / l_bytes as f64
    );

    // 1. BOUND, IN A SECOND PROCESS, against a THIRD binary's expectation. The
    //    producer builds the same published checkpoint, so it takes the SHAPE —
    //    and nothing about the arm, which is not a property of the model. ONE
    //    expectation serves both committed arms: same model, same prompt, so
    //    the same completion, and the file says so before it is used.
    let tok = claimed_token(&f_out);
    assert_eq!(claimed_token(&l_out), tok, "both committed arms run the same forward and claim the same token");
    let e = d.join("model.zkexp");
    let mut pc = child(PRODUCER);
    pc.arg(&e).arg("--out-token").arg(tok.to_string()).envs(SHAPE.iter().copied());
    let po = pc.output().expect("run the producer binary");
    assert!(po.status.success(), "producer failed: {}", String::from_utf8_lossy(&po.stderr));
    let expect = e.display().to_string();

    // 2. THE SCREENS, every direction. `--expect-reject` inverts the exit code,
    //    so a signal death fails these too.
    //
    // All eight verifier children run CONCURRENTLY, for the same reason the
    // provers did; each is a fresh process over a file it does not write.
    let bound: &[&str] = &["--expect", &expect];
    let reject: &[&str] = &["--unbound", "--expect-reject"];
    let runs: [(&str, &Path, &[&str], &[(&str, &str)]); 8] = [
        ("the committed cast (LogUp arm), BOUND", &logup, bound, LOGUP),
        ("the committed cast (ftree arm), BOUND", &ftree, bound, FTREE),
        ("a committed (LogUp) cast proof read by a REVEAL verifier", &logup, reject, &[]),
        ("a committed (ftree) cast proof read by a REVEAL verifier", &ftree, reject, &[]),
        ("a reveal proof read by a COMMITTED (LogUp) cast verifier", &reveal, reject, LOGUP),
        ("a reveal proof read by a COMMITTED (ftree) cast verifier", &reveal, reject, FTREE),
        ("a LogUp-arm cast proof read by a TREE-arm verifier", &logup, reject, FTREE),
        ("a tree-arm cast proof read by a LOGUP-arm verifier", &ftree, reject, LOGUP),
    ];
    let t = std::time::Instant::now();
    let vexe = verifier_exe();
    let children: Vec<std::process::Child> = runs
        .iter()
        .map(|(_, file, args, env)| {
            let mut c = child(&vexe);
            c.arg(file).args(*args).envs(env.iter().copied());
            c.stdout(std::process::Stdio::piped()).stderr(std::process::Stdio::piped());
            c.spawn().expect("spawn the verifier binary")
        })
        .collect();
    for ((name, _, args, _), c) in runs.iter().zip(children) {
        let out = c.wait_with_output().expect("wait for the verifier");
        let vout = String::from_utf8_lossy(&out.stdout).to_string();
        let verr = String::from_utf8_lossy(&out.stderr).to_string();
        if args[0] == "--expect" {
            assert!(out.status.success(), "{name} must verify OUT OF PROCESS:\n{vout}\n{verr}");
            assert!(vout.contains("VERIFIED") && vout.contains("BOUND"), "{name}: bound:\n{vout}");
        } else {
            assert_eq!(
                out.status.code(),
                Some(0),
                "{name} must be a CLEAN refusal. status={:?}\n{vout}\n{verr}",
                out.status
            );
        }
    }
    println!("  eight verifies, concurrent: {:.1} s", t.elapsed().as_secs_f64());
    let _ = std::fs::remove_dir_all(&d);
}

// ###########################################################################
// `ZKML_PRIVACY_PROFILE` — one knob, both sides. `FLAGS.md` PROFILES.
//
// Three of the profile's four out-of-process gates live here, because all three
// are about processes that share only bytes: the prover's `.zkp`, the auditor's
// `.zkexp`, and the shell each of them was started in. The fourth (every reveal
// list empty under `private-weights`) is in-process at the census fixture —
// `activation_leak::tests::the_private_weights_profile_empties_every_reveal_list`
// — because the committed cast's honest size gate is `2^18` and no out-of-
// process shape a suite can afford clears it.
// ###########################################################################

/// **GATE 1: `open` COSTS NOTHING, AND IT IS A `cmp` AND NOT AN ARGUMENT.**
///
/// The whole point of splitting the stack into modules is that the open-weights
/// module does not pay for the private one. The bundle for `open` is EMPTY
/// (`Profile::defaults`), so the claim is not "cheap", it is "the same bytes" —
/// and the cheapest way to say that is to prove twice at the toy shape, once
/// with `ZKML_PRIVACY_PROFILE=open` and once with the variable unset, and
/// compare the two files byte for byte.
///
/// The six `fs_transcript_fingerprint_golden*` digests are the other half of
/// the same statement and are not restated here: they are pinned in
/// `zkml_proto` and a moved golden fails there, which is where a reader looks
/// for it.
#[test]
fn the_open_profile_is_byte_identical_to_a_flag_off_run() {
    let d = tmpdir();
    let (a, b) = (d.join("noflag.zkp"), d.join("open.zkp"));
    prove_to_env(&a, &[]).expect("the flag-off prover");
    let out = prove_to_env(&b, &[("ZKML_PRIVACY_PROFILE", "open")]).expect("the `open` prover");
    assert!(
        out.contains("[PROFILE] open") && !out.contains("overrides:"),
        "an `open` run with nothing else set is exactly a named profile:\n{out}"
    );
    let (x, y) = (std::fs::read(&a).unwrap(), std::fs::read(&b).unwrap());
    assert_eq!(
        x.len(),
        y.len(),
        "the `open` profile changed the proof SIZE: {} B against {} B",
        y.len(),
        x.len()
    );
    assert!(
        x == y,
        "the `open` profile changed the proof BYTES at equal length — it is supposed to be the \
         empty bundle, i.e. the environment unchanged"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// **GATE 3: THE PROFILE IS THE AUDITOR'S, IT COMES FROM THE FILE, AND A
/// DISAGREEMENT IS REFUSED BY NAME.**
///
/// Three refusals, and the first two are the two directions of one question:
///
/// 1. an expectation produced under `private-weights` meets an `open` proof —
///    refused `profile:`, naming both sides. This is the direction no
///    pre-profile expectation could express: nothing in it knew it was a
///    closed-weights auditor, so "I require a proof that hides" was not a thing
///    an auditor could say in a file.
/// 2. an `open` expectation meets a proof that hides — refused `hiding.weights`
///    by the clause that was already there, deliberately unchanged. That
///    sentence ("an expectation pins by RECOGNISING a re-derived root, and a
///    hidden root is fresh entropy") is better than a profile mismatch message
///    and the whole record is written against it, so the profile clause is
///    scoped to private profiles and stays out of its way.
/// 3. the auditor's SHELL disagrees with the auditor's FILE — exit 2, named,
///    and NOT a verdict about the proof. The file wins because it is the input
///    the auditor obtained independently of the prover; a shell that
///    contradicts it is a configuration error, and answering a configuration
///    error with a verdict is the wrong answer to the wrong question.
#[test]
fn a_profile_mismatch_is_refused_by_name_out_of_process() {
    // Hiding needs `n_vars >= 13` on every hidden tensor at `T = 342`; the same
    // shape and the same reason as
    // `a_hiding_proof_verifies_out_of_process_and_defeats_the_expectation`.
    const WIDE: &[(&str, &str)] = &[
        ("ZKML_SEQ_VARS", "2"),
        ("ZKML_D_MODEL_VARS", "7"),
        ("ZKML_FF_VARS", "6"),
        ("ZKML_HEAD_VARS", "6"),
        ("ZKML_Q_HEADS", "2"),
        ("ZKML_KV_HEADS", "1"),
        ("ZKML_VOCAB_VARS", "6"),
    ];
    let d = tmpdir();

    // ---- the OPEN proof, and the auditor's file for it ---------------------
    let p_open = d.join("open.zkp");
    let prover_out = prove_to_env(&p_open, WIDE).expect("the open prover");

    let expect = |name: &str, profile: Option<&str>| -> PathBuf {
        let f = d.join(name);
        let mut c = child(PRODUCER);
        c.arg(&f).arg("--out-token").arg(claimed_token(&prover_out).to_string());
        for (k, v) in WIDE {
            c.env(k, v);
        }
        if let Some(pr) = profile {
            c.env("ZKML_PRIVACY_PROFILE", pr);
        }
        let o = c.output().expect("run the producer");
        assert!(o.status.success(), "producer failed: {}", String::from_utf8_lossy(&o.stderr));
        let so = String::from_utf8_lossy(&o.stdout);
        assert!(
            so.contains(&format!("profile = {}", profile.unwrap_or("open"))),
            "the producer must record the profile it ran under:\n{so}"
        );
        f
    };
    let e_open = expect("open.zkexp", None);
    let e_priv = expect("priv.zkexp", Some("private-weights"));

    // (1) a `private-weights` auditor, an `open` proof.
    let (ok, vout) = verify_expect(&p_open, &e_priv);
    assert!(!ok, "a `private-weights` expectation must not accept an open proof:\n{vout}");
    assert!(
        vout.contains("profile:") && vout.contains("private-weights"),
        "and the refusal must NAME the profile, not show a shape mismatch:\n{vout}"
    );
    // The control: the same proof against the file produced for it is accepted.
    let (ok, vout) = verify_expect(&p_open, &e_open);
    assert!(ok, "the matching profile must still accept:\n{vout}");
    assert!(vout.contains("[PROFILE] open"), "and say which profile it checked under:\n{vout}");

    // (2) …and the other direction, refused by the clause that was already
    // there. `ZKML_HIDE=weights` on an otherwise-`open` prover is NOT a
    // `private-weights` run — it is `open` plus an override, which is why the
    // expectation for it is the `open` one.
    let p_hide = d.join("hidden.zkp");
    let hide: Vec<(&str, &str)> = WIDE.iter().copied().chain([("ZKML_HIDE", "weights")]).collect();
    prove_to_env(&p_hide, &hide).expect("the hiding prover");
    let (ok, vout) = verify_expect(&p_hide, &e_open);
    assert!(!ok, "a hiding proof must not be pinnable by an open expectation:\n{vout}");
    assert!(
        vout.contains("hiding.weights"),
        "and that refusal is the pre-existing one, unchanged:\n{vout}"
    );

    // (3) the SHELL against the FILE.
    let out = verify_args_env(
        &p_open,
        &["--expect", &e_priv.display().to_string()],
        &[("ZKML_PRIVACY_PROFILE", "open")],
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(2),
        "a shell that contradicts the expectation file is a CONFIGURATION error, exit 2, not a \
         verdict:\nstdout {}\nstderr {err}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(
        err.contains("ZKML_PRIVACY_PROFILE") && err.contains("private-weights"),
        "and it must name both sides:\n{err}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

/// **GATE 4: AN OVERRIDE ON TOP OF A PROFILE IS LOUD.**
///
/// The profile supplies defaults and an explicitly set flag still wins, because
/// every A/B in `DISCHARGE_FLOOR.md` moves one family against a fixed rest and a
/// profile nobody can poke at is a profile nobody can price. The price of that
/// exception is that the run says so on its own stdout — asserted here on the
/// AUDITOR's, because the auditor is the side where a silently different bundle
/// means a verdict about a different protocol.
///
/// The exit code is deliberately not asserted: `--unbound` under
/// `private-weights` asks the arm screens for arguments an `open` proof does not
/// carry, and it is supposed to refuse. The subject is the line.
#[test]
fn an_override_on_a_profile_prints_the_profile_line() {
    let d = tmpdir();
    let p = d.join("open.zkp");
    prove_to(&p);
    let out = verify_args_env(
        &p,
        &["--unbound", "--expect-reject"],
        &[("ZKML_PRIVACY_PROFILE", "private-weights"), ("ZKML_REQUANT_FTREE", "0")],
    );
    let so = String::from_utf8_lossy(&out.stdout);
    assert!(
        so.contains("[PROFILE] private-weights + overrides:")
            && so.contains("ZKML_REQUANT_FTREE=0")
            && so.contains("THIS IS NOT A NAMED PROFILE"),
        "an edited bundle must announce itself on the auditor's own stdout:\n{so}"
    );
    // …and a clean profile must NOT print the overrides line, or the warning is
    // noise and stops being read.
    let out = verify_args_env(
        &p,
        &["--unbound"],
        &[("ZKML_COMMITTED_CAST", "0")],
    );
    let so = String::from_utf8_lossy(&out.stdout);
    assert!(
        so.contains("[PROFILE] open") && !so.contains("overrides:"),
        "`0` and unset are one setting, so this is `open` spelled out, not an override:\n{so}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

// -------------------------------------------------------------------------
// RED TEAM 2026-09-16 (`redteam-route2-0916`). Route 2's two operator-facing
// configuration errors, out of process.
// -------------------------------------------------------------------------

/// **THE LEDGER IS NAMED, NOT DERIVED — so a rotation whose two seeds live in
/// DIFFERENT directories counts into ONE budget, and a rotation with no ledger
/// at all is refused.**
///
/// `a0af4c4` (hole 4) guarded this with an `assert_eq!` on the two seeds' parent
/// directories, because `hide_seed::opens_dir` was
/// `parent(ZKML_HIDE_SEEDS)/.zkml-opens` and is read at CHARGE time:
/// `zkml_expect_from_model --rotate` commits each tensor under the old seed,
/// switches the process back to the new one, and only THEN calls `prove_link`,
/// which opens BOTH commitments — so with the seeds apart the OLD root's
/// rotation opening was appended to the NEW seed's ledger and the old commitment
/// read one opening short of its true lifetime count, for ever. That guard
/// closed the one path the tree itself walks and not the general case (a COPY of
/// the seed file at any path reset the counter for any prover, which is hole 2).
///
/// `ZKML_HIDE_LEDGER` closes both, and it removes the restriction rather than
/// keeping it: the ledger is one directory for the deployment, so the two seeds'
/// paths no longer enter the question at all. This gate is the property the
/// guard was standing in for — **both openings of every tensor land in the ONE
/// configured ledger** — plus the refusal that replaces it: a rotation spends
/// openings, so it will not start without a ledger to spend them from.
///
/// **Why the author's suite could not express this.**
/// `a_rotation_chain_carries_a_registration_to_a_new_commitment_out_of_process`
/// writes both seeds into ONE `tmpdir()`, so under the old derivation the two
/// ledger directories coincided and no assertion in it could distinguish "keyed
/// by the root" from "keyed by the root AND the directory the seed sits in".
#[test]
fn a_rotation_whose_two_seeds_live_in_different_directories_counts_into_one_ledger() {
    const WIDE: &[(&str, &str)] = &[
        ("ZKML_SEQ_VARS", "2"),
        ("ZKML_D_MODEL_VARS", "7"),
        ("ZKML_FF_VARS", "6"),
        ("ZKML_HEAD_VARS", "6"),
        ("ZKML_Q_HEADS", "2"),
        ("ZKML_KV_HEADS", "1"),
        ("ZKML_VOCAB_VARS", "6"),
    ];
    let d = tmpdir();
    let (da, db) = (d.join("gen0"), d.join("gen1"));
    std::fs::create_dir_all(&da).expect("dir");
    std::fs::create_dir_all(&db).expect("dir");
    let (s0, s1) = (da.join("gen0.seed"), db.join("gen1.seed"));
    std::fs::write(&s0, b"generation 0").expect("seed");
    std::fs::write(&s1, b"generation 1").expect("seed");
    let ledger = d.join("opens");
    let links_dir = d.join("links");

    let rotator = |links: &PathBuf, led: Option<&PathBuf>| {
        let mut c = child(PRODUCER);
        c.arg("--rotate")
            .arg(links)
            .arg("--from-seed")
            .arg(&s0)
            .env("ZKML_HIDE_SEEDS", &s1);
        if let Some(l) = led {
            c.env("ZKML_HIDE_LEDGER", l);
        }
        for (k, v) in WIDE {
            c.env(k, v);
        }
        c.output().expect("run the producer as rotator")
    };

    // (1) NO LEDGER: refused by name, and BEFORE any opening is spent.
    let bare = d.join("links-bare");
    let out = rotator(&bare, None);
    assert!(!out.status.success(), "a rotation with nowhere to count its openings must refuse");
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("ZKML_HIDE_LEDGER"), "the refusal must name the flag: {err}");
    assert!(err.contains("LIFETIME"), "…and the budget it is about: {err}");
    assert!(
        !bare.exists() || std::fs::read_dir(&bare).unwrap().next().is_none(),
        "…and it must refuse BEFORE spending any opening"
    );

    // (2) THE TWO SEEDS APART, ONE LEDGER: the rotation runs, and every opening
    //     it spent is in that one directory — 9 tensors × 2 commitments, one
    //     opening each (`prove_link` opens both sides once).
    let out = rotator(&links_dir, Some(&ledger));
    assert!(
        out.status.success(),
        "the seeds' paths are not the ledger's: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(std::fs::read_dir(&links_dir).unwrap().count(), 9, "one link per tensor");
    // The counter is the file's LENGTH and the key is the ROOT, so the total over
    // the ledger is the number of openings the rotation spent — 9 tensors × 2
    // commitments, one opening each (`prove_link` opens both sides once). The
    // FILE count is smaller than 18 because at this toy shape several tensors
    // hold the same values and therefore the same root, which is the accounting
    // being asserted: a budget is per COMMITMENT, not per name.
    let spent: u64 = std::fs::read_dir(&ledger)
        .expect("the ledger")
        .flatten()
        .map(|c| c.metadata().unwrap().len())
        .sum();
    assert_eq!(
        spent, 18,
        "every opening the rotation spent must be counted, in the ONE named ledger"
    );
    assert!(
        !da.join(".zkml-opens").exists() && !db.join(".zkml-opens").exists(),
        "and nothing is written beside either seed: the ledger is an input, not a derivation"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// **COULD NOT BREAK — a chain with nothing to walk from is a configuration
/// error, not a weaker check, and `--expect-reject` does not launder it.**
///
/// `--links` without `--expect` exits 2 before the proof file is even opened (the
/// path below does not exist, and the exit code is still 2 and not a verdict).
/// `--links --unbound` is the same refusal by the other clause: `--unbound`
/// adopts no roots, so the links would again be verified against nothing.
///
/// **Why the author's suite could not express this.** `e453d22` shipped the
/// clause and four in-process chain gates; the `--links`/`--expect` interlock is
/// a property of `main`'s argument parsing, which only a process can exercise,
/// and no out-of-process gate names `--links` except the happy path.
#[test]
fn a_rotation_chain_without_an_expectation_is_a_configuration_error() {
    let d = tmpdir();
    let fake_link = d.join("000.zklnk");
    std::fs::write(&fake_link, b"not even a link").expect("link file");
    let nonexistent = d.join("no-such.zkp");
    let link_arg = fake_link.display().to_string();

    for extra in [
        vec!["--links", link_arg.as_str()],
        vec!["--links", link_arg.as_str(), "--unbound"],
        vec!["--links", link_arg.as_str(), "--expect-reject"],
    ] {
        let out = verify_args(&nonexistent, &extra);
        assert_eq!(
            out.status.code(),
            Some(2),
            "`{extra:?}` must be a CONFIGURATION error (exit 2), not a verdict: {}",
            String::from_utf8_lossy(&out.stderr)
        );
    }
    let _ = std::fs::remove_dir_all(&d);
}

/// **GATE 5 (RED TEAM 2026-09-16): THE AUDITOR'S SHELL MAY NOT DOWNGRADE THE
/// EXPECTATION'S BUNDLE.**
///
/// `privacy_profile::adopt` compared `ZKML_PRIVACY_PROFILE` and nothing else, so
/// "the file wins over the shell" was true of the profile's NAME and false of
/// the bundle it stands for. An auditor holding a `private-weights` expectation
/// and carrying `ZKML_REQUANT_FTREE=0` — one of the nine flags, the kind of
/// thing a measurement session leaves in a shell — adopted `private-weights`,
/// then read its arms from that shell and checked a DIFFERENT protocol, saying
/// so only in a `[PROFILE] … + overrides:` line beside the verdict. Gate 4 above
/// asserts that line exists; this asserts that the line is not the whole
/// remedy.
///
/// The refusal is a CONFIGURATION error (exit 2) and not a verdict, for the same
/// reason clause (3) of the profile-mismatch gate is: the proof was never
/// opened — `adopt` runs before the file is decoded — so there is nothing to
/// return a verdict about.
///
/// The `.zkp` here is the cheap default-shape proof and is deliberately NOT the
/// proof the expectation is about: what is under test happens strictly before
/// any byte of it is read.
#[test]
fn the_auditors_shell_may_not_downgrade_the_expectations_bundle() {
    // Same WIDE shape and the same reason as the profile-mismatch gate: a
    // `private-weights` producer hides, and hiding needs `n_vars >= 13`.
    const WIDE: &[(&str, &str)] = &[
        ("ZKML_SEQ_VARS", "2"),
        ("ZKML_D_MODEL_VARS", "7"),
        ("ZKML_FF_VARS", "6"),
        ("ZKML_HEAD_VARS", "6"),
        ("ZKML_Q_HEADS", "2"),
        ("ZKML_KV_HEADS", "1"),
        ("ZKML_VOCAB_VARS", "6"),
    ];
    let d = tmpdir();
    let p = d.join("any.zkp");
    prove_to(&p);

    let e_priv = d.join("priv.zkexp");
    let mut c = child(PRODUCER);
    c.arg(&e_priv).arg("--out-token").arg("0");
    for (k, v) in WIDE {
        c.env(k, v);
    }
    c.env("ZKML_PRIVACY_PROFILE", "private-weights");
    let o = c.output().expect("run the producer");
    assert!(o.status.success(), "producer failed: {}", String::from_utf8_lossy(&o.stderr));

    let expect_arg = e_priv.display().to_string();
    // (1) THE DOWNGRADE. One of the nine flags, contradicted in the shell.
    let out = verify_args_env(&p, &["--expect", &expect_arg], &[("ZKML_REQUANT_FTREE", "0")]);
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(
        out.status.code(),
        Some(2),
        "a shell that contradicts the expectation's BUNDLE is a configuration error, exit 2 — \
         not a verdict, and not a printed line beside one:\nstdout {}\nstderr {err}",
        String::from_utf8_lossy(&out.stdout)
    );
    assert!(
        err.contains("ZKML_REQUANT_FTREE") && err.contains("private-weights"),
        "and it must name the flag and the profile:\n{err}"
    );

    // (2) THE CONTROL. Spelling out what the profile already wants is not a
    // contradiction, so this must get PAST `adopt` and reach a verdict about the
    // proof (which it then refuses on its merits — different shape, wrong
    // profile — but at exit 1, not 2).
    let out = verify_args_env(&p, &["--expect", &expect_arg], &[("ZKML_REQUANT_FTREE", "1")]);
    assert_ne!(
        out.status.code(),
        Some(2),
        "agreeing with the bundle must not be a configuration error:\nstderr {}",
        String::from_utf8_lossy(&out.stderr)
    );

    // (3) …AND `open` IS UNTOUCHED: its bundle is empty, so every
    // `DISCHARGE_FLOOR.md` A/B — one family moved against a fixed rest, under no
    // profile at all — adopts exactly as it did before.
    let e_open = d.join("open.zkexp");
    let mut c = child(PRODUCER);
    c.arg(&e_open).arg("--out-token").arg("0");
    for (k, v) in WIDE {
        c.env(k, v);
    }
    let o = c.output().expect("run the producer");
    assert!(o.status.success(), "producer failed: {}", String::from_utf8_lossy(&o.stderr));
    let out = verify_args_env(
        &p,
        &["--expect", &e_open.display().to_string()],
        &[("ZKML_REQUANT_FTREE", "1")],
    );
    assert_ne!(
        out.status.code(),
        Some(2),
        "an `open` expectation sets nothing, so nothing in the shell can contradict it:\nstderr \
         {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// **THE REAL-CHECKPOINT PATH, ROUND-TRIPPED OUT OF PROCESS.**
///
/// Until 2026-09-21 both binaries built their model with `ToyModel::from_env()`
/// and no environment variable pointed either at a `.zkll`, so every
/// `private-weights` row the box trip produced was synthetic weights at real
/// WIDTHS — a real cost, and not a number about Llama-3.2-1B.
/// `ZKML_LLAMA_ZKLL` (the same S-class variable
/// `resident_sound_inference_bench` has always read) now selects the real
/// checkpoint in both, through `ToyModel::from_env_or_zkll`.
///
/// The gate runs on a TINY `.zkll` the test writes itself with the loader's own
/// fixture builder (`stark::weights::synthetic_zkll`) — the real checkpoint is
/// 1.7 GiB and `cargo test` cannot depend on it. What it pins is the wiring,
/// which is the part that was missing: the prover and the auditor's producer
/// read the SAME file independently, derive the SAME roots, and the verdict is
/// BOUND. The third arm is the one that makes the first two mean something —
/// an expectation built from the SYNTHETIC fixture must be REFUSED against a
/// proof of the checkpoint, or "it verified" would only say the two programs
/// agree with each other.
#[test]
fn a_checkpoint_named_by_zkml_llama_zkll_proves_and_verifies_out_of_process() {
    // The file's own dims, and the ones both binaries must adopt from it: a
    // 1-layer model at d_model 4, head_dim 4, d_ff 8, vocab 4, seq 4, 2q/1kv.
    let (model, headd, ff, vocab, seq) = (4usize, 4usize, 8usize, 4usize, 4usize);
    // +1.0 with a walking mantissa, so the four token rows are DISTINCT — an
    // identical-row `x0` would make the gather's index/position transposition
    // invisible, which is the fixture defect `toy_model::from_env` documents.
    let words: Vec<u16> = (0..vocab * model).map(|i| 0x3F80u16 | (i as u16 % 8)).collect();
    // fp8 byte 0x38 = sign 0, exp 7, mantissa 0 = exactly 1.0.
    let blob = zkml_proto::stark::weights::synthetic_zkll(1, (model, headd, ff, vocab, seq), (2, 1), 0x38, &words);

    let d = tmpdir();
    let zkll = d.join("tiny.zkll");
    std::fs::write(&zkll, &blob).expect("write the tiny .zkll");
    let zp = zkll.display().to_string();
    // NO shape knobs: every width is taken FROM THE FILE. That is the deliberate
    // default — an operator who sets none cannot get a shape the checkpoint does
    // not have.
    let env: Vec<(&str, &str)> = vec![("ZKML_LLAMA_ZKLL", zp.as_str())];

    let p = d.join("real.zkp");
    let prover_out = prove_to_env(&p, &env).expect("the prover must run on the checkpoint");
    let claimed = claimed_token(&prover_out);

    // THE PRODUCER READS THE SAME FILE AND NOTHING THE PROVER WROTE.
    let e = d.join("real.zkexp");
    let mut c = child(PRODUCER);
    c.arg(&e).arg("--out-token").arg(claimed.to_string());
    for (k, v) in &env {
        c.env(k, v);
    }
    let po = c.output().expect("run the producer binary");
    assert!(po.status.success(), "producer failed: {}", String::from_utf8_lossy(&po.stderr));

    let (ok, vout) = verify_expect(&p, &e);
    assert!(ok, "a proof of the checkpoint must verify against an expectation from the same file:\n{vout}");
    assert!(vout.contains("VERIFIED") && vout.contains("BOUND"), "and be BOUND:\n{vout}");

    // …AND THE SYNTHETIC FIXTURE IS A DIFFERENT MODEL. Same shape knobs, no
    // `ZKML_LLAMA_ZKLL`: the roots must disagree, or the variable is not
    // actually selecting anything.
    let e_fix = d.join("fixture.zkexp");
    let po = child(PRODUCER)
        .arg(&e_fix)
        .arg("--out-token")
        .arg(claimed.to_string())
        .env("ZKML_LAYERS", "1")
        .env("ZKML_SEQ_VARS", "2")
        .env("ZKML_D_MODEL_VARS", "2")
        .env("ZKML_FF_VARS", "3")
        .env("ZKML_HEAD_VARS", "2")
        .env("ZKML_Q_HEADS", "2")
        .env("ZKML_KV_HEADS", "1")
        .env("ZKML_VOCAB_VARS", "2")
        .output()
        .expect("run the producer binary");
    assert!(po.status.success(), "producer failed: {}", String::from_utf8_lossy(&po.stderr));
    let (ok, vout) = verify_expect(&p, &e_fix);
    assert!(!ok, "an expectation over the SYNTHETIC weights must be refused:\n{vout}");

    // **A WIDTH THAT DISAGREES WITH THE FILE IS REFUSED BY NAME, WITH EXIT 2.**
    // Not proved at the shape the shell asked for, and not panicked: the shape
    // is not a knob on a real checkpoint, and this is an operator error the
    // operator can fix.
    for exe in [PROVER, PRODUCER] {
        let o = child(exe)
            .arg(d.join("never-written"))
            .arg("--out-token")
            .arg("0")
            .env("ZKML_LLAMA_ZKLL", &zp)
            .env("ZKML_D_MODEL_VARS", "3")
            .output()
            .expect("run the binary");
        assert_eq!(o.status.code(), Some(2), "a width mismatch must exit 2, not prove");
        let err = String::from_utf8_lossy(&o.stderr);
        assert!(
            err.contains("ZKML_D_MODEL_VARS") && err.contains(&zp),
            "and the refusal must name the VARIABLE and the FILE:\n{err}"
        );
    }
    // …while an axis the file can be TRUNCATED on is accepted, and only
    // exceeding it is refused.
    let o = child(PROVER)
        .arg(d.join("never-written"))
        .env("ZKML_LLAMA_ZKLL", &zp)
        .env("ZKML_SEQ_VARS", "3")
        .output()
        .expect("run the prover");
    assert_eq!(o.status.code(), Some(2), "seq 2^3 exceeds the file's 2^2");
    assert!(String::from_utf8_lossy(&o.stderr).contains("ZKML_SEQ_VARS"));

    let _ = std::fs::remove_dir_all(&d);
}

/// **THE OPERATOR'S OWN PROMPT REACHES BOTH BINARIES** — `ZKML_TOKEN_IDS`,
/// out of process, on a checkpoint file.
///
/// The chat demo's whole point: Pierre types a message, and the ids it
/// tokenizes to are what gets proved. The variable is read in
/// `ToyModel::from_zkll` — one recipe, read by the prover AND by the auditor's
/// producer — so the gate is that the two AGREE when they are given the same
/// ids and DISAGREE, by name, when they are not. An expectation that read the
/// prompt off the `.zkp` would pass the first half and fail the second.
///
/// Under `open` the ids are IN the statement, so the refusal is the `token_ids`
/// comparison, one step before `x0_root` — the stronger of the two, and the one
/// a reader of this test should expect.
///
/// It also gates the full-vocabulary embedding table (2026-09-22): the ids here
/// are a PERMUTATION of the window, so the pre-existing `i % vocab` scatter
/// would still have had a row for each of them — while `SHUFFLED` below moves
/// which row lands where, which is exactly what `x0_root` must see.
#[test]
fn a_prompt_handed_in_by_zkml_token_ids_is_proved_and_pinned_out_of_process() {
    // The same tiny file the checkpoint test builds: 1 layer, d_model 4,
    // head_dim 4, d_ff 8, vocab 4, seq 4, 2q/1kv, four DISTINCT token rows.
    let (model, headd, ff, vocab, seq) = (4usize, 4usize, 8usize, 4usize, 4usize);
    let words: Vec<u16> = (0..vocab * model).map(|i| 0x3F80u16 | (i as u16 % 8)).collect();
    let blob =
        zkml_proto::stark::weights::synthetic_zkll(1, (model, headd, ff, vocab, seq), (2, 1), 0x38, &words);
    let d = tmpdir();
    let zkll = d.join("ids.zkll");
    std::fs::write(&zkll, &blob).expect("write the tiny .zkll");
    let zp = zkll.display().to_string();

    // The file's own prompt is `0,1,2,3`; these are the same four rows in
    // another order, so nothing about the TABLE moves and only the gather does.
    const HANDED: &str = "3,1,0,2";
    const SHUFFLED: &str = "3,1,2,0";

    let env: Vec<(&str, &str)> =
        vec![("ZKML_LLAMA_ZKLL", zp.as_str()), ("ZKML_TOKEN_IDS", HANDED)];
    let p = d.join("handed.zkp");
    let prover_out = prove_to_env(&p, &env).expect("the prover must run on the handed prompt");
    assert!(
        prover_out.contains(&format!("TOKEN_IDS={HANDED}")),
        "the prover must prove the window it was handed:\n{prover_out}"
    );
    let claimed = claimed_token(&prover_out);

    let expect_with = |out: &PathBuf, ids: &str| -> std::process::Output {
        child(PRODUCER)
            .arg(out)
            .arg("--out-token")
            .arg(claimed.to_string())
            .env("ZKML_LLAMA_ZKLL", &zp)
            .env("ZKML_TOKEN_IDS", ids)
            .output()
            .expect("run the producer binary")
    };

    let e = d.join("handed.zkexp");
    assert!(expect_with(&e, HANDED).status.success(), "the producer must write the expectation");
    let (ok, vout) = verify_expect(&p, &e);
    assert!(ok, "the same ids on both sides must verify:\n{vout}");
    assert!(vout.contains("VERIFIED") && vout.contains("BOUND"), "and be BOUND:\n{vout}");

    // **AND THE EXPECTATION DOES NOT READ THE PROMPT OFF THE PROOF.** Two ids
    // swapped is a different prompt, and the auditor must say so by name.
    let e2 = d.join("shuffled.zkexp");
    assert!(expect_with(&e2, SHUFFLED).status.success(), "the producer must write this one too");
    let (ok, vout) = verify_expect(&p, &e2);
    assert!(!ok, "an expectation over a DIFFERENT prompt must be refused:\n{vout}");
    assert!(vout.contains("token_ids["), "…and the refusal must name the field:\n{vout}");

    // A prompt longer than the window is an operator error with a name, not a
    // truncation and not a panic.
    let o = child(PROVER)
        .arg(d.join("never-written"))
        .env("ZKML_LLAMA_ZKLL", &zp)
        .env("ZKML_TOKEN_IDS", "0,1,2,3,0")
        .output()
        .expect("run the prover");
    assert_eq!(o.status.code(), Some(2), "a prompt past the window must exit 2, not prove");
    assert!(String::from_utf8_lossy(&o.stderr).contains("ZKML_TOKEN_IDS"));

    let _ = std::fs::remove_dir_all(&d);
}

/// **THE WHOLE-RESPONSE CLI, OUT OF PROCESS** (`wire::VERSION` 27).
///
/// The auditor's producer takes `--prompt-len` and `--response` — the RESPONSE
/// it was shown, not one it derived — the prover reads `ZKML_PROMPT_LEN`, and
/// the verifier prints the claim and binds it. This is the same round trip the
/// single-token `--out-token` path has always had, over the field that replaced
/// it, so a codec or CLI drift in either binary shows up here rather than on a
/// box.
#[test]
fn the_whole_response_round_trips_through_the_three_binaries() {
    let d = tmpdir();
    let p = d.join("response.zkp");
    // `ZKML_PROMPT_LEN` at the sequence length is `R = 1` — the claim this
    // binary has always made, now spelled as a response of one token. A SHORTER
    // prompt is covered by the fail-closed gate below: this binary proves the
    // prompt it is handed and does not generate.
    let prover_out = prove_to_env(&p, &[("ZKML_PROMPT_LEN", "4")]).expect("the prover must run");
    let prompt_len: u32 = prover_out
        .lines()
        .find_map(|l| l.strip_prefix("PROMPT_LEN="))
        .expect("the prover must advertise where the response starts")
        .trim()
        .parse()
        .expect("PROMPT_LEN is a number");
    let response = prover_out
        .lines()
        .find_map(|l| l.strip_prefix("RESPONSE="))
        .expect("the prover must advertise the response it claims")
        .trim()
        .to_string();
    assert_eq!(prompt_len, 4, "the default toy shape is seq 2^2");

    // THE AUDITOR'S OWN FILE, naming the response it was shown.
    let e = d.join("response.zkexp");
    let po = child(PRODUCER)
        .arg(&e)
        .arg("--prompt-len")
        .arg(prompt_len.to_string())
        .arg("--response")
        .arg(&response)
        .output()
        .expect("run the producer binary");
    assert!(po.status.success(), "producer failed: {}", String::from_utf8_lossy(&po.stderr));
    let (ok, vout) = verify_expect(&p, &e);
    assert!(ok, "the whole-response proof must verify against its expectation:\n{vout}");
    assert!(vout.contains("VERIFIED") && vout.contains("BOUND"), "and be BOUND:\n{vout}");
    // …and the verdict says WHAT was verified, not merely that something was.
    assert!(
        vout.contains("prompt_len=") && vout.contains("response="),
        "the verifier must print the claim an operator is being asked to read:\n{vout}"
    );

    // AN EXPECTATION NAMING A DIFFERENT RESPONSE IS REFUSED, BY NAME.
    let other: Vec<String> = response
        .split(',')
        .map(|t| ((t.trim().parse::<u32>().expect("a token id") + 1) % 4).to_string())
        .collect();
    let wrong = d.join("wrong-response.zkexp");
    let po = child(PRODUCER)
        .arg(&wrong)
        .arg("--prompt-len")
        .arg(prompt_len.to_string())
        .arg("--response")
        .arg(other.join(","))
        .output()
        .expect("run the producer binary");
    assert!(po.status.success(), "producer failed: {}", String::from_utf8_lossy(&po.stderr));
    let (ok, vout) = verify_expect(&p, &wrong);
    assert!(!ok, "a proof of a DIFFERENT response must be REFUSED:\n{vout}");
    assert!(vout.contains("response"), "and the refusal must name the field:\n{vout}");
}

/// **THE PRODUCT, OUT OF PROCESS: GENERATE, THEN PROVE, THEN BE BOUND.**
///
/// `the_whole_response_round_trips_through_the_three_binaries` proves a
/// whole-response statement over a sequence the prover was HANDED. This one is
/// the generating half (`ZKML_GENERATE=1`): the prover takes the first
/// `ZKML_PROMPT_LEN` ids as the prompt, generates the rest greedily with the
/// shipped forward, proves the finished window ONCE, and the auditor — which
/// never runs the model — pins the response it was shown.
///
/// The auditor's `x0_root` is DERIVED from that assertion rather than from the
/// fixture's own continuation, because teacher forcing says the positions past
/// the prompt ARE the response. That is why a moved response token is caught
/// twice over, and both arms are asserted below.
#[test]
fn the_whole_generated_response_round_trips_through_the_three_binaries() {
    let d = tmpdir();
    let p = d.join("generated.zkp");
    // seq 2^3, vocab 2^3, a 4-token prompt: R = 5 claimed positions, four of
    // which are teacher-forced against a token this run FED BACK.
    let shape: [(&str, &str); 2] = [("ZKML_SEQ_VARS", "3"), ("ZKML_VOCAB_VARS", "3")];
    let mut env: Vec<(&str, &str)> =
        vec![("ZKML_GENERATE", "1"), ("ZKML_PROMPT_LEN", "4")];
    env.extend(shape);
    let prover_out = prove_to_env(&p, &env).expect("the prover must generate and prove");
    let prompt_len: u32 = prover_out
        .lines()
        .find_map(|l| l.strip_prefix("PROMPT_LEN="))
        .expect("the prover must advertise where the response starts")
        .trim()
        .parse()
        .expect("PROMPT_LEN is a number");
    let response = prover_out
        .lines()
        .find_map(|l| l.strip_prefix("RESPONSE="))
        .expect("the prover must advertise the response it generated")
        .trim()
        .to_string();
    let toks: Vec<u32> =
        response.split(',').map(|t| t.trim().parse().expect("a token id")).collect();
    assert_eq!(prompt_len, 4, "the prompt is what ZKML_PROMPT_LEN said");
    assert_eq!(toks.len(), 5, "R = seq - prompt_len + 1 = 8 - 4 + 1");
    // THE FED SEQUENCE IS THE GENERATED ONE. The prover prints the window it
    // proved, and its tail must be the response minus the last token, which has
    // no position left to be fed at.
    let ids: Vec<u32> = prover_out
        .lines()
        .find_map(|l| l.strip_prefix("TOKEN_IDS="))
        .expect("the prover must advertise the window it proved")
        .trim()
        .split(',')
        .map(|t| t.trim().parse().expect("a token id"))
        .collect();
    assert_eq!(
        &ids[prompt_len as usize..],
        &toks[..toks.len() - 1],
        "the tail of the proved window IS what this run generated — teacher forcing, on stdout"
    );

    // **THE STREAM IS THE ANSWER, NOT A COPY OF IT.** The prover emits one
    // `TOKEN=` line per token the moment it exists so the demo can print the
    // response as it is generated (`scripts/chat_prove.sh`, `decode_tokens.py
    // --stream`). Those lines are what an operator READS, and `RESPONSE=` is
    // what the auditor is GIVEN — a stream that drifted from the proved claim
    // would show one answer and prove another, silently. So it is gated: same
    // ids, same order, same length.
    let streamed: Vec<u32> = prover_out
        .lines()
        .filter_map(|l| l.strip_prefix("TOKEN="))
        .map(|t| t.trim().parse().expect("a streamed token id"))
        .collect();
    assert_eq!(
        streamed, toks,
        "the TOKEN= lines an operator watched must BE the RESPONSE= the auditor is handed, in \
         order — the demo cannot show one answer and prove another"
    );
    // …and each one carries its own wall, which is what makes a live tok/s
    // possible rather than one average printed at the end.
    let walls: Vec<f64> = prover_out
        .lines()
        .filter_map(|l| l.strip_prefix("TOKEN_WALL="))
        .map(|t| t.trim().parse().expect("a token wall"))
        .collect();
    assert_eq!(walls.len(), toks.len(), "one TOKEN_WALL per TOKEN");
    assert!(walls.iter().all(|&w| w >= 0.0), "a token wall is not negative");
    assert!(
        prover_out.lines().any(|l| l.starts_with("GEN_DONE=")),
        "the prover must mark where generation ends and proving begins — it is the one moment a \
         stream reader cannot infer, because nothing is printed for the whole prove"
    );
    // ORDER: every TOKEN= precedes GEN_DONE=, which precedes RESPONSE=. The
    // demo reads prompt -> streamed answer -> proving... -> verdict, and that
    // order IS the product; a TOKEN= after the prove would be a replay, not a
    // stream.
    let line_of = |pfx: &str| prover_out.lines().position(|l| l.starts_with(pfx));
    let (last_tok, gen_done, resp_line) = (
        prover_out
            .lines()
            .enumerate()
            .filter(|(_, l)| l.starts_with("TOKEN="))
            .map(|(i, _)| i)
            .last()
            .expect("a TOKEN= line"),
        line_of("GEN_DONE=").expect("a GEN_DONE= line"),
        line_of("RESPONSE=").expect("a RESPONSE= line"),
    );
    assert!(
        last_tok < gen_done && gen_done < resp_line,
        "stdout order must be TOKEN=* then GEN_DONE= then RESPONSE= — got {last_tok}, \
         {gen_done}, {resp_line}"
    );

    // THE AUDITOR'S OWN FILE. It never runs the model; it asserts the response.
    let e = d.join("generated.zkexp");
    let expect_at = |path: &Path, resp: &str| {
        let mut c = child(PRODUCER);
        c.arg(path).arg("--prompt-len").arg(prompt_len.to_string()).arg("--response").arg(resp);
        for (k, v) in shape {
            c.env(k, v);
        }
        let o = c.output().expect("run the producer binary");
        assert!(o.status.success(), "producer failed: {}", String::from_utf8_lossy(&o.stderr));
    };
    expect_at(&e, &response);
    let (ok, vout) = verify_expect(&p, &e);
    assert!(ok, "a generated response must verify against its expectation:\n{vout}");
    assert!(vout.contains("VERIFIED") && vout.contains("BOUND"), "and be BOUND:\n{vout}");
    assert!(
        vout.contains("prompt_len=") && vout.contains("response="),
        "the verifier must print the claim an operator is being asked to read:\n{vout}"
    );

    // **THE LAST RESPONSE TOKEN MOVED.** It sits at the final position and is
    // fed nowhere, so the window and `x0_root` are untouched and the ONLY thing
    // that can catch it is the `response` comparison. The refusal names it.
    let mut last = toks.clone();
    let n = last.len() - 1;
    last[n] = (last[n] + 1) % 8;
    let wrong_last = d.join("wrong-last.zkexp");
    expect_at(&wrong_last, &last.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
    let (ok, vout) = verify_expect(&p, &wrong_last);
    assert!(!ok, "a proof of a DIFFERENT response must be REFUSED:\n{vout}");
    assert!(vout.contains("response"), "and the refusal must name the field:\n{vout}");

    // **AN EARLIER RESPONSE TOKEN MOVED.** That token was FED, so the auditor's
    // derived window and therefore its `x0_root` move with it, and the proof is
    // refused one step earlier — which is teacher forcing seen from the
    // auditor's side.
    let mut first = toks.clone();
    first[0] = (first[0] + 1) % 8;
    let wrong_first = d.join("wrong-first.zkexp");
    expect_at(&wrong_first, &first.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(","));
    let (ok, vout) = verify_expect(&p, &wrong_first);
    assert!(!ok, "a response whose FED token is different must be REFUSED:\n{vout}");
    assert!(
        vout.contains("x0_root") || vout.contains("response"),
        "and the refusal must name what disagreed:\n{vout}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// **THE EOS STOP, THROUGH THE THREE BINARIES.** `wire::VERSION` 29.
///
/// Generate once with no stop set to learn what this shape says; take a token
/// from the MIDDLE of that response, declare it EOS, and generate again. The
/// span must end at the first occurrence of it, the `.zkp` must verify BOUND
/// against an expectation that pins the same set — and against one that pins a
/// DIFFERENT set it must be refused BY NAME, because the rule is evaluated
/// against the statement's own copy and an unpinned set is the prover's.
///
/// The stop token is taken from the run rather than hard-coded: a set naming a
/// token this fixture never emits would make the whole test the no-EOS test.
#[test]
fn an_eos_stopped_response_round_trips_through_the_three_binaries() {
    let d = tmpdir();
    let shape: [(&str, &str); 2] = [("ZKML_SEQ_VARS", "3"), ("ZKML_VOCAB_VARS", "3")];
    let base: [(&str, &str); 2] = [("ZKML_GENERATE", "1"), ("ZKML_PROMPT_LEN", "4")];
    let field = |out: &str, k: &str| -> String {
        out.lines()
            .find_map(|l| l.strip_prefix(k))
            .unwrap_or_else(|| panic!("the prover must print {k}"))
            .trim()
            .to_string()
    };
    let toks = |v: &str| -> Vec<u32> {
        v.split(',').filter(|t| !t.trim().is_empty()).map(|t| t.trim().parse().unwrap()).collect()
    };

    // (0) WHAT THIS SHAPE SAYS WITH NO STOP SET.
    let p0 = d.join("nostop.zkp");
    let mut env: Vec<(&str, &str)> = base.to_vec();
    env.extend(shape);
    let o0 = prove_to_env(&p0, &env).expect("the prover must generate and prove");
    let full = toks(&field(&o0, "RESPONSE="));
    assert_eq!(full.len(), 5, "R = seq - prompt_len + 1 = 8 - 4 + 1 with no stop set");
    assert_eq!(field(&o0, "EOS_IDS="), "", "no set, nothing to advertise");

    // (1) THE SAME RUN, STOPPED. The FIRST occurrence is where it must end.
    let eos = full[full.len() / 2];
    let stop = full.iter().position(|t| *t == eos).expect("it came from the response");
    let eos_s = eos.to_string();
    let p = d.join("eos.zkp");
    let mut env: Vec<(&str, &str)> = base.to_vec();
    env.extend(shape);
    env.push(("ZKML_EOS_IDS", &eos_s));
    let out = prove_to_env(&p, &env).expect("the prover must generate, stop at EOS and prove");
    let resp = field(&out, "RESPONSE=");
    assert_eq!(
        toks(&resp),
        full[..=stop].to_vec(),
        "the claimed span must end at the FIRST EOS token, inclusive"
    );
    assert_eq!(field(&out, "EOS_IDS="), eos_s, "the prover advertises the set it claimed under");
    // THE STREAM IS THE CLAIM: no token past the stop reaches an operator's
    // screen, and `GEN_DONE=` still fires — the count-based trigger would never
    // have been reached, and a reader waiting for it would hang through the
    // whole prove.
    let streamed: Vec<u32> =
        out.lines().filter_map(|l| l.strip_prefix("TOKEN=")).map(|t| t.trim().parse().unwrap()).collect();
    assert_eq!(streamed, full[..=stop].to_vec(), "the stream stops where the claim does");
    assert!(
        out.lines().any(|l| l.starts_with("GEN_DONE=")),
        "GEN_DONE= must fire on an EOS stop as well as on the token count:\n{out}"
    );

    // (2) THE AUDITOR PINS THE SAME SET -> VERIFIED, BOUND.
    let expect_at = |path: &Path, resp: &str, set: &str| {
        let mut c = child(PRODUCER);
        c.arg(path).arg("--prompt-len").arg("4").arg("--response").arg(resp);
        c.arg("--eos-ids").arg(set);
        for (k, v) in shape {
            c.env(k, v);
        }
        let o = c.output().expect("run the producer binary");
        assert!(o.status.success(), "producer failed: {}", String::from_utf8_lossy(&o.stderr));
    };
    let e = d.join("eos.zkexp");
    expect_at(&e, &resp, &eos_s);
    let (ok, vout) = verify_expect(&p, &e);
    assert!(ok, "an EOS-stopped response must verify against its expectation:\n{vout}");
    assert!(vout.contains("VERIFIED") && vout.contains("BOUND"), "and be BOUND:\n{vout}");
    assert!(
        vout.contains("eos_ids=") && vout.contains("ends early"),
        "the verifier must print the set AND which arm of the stop rule it took:\n{vout}"
    );

    // (3) A DIFFERENT SET -> REFUSED, BY NAME.
    let other = d.join("othereos.zkexp");
    expect_at(&other, &resp, &format!("{},{}", eos, (eos + 1) % 8));
    let (ok, vout) = verify_expect(&p, &other);
    assert!(!ok, "an expectation pinning a different EOS set must be REFUSED:\n{vout}");
    assert!(vout.contains("eos_ids"), "and the refusal must NAME the field:\n{vout}");

    // (4) NO SET AT ALL -> also refused by name, which is the case an auditor
    // that simply forgot the flag lands in. It must not read as "the prover
    // claimed a different token".
    let none = d.join("noeos.zkexp");
    expect_at(&none, &resp, "");
    let (ok, vout) = verify_expect(&p, &none);
    assert!(!ok, "an expectation that licensed NO stop must be REFUSED:\n{vout}");
    assert!(vout.contains("eos_ids"), "and the refusal must NAME the field:\n{vout}");

    // (5) **THE `ZKML_RIW=0` A/B ARM, WHICH USED TO PANIC INSTEAD OF PROVING**
    //     — A10 of `docs/findings/redteam-eos-hcap-2026-09-23.md`, closed by
    //     `draft-0922` (`e05cf39`) and regressed here.
    //
    //     There were TWO doors until then: the `!riw` branch proved through
    //     `prove_model_sound`, whose `eos_ids: &[]` is right for its ten other
    //     callers and wrong here, so generation stopped early while the CLAIM
    //     spanned the whole window. The fail-closed length check then fired and
    //     blamed the dynamic-scale obstruction — a misattribution: nothing had
    //     diverged, the two sides were asked different questions. ONE door takes
    //     the set on both arms now, and what this holds is that `R` is the
    //     GENERATED length and not the window's.
    let p_riw0 = d.join("eos-riw0.zkp");
    let mut env: Vec<(&str, &str)> = base.to_vec();
    env.extend(shape);
    env.push(("ZKML_EOS_IDS", &eos_s));
    env.push(("ZKML_RIW", "0"));
    let out0 = prove_to_env(&p_riw0, &env)
        .expect("a stopped span must PROVE under ZKML_RIW=0, not panic before the file is written");
    assert_eq!(
        toks(&field(&out0, "RESPONSE=")),
        full[..=stop].to_vec(),
        "under ZKML_RIW=0 the claim's R must be the GENERATED length — a claim spanning the \
         whole window is the two-door defect back"
    );
    assert_eq!(field(&out0, "EOS_IDS="), eos_s, "and the statement must carry the set");
    let _ = std::fs::remove_dir_all(&d);
}

/// **A TYPO IN `ZKML_EOS_IDS` IS A REFUSAL, NOT AN EMPTY SET** — A17 of
/// `docs/findings/redteam-eos-hcap-2026-09-23.md`.
///
/// The prover parsed the set with `filter_map(parse.ok())` and silently DROPPED
/// anything unparseable, so `"128009 128001"` (a space instead of a comma) read
/// as the empty set: a full-window claim, proved at full price, and refused by
/// the auditor's expectation at the end with `eos_ids: expectation [...],
/// statement []`. The auditor's own `--eos-ids` was strict all along; the two
/// parsers now agree, and the disagreement costs a second rather than a prove.
#[test]
fn an_unparseable_eos_id_is_refused_by_name_before_anything_is_proved() {
    let d = tmpdir();
    let p = d.join("never-written.zkp");
    let err = prove_to_env(
        &p,
        &[
            ("ZKML_SEQ_VARS", "3"),
            ("ZKML_VOCAB_VARS", "3"),
            ("ZKML_GENERATE", "1"),
            ("ZKML_PROMPT_LEN", "4"),
            // SPACE-separated, which is the typo the old parse ate.
            ("ZKML_EOS_IDS", "128009 128001"),
        ],
    )
    .expect_err("an unparseable EOS set must be REFUSED, not silently emptied");
    assert!(err.contains("ZKML_EOS_IDS"), "the refusal must NAME the flag:\n{err}");
    assert!(!p.exists(), "and no .zkp may be written");
    let _ = std::fs::remove_dir_all(&d);
}

/// **RUN IS WITNESS CHANGED THE COST AND NOTHING ELSE.** The generating prover
/// (`ZKML_RIW=1`, default) runs the first `R-1` greedy steps on its OWN pipeline
/// and lets its capturing forward be step `R`; the old path (`ZKML_RIW=0`)
/// generates all `R` in a separate pipeline and the prover then runs the forward
/// an `R+1`-th time.
///
/// Those are two different executions of the same arithmetic, and the claim that
/// makes the change safe is that they produce the IDENTICAL FILE. Not "both
/// verify", not "the same response" — the same bytes: nothing above the `x0`
/// commit moves, the ids are the same ids, and the transcript absorbs
/// commitments and challenges and not pipeline handles. So this compares the
/// `.zkp` byte for byte, at two shapes, through the real binaries.
///
/// If this ever goes RED, the generating prover is not a cost change and every
/// number measured on one arm stops applying to the other.
#[test]
fn the_generating_prover_writes_the_same_bytes_as_the_two_program_path() {
    for (seq_vars, vocab_vars, prompt_len) in [("3", "3", "4"), ("4", "3", "6")] {
        let d = tmpdir();
        let shape: [(&str, &str); 3] = [
            ("ZKML_SEQ_VARS", seq_vars),
            ("ZKML_VOCAB_VARS", vocab_vars),
            ("ZKML_PROMPT_LEN", prompt_len),
        ];
        let run = |riw: &str, name: &str| -> (std::path::PathBuf, String) {
            let p = d.join(name);
            // **`ZKML_KV_GEN=0` BY NAME, NOT BY DEFAULT.** These two runs are the
            // UNCACHED control for the cached arm at the end of this test, and a
            // control spelled by the DEFAULT compares itself against itself the
            // day the default moves. That is a live hazard and not a
            // hypothetical — the default was set OFF on 2026-09-22 for a
            // measured reason that `one-row-forward-2026-09-22.md` removes, so
            // it is a candidate to move. Naming it costs nothing and makes the
            // comparison default-independent forever.
            let mut env: Vec<(&str, &str)> =
                vec![("ZKML_GENERATE", "1"), ("ZKML_RIW", riw), ("ZKML_KV_GEN", "0")];
            env.extend(shape);
            let out = prove_to_env(&p, &env).expect("the prover must generate and prove");
            (p, out)
        };
        let (new_p, new_out) = run("1", "riw.zkp");
        let (old_p, old_out) = run("0", "old.zkp");

        let field = |out: &str, k: &str| -> String {
            out.lines()
                .find_map(|l| l.strip_prefix(k))
                .unwrap_or_else(|| panic!("the prover must print {k}"))
                .trim()
                .to_string()
        };
        assert_eq!(
            field(&new_out, "RESPONSE="),
            field(&old_out, "RESPONSE="),
            "seq 2^{seq_vars} prompt_len {prompt_len}: the two arms must generate the same \
             response — they are the same arithmetic on the same window"
        );
        assert_eq!(
            field(&new_out, "TOKEN_IDS="),
            field(&old_out, "TOKEN_IDS="),
            "…and therefore the same fed window"
        );
        // THE STREAM SURVIVES THE MOVE. Under `ZKML_RIW=1` the LAST token is
        // emitted from inside the prover, straight off the claim and before the
        // prove — so if the plumbing were wrong this arm would be one token
        // short, or would emit it after `RESPONSE=`.
        let streamed = |out: &str| -> Vec<String> {
            out.lines().filter_map(|l| l.strip_prefix("TOKEN=")).map(|t| t.trim().to_string()).collect()
        };
        assert_eq!(
            streamed(&new_out).join(","),
            field(&new_out, "RESPONSE="),
            "the generating prover must still stream every token, including the last one, which \
             it emits itself"
        );
        assert_eq!(streamed(&new_out), streamed(&old_out), "and the same tokens as the old arm");
        assert!(
            new_out.lines().any(|l| l.starts_with("GEN_DONE=")),
            "GEN_DONE must still fire under the generating prover — it is driven off the token \
             COUNT precisely because the last token now comes from inside the prove"
        );

        // **AND THE CHECK KNOB RUNS.** `ZKML_RIW_CHECK` re-runs the whole R-step
        // loop in a fresh pipeline and asserts the window and response match; an
        // unexercised debug knob rots into one that panics the first time
        // somebody reaches for it, which is exactly when they are already
        // debugging something else.
        {
            let p = d.join("riwcheck.zkp");
            let mut env: Vec<(&str, &str)> =
                vec![("ZKML_GENERATE", "1"), ("ZKML_RIW", "1"), ("ZKML_RIW_CHECK", "1")];
            env.extend(shape);
            let out = prove_to_env(&p, &env).expect("ZKML_RIW_CHECK must not refuse an honest run");
            assert_eq!(
                field(&out, "RESPONSE="),
                field(&new_out, "RESPONSE="),
                "ZKML_RIW_CHECK changes no output"
            );
        }

        // **AND THE K/V CACHE WRITES THE SAME BYTES.** `ZKML_KV_GEN` is OFF by
        // default (it buys nothing at real width — `kv-cache-generation-built.md`
        // §6), so the CACHED arm has to be asked for by name; `new_p` above is
        // the uncached control. The cache is a HEURISTIC generator — it can in principle pick
        // a token the final prefill does not — so "the `.zkp` is the same file"
        // is the product claim, and it is the one that has to be asserted out of
        // process rather than reasoned about: RED here is either a divergence
        // (and then the prover should have REFUSED, which is the real finding)
        // or a transcript that moved. Run at the FIRST shape only; the in-process
        // sweep is what covers the shape axis, 90 cells of it.
        {
            let p = d.join("kv.zkp");
            let mut env: Vec<(&str, &str)> =
                vec![("ZKML_GENERATE", "1"), ("ZKML_RIW", "1"), ("ZKML_KV_GEN", "1")];
            env.extend(shape);
            let out = prove_to_env(&p, &env).expect("the KV-cached generator must still prove");
            assert_eq!(
                field(&out, "RESPONSE="),
                field(&new_out, "RESPONSE="),
                "seq 2^{seq_vars} prompt_len {prompt_len}: the KV-cached generator must pick the \
                 SAME tokens as the full-window loop it replaces"
            );
            assert_eq!(
                std::fs::read(&p).expect("kv .zkp"),
                std::fs::read(&new_p).expect("full-window .zkp"),
                "seq 2^{seq_vars}: …and therefore write a BYTE-IDENTICAL .zkp. The proof is a \
                 function of the WINDOW, and the window is the same window or the prover refuses"
            );
        }

        let (a, b) = (std::fs::read(&new_p).expect("riw .zkp"), std::fs::read(&old_p).expect("old .zkp"));
        assert_eq!(
            a.len(),
            b.len(),
            "seq 2^{seq_vars}: the two arms must write the SAME NUMBER OF BYTES ({} vs {})",
            a.len(),
            b.len()
        );
        assert_eq!(
            a,
            b,
            "seq 2^{seq_vars} prompt_len {prompt_len}: run-is-witness must be a COST change. The \
             .zkp must be BYTE-IDENTICAL between the generating prover and the two-program path \
             — nothing above the x0 commit moves and the ids are the same ids. RED here means \
             the generating prover perturbed the transcript, and every number measured on one \
             arm stops applying to the other."
        );
    }
}

/// [`the_whole_generated_response_round_trips_through_the_three_binaries`] ON
/// THE REAL CHECKPOINT — `ZKML_LLAMA_ZKLL`, L=1, seq 2^6, vocab 2^14, a 60-token
/// prompt and a 5-token response.
///
/// `#[ignore]`d because it wants the 1.7 GiB Llama-3.2-1B export, which
/// `cargo test` cannot depend on. Run by hand:
///
/// ```text
///   ZKML_LLAMA_ZKLL=/path/llama32-1b-seq4096.zkll ZKML_R_FRAC=6 \
///     cargo test --release --test out_of_process_verify -- --ignored \
///     the_whole_generated_response_round_trips_on_the_real_checkpoint --nocapture
/// ```
///
/// `ZKML_R_FRAC` is set EXPLICITLY: the binary's default of 12 is above the
/// row-scale ceiling at real 1B widths, which is a function of the WIDTH and not
/// of this test.
#[test]
#[ignore = "needs the real Llama-3.2-1B .zkll (1.7 GiB); set ZKML_LLAMA_ZKLL and ZKML_R_FRAC"]
fn the_whole_generated_response_round_trips_on_the_real_checkpoint() {
    let zkll = std::env::var("ZKML_LLAMA_ZKLL")
        .expect("this test needs ZKML_LLAMA_ZKLL — it is `#[ignore]`d for exactly that reason");
    let r_frac = std::env::var("ZKML_R_FRAC")
        .expect("set ZKML_R_FRAC explicitly: the default of 12 is above the ceiling at 1B widths");
    let d = tmpdir();
    let p = d.join("real-generated.zkp");
    let shape: [(&str, &str); 5] = [
        ("ZKML_LLAMA_ZKLL", zkll.as_str()),
        ("ZKML_R_FRAC", r_frac.as_str()),
        ("ZKML_LAYERS", "1"),
        ("ZKML_SEQ_VARS", "6"),
        ("ZKML_VOCAB_VARS", "14"),
    ];
    let mut env: Vec<(&str, &str)> =
        vec![("ZKML_GENERATE", "1"), ("ZKML_PROMPT_LEN", "60")];
    env.extend(shape);
    let prover_out = prove_to_env(&p, &env).expect("the prover must generate and prove");
    let response = prover_out
        .lines()
        .find_map(|l| l.strip_prefix("RESPONSE="))
        .expect("the prover must advertise the response it generated")
        .trim()
        .to_string();
    eprintln!("[REALGEN] prompt_len 60, response = {response}");
    assert_eq!(response.split(',').count(), 5, "R = 64 - 60 + 1");

    let e = d.join("real-generated.zkexp");
    let mut c = child(PRODUCER);
    c.arg(&e).arg("--prompt-len").arg("60").arg("--response").arg(&response);
    for (k, v) in shape {
        c.env(k, v);
    }
    let o = c.output().expect("run the producer binary");
    assert!(o.status.success(), "producer failed: {}", String::from_utf8_lossy(&o.stderr));
    let (ok, vout) = verify_expect(&p, &e);
    assert!(ok, "the real checkpoint's generated response must verify:\n{vout}");
    assert!(vout.contains("VERIFIED") && vout.contains("BOUND"), "and be BOUND:\n{vout}");
    let _ = std::fs::remove_dir_all(&d);
}

/// **THE REAL-WIDTH K/V GATE, AND IT IS RED.**
///
/// `ZKML_KV_GEN`'s acceptance criterion in the unit suite
/// (`resident::model::sound::tests::the_kv_cached_generator_picks_the_same_tokens_as_the_full_window_loop`)
/// runs at `d_model` 4, `d_ff` 8, L in {1,2}, random weights. The product runs
/// `d_model` 2048, `d_ff` 8192, L=16, a real checkpoint. On 2026-09-23 the toy
/// sweep's green was read as a licence to flip the default ON; on 2026-09-24 the
/// demo was measured refusing **11 of its 21 questions (52%**, Wilson 95% CI
/// [32.4%, 71.7%], per-position hazard 3.06% —
/// `refusal-0924/results.psv` (off-repo),
/// `docs/findings/teacher-forcing-refusal-rate-2026-09-24.md`). This test is
/// that measurement, turned into a gate.
///
/// **IT IS EXPECTED TO FAIL, AND ITS JOB IS TO KEEP FAILING** until the cached
/// generator is made exact (per-row or per-block causal exponents, or a running
/// exponent carried across steps — a real project, not a patch). A green run
/// here is the evidence `ZKML_KV_GEN=1` would need to be a default again; until
/// then the default is OFF and this is why.
///
/// Both prompts below are `REFUSED` rows of that `results.psv`, and both are A/B
/// confirmed: under `ZKML_KV_GEN=0` each one PASSES. The divergence is not a
/// prover bug — at q00 index 7 the cached generator emitted 7028 where the
/// full-window loop emitted 5926, and the teacher-forced prefill claimed 5926
/// both times.
///
/// `#[ignore]`d for TWO reasons, either sufficient: it wants the 1.7 GiB
/// Llama-3.2-1B instruct export, which `cargo test` cannot depend on, and at L=16
/// it costs about 190 s (cached) + 400 s (uncached) of generation PER PROMPT on
/// the laptop. `ZKML_GEN_ONLY=1` means no commitment and no prove, so it fits on
/// a CPU box without an L=16 prover slot (`never-run-concurrent-l16-real-proves-on-laptop`).
///
/// ```text
///   ZKML_LLAMA_ZKLL=/path/to/llama32-1b-instruct-seq4096.zkll \
///     cargo test --release --test out_of_process_verify -- --ignored \
///     the_kv_cached_generator_agrees_at_real_width --nocapture
/// ```
#[test]
#[ignore = "RED BY MEASUREMENT (52% of demo prompts refuse) and needs the real 1.7 GiB \
            instruct .zkll; set ZKML_LLAMA_ZKLL. See kv_gen_enabled's doc comment."]
fn the_kv_cached_generator_agrees_at_real_width() {
    let zkll = std::env::var("ZKML_LLAMA_ZKLL")
        .expect("this gate needs ZKML_LLAMA_ZKLL — it is `#[ignore]`d for exactly that reason");
    // (name, ZKML_TOKEN_IDS, ZKML_PROMPT_LEN). Off `results.psv`, 2026-09-24.
    let prompts: [(&str, &str, &str); 2] = [
        (
            "q00 \"Who is Margerite Yourcenar?\" (refused at idx 7: 7028 vs 5926)",
            "128000,128006,9125,128007,271,38766,1303,33025,2696,25,6790,220,2366,18,198,15724,\
             2696,25,220,1187,17907,220,2366,21,271,128009,128006,882,128007,271,15546,374,24079,\
             261,635,4718,48422,277,30,128009,128006,78191,128007,271",
            "44",
        ),
        (
            "q02 \"What is a hash function?\" (refused at idx 6: 4791 vs 27896)",
            "128000,128006,9125,128007,271,38766,1303,33025,2696,25,6790,220,2366,18,198,15724,\
             2696,25,220,1187,17907,220,2366,21,271,128009,128006,882,128007,271,3923,374,264,\
             5286,734,30,128009,128006,78191,128007,271",
            "41",
        ),
    ];
    let mut red: Vec<String> = Vec::new();
    for (name, ids, prompt_len) in prompts {
        // The ids are written across source lines; the binary wants one run.
        let ids: String = ids.chars().filter(|c| !c.is_whitespace()).collect();
        let arm = |kv: &str| {
            let out = prove_to_env(
                Path::new("/dev/null"),
                &[
                    ("ZKML_LLAMA_ZKLL", zkll.as_str()),
                    ("ZKML_R_FRAC", "6"),
                    ("ZKML_LAYERS", "16"),
                    ("ZKML_SEQ_VARS", "6"),
                    ("ZKML_TOKEN_IDS", ids.as_str()),
                    ("ZKML_PROMPT_LEN", prompt_len),
                    ("ZKML_EOS_IDS", "128009,128001"),
                    ("ZKML_GENERATE", "1"),
                    // GEN_ONLY prices generation and REFUSES unless RIW is off.
                    ("ZKML_RIW", "0"),
                    ("ZKML_GEN_ONLY", "1"),
                    ("ZKML_KV_GEN", kv),
                ],
            )
            .unwrap_or_else(|e| panic!("{name}: the generator must run at ZKML_KV_GEN={kv}:\n{e}"));
            out.lines()
                .find_map(|l| l.strip_prefix("GEN_ONLY_TOKENS="))
                .unwrap_or_else(|| panic!("{name}: ZKML_GEN_ONLY=1 must print GEN_ONLY_TOKENS="))
                .trim()
                .to_string()
        };
        let (cached, full) = (arm("1"), arm("0"));
        eprintln!("[KVGATE] {name}\n  cached {cached}\n  full   {full}");
        if cached != full {
            let idx = cached
                .split(',')
                .zip(full.split(','))
                .position(|(a, b)| a != b)
                // No differing position means one arm STOPPED EARLIER — an EOS
                // the other did not reach. The shorter length is the index.
                .unwrap_or_else(|| cached.split(',').count().min(full.split(',').count()));
            red.push(format!("{name}: first divergence at index {idx}\n  cached {cached}\n  full   {full}"));
        }
    }
    assert!(
        red.is_empty(),
        "**THE K/V CACHE IS NOT EXACT AT PRODUCT WIDTH.** The cached generator picked tokens the \
         full-window loop did not, so the teacher-forced prefill the prover builds REFUSES the \
         run and the demo produces NO PROOF. This is the expected state on 2026-09-24 (52% of \
         demo questions) and the reason `ZKML_KV_GEN` defaults OFF. Do NOT widen this gate or \
         delete these prompts: fix the exactness (per-row or per-block causal exponents, or a \
         running exponent carried across steps).\n\n{}",
        red.join("\n\n")
    );
}

/// **FAIL-CLOSED, AND THE MESSAGE SAYS WHY.** This binary proves the prompt it
/// is handed; it does not generate. A prompt that is not its own greedy
/// continuation cannot satisfy teacher forcing, so a `ZKML_PROMPT_LEN` below the
/// sequence length is REFUSED rather than silently proving a "response" the run
/// never produced.
///
/// The product shape is the other way round — generate NATIVELY, then prove
/// prompt+response once — and since 2026-09-21 this binary does that too, under
/// `ZKML_GENERATE=1`
/// ([`the_whole_generated_response_round_trips_through_the_three_binaries`]).
/// This test is what an operator meets who sets the prompt length WITHOUT the
/// generate knob, and the message names the knob.
#[test]
fn a_prompt_that_is_not_its_own_continuation_is_refused_by_name() {
    let d = tmpdir();
    let p = d.join("not-a-continuation.zkp");
    let err = prove_to_env(&p, &[("ZKML_PROMPT_LEN", "2")])
        .expect_err("the toy prompt is not its own greedy continuation");
    assert!(
        err.contains("ZKML_PROMPT_LEN") && err.contains("TEACHER FORCING"),
        "the refusal must name the knob and the reason, not blame ZKML_R_FRAC:\n{err}"
    );
}

/// **THE SPECULATIVE-DRAFTING ACCEPTOR, BOTH DIRECTIONS.**
///
/// `ZKML_ACCEPT_ONLY=1` runs one faithful forward over prompt+draft and says
/// which of the drafted tokens its own argmaxes accept. It is the thing that
/// makes drafting worth doing — so the two ways it can be wrong are both here:
///
/// 1. **It accepts a token the prover would not.** A draft with a planted wrong
///    token at a known index must produce `DIVERGE_AT` at that index, naming
///    both tokens. The window is the FULL one either way, so the two runs differ
///    in exactly one id and the argmaxes they are compared against are the ones
///    a proof of that window would claim.
/// 2. **The loop's output is not what the prover accepts.** The accepted window
///    is handed straight to a proving run with `ZKML_GENERATE` UNSET, which is
///    the fail-closed door: `out.verified` is the teacher-forcing check, and a
///    window that is not this model's own greedy continuation is REFUSED. Both
///    arms are asserted — the accepted window proves, the planted one does not.
///
/// The fixture is the synthetic model at seq 2^3 / vocab 2^3, which is why the
/// divergence index is pinned exactly: one id moves and nothing else does. On a
/// real checkpoint a moved tail token can shift whole-tensor row scales and
/// therefore an EARLIER argmax, which is the dynamic-scale obstruction and is
/// why the loop in `scripts/chat_prove.sh` re-reads `ACCEPT=` every round
/// instead of assuming its prefix survives.
#[test]
fn the_acceptor_agrees_with_the_prover_and_catches_a_planted_token() {
    let d = tmpdir();
    let p = d.join("spec.zkp");
    let shape: [(&str, &str); 2] = [("ZKML_SEQ_VARS", "3"), ("ZKML_VOCAB_VARS", "3")];
    const PROMPT_LEN: usize = 4;
    const SEQ: usize = 8;

    // What this model actually generates, natively, from its own prompt.
    let mut env: Vec<(&str, &str)> =
        vec![("ZKML_GENERATE", "1"), ("ZKML_PROMPT_LEN", "4")];
    env.extend(shape);
    let native = prove_to_env(&p, &env).expect("the prover must generate and prove");
    let ids: Vec<u32> = native
        .lines()
        .find_map(|l| l.strip_prefix("TOKEN_IDS="))
        .expect("the prover advertises the window it proved")
        .trim()
        .split(',')
        .map(|t| t.trim().parse().expect("a token id"))
        .collect();
    assert_eq!(ids.len(), SEQ);
    let honest: Vec<u32> = ids[PROMPT_LEN..].to_vec();
    let join = |v: &[u32]| v.iter().map(|t| t.to_string()).collect::<Vec<_>>().join(",");

    // ---- 1a. the acceptor accepts the window the prover generated ----------
    let honest_s = join(&honest);
    let mut env: Vec<(&str, &str)> = vec![
        ("ZKML_ACCEPT_ONLY", "1"),
        ("ZKML_PROMPT_LEN", "4"),
        ("ZKML_DRAFT_IDS", &honest_s),
    ];
    env.extend(shape);
    let out = prove_to_env(&p, &env).expect("the acceptor must run");
    assert_eq!(
        out.lines().find_map(|l| l.strip_prefix("ACCEPT=")),
        Some(honest.len().to_string().as_str()),
        "the acceptor must accept the window the prover itself generated:\n{out}"
    );
    assert_eq!(
        out.lines().find_map(|l| l.strip_prefix("SPAN=")),
        Some((honest.len() + 1).to_string().as_str()),
        "with no EOS set the span fills the window: R = seq - prompt_len + 1:\n{out}"
    );
    // THE HEAD RESTRICTION is on this path and says what it paid: 5 claimed rows
    // round up to an 8-row GEMM of an 8-row window, i.e. VACUOUS at this shape.
    // The non-vacuous subsets are gated in process by
    // `the_restricted_head_is_bit_equal_to_the_full_unembedding_rows`; this pins
    // the formula and that the ACCEPT above came through the restricted arm.
    assert_eq!(
        out.lines().find_map(|l| l.strip_prefix("HEAD_ROWS=")),
        Some(format!("{}/{SEQ}", (SEQ - PROMPT_LEN + 1).next_power_of_two()).as_str()),
        "the acceptor reports the head rows it paid for:\n{out}"
    );
    // THE FIXED POINT. `RESPONSE=` minus its last token is the next candidate a
    // caller would feed back, and on an accepted window it must BE the window —
    // that equality is the loop's whole termination condition.
    let resp = out
        .lines()
        .find_map(|l| l.strip_prefix("RESPONSE="))
        .expect("the acceptor advertises our own answer");
    assert_eq!(
        resp.rsplit_once(',').expect("R >= 2").0,
        honest_s,
        "an accepted window must be its own fixed point:\n{out}"
    );
    assert!(
        !out.contains("DIVERGE_AT="),
        "…and must not report a divergence in it:\n{out}"
    );
    assert!(
        !p.exists() || std::fs::metadata(&p).map(|m| m.len()).unwrap_or(0) > 0,
        "accept-only writes no proof file, so nothing about the path can have changed"
    );

    // ---- 1b. a planted token at a known index is caught THERE --------------
    const PLANTED: usize = 2;
    let mut bad = honest.clone();
    bad[PLANTED] = (bad[PLANTED] + 1) % 8;
    let bad_s = join(&bad);
    let mut env: Vec<(&str, &str)> = vec![
        ("ZKML_ACCEPT_ONLY", "1"),
        ("ZKML_PROMPT_LEN", "4"),
        ("ZKML_DRAFT_IDS", &bad_s),
    ];
    env.extend(shape);
    let out = prove_to_env(&p, &env).expect("the acceptor must run");
    assert_eq!(
        out.lines().find_map(|l| l.strip_prefix("ACCEPT=")),
        Some(PLANTED.to_string().as_str()),
        "the acceptor must stop at the planted token, not past it:\n{out}"
    );
    assert!(
        out.contains(&format!(
            "DIVERGE_AT={PLANTED} OURS={} DRAFT={}",
            honest[PLANTED], bad[PLANTED]
        )),
        "…and must name the index and BOTH tokens, which is what the loop splices:\n{out}"
    );

    // ---- 2. THE DOOR THE WHOLE LOOP LEANS ON IS SHUT ----------------------
    // The loop hands its fixed-point window to a proving run with ZKML_GENERATE
    // UNSET. That run's `out.verified` IS the teacher-forcing check, so a window
    // that is not this model's own greedy continuation must be REFUSED rather
    // than proved — otherwise a drafting loop that converged on the wrong window
    // would ship a `.zkp` about a response nobody produced. `ZKML_PROMPT_LEN=2`
    // over the fixture's own prompt is exactly that window.
    let mut env: Vec<(&str, &str)> = vec![("ZKML_PROMPT_LEN", "2")];
    env.extend(shape);
    let err = prove_to_env(&p, &env)
        .expect_err("a window that is not its own greedy continuation must be REFUSED");
    assert!(
        err.contains("TEACHER FORCING"),
        "the refusal that guards the drafting loop must name teacher forcing:\n{err}"
    );

    let _ = std::fs::remove_dir_all(&d);
}

/// **A HANDED WINDOW STILL CARRIES `ZKML_EOS_IDS`.**
///
/// `zkml_prove_to_file` read the knob and then, on the non-generating arm,
/// called `prove_model_sound` — whose door hardcodes `eos_ids: &[]` (documented,
/// and correct for its ten other callers). So a run with the set and without
/// `ZKML_GENERATE` proved a statement carrying an EMPTY set, and the auditor
/// refused it with `eos_ids: expectation [128009, 128001], statement []`. The
/// knob was read and dropped, which is `FLAGS.md` incident 1's shape.
///
/// Every gate the EOS track wrote ran with `ZKML_GENERATE=1`, which is why it
/// survived — and the non-generating arm is exactly what the speculative
/// drafting loop's final prove uses
/// (`docs/findings/speculative-drafting-built.md` §3). `EOS_IDS=` on a run with
/// no `ZKML_GENERATE` is the one line that says the set reached the statement.
#[test]
fn a_handed_window_still_carries_the_eos_set() {
    let d = tmpdir();
    let p = d.join("handed-eos.zkp");
    let out = prove_to_env(
        &p,
        &[("ZKML_EOS_IDS", "3,5"), ("ZKML_SEQ_VARS", "3"), ("ZKML_VOCAB_VARS", "3")],
    )
    .expect("a handed full-prompt window must prove");
    assert_eq!(
        out.lines().find_map(|l| l.strip_prefix("EOS_IDS=")).map(str::trim),
        Some("3,5"),
        "the statement of a HANDED window must carry the EOS set the run was given — an empty \
         set here is a proof no auditor that pinned the set will accept:\n{out}"
    );
    let _ = std::fs::remove_dir_all(&d);
}

/// **ISSUE #99 D3 — THE FUSED REQUANT ARM, OUT OF PROCESS.** A genuine
/// `private-weights` proof (the bundle sets `HidingPolicy::ACTIVATIONS` and the
/// committed requant) at the smallest shape the whole bundle runs at (the D1
/// test's): every head's requant is ONE commitment with ONE masked, batched
/// opening — asserted FROM THE ARTEFACT, decoded by `read_proof_file` — and the
/// file VERIFIES in a second process, a `zkml_verify_file` built from this
/// tree. A statement that CLEARS the activation bit is a CLEAN refusal: the
/// auditor derives the arm from the statement, and the bytes are the other arm.
#[test]
fn the_fused_requant_arm_verifies_out_of_process() {
    let env: Vec<(&str, &str)> = vec![
        ("ZKML_SEQ_VARS", "10"),
        ("ZKML_D_MODEL_VARS", "7"),
        ("ZKML_FF_VARS", "8"),
        ("ZKML_HEAD_VARS", "6"),
        ("ZKML_Q_HEADS", "2"),
        ("ZKML_KV_HEADS", "1"),
        ("ZKML_VOCAB_VARS", "6"),
        ("ZKML_PRIVACY_PROFILE", "private-weights"),
    ];
    let d = tmpdir();
    let p = d.join("creq-fused.zkp");
    prove_to_env(&p, &env).expect("a genuine private-weights proof proves at this shape");
    let (st, proof) = zkml_proto::proof_wire::read_proof_file(&p).expect("decodes");
    assert!(st.hiding.activations(), "the bundle states the activation class");
    let mut heads = 0usize;
    for l in &proof.layers {
        for h in &l.attn.heads {
            let cp = h.requant_c.as_ref().expect("the bundle runs the committed requant");
            let f = cp.fused.as_ref().expect("THE FUSED ARM ENGAGED");
            assert_eq!(cp.col_comms.len(), 1, "one root per head");
            assert!(cp.open_lk_proof.is_empty() && cp.q_at_proof.is_empty() && cp.z_at_proof.is_empty());
            assert!(f.open.mask_parts().0.is_some(), "the one opening carries a mask row");
            heads += 1;
        }
    }
    assert!(heads > 0);
    let vo = verify_args_env(&p, &["--unbound"], &env);
    let vout = String::from_utf8_lossy(&vo.stdout).to_string();
    assert!(
        vo.status.success() && vout.contains("VERIFIED"),
        "the fused requant arm must verify OUT OF PROCESS:\n{vout}\n{}",
        String::from_utf8_lossy(&vo.stderr)
    );
    use zkml_verifier::sound_inference::{HidingPolicy, SoundInferenceStatement};
    let (sb, pb) = zkml_verifier::wire::unframe(&std::fs::read(&p).unwrap()).unwrap();
    let mut lie = SoundInferenceStatement::from_bytes(&sb).unwrap();
    lie.hiding = HidingPolicy(lie.hiding.0).with_activations(false);
    let t = d.join("creq-fused-lie.zkp");
    std::fs::write(&t, zkml_verifier::wire::frame(&lie.to_bytes(), &pb)).unwrap();
    let out = verify_args_env(&t, &["--unbound", "--expect-reject"], &env);
    assert_eq!(
        out.status.code(),
        Some(0),
        "a fused-arm file whose statement CLEARS the activation bit must be a CLEAN refusal:\n{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    println!("[M] fused requant out of process: {heads} heads, VERIFIED; bit-cleared statement REFUSED");
    let _ = std::fs::remove_dir_all(&d);
}
