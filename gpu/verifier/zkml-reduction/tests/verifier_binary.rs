//! **THE LINK-LEVEL GATE, and the reason it lives in `zkml-reduction/tests`.**
//!
//! `env!("CARGO_BIN_EXE_zkml_verify_file")` is the only handle Cargo GUARANTEES
//! points at a freshly built copy of that binary, and it is defined only for
//! integration tests of the package that owns the bin. Asserting a property of
//! an executable against a path that might be stale is how the previous version
//! of this gate spent one run reading a 119 MB prover-linked artifact left over
//! from before the move.
//!
//! Its existence has a second, load-bearing effect: `cargo test --workspace`
//! builds a package's BINS in order to build that package's integration tests.
//! Without a test file here, the workspace test run compiles `zkml_verify_file`
//! only as a libtest harness and never as a program, and
//! `../tests/out_of_process_verify.rs` — which drives the real executable and
//! needs the prover's, so it cannot move here — has nothing correct to run.

use std::path::Path;

const VERIFIER: &str = env!("CARGO_BIN_EXE_zkml_verify_file");

/// **THE LINK-LEVEL GATE.** The auditor's executable must contain no code from
/// the prover crate — asserted against the COMPILED BINARY, not against its
/// source.
///
/// # Why this test looks different from the one it replaces
///
/// It used to read `src/bin/zkml_verify_file.rs` and grep for `prove_`,
/// `GpuPipeline`, `LigeroProverState` and friends. That gate was honest about
/// itself: the file it guarded said, in so many words,
///
/// > While that row says NO, the gate on this file stays a SOURCE GREP: a
/// > link-level assertion (`nm` over this binary, or a dependency-closure check)
/// > can only become the enforcement once this file moves to `zkml-reduction`.
///
/// A source grep is satisfied by a file that NAMES nothing and LINKS everything.
/// The binary is a `zkml-reduction` bin now, so the stronger statement is
/// available and this is it.
///
/// # Two assertions, and they check different things
///
/// **(1) STRUCTURAL — the build graph.** `zkml-reduction`'s manifest must not
/// list `zkml-proto` in any dependency table. This is the real enforcement:
/// Cargo refuses the cycle, so a prover symbol cannot reach the binary at all.
/// It is a compile error rather than a review failure, which is the same
/// mechanism `boundary_crate_has_no_dependencies` uses one level down.
///
/// **(2) OBSERVATIONAL — the symbol table.** Read the executable and refuse any
/// occurrence of the mangled crate name `zkml_proto`. Rust's legacy mangling
/// spells a symbol from that crate `_ZN10zkml_proto…`, so the crate name appears
/// literally in the bytes of anything linked from it.
///
/// **(2) CARRIES A FLOOR, deliberately** (`TCB_SPLIT_MAP.md` §9.4: a source-text
/// gate needs a floor on what it found, or a refactor moves its subject out from
/// under it and it keeps passing on the remainder). The same scan must FIND
/// `zkml_reduction` — if it cannot see that, it is reading a stripped binary and
/// its silence means nothing. Without the floor a `strip` in the release profile
/// would turn this gate green and empty.
#[test]
fn the_verifier_binary_does_not_link_the_prover() {
    // (1) THE BUILD GRAPH.
    let manifest = std::fs::read_to_string(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
        .expect("the reduction crate's manifest");
    let code: String = manifest
        .lines()
        .filter(|l| !l.trim_start().starts_with('#'))
        .collect::<Vec<_>>()
        .join("\n");
    assert!(
        !code.contains("zkml-proto"), // TCB-SCAN-EXEMPT: this gate's subject IS the name
        "`zkml-reduction` declares a dependency on the prover crate. The binary's \
         guarantee is structural — Cargo refuses the cycle — and this line removes it."
    );
    assert!(
        code.contains("[dependencies]"),
        "the manifest scan found no dependency table at all; it is reading the wrong file"
    );

    // …and the binary really is that crate's, not this one's.
    assert!(
        std::path::Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/src/bin/zkml_verify_file.rs"))
            .exists(),
        "the verifier binary's source is not in `zkml-reduction`"
    );
    assert!(
        !std::path::Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../prover/src/bin/zkml_verify_file.rs"
        ))
        .exists(),
        "a second copy of the verifier binary exists in the PROVER crate. Two \
         binaries with one name is how the gate ends up measuring the wrong one."
    );

    // (2) THE SYMBOL TABLE.
    let exe = std::path::Path::new(VERIFIER);
    let bytes = std::fs::read(exe).expect("read the verifier executable");
    let find = |needle: &str| -> bool {
        bytes.windows(needle.len()).any(|w| w == needle.as_bytes())
    };
    // THE FLOOR FIRST: if the scan cannot see the crate that IS linked, it cannot
    // testify about the one that is not.
    assert!(
        find("zkml_reduction"),
        "the symbol scan of {} found no `zkml_reduction` symbol, so it is reading a \
         stripped binary and its verdict about the PROVER crate below is worthless. \
         Fix the scan (or the profile); do not weaken the assertion below.",
        exe.display()
    );
    assert!(
        !find("zkml_proto"), // TCB-SCAN-EXEMPT: the mangled crate name is the needle
        "the auditor's executable {} contains symbols from the PROVER crate. Every \
         `zkml_verify_file` before this commit did; the point of moving it into \
         `zkml-reduction` was that it no longer can.",
        exe.display()
    );
}

