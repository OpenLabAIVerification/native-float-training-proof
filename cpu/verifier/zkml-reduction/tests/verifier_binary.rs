//! **THE LINK-LEVEL GATE, and the reason it lives in `zkml-reduction/tests`.**
//!
//! `env!("CARGO_BIN_EXE_<name>")` is the only handle Cargo GUARANTEES
//! points at a freshly built copy of each binary, and it is defined only for
//! integration tests of the package that owns the bin. Asserting a property of
//! an executable against a path that might be stale is how the previous version
//! of this gate spent one run reading a 119 MB prover-linked artifact left over
//! from before the move.
//!
use std::path::Path;

const VERIFIERS: &[(&str, &str)] = &[
    (
        "deepseek_private_training_verify",
        env!("CARGO_BIN_EXE_deepseek_private_training_verify"),
    ),
    (
        "tiny_transformer_input_verify",
        env!("CARGO_BIN_EXE_tiny_transformer_input_verify"),
    ),
    (
        "tiny_transformer_stream_verify",
        env!("CARGO_BIN_EXE_tiny_transformer_stream_verify"),
    ),
    (
        "tiny_transformer_chain_verify",
        env!("CARGO_BIN_EXE_tiny_transformer_chain_verify"),
    ),
    #[cfg(feature = "legacy-training-verifiers")]
    (
        "full_training_stream_verify",
        env!("CARGO_BIN_EXE_full_training_stream_verify"),
    ),
    #[cfg(feature = "legacy-training-verifiers")]
    (
        "private_numerical_verify",
        env!("CARGO_BIN_EXE_private_numerical_verify"),
    ),
];

/// **THE LINK-LEVEL GATE.** The auditor's executable must contain no code from
/// the prover crate — asserted against the COMPILED BINARY, not against its
/// source.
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

    let prover_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../prover");
    assert!(
        prover_dir.join("Cargo.toml").is_file() && prover_dir.join("src/lib.rs").is_file(),
        "the duplicate-source check must locate the prover package"
    );

    for &(name, executable) in VERIFIERS {
        // …and each binary really is that crate's, not this one's.
        let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
        let source = format!("src/bin/{name}.rs");
        assert!(
            manifest_dir.join(&source).exists(),
            "the `{name}` verifier binary's source is not in `zkml-reduction`"
        );
        assert!(
            !prover_dir.join(&source).exists(),
            "a second copy of `{name}` exists in the PROVER crate. Two binaries \
             with one name is how the gate ends up measuring the wrong one."
        );

        // (2) THE SYMBOL TABLE, independently for each executable.
        let exe = Path::new(executable);
        let bytes = std::fs::read(exe)
            .unwrap_or_else(|error| panic!("read `{name}` executable {}: {error}", exe.display()));
        let find =
            |needle: &str| -> bool { bytes.windows(needle.len()).any(|w| w == needle.as_bytes()) };
        // THE FLOOR FIRST: if the scan cannot see the crate that IS linked, it cannot
        // testify about the one that is not.
        assert!(
            find("zkml_reduction"),
            "the symbol scan of `{name}` at {} found no `zkml_reduction` symbol, so \
             it is reading a stripped binary and its verdict about the PROVER crate \
             below is worthless. Fix the scan (or the profile); do not weaken the \
             assertion below.",
            exe.display()
        );
        assert!(
            !find("zkml_proto"), // TCB-SCAN-EXEMPT: the mangled crate name is the needle
            "the auditor's executable `{name}` at {} contains symbols from the PROVER \
             crate. Hosting it in `zkml-reduction` must keep the prover out of the \
             independent verifier.",
            exe.display()
        );
    }
}

#[test]
fn legacy_training_verifiers_require_an_explicit_nondefault_feature() {
    let manifest = std::fs::read_to_string(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("Cargo.toml"),
    )
    .unwrap();
    for name in ["private_numerical_verify", "full_training_stream_verify"] {
        let block = manifest
            .split("[[bin]]")
            .find(|block| block.contains(&format!("name = \"{name}\"")))
            .unwrap();
        assert!(block.contains("required-features = [\"legacy-training-verifiers\"]"));
    }
    let features = manifest
        .split("[features]")
        .nth(1)
        .unwrap()
        .split("[dependencies]")
        .next()
        .unwrap();
    assert!(features.contains("legacy-training-verifiers = []"));
    assert!(
        !features
            .lines()
            .any(|line| line.trim_start().starts_with("default")
                && line.contains("legacy-training-verifiers"))
    );
}
