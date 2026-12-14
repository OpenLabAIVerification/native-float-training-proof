//! THE TEST CENSUS — declared vs. executed, reconciled to the unit, in-suite.
//!
//! # The incident this exists for
//!
//! A review counted **1015 `#[test]`s declared and 934 executed**. The 81-test
//! gap had two causes and neither was visible from a passing run:
//!
//! * **48 were COMPILED OUT.** `cargo test` reports every `#[ignore]` with its
//!   reason, so nothing is *silently skipped* — but a test inside a
//!   `#[cfg(feature = "cuda")]` module does not appear in the run at all. A
//!   reader scanning `gpu_ntt.rs` sees a dense device-vs-CPU suite and gets no
//!   signal that none of it runs. Three real defects shipped behind
//!   feature-gated tests ("a cuda-gated test is not a test").
//! * **8 soundness tamper gates were RELEASE-ONLY**, via
//!   `#[cfg_attr(debug_assertions, ignore)]`. A `cargo test` on a dev machine —
//!   the default profile — skipped precisely the gates that prove the verifier
//!   rejects a forgery.
//!
//! Both are accounting failures, so the fix is accounting: this module
//! reconciles the two numbers *inside the suite*, in both profiles, and fails
//! when they diverge without an allowlist entry.
//!
//! # How the reconciliation works
//!
//! `declared(src/) − compiled_out(allowlist) + macro_expansion_delta == listed`
//!
//! where `listed` is obtained by re-invoking **this very test binary** with
//! `--list`, so it is the runner's own truth rather than a number a human typed
//! into a doc. No script, no CI plumbing, no way for the two halves to drift.
//!
//! # Extends, does not replace
//!
//! [`crate::gpu_ref_models`]'s `gpu_only_test_census` carries the 48 with
//! *per-test reasons* and pins `gpu_ntt.rs`'s count. That module answers "which
//! ones, and can they be restored?"; this one answers "does the arithmetic still
//! close?". Keep both.

use std::path::{Path, PathBuf};

/// Prover package root, resolved at compile time so the walk works from any CWD.
pub fn manifest_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Every `.rs` file under `dir`, sorted, recursive.
pub fn rust_files(dir: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut stack = vec![dir.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&d) else { continue };
        for e in entries.flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if p.extension().is_some_and(|x| x == "rs") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// Count of lines that ARE a `#[test]` attribute — not lines that mention one.
///
/// The distinction is load-bearing: `gpu_ref_models.rs` counts the string
/// `"#[test]"` in its own census code, and this module's doc comment names the
/// attribute several times. A naive `grep -c '#\[test\]'` over `src/` is 6 too
/// high for exactly that reason.
pub fn declared_tests_in(src: &str) -> usize {
    src.lines().filter(|l| l.trim() == "#[test]").count()
}

/// A file whose `#[test]`s do not reach the default build, with the reason.
pub struct CompiledOut {
    pub file: &'static str,
    pub count: usize,
    pub reason: &'static str,
}

/// THE ALLOWLIST. Every entry is a set of `#[test]`s that a default
/// `cargo test --lib` never sees. Adding one is a deliberate act with a written
/// reason; that is the whole mechanism.
///
/// Checked against `integration-round7` @ `de4a3c7`: the proof-serialization
/// work adds no feature-gated test, so this table survives that merge unchanged
/// (39 / 5 / 2 / 2 on both sides). The reconciliation total moves, but it is
/// computed at runtime and needs no edit.
pub const COMPILED_OUT: &[CompiledOut] = &[
    CompiledOut {
        file: "src/gpu_ntt.rs",
        count: 39,
        reason: "the WHOLE MODULE is `#[cfg(any(feature = \"cuda\", feature = \"cuda_kernels\"))]` at \
                 lib.rs. Each test compares a CUDA kernel against a CPU reference, so none can be \
                 un-gated. `gpu_ref_models.rs::gpu_only_test_census` carries the per-test list and \
                 names the three that have NO ungated CPU model.",
    },
    CompiledOut {
        file: "src/resident/mlp/ops/tests.rs",
        count: 5,
        reason: "per-test `#[cfg(feature = \"cuda_kernels\")]` device comparisons; the ungated CPU \
                 models of the same kernels live in the same file and DO run.",
    },
    CompiledOut {
        file: "src/cast.rs",
        count: 2,
        reason: "per-test `#[cfg(any(feature = \"cuda\", feature = \"cuda_kernels\"))]` gates on the \
                 device cast/quantize path. `gpu_only_test_census` records \
                 `zkml_cast_quantize_host` as one of the THREE kernels with NO ungated CPU model — \
                 format behaviour at the exponent extremes has no laptop gate. Open work, not a \
                 clean exemption.",
    },
    CompiledOut {
        file: "src/hash_pcs.rs",
        count: 2,
        reason: "per-test `#[cfg(any(feature = \"cuda\", feature = \"cuda_kernels\"))]` gates on the \
                 GPU Ligero commit (`commit_gpu`, GPU-root == CPU-root). Mitigated: the VERIFIER \
                 re-encodes with arkworks, so a wrong device NTT fails CLOSED — a liveness bug, not \
                 a soundness one. The CPU commit path this file also holds is fully ungated AND in \
                 the mutation target set.",
    },
    CompiledOut {
        file: "src/logup_ftree.rs",
        count: 2,
        reason: "The box twins of the fraction tree's TWO GPU layer arms — \
                 `the_device_arm_is_bit_identical_to_the_cpu_arm` (the original two-context \
                 decomposition over `cuda/gl2_sumcheck3.cu`) and \
                 `the_spec_device_arm_is_bit_identical_to_the_cpu_arm` (the fused \
                 `cuda/gl2_ftree_layer.cu`). BOTH have an ungated CPU model, and the model is the \
                 point: `FTreeArm::Model` drives `gpu_ref_models::ftree_layer_model` and \
                 `FTreeArm::SpecModel` drives `logup_ftree::FtModel` — each an independent \
                 implementation of its kernel's contract, sharing no arithmetic body with the \
                 host oracle — through the SAME driver loop, and \
                 `the_{model,spec_model}_arm_is_bit_identical_to_the_cpu_arm` assert the identical \
                 equalities (every round poly, every final, the FS digest) on every build. The \
                 gated twins add exactly one thing the laptop cannot check: that the device \
                 actually FIRED (census `device > 0`).",
    },
    CompiledOut {
        file: "src/adamw/adamw_native_private_pcs/backend.rs",
        count: 1,
        reason: "`cuda_open_rejects_cpu_root_before_spending_budget` requires the CUDA backend. \
                 CPU opening budgets are covered by the ungated native PCS tests.",
    },
    CompiledOut {
        file: "src/adamw/adamw_native_private_pcs/cuda.rs",
        count: 1,
        reason: "`cuda_and_cpu_verify_each_others_native_opening_at_nano_gate_shape` requires \
                 both backends. The CPU commit and opening implementation has ungated tests.",
    },
    CompiledOut {
        file: "src/adamw/adamw_native_private_sumcheck/cuda.rs",
        count: 1,
        reason: "`native_sumcheck_cuda_matches_cpu_rounds_and_terminal` requires a CUDA device. \
                 The CPU folded sumcheck has an ungated comparison against a naive reference.",
    },
];

/// Tests produced by macro EXPANSION rather than by a textual `#[test]`.
///
/// `field_bound!` emits four `#[test]`s per *invocation*, which the textual
/// walk counts zero times. The census closes the gap explicitly rather than by
/// loosening the equality — a macro that quietly manufactures or destroys tests
/// is exactly the kind of drift this file exists to refuse.
///
/// # `textual_in_definition` is 0 now, and that is a MEASUREMENT
///
/// It was 4: the macro's own body contains four `#[test]` lines, and while
/// `field_bound!` was defined in `src/field_bound.rs` the walk over this crate's
/// `src/` counted them once and they had to be subtracted. The macro moved to
/// `zkml-reduction` with the TCB split (its predicate calls
/// `cast::magnitude_is_canonical`, which crossed first), so the walk no longer
/// sees them and subtracting would UNDER-count by four. The census caught the
/// stale 4 on the first run after the move — which is, again, the mechanism
/// working.
///
/// `defined_in` is likewise empty: there is no longer a file under this crate's
/// `src/` to exclude from the invocation count.
pub struct MacroExpansion {
    pub macro_name: &'static str,
    /// `#[test]` lines inside the macro's own definition (subtracted).
    pub textual_in_definition: usize,
    /// Tests emitted per invocation (added, once per invocation).
    pub emitted_per_invocation: usize,
    /// File under this crate's `src/` the macro is defined in, excluded from the
    /// invocation count so the definition's own doc examples do not register.
    /// EMPTY when the macro lives in another crate — there is nothing to skip.
    pub defined_in: &'static str,
    /// The token an invocation line ENDS with. Matching the tail rather than the
    /// head is deliberate: call sites write `crate::field_bound! {`, and a
    /// head-anchored `field_bound! {` silently counted ZERO invocations. The
    /// census caught that on its first real use — which is the mechanism working.
    pub invocation_token: &'static str,
}

pub const MACRO_EXPANSIONS: &[MacroExpansion] = &[MacroExpansion {
    macro_name: "field_bound!",
    textual_in_definition: 0,
    emitted_per_invocation: 4,
    defined_in: "",
    invocation_token: "field_bound! {",
}];

/// Count `field_bound! {` invocations across `src/`, excluding the definition
/// file's own doc examples.
pub fn count_macro_invocations(token: &str, defined_in: &str) -> usize {
    let root = manifest_dir();
    let mut n = 0;
    for f in rust_files(&root.join("src")) {
        let rel = f.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
        if rel == defined_in {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&f) else { continue };
        for line in text.lines() {
            let t = line.trim();
            // An invocation IS a line ending in the token (possibly with a
            // `crate::` / `zkml_proto::` path prefix); a mention lives inside a
            // doc comment, which is filtered by requiring the line to end there
            // and not start with `//`.
            if t.ends_with(token) && !t.starts_with("//") {
                n += 1;
            }
        }
    }
    n
}

/// Ask the running test binary how many tests it actually has.
///
/// This is the half a hand-maintained census cannot fake: `--list` is libtest's
/// own enumeration of what got COMPILED IN, ignored ones included.
pub fn listed_test_count() -> Option<usize> {
    let exe = std::env::current_exe().ok()?;
    let out = std::process::Command::new(exe).args(["--list", "--format", "terse"]).output().ok()?;
    let text = String::from_utf8_lossy(&out.stdout);
    // libtest's trailing summary: "1000 tests, 0 benchmarks".
    for line in text.lines().rev() {
        if let Some(n) = line.strip_suffix(" benchmarks").and_then(|l| l.split(", ").next()) {
            if let Some(n) = n.strip_suffix(" tests").or_else(|| n.strip_suffix(" test")) {
                return n.trim().parse().ok();
            }
        }
    }
    // Fall back to counting `name: test` lines.
    let n = text.lines().filter(|l| l.ends_with(": test")).count();
    (n > 0).then_some(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// THE RECONCILIATION. Declared minus compiled-out equals executed.
    ///
    /// A divergence means one of:
    /// * a new `#[cfg(feature = ...)]` test was added — put it in
    ///   [`COMPILED_OUT`] *with a reason*, and while writing that reason ask the
    ///   question that three shipped defects went without: **does this need an
    ///   ungated CPU model?**
    /// * a whole module became feature-gated, taking its tests with it;
    /// * a macro started emitting tests — declare it in [`MACRO_EXPANSIONS`].
    ///
    /// It runs in BOTH profiles and needs no CI plumbing: the number on the
    /// right comes from libtest, not from a doc.
    #[test]
    fn declared_and_executed_test_counts_reconcile() {
        let root = manifest_dir();
        let mut declared = 0usize;
        for f in rust_files(&root.join("src")) {
            let Ok(text) = std::fs::read_to_string(&f) else { continue };
            declared += declared_tests_in(&text);
        }

        let compiled_out: usize = COMPILED_OUT.iter().map(|c| c.count).sum();

        let mut macro_delta: isize = 0;
        for m in MACRO_EXPANSIONS {
            let invocations = count_macro_invocations(m.invocation_token, m.defined_in);
            macro_delta -= m.textual_in_definition as isize;
            macro_delta += (invocations * m.emitted_per_invocation) as isize;
        }

        let expected = declared as isize - compiled_out as isize + macro_delta;

        let Some(listed) = listed_test_count() else {
            // Re-invoking the binary is the only part that can fail for
            // environmental reasons (a sandbox that forbids exec). Say so loudly
            // rather than passing vacuously — a census that can silently skip its
            // own check is the defect it is here to prevent.
            panic!(
                "could not re-invoke the test binary with --list, so the census could not run. \
                 This gate must not pass vacuously; fix the environment or delete the gate \
                 deliberately."
            );
        };

        assert_eq!(
            expected, listed as isize,
            "TEST CENSUS DIVERGED.\n  declared `#[test]` lines under src/ : {declared}\n  \
             allowlisted compiled-out            : {compiled_out}\n  macro-expansion delta               : \
             {macro_delta}\n  => expected executable tests        : {expected}\n  libtest actually \
             lists                : {listed}\n\nA test you can read but cannot run is not a test. If \
             you added a `#[cfg(feature = ...)]` test, add it to \
             `test_census::COMPILED_OUT` WITH A REASON — and while writing the reason, ask whether \
             it needs an ungated CPU model. If a macro now emits tests, declare it in \
             `MACRO_EXPANSIONS`."
        );
    }

    /// `#[cfg_attr(debug_assertions, ignore)]` is BANNED.
    ///
    /// Eight soundness tamper gates carried it. The default `cargo test` — what
    /// a developer runs, what a pre-commit hook runs — skipped exactly the tests
    /// that prove the verifier rejects a forgery, and the suite was green while
    /// they did not execute. All eight have since been un-gated and pass in both
    /// profiles.
    ///
    /// If a gate is genuinely too slow in debug, the honest forms are
    /// `#[ignore = "why"]` (visible in every run's summary) or a smaller input.
    /// "It's slow in debug" is not a reason to stop checking soundness on the
    /// profile everyone actually runs.
    #[test]
    fn no_test_is_release_only() {
        use zkml_reduction::tcb_scan as sc;
        // EVERY WORKSPACE CRATE, ENUMERATED FROM THE MANIFEST. This gate was
        // written because EIGHT soundness tamper gates were found parked behind
        // this exact attribute — and for five TCB passes it walked a hardcoded
        // list of directories that did not include the crate its subjects were
        // moving to. `zkml-reduction/src` was added by hand once; the next crate
        // would have had to be added by hand again. It no longer does.
        sc::assert_no_offence(
            "no test in the workspace is release-only",
            &sc::workspace_crates(),
            sc::Half::Whole,
            sc::Controls {
                must_flag: &["    #[cfg_attr(debug_assertions, ignore)]"],
                must_pass: &[
                    "    #[ignore = \"needs a real checkpoint\"]",
                    "    // #[cfg_attr(debug_assertions, ignore)] in prose",
                ],
            },
            "RELEASE-ONLY TEST(S) FOUND — `#[cfg_attr(debug_assertions, ignore)]` is banned. \
             Eight soundness tamper gates carried this and were skipped by the default \
             profile. Use `#[ignore = \"reason\"]` (which every run reports) or shrink the \
             input.",
            &|_, line| {
                let t = line.trim();
                t.starts_with("#[cfg_attr(debug_assertions") && t.contains("ignore")
            },
        );
    }

    /// The ignored set is PINNED, by name.
    ///
    /// `#[ignore]` is legitimate — device tests, benches, real-checkpoint runs —
    /// but it is also how a failing soundness gate gets quietly parked. Pinning
    /// the names means parking one is a visible diff, and un-parking one is too.
    /// The count is deliberately split so a bench and a soundness gate cannot
    /// swap places without the census noticing.
    ///
    /// **ON MERGE WITH `integration-round7` @ `de4a3c7`** this becomes `(8, 29)`:
    /// that branch adds one `#[ignore = "reason"]` and removes none. Verified
    /// against its tree.
    ///
    /// Moved 7 -> 8 (with-reason) 2026-08-20 by the f64-redundancy census.
    /// `verifier_boundary::f64_census::f64_census_verify_path` reads
    /// `profile::hist`, which is a PROCESS-GLOBAL registry behind a
    /// PROCESS-GLOBAL enable flag, so under `cargo test --workspace` it saw other
    /// threads' counters and other tests calling `set_enabled(false)`. It is a
    /// MEASUREMENT, parked with its own command in its docs; the REGRESSION GATES
    /// for the same property are `zkml_reduction::rope::tests::
    /// one_sweep_costs_one_cos_and_one_sin_per_grid_point` and
    /// `::the_memo_sweeps_at_most_once_per_config`, which run in the suite on
    /// THREAD-LOCAL counters and are green.
    ///
    /// Moved 15 -> 16 (with-reason) 2026-09-05 by
    /// `resident::model::faithful_inference::tests::the_layer_split_partitions_inference_layer`,
    /// the partition measurement for the new `inference.layer.{attn,mlp,tail,
    /// rowscale}` split. Parked for the SAME reason as the f64 census above — it
    /// reads the process-global `profile` registry — and its parallel-safe twin
    /// `the_layer_split_keys_are_parents_not_leaves` (the prefix contract, which
    /// is the property that can silently corrupt an apportionment) IS in the
    /// suite. The `without_reason` column did not move.
    #[test]
    /// Moved 12 -> 13 (with-reason) 2026-08-26 by `lookup::tests::table_perm_ab`,
    /// the before/after for the un-keyed gather above `arg.lookup_absorb`. It is
    /// a BENCHMARK — 2^25 gathers against a 2^25-entry table, ~3.5 minutes in
    /// release — so it is parked with a reason and run by hand; the property it
    /// protects (`table_perm_is_unchanged_by_the_key_type`) is un-ignored and in
    /// the suite. The `without_reason` column did not move.
    ///
    /// Moved 4 -> 3 by the unbound-value work (the exhaustive SiLU-table census
    /// twin became moot once the table left the statement) on top of 6 -> 4 by
    /// the weight-gradient scale fix. TWO branches moved this pin in the same
    /// merge and neither predicted value was right — the merged count is 3, not
    /// 4 or 5. Measure the tree; do not add the deltas.
    ///
    /// Moved 5 -> 4 (with-reason) 2026-08-12 by CLOSING the finding the 4 -> 5
    /// move recorded, which is the direction this column exists to make
    /// visible. `stark::model::decode_ext::tests::decode_step_is_bit_equal_to_the_prefill_row`
    /// was parked the same day for FAILING; threading the sequence-wide dynamic
    /// scales into `forward_with_scales` made it pass un-weakened, so the
    /// `#[ignore]` came off and its green companion became a negative control
    /// (`decode_without_the_inherited_scales_disagrees_with_prefill`). Measured,
    /// not derived: the tree reports 4/29.
    ///
    /// (The 4 -> 5 move it undoes: the decode restore added a soundness-adjacent
    /// gate that FAILED, parked rather than weakened, LOUDLY.)
    ///
    /// Moved 3 -> 4 (with-reason) 2026-08-05 by `rowscale_certify`'s cost
    /// MEASUREMENT — `the_certificate_costs_what_soundness_md_priced_it_at`, which
    /// is a benchmark rather than a property and is minutes long in a debug build.
    /// The `without_reason` column did not move, which is the column that matters.
    ///
    /// 2026-09-05, 16 -> 17: **caught a MERGE, which is the case no single branch
    /// can catch.** Two branches landed the same day and each added one
    /// `#[ignore = ".."]`, so each correctly bumped 15 -> 16 in its own commit and
    /// each was green alone. The merge has both, and only this pin said so. That
    /// is the argument for pinning an absolute count rather than asserting a
    /// delta.
    ///
    /// Previously, moved 6 -> 4 by the weight-gradient scale fix: two `#[ignore = ".."]`
    /// gates became runnable once the four grad_W families stopped being wrong
    /// by their operand scale (they were parked BECAUSE of the defect). Before
    /// that, moved 8 -> 6 by the TCB split: two `#[ignore = "..."]` tests left this
    /// crate with the stratum-0 modules and now live in `zkml-reduction`, which
    /// has its own test binary this census cannot see (see the follow-up note in
    /// GATE_DISCIPLINE.md — the census is per-crate and the workspace grew).
    ///
    /// 2026-09-08, 17 -> 18: `hash_pcs::tests::ligero_commit_throughput_bench`.
    /// A measurement, not a gate — it prints seconds per committed field element,
    /// so that any argument later bolted onto this prover can be priced in a
    /// currency somebody actually measured rather than in literature gate counts
    /// alone. Parked with a reason, which is what this pin asks for.
    ///
    /// 2026-09-15, 18 -> 19: `redteam_bf16::the_census_does_not_hide_the_
    /// committed_discharge_inside_claims`. A RED-TEAM FORGERY THAT CURRENTLY
    /// FAILS — the proof-size census charges the whole committed discharge to
    /// `claims` (97.6 % of a bf16-arm proof), and the fix lives in
    /// `proof_wire.rs`, which is owned by another worktree. Parked rather than
    /// deleted so that the defect is a failing test somebody has to un-ignore,
    /// not a paragraph in a report. Its reason names the fix.
    fn the_ignored_set_is_pinned() {
        let root = manifest_dir();
        let mut with_reason = 0usize;
        let mut without_reason = 0usize;
        for dir in ["src", "tests"] {
            for f in rust_files(&root.join(dir)) {
                let Ok(text) = std::fs::read_to_string(&f) else { continue };
                for line in text.lines() {
                    let t = line.trim();
                    if t == "#[ignore]" {
                        without_reason += 1;
                    } else if t.starts_with("#[ignore") && t.contains('=') {
                        with_reason += 1;
                    }
                }
            }
        }
        assert_eq!(
            (with_reason, without_reason),
            // 19 -> 21 (2026-09-16, two branches, one merge): the mask-row red team parks
            // `a_zero_mask_verifies_and_gives_the_bare_row_back` BY DESIGN (the verifier
            // cannot attest the mask distribution; the prover asserts a nonzero mask), and
            // Route 2 parks `commitment_link::tests::a_link_at_the_reference_widths_is_measured`
            // (two 2^28 hiding commitments, ~20 GiB — the L=16 per-rotation byte figure,
            // for the box). Each branch bumped 19 -> 20; the merge is 21.
            // 21 -> 23 (2026-09-16, RED TEAM `redteam-route2-0916`): two LIVE
            // holes parked with their fixes in the test doc —
            // `hide_seed::tests::a_per_run_commitment_must_not_be_seeded` (the
            // seeded pad is applied to `x0`/row scales/multiplicity too, so
            // `x0_root` is a prompt fingerprint) and
            // `hide_seed::tests::the_lifetime_ledger_must_not_move_with_the_seed_file`
            // (the ledger is keyed by the seed's DIRECTORY while the pad is keyed
            // by its CONTENT, so a copy of the seed resets the counter). Both are
            // non-local fixes; the attacks themselves are gated GREEN beside them.
            // 23 -> 22 (2026-09-16, `route2-fixes-0916`): the first of the two is
            // FIXED and running — the derived pad is opt-in per commitment
            // (`hide_seed::registered_scope`), so `x0`, the row scales and the
            // multiplicity column draw fresh entropy again.
            // 22 -> 21 (2026-09-16, `route2-fixes-0916`): and so is the second —
            // the lifetime ledger is `ZKML_HIDE_LEDGER`, an absolute directory
            // the owner NAMES, and a registered opening with none configured is
            // refused rather than charged nowhere.
            // 21 -> 22 (2026-09-17, RED TEAM `redteam-exphist-0917`): ONE LIVE
            // finding — `redteam_exphist::the_wexp_fraction_tree_multiplicity_
            // column_does_not_hide`. The committed wide-exp's fraction-tree arm
            // commits the multiplicity column with `hide_m = false`
            // (`src/logup_ftree.rs:1666`) under EVERY profile, and that column IS
            // the residual matrix as a multiset
            // (`full_zkp_training@8ce4b36f:cpu/docs/findings/exp-histogram-channel.md`). Non-local (the flag is
            // shared with the cast/requant/membership arms); its reason names the
            // fix and the four attacks beside it are gated GREEN.
            // 22 -> 21 (2026-09-17, `activation-hiding-0917`): and it is FIXED.
            // `logup_ftree_verify::multiplicity_hides` derives the bit from the
            // statement's `HidingPolicy` at all four consumers of the seam, the
            // auditor REBUILDS the commitment at that width before `verify_ext`,
            // and the test now runs as `..._hides_under_a_private_profile` with
            // the OPEN configuration kept as its control.
            // 21 -> 22 (2026-09-21, RED TEAM `redteam-shared-alpha-0921`): ONE
            // LIVE finding — `redteam_sharedalpha::the_shared_alpha_arm_ships_
            // below_the_repo_soundness_floor`. The shared-α wide-exp arm's union
            // Schwartz-Zippel bound is `(Sum_b N_b + |table|)/p^2` = 2^-97.5 at
            // the reference layer, BELOW `hash_pcs::MIN_SOUNDNESS_BITS` = 100,
            // and no check computed the bound. Non-local: the fix is a narrower alpha
            // scope or a second independent alpha, both of which move the
            // measured 5.34x. Its reason names both and prices them; the six
            // attacks beside it are gated GREEN.
            // 22 -> 21 (2026-09-21, `shared-alpha-floor-0921`): and it is FIXED.
            // `logup_ftree_verify::SHARED_ALPHA_INSTANCES` = 2 independent alphas,
            // both required to accept, take the reference layer to 2^-195.0;
            // `shared_alpha_soundness_bits` COMPUTES the bound from public shape
            // and `verify_wexp_shared_lookup` REFUSES below the floor. The test
            // runs as `..._clears_the_repo_soundness_floor` with the ONE-alpha
            // figure kept as its control. wire::VERSION 25.
            // 21 -> 22 (2026-09-21, `genprover-0921`): the whole-response
            // round trip ON THE REAL CHECKPOINT
            // (`out_of_process_verify::the_whole_generated_response_round_trips_
            // on_the_real_checkpoint`). Not a parked defect — it needs the 1.7
            // GiB Llama-3.2-1B `.zkll`, which `cargo test` cannot depend on, and
            // its reason names the two variables it wants.
            // 22 -> 23 (2026-09-25): `6e3dc528` parked
            // `out_of_process_verify.rs::the_kv_cached_generator_agrees_at_real_width`
            // with a reason — a 1.7 GiB `.zkll` and ~10 min/prompt — and did not
            // bump this pin. It is a gate that must STAY RED until per-row or
            // per-block causal exponents land; see the archived generation flag reference.
            // 23 -> 26 (2026-10-02, `acthide-1002`, issue #99): three MEASUREMENTS
            // in `redteam_acthide`, each with its reason — the commit/open census
            // (a process-global recorder, so it must run alone), the per-opening
            // pad price at the reference widths, and the alternating min-of-5 A/B
            // of `HidingPolicy::ACTIVATIONS`. Timing, not parked defects.
            // 26 -> 27 (2026-10-02, `acthide-1002`, issue #99 D1): the
            // alternating min-of-5 A/B of `HidingPolicy::X0` under
            // `private-weights` (`x0_class_ab_at_the_gate_fixture_min_of_5`).
            // Timing, not a parked defect.
            // 27 -> 28 (2026-10-03, `acthide-d2-1003`, issue #99 D2): the
            // alternating min-of-5 A/B of the MLP gate LogUp's class
            // (`mlp_gate_class_ab_at_the_gate_fixture_min_of_5`). Timing.
            // 28 -> 29 (2026-10-03, `acthide-d3d4-1003`, issue #99 D3): the
            // per-head price of the fused requant at the reference shape
            // (`committed_requant::tests::fused_arm_price_per_head_at_the_reference_shape`),
            // alternating min-of-5. Timing, not a parked defect.
            // 2026-12-08: training tests added after the old pin bring the
            // pre-cleanup counts to (66, 29). The inference archive removes
            // ten reasoned and three unreasoned ignores.
            (56, 26),
            "the `#[ignore]` population changed: {with_reason} with a reason, {without_reason} \
             without. Record why when adding an ignore and update the pin in the same \
             commit that changes the ignored population."
        );
    }

    /// Integration test targets are separate crates that the library census
    /// cannot see. Pin their declared counts across the workspace, including
    /// the out-of-process training and standalone verifier gates.
    #[test]
    fn the_integration_test_binaries_are_pinned() {
        let expected: &[(&str, usize)] = &[
            ("chained_run_artefact.rs", 15),
            ("committed_inverse_argument.rs", 1),
            ("committed_inverse_byte_terminal.rs", 2),
            ("committed_inverse_multiproof.rs", 1),
            ("committed_inverse_multirow.rs", 1),
            ("committed_inverse_wire_terminal.rs", 1),
            ("compiled_backward.rs", 10),
            ("compiled_complete.rs", 9),
            ("compiled_forward.rs", 10),
            ("compiled_fp8_conversion.rs", 12),
            ("compiled_gradient_norm.rs", 7),
            ("compiled_initial_state.rs", 7),
            ("compiled_input_quantization.rs", 7),
            ("compiled_layer_statement.rs", 10),
            ("compiled_loss.rs", 11),
            ("compiled_metadata.rs", 10),
            ("compiled_optimizer.rs", 9),
            ("compiled_optimizer_arithmetic.rs", 10),
            ("fp32_lookup_coverage.rs", 1),
            ("grad_cap.rs", 1),
            ("leaf_reading_differential.rs", 2),
            ("native_pcs_compact_codec.rs", 1),
            ("native_pcs_multiproof.rs", 1),
            ("native_registered_join.rs", 1),
            ("packed_mask_profile.rs", 1),
            ("private_grouped_optimizer.rs", 7),
            ("private_training_boundary.rs", 4),
            ("quantized_frac_differential.rs", 4),
            ("raw_master_executor.rs", 1),
            ("redteam_edges.rs", 8),
            ("rmsnorm_in_frac_budget.rs", 4),
            ("shared_fp32_decode.rs", 6),
            ("ssa_fp32_coverage.rs", 4),
            ("tiny_transformer.rs", 15),
            ("tiny_transformer_attention_graph.rs", 6),
            ("tiny_transformer_carried.rs", 1),
            ("tiny_transformer_dot_graph.rs", 5),
            ("tiny_transformer_embedding_graph.rs", 8),
            ("tiny_transformer_exact_graph.rs", 3),
            ("tiny_transformer_fp8.rs", 10),
            ("tiny_transformer_head_loss_graph.rs", 5),
            ("tiny_transformer_input_elision.rs", 4),
            ("tiny_transformer_inputs.rs", 1),
            ("tiny_transformer_inputs.rs", 8),
            ("tiny_transformer_layout.rs", 4),
            ("tiny_transformer_linear_graph.rs", 4),
            ("tiny_transformer_metadata_graph.rs", 6),
            ("tiny_transformer_mlp_graph.rs", 6),
            ("tiny_transformer_model_graph.rs", 2),
            ("tiny_transformer_native_math.rs", 5),
            ("tiny_transformer_native_unary.rs", 4),
            ("tiny_transformer_norm_backward_graph.rs", 6),
            ("tiny_transformer_norm_graph.rs", 5),
            ("tiny_transformer_optimizer_graph.rs", 6),
            ("tiny_transformer_outer_simulator.rs", 2),
            ("tiny_transformer_package.rs", 3),
            ("tiny_transformer_public_prefixes.rs", 1),
            ("tiny_transformer_registered_profiles.rs", 8),
            ("tiny_transformer_replanned_profile.rs", 7),
            ("tiny_transformer_rope_graph.rs", 3),
            ("tiny_transformer_statement.rs", 13),
            ("tiny_transformer_stream_codec.rs", 1),
            ("tiny_transformer_word_join.rs", 1),
            ("tiny_transformer_word_join.rs", 6),
            ("train_profile_residue.rs", 1),
            ("transcript_keying_is_a_timer.rs", 1),
            ("verifier_binary.rs", 2),
        ];
        let mut actual: Vec<(String, usize)> = Vec::new();
        // Walk each workspace crate from the manifest.
        for c in zkml_reduction::tcb_scan::workspace_crates() {
            let d = c.dir.join("tests");
            if !d.exists() {
                continue;
            }
            for f in rust_files(&d) {
                let name = f.file_name().unwrap().to_string_lossy().to_string();
                let text = std::fs::read_to_string(&f).unwrap();
                actual.push((name, declared_tests_in(&text)));
            }
        }
        actual.sort();
        let expected: Vec<(String, usize)> =
            expected.iter().map(|(n, c)| (n.to_string(), *c)).collect();
        assert_eq!(
            actual, expected,
            "the integration-test binaries changed. They are separate crates, so the lib census \
             cannot see them. The walk covers every workspace member's \
             `tests/` directory, including the standalone verifier gate in `zkml-reduction`."
        );
    }

    /// A file-by-file breakdown, so a divergence points at a file instead of a
    /// number. Not a gate on its own — it pins the allowlist's own arithmetic
    /// against the tree, which is the part a stale reason would hide.
    #[test]
    fn every_allowlist_entry_still_describes_its_file() {
        let root = manifest_dir();

        // EXHAUSTIVENESS first: no file may carry a feature-gated `#[test]`
        // without an allowlist entry. Without this the totals could still
        // reconcile while the attribution silently moved to a new file.
        let mut unlisted = Vec::new();
        for f in rust_files(&root.join("src")) {
            let rel = f.strip_prefix(&root).unwrap().to_string_lossy().replace('\\', "/");
            if COMPILED_OUT.iter().any(|c| c.file == rel) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&f) else { continue };
            let lines: Vec<&str> = text.lines().collect();
            let gated = lines
                .windows(2)
                .filter(|w| {
                    let a = w[0].trim();
                    a.starts_with("#[cfg(") && a.contains("feature") && w[1].trim() == "#[test]"
                })
                .count();
            if gated > 0 {
                unlisted.push(format!("{rel} ({gated})"));
            }
        }
        assert!(
            unlisted.is_empty(),
            "feature-gated `#[test]`s in files with no allowlist entry: {}. Add them to \
             `COMPILED_OUT` with a reason that answers: does the kernel under test have an UNGATED \
             CPU model? Three real defects shipped because that question went unasked.",
            unlisted.join(", ")
        );

        for c in COMPILED_OUT {
            let path = root.join(c.file);
            assert!(path.exists(), "allowlist names {} which does not exist", c.file);
            let text = std::fs::read_to_string(&path).unwrap();
            let declared = declared_tests_in(&text);
            if matches!(
                c.file,
                "src/gpu_ntt.rs"
                    | "src/adamw/adamw_native_private_pcs/cuda.rs"
                    | "src/adamw/adamw_native_private_sumcheck/cuda.rs"
            ) {
                // Whole module gated: every declared test is compiled out.
                assert_eq!(
                    declared, c.count,
                    "{} declares {declared} tests but the allowlist says {} are compiled out. The \
                     whole module is feature-gated, so these must be equal — and the moment they \
                     are not is the moment to ask whether the new test needs an ungated CPU model.",
                    c.file, c.count
                );
            } else {
                // Per-test gating: an attribute line that mentions a `feature`
                // cfg and is IMMEDIATELY followed by `#[test]`. Both live forms
                // appear in the tree — `#[cfg(feature = "cuda_kernels")]` and
                // `#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]`.
                let lines: Vec<&str> = text.lines().collect();
                let gated = lines
                    .windows(2)
                    .filter(|w| {
                        let a = w[0].trim();
                        a.starts_with("#[cfg(") && a.contains("feature") && w[1].trim() == "#[test]"
                    })
                    .count();
                assert_eq!(
                    gated, c.count,
                    "{} has {gated} feature-gated `#[test]`s but the allowlist says {}. A \
                     device-gated test is not a test: if you added one, say in the allowlist reason \
                     whether an UNGATED CPU model exists for the kernel it covers.",
                    c.file, c.count
                );
            }
        }
    }
}
