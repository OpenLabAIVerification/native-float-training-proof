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

/// Repo root, resolved at compile time so the walk works from any CWD.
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

/// Files whose module is feature-gated as a whole (no per-test attribute).
pub const WHOLE_FILE_GATED: &[&str] = &["src/gpu1to1/portdev.rs", "src/gpu1to1/tests/req_dev.rs", "src/gpu1to1/tests/p2dev_k3.rs", "src/gpu1to1/tests/p2dev_sa_k3.rs", "src/gpu1to1/tests/e1_ft.rs", "src/gpu1to1/tests/e1_b3.rs", "src/skel.rs", "src/skel/full.rs", "src/skel/v4.rs", "src/gpu1to1/tests/ak3_b1_gate.rs", "src/gpu1to1/ak3_layer.rs", "src/gpu1to1/tests/devtx.rs", "src/gpu1to1/tests/p2dev.rs", "src/gpu1to1/tests/witdev.rs", "src/gpu1to1/tests/txs_k3.rs", "src/gpu1to1/fwdmod/attn_witness.rs", "src/gpu1to1/fwdmod/silu.rs", "src/gpu1to1/fwdmod/weights.rs", "src/gpu1to1/fwdmod/step.rs", "src/gpu1to1/fwdmod/mlp_wire.rs", "src/gpu1to1/fwdmod/mlp_witness.rs", "src/skel/attempt.rs", "src/c2p_gpu.rs", "src/resident/early_free.rs", "src/skel/mask_audit.rs", "src/skel/scrub_complete_tests.rs", "src/skel/msc_route.rs", "src/skel/full_restore_test.rs", "src/gpu1to1/tests/e1_ft_rag.rs", "src/c2p_gpu_ft.rs", "src/gpu_ntt/msc_dev_kat.rs", "src/resident/model/sound/tests/rsoff_f2.rs", "src/resident/reduce/msc1cl_tests.rs", "src/gpu1to1/tests/wit_dev_oracle.rs", "src/gpu1to1/tests/ak3_fold.rs", "src/gpu1to1/tests/wexp_cf_dev.rs", "src/gpu1to1/tests/a8_pin_cast.rs", "src/gpu1to1/tests/k2_xfer.rs"];

/// THE ALLOWLIST. Every entry is a set of `#[test]`s that a default
/// `cargo test --lib` never sees. Adding one is a deliberate act with a written
/// reason; that is the whole mechanism.
///
/// Checked against `integration-round7` @ `de4a3c7`: the proof-serialization
/// work adds no feature-gated test, so this table survives that merge unchanged
/// (39 / 5 / 2 / 2 on both sides). The reconciliation total moves, but it is
/// computed at runtime and needs no edit.
pub const COMPILED_OUT: &[CompiledOut] = &[CompiledOut { file: "src/gpu1to1/portdev.rs", count: 6, reason: "`mod portdev` is `cfg(feature = \"cuda_kernels\")`: PORTDEV privacy hardening and device dot_sums_dev tests (`allowed_at` bit-1/bit-2/lift table, `setup_fallback_ok_at` fixed private text + source gates, host equality on edge sizes, D2H copy probe + leak control, Class::Secret `part` scrub with k2_test_hooks canary, and T-SC1 2-secret launch-log equality); 4 of 6 run CUDA kernels on GPU. The 6 `#[test]` functions are pinned. Sits on the array head line so no line of the file moves." }, CompiledOut { file: "src/gpu1to1/tests/privfix1_sa.rs", count: 8, reason: "`mod privfix1_sa_tests` is `cfg(all(test, feature = \"cuda_kernels\"))`: the second author's device tests of PRIVFIX1 from the spec brief (the residual twin sum and class, the Secret mirror scrub with the Work control, the fixed length text, the secret adopt handle, the upload scrubs, the margins flag refusal in a child process); they need a GPU, and the CPU half is in `src/gpu_pipeline/privfix1_sa.rs`. The 8 `#[test]` functions are pinned. The entry sits on the line of the array head so that no line of the file moves." }, CompiledOut { file: "src/skel/scrub_complete_tests.rs", count: 12, reason: "`mod skel` is `cfg(feature = \"skel\")`: the completeness test of the host scrubs of secret witness data (second author, from the type definitions): every word to capacity of the exp, cast, requant, phase-1 oracle, B1 and C2pP stack vectors reads 0 after the scrub, the Lent owner scrubs before the free in the release form, with controls. Pure CPU code; the 12 `#[test]` functions are pinned. This entry sits on the line of the array head so that no line of the file moves." }, CompiledOut { file: "src/gpu1to1/tests/p2dev_sa_k3.rs", count: 6, reason: "`mod p2dev_sa_k3_tests` is `cfg(all(test, feature = \"cuda_kernels\", feature = \"field_k3\"))`: the second author's device tests of the refusal and scrub path of the cast witness twin (honest input never refused under 4 profiles, the open fallback holds the other casts, the 3 private profiles abort with 1 fixed text, the abort path zeroes every engine block with a canary that must fail); they need a GPU. The 6 `#[test]` functions are pinned. The entry sits on the line of the array head so that no line of the file moves." },
    CompiledOut {
        file: "src/gpu_ntt.rs",
        count: 88,
        reason: "the WHOLE MODULE is `#[cfg(any(feature = \"cuda\", feature = \"cuda_kernels\"))]` at \
                 lib.rs. Each test compares a CUDA kernel against a CPU reference, so none can be \
                 un-gated. `gpu_ref_models.rs::gpu_only_test_census` carries the per-test list and \
                 names the three that have NO ungated CPU model. 58 -> 71 (MSCDEV, 13 device \
                 gates, each with its row there): `masked_round_d_zeroes_the_unmasked_values`, \
                 `msc_device_body_equals_host_body_for_every_degree_class`, \
                 `msc_device_degree2_entry_equals_host_body`, \
                 `msc_device_refuses_a_bad_degree_table_by_name`, \
                 `msc_device_scrubs_the_state_on_an_early_error`, \
                 `msc_device_d2h_probe_counts_only_public_values`, \
                 `msc3_closed_operand_finals_are_not_downloaded`, \
                 `msc3_device_body_equals_composed_oracle`, \
                 `msc3_device_refuses_a_bad_table_by_name`, \
                 `msc3_device_scrubs_the_state_on_an_early_error`, \
                 `msc_atom_device_sigma_equals_s_of_r`, `msc_atom_refuses_a_low_degree_round`, \
                 `masked_atom_run_has_masked_final_and_the_clear_final_moves_sigma`, \
                 `msc_atom_op0_last_round_needs_the_raised_table`, \
                 `msc_atoms_are_scrubbed_on_overwrite_and_early_returns`, \
                 `ozaki_operand_planes_dev_is_refused_under_private_weights_and_runs_open`, \
                 `msc3_poison_no_witness_or_claim_word_reaches_the_host`, \
                 `msc3_mutant_mu0_every_round_is_caught`, \
                 `maskeffs_from_array_scrubs_the_source`. 80 -> 81: \
                 `ozaki_hook_window_excludes_other_threads` (the test lock of the Ozaki hooks). \
                 81 -> 82 (W1POOL A1): `ozaki_pool_large_block_limit_is_gated_and_zero`. \
                 82 -> 83 (W5K-3): `softmax_rowsum_w5k3_edges_and_carry_control`. \
                 83 -> 84 (W5_PRV_ATTN): `restrict_dev_point_matches_single`. \
                 84 -> 85 (T21 HMT, review of W6 B-1): \
                 `devpool_async_tier_is_read_back_poisoned_and_a_planted_skip_is_caught`.",
    },
    CompiledOut {
        file: "src/gpu_ntt/msc_dev_kat.rs",
        count: 11,
        reason: "`mod msc_dev_kat` is `cfg(all(test, feature = \"cuda_kernels\", feature = \"field_k3\"))` in \
                 gpu_ntt.rs, and all 11 tests are `#[ignore]`d (they read the MREF2, RCOPY, MREF3, LAWREF and \
                 RCOPY2 mm inputs): the device masked round against separate-author reference texts. \
                 Counted in the ignored pin.",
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
        count: 3,
        reason: "per-test `#[cfg(any(feature = \"cuda\", feature = \"cuda_kernels\"))]` gates on the \
                 GPU Ligero commit (`commit_gpu`, GPU-root == CPU-root). Mitigated: the VERIFIER \
                 re-encodes with arkworks, so a wrong device NTT fails CLOSED — a liveness bug, not \
                 a soundness one. The CPU commit path this file also holds is fully ungated AND in \
                 the mutation target set.",
    },
    CompiledOut {
        file: "src/resident/early_free.rs",
        count: 1,
        reason: "`early_free_scrub`: the early-free scrub test needs `GpuMatrix` and a device \
                 (gpu_ntt is cuda-gated, the file is gated whole, 1 test); its CPU model is the plain-versus-secret scrub control \
                 inside the same test, so no ungated model exists. Box-gated by MEMP.",
    },
    CompiledOut {
        file: "src/sumcheck_ext.rs",
        count: 1,
        reason: "`zc_tail_matches_cpu`, the box twin of the stacked zero-check tail on \
                 `cuda/gl2_sumcheck3.cu`. Its ungated twin \
                 `the_device_tail_model_matches_the_host_tail_on_stacked_folds` runs \
                 `gpu_ref_models::sumcheck3_resident_model` against the host tail on every build; \
                 the box twin adds that the device actually FIRED (census `device > 0`).",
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
        file: "src/gpu1to1/tests/k1.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/k1.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/k2.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/k2.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/k3.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/k3.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/k4.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/k4.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/k5.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/k5.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/k6.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/k6.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/a1a.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/a1a.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/a1b.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/a1b.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/a1b_deltas.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/a1b_deltas.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/a1c.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/a1c.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/a2a.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/a2a.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/a2b.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/a2b.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/a2c.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/a2c.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/a3.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/a3.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/a4.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/a4.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/a5.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/a5.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/a6.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/a6.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/a7.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/a7.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/a8.rs",
        count: 3,
        reason: "1:1 port device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 device against the ungated host model in `src/gpu1to1/model/a8.rs` and the pin oracle. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/wf.rs",
        count: 7,
        reason: "Witness-forward twin device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 the hedge scan against the pin's own host scan (wf_gk_edges), T-SC1 of the hedge, \
                 the add and K-ATTN (wf_tsc1, wf_attn_tsc1), a wall-time probe (wf_attn_time), \
                 the wf.acc scrub read-back (wf_acc_scrub), the fp8 code handles (wf_codes_dev) \
                 and the secret resident scrub read-back (wf_resident_secret_scrub). \
                 The 7 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/privfix1.rs",
        count: 3,
        reason: "PRIVFIX1, `cfg(all(test, feature = \"cuda_kernels\"))`, both field builds: the refusal by name of \
                 `ZKML_FWD5_MARGINS` under each private profile, and the class and scrub of the A8 residual twin under \
                 hiding with the Work control, and the refusal of `ZKML_1TO1_GATE` under each private profile. The 3 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/wf_acc_priv.rs",
        count: 6,
        reason: "L7a, the private head sum (`wf.acc` under hiding), `cfg(all(test, feature = \"cuda_kernels\"))`, both field \
                 builds: the arm table, the device sum against the host field sum with the zero-copy ledger and the scrub, \
                 the launch log over 3 data sets, the aborts by name, the wiring scan (with TwinProbe::new_private check), \
                 and the injected Launch fault fixed probe line (gk_test only). The 6 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/fwdmod/attn_witness.rs",
        count: 1,
        reason: "Forward-module attention adapter, `cfg(feature = \"cuda_kernels\")`: a host test of the \
                 refusal config; the adapter compares against the ungated host `AttnCapture` \
                 type (`attn_diff`), and the device fields are checked at the gate by the \
                 compare hook. The 1 `#[test]` function is pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/fwdmod/silu.rs",
        count: 1,
        reason: "Forward-module SiLU op device test, `cfg(feature = \"cuda_kernels\")`: the arena-region \
                 gather against `silu_index` (the ungated host map in \
                 `resident::mlp::sound`), plus the hiding refusal at plan time. The 1 `#[test]` is \
                 pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/fwdmod/weights.rs",
        count: 1,
        reason: "Forward-module weight-set device test, `cfg(feature = \"cuda_kernels\")`: the regions \
                 name the pinned weight buffers and a missing site refuses by name; the registry \
                 (`GpuPipeline::upload_weight`) is the existing host-visible pin. The 1 `#[test]` \
                 is pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/fwdmod/step.rs",
        count: 3,
        reason: "Forward-module step API, a `cfg(feature = \"cuda_kernels\")` module: `first_diff` is a \
                 pure byte comparison and `forward_run_new_refuses_private_weights_by_name` checks a \
                 profile refusal that runs before any device call; both are host logic with no \
                 kernel under test, and `borrowed_view_keeps_the_allocation_and_frees_nothing` checks the arena view \
                 lifetime on the device (the arena's sizing logic has an ungated host test in arena.rs). The 3 \
                 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/fwdmod/mlp_wire.rs",
        count: 1,
        reason: "Forward-module M wiring helper, a `cfg(feature = \"cuda_kernels\")` module: a host \
                 test of the shape and committed-mode derivation from the declared fracs; the \
                 numbers are the ungated host forward's (`crate::scale`, committed-cast discharge). \
                 The 1 `#[test]` function is pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/fwdmod/mlp_witness.rs",
        count: 2,
        reason: "Forward-module MlpHalfWitness adapter, a `cfg(feature = \"cuda_kernels\")` module: \
                 refusal tests of the adapter and the field comparison, run against the ungated \
                 host `MlpHalfWitness` type; the device fields are checked at the gate by \
                 `witness_diff` on a box row. The 2 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/fwdm_red.rs",
        count: 2,
        reason: "Forward-module M device tests, `cfg(feature = \"cuda_kernels\")`: the reduction, \
                 edge, cast and tail kernels against the ungated host forward in the same file \
                 (`crate::scale` operand fracs, the fp8 and bf16 casts, the committed-cast \
                 discharge); the kernels have a CPU model, the device run only checks it. The 2 \
                 `#[test]` functions are pinned (fwdm_red_gk, fwdm_mlpk_gk); add cases to their \
                 tables, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/s2a1.rs",
        count: 3,
        reason: "Exact-cast twin device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 the exact-cast table and witness twins against the host reference \
                 `zkml_reduction::cast_exact_ref` (another author), on every registered table key. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/s2a2.rs",
        count: 3,
        reason: "Form-H requant twin device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 the form-H requant witness twin against the host reference \
                 `zkml_reduction::cast_exact_ref` (another author). \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/s2a3.rs",
        count: 3,
        reason: "Wide-exp twin device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 the exp witness, block split and pushforward twins against the host reference \
                 `zkml_reduction::cast_exact_ref::exp` (another author) and its exp KATs. \
                 The 3 `#[test]` functions are pinned; add cases to the table, not `#[test]` lines.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/e1_ft.rs",
        count: 8,
        reason: "E1 streamed-FT byte gate, refusal/fallback, callback-error, flag, stacked-batch (B2), engine-guard, S-T10 timing (env gated), and W8B flag-matrix/EQDEV parity tests: `mod e1_ft` is \
                 `cfg(all(feature = \"cuda_kernels\", any(test, feature = \"skel\")))`, so the \
                 whole file is compiled out of a default build. The ungated CPU model is the FT \
                 of `zkml_reduction::fasr_next::ft` that the test compares against. The 8 \
                 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/e1_b3.rs",
        count: 2,
        reason: "E1 b3: the AK3 layer prover at statement version 4 (stacked FT in `LayerProof.stacks`) against \
                 the host harness prover `zkml_reduction::fasr_next::harness` (another author) and D2's `LayerV`; \
                 `mod tests` is `cfg(all(test, feature = \"cuda_kernels\"))`, so the whole file is compiled out of a \
                 default build. The 2 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/skel/full.rs",
        count: 25,
        reason: "`mod skel` is `cfg(feature = \"skel\")`: the column-evaluation test against \
                 D2's `table_mle` (an ungated CPU function), the scrub read-back, capacity and \
                 planted-word tests of the lent secrets, the tie-site witness test and the layer lin \
                 claim conversion tests (MGLUE dea1e793: `converts_field_by_field`, \
                 `refuses_an_unopened_oracle`) run in skel builds only. The 25 `#[test]` functions \
                 are pinned.",
    },
    CompiledOut {
        file: "src/skel.rs",
        count: 1,
        reason: "`mod skel` is `cfg(feature = \"skel\")`: the exact-tie test of the cast witness \
                 grid runs in skel builds only. The 1 `#[test]` function is pinned.",
    },
    CompiledOut {
        file: "src/skel/v4.rs",
        count: 19,
        reason: "`mod skel` is `cfg(feature = \"skel\")`: the proof-end layout table, the claim sink \
                 and the root records are pure CPU code, tested in skel builds only. The 19 \
                 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/skel/mask_audit.rs",
        count: 4,
        reason: "`mod skel` is `cfg(feature = \"skel\")`: the mask-presence counters (MGLUE audit \
                 0f3e6d55) are pure CPU code. The 4 `#[test]` functions are pinned: \
                 `counters_count_and_reset`, `scalar_group_check_fails_on_skipped_scatter`, \
                 `class_off_refusals_and_names`, `audit_hold_excludes_other_threads` (the test \
                 lock of the counters).",
    },
    CompiledOut {
        file: "src/skel/attempt.rs",
        count: 1,
        reason: "`mod skel` is `cfg(feature = \"skel\")` and the attempt seed needs cuda_kernels: \
                 the kept-commitment wipe test runs in skel + cuda_kernels + seed_probe builds only. \
                 The 1 `#[test]` function is pinned.",
    },
    CompiledOut {
        file: "src/skel/full_restore_test.rs",
        count: 10,
        reason: "device tests of the main commit and restore of a masked layer (restore equals the commit, held and from host \
                 stacks, the host staging wiped with its no-wipe control, 2 mutants die, the first root holds the scheduled units, redo and the host main commit refusal, plus W8A G-13 pipe ExpBlock batch before release_held with post-release refusal control, P2-1 ProofGuard drop planted PinRing control, and P2-5 G-2 skipped-drain control); they need a GPU and c2p_test_seed, cuda_kernels, field_k3 together.",
    },
    CompiledOut {
        file: "src/skel/msc_route.rs",
        count: 36,
        reason: "`mod skel` is `cfg(feature = \"skel\")`: the slot-unit lifetime test (O6), the port schedule tests, the slot \
                 producer tests, the layer lin tests and the P0 unit schedule tests are host tests; they run in skel builds only; the device redo test \
                 needs a GPU, c2p_test_seed and cuda. The 36 `#[test]` functions are pinned (18 + 3 P0 unit schedule tests + 4 stop 12 scatter tests + 1 CLR67 `finals_per_layer_is_the_route_scalar_count` + 4 Z2-B head form A tests of `head_form_a_tests` + 6 Z2-B fix tests of the same module: `head_home_scalar_key_equals_the_committed_scalar_key`, `slot_buffer_is_allocated_once_at_the_final_size`, `head_fill_writes_the_head_frame_and_scrubs_every_word_buffer`, `head_fill_error_paths_and_unwind_scrub_with_a_skip_control`, `head_arm_is_checked_against_the_committed_frame_by_name`, `an_open_head_space_is_not_an_open_layer_for_a_layer_unit`) (the part F byte test is MPORT-R's; the D7a test is `presence_does_not_move_with_w_but_moves_with_the_arm`).",
    },
    CompiledOut {
        file: "src/resident/reduce/rope_masked.rs",
        count: 8,
        reason: "the test module is `cfg(all(test, feature = \"cuda_kernels\", feature = \"skel\"))` (PORTROPE): the \
                 masked rope core against the CPU relation, the refusals with mutants, the site check, the device weight against the host reference and the \
                 host weight-build seconds log, the site-wire unit verified under the MPORTV arm, and the clear of the final (the atom term off, a wrong m does not). Box only. UNGATED CPU model: the host relation `gen_rope_weights` \
                 with the dense sum (rope_ref in the test) is the reference; the clear rope prover \
                 `prove_gen_rope_chained_ext` and the host batch reference stay in the default suite.",
    },
    CompiledOut {
        file: "src/resident/reduce/tests.rs",
        count: 18,
        reason: "per-test `#[cfg(all(feature = \"cuda_kernels\", feature = \"skel\"))]`: the honest \
                 masked rowscale core against MV2a's `verify_masked_unit` arm (device prover, no \
                 ungated CPU model of the device run), the arm-off wrapper (MPORT-R and MPORT-HB both \
                 added `rowscale_port_arm_off_is_the_clear_arm`: 1 test after the merge), \
                 `batch_claims_masked_core_accepted_by_mv2a_arm` and \
                 `hadamard_masked_degs_two_raises_and_one_raise_refused` and \
                 `batch_claims_masked_core_site_is_checked_by_name` (5), and MPORT-HB's 4: \
                 `hadamard_masked_core_accepted_by_mv2a_arm`, `hadamard_masked_core_wrong_site_refused`, \
                 `hadamard_dispatch_part_f_reaches_masked_core_and_off_does_not`, \
                 `batch_claims_as_first_port_unit_takes_the_driver_layer` (9), and PORTA's 4: \
                 `rowscale_masked_core_accepted_by_arm_and_phi_matches`, \
                 `rowscale_site_part_f_off_runs_the_clear_arm`, `port_phi_side_table_take_once_and_refusal` \
                 and `rowscale_phi_host_seconds_per_norm_unit` (13), and PORTMM's 4: `matmul_masked_degs_two_raises`, \
                 `matmul_masked_core_accepted_by_unit_arm`, `matmul_dispatch_part_f_reaches_masked_core_and_off_does_not` \
                 and `matmul_masked_unit_at_site_verifies_under_mportv_arm` (17 in all). 17 -> 18 (MSCHOST): \
                 `msc_dev_effs_batch_round_equals_the_host_form` (device mask words against the host form of \
                 the same words, with `c2p_test_seed`; the host form is its ungated reference). Box only.",
    },
    CompiledOut {
        file: "src/resident/reduce/c1a_tests.rs",
        count: 8,
        reason: "per-test `#[cfg(all(feature = \"cuda_kernels\", feature = \"skel\"))]`: the device masked \
                 rowscale, batch and hadamard units leave the prover and verifier chains equal (digest), with a \
                 changed-final control. 5 -> 8 (RSOFFT, M-X106): `rowscale_port_arm_0xf4_accepted_and_linked_refused_by_name_elsewhere` \
                 (0xF4 accepted, linked refused by exactly NAME_RS_LINK at 0x07, 0x04 and 0x00, the 0xF4 accept is the control), \
                 `rowscale_port_arm_link_off_line_once_per_0xf4_call` (child-process stderr count: 0 prints at 0x00, 0x04, 0x07, 1 at 0xF4; \
                 control: the forced Part F hook prints at 0x00) and its `#[ignore]` child `rowscale_port_arm_child_marks`. Box only.",
    },
    CompiledOut {
        file: "src/resident/reduce/msc1cl_tests.rs",
        count: 10,
        reason: "source `#[test]` count (5 macro lines, 3 in scalar_tests, 2 in edge_fold; they expand to 42 tests). File-level `#![cfg(all(test, feature = \"cuda_kernels\", feature = \"skel\", feature = \"stmt_dev\"))]`: \
                 stop 12 gate (a), 5 arms (mm, hadamard, batch, rowscale, rope) x (pass, m0, kappa_dropped_ref, \
                 kappa_dropped_dev, cell_flip): the device prover with nonzero m, then the verifier claim check on the \
                 same transcript. Plus 5 arms x (scalar_fold, scalar_edge, scalar_m0): the scalar-cell part of the claim (fold and edge terms) from both claim builders against the frame. Box only; run with `--test-threads=1` (ZKML_MSC_ATOMS_FORCE0 is process-global).",
    },
    CompiledOut {
        file: "src/resident/model/sound/tests/rsoff_f2.rs",
        count: 4,
        reason: "whole module `#[cfg(all(feature = \"stmt_dev\", feature = \"skel\", feature = \"cuda_kernels\"))]` and \
                 `#[ignore]` (skel::adopt is global): RSOFF composed 1-layer 0xF4 clear-scale tamper test; \
                 its CPU-side guards are in zkml-reduction v4v tests. Counted in the ignored pin. 1 -> 3 (RSOFFT, M-X106): \
                 `rsoff_f2_link_off_line_count_and_refusal_names` (whole proof at L = 1 and 2: RS_LINK_OFF_LINE 2L times, 0xF4 verifies, \
                 0x07 and 0x00 refused first by exactly NAME_RS_LINK; control: no link prints 0) and its child `rsoff_link_child_proof`, both `#[ignore]` with a reason. 3 -> 4 (INTG d2cc625d7): `rsoff_f2_prover_spill_roundtrip_0xf4` (the prover census over a spill of 0xF4 layers equals the resident census; control: without the statement call layer 0 does not decode), `#[ignore]` with a reason. Box only.",
    },
    CompiledOut {
        file: "src/c2p_gpu.rs",
        count: 15,
        reason: "the module is cuda-gated and the test needs `c2p_test_seed` (a known seed): the device \
                 MSC mask cells against the CPU reference `skel::msc_prove::mask_value`. 7 -> 9 (SCALB 88ec0744): \
                 `device_scal_scatter_equals_the_mref2_kat_and_stays_in_r_s` and \
                 `device_scal_masked_final_equals_the_host_reference`. 9 -> 10 (SCALB2): \
                 `device_scal_words_equal_the_mref2_scalgroup_words`. 10 -> 11 (SCALB2): \
                 `home_scalar_buffer_is_scrubbed_and_control_is_not`. 11 -> 13 (MSCHOST): \
                 `secdev_mask_words_equal_the_host_form_and_the_reference` and \
                 `secdev_drop_scrubs_with_a_read_back_zero_and_a_failed_scrub_is_refused`. 13 -> 14 (MSCHOST-6): \
                 `mref2_mask_kat_equals_the_device_words_and_the_cpu_reference` (MREF2 label v2, 576 mask lines, device and CPU by value; \
                 control: ZKML_TEST_MASK_FLIP=1 fails the device half; no check removed). 14 -> 15 (Z2-B fix, B-1): \
                 `head_home_scalar_equals_the_committed_head_scalar_and_the_layer_key_differs` (control: the old layer_space key gives another scalar). Box only.",
    },
    CompiledOut {
        file: "src/c2p_gpu_ft.rs",
        count: 4,
        reason: "child of the cuda-gated `c2p_gpu`; the tests need `c2p_test_seed` (a known seed): \
                 the device FT child scalars against the MREF2 label values and the MREF v2 \
                 FTSCGROUP placement rows, refusals by name. Box only.",
    },
    CompiledOut {
        file: "src/gpu1to1/ak3_layer.rs",
        count: 7,
        reason: "AK3 layer scratch tests, `cfg(feature = \"cuda_kernels\")` (module `gpu1to1`): \
                 a scratch block reads zero after a normal drop and after an unwind, the whole \
                 capacity is zeroed, and the mutant without the guard is caught. They read device \
                 memory after the scrub, so no ungated CPU model exists. 3 more: the lazy range table \
                 equals the eager one for every shape, is built only when read and only once, and has 1 \
                 call site in the RangeTab arm. The 7 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/txs_k3.rs",
        count: 15,
        reason: "GR-2 device port transcript KATs, `cfg(all(test, feature = \"cuda_kernels\", feature = \
                 \"field_k3\"))`: the device SHA-256 transcript t and the chunk-parallel BLAKE3 absorb \
                 against the host Transcript, TView and blake3 crate (the ungated references, written by \
                 another author), with planted controls. The 15 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/devtx.rs",
        count: 5,
        reason: "GPU-TX2 device transcript tests, `cfg(all(test, feature = \"cuda_kernels\"))`: the \
                 device round loop against the host chain (the reference), the chain types, the \
                 planted faults with the abort scrub, the named refusals, and W5K-3 adaptive k_eq + \
                 fused k_final_tx_round + k_ak3_tail_loop controls. The ungated reference \
                 is the host loop itself. The 5 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/ak3.rs",
        count: 9,
        reason: "GF(p^3) engine device tests, `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 the k = 3 layer prover (casts, requant, exp) on the device against the generic \
                 CPU prover `zkml_reduction::fasr_next::harness` at Gl3 (another author), its \
                 pinned KATs, D2's verifier, the forgery classes, the R-SC3 scrub and T-SC1. The \
                 ungated CPU model is the harness prover itself. `ak3_pool_gate` is gated on `gk_test` (it calls the `gk_test`-only `zkml_1to1_k2_force_fail`), so a `cuda_kernels` build without it compiles. A1 F-1: the file is mounted a 2nd time at field_k3 (`gpu1to1::ak3_k3_tests`); there only `ak3_cast_forgeries_are_refused_at_k3` and `ak3_commit_ys_scratch_reads_zero` run, the other 7 carry `not(feature = \"field_k3\")` until M2 wave 1. The 9 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/p2dev.rs",
        count: 4,
        reason: "P2GPU: the exact-cast witness twin (s2a1) against the host phase 1 \
                 (`harness::phase1`, another author), `cfg(all(test, feature = \"cuda_kernels\"))`, \
                 so the whole file is compiled out of a default build. The 4 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/witdev.rs",
        count: 32,
        reason: "WITDEV: the device cast witness against D1's `quantize_ref` and `quantize_bf16_ref` \
                 (another author), the B1 stash keying, the R2' cap, the held-path refusal, and the 5 \
                 `stream0_order` cross-stream event-wait tests (including hoisted `wait_main` with mid-slot \
                 stale control and slow-producer hazard canary); \
                 `cfg(all(test, feature = \"cuda_kernels\"))`, so the whole file is compiled out of a \
                 default build. The 32 `#[test]` functions are pinned (1 R2' cap, 2 WITPRIV, 7 L4 held entry, 1 held private cap, 5 stream0_order).",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/wexp_cf_dev.rs",
        count: 20,
        reason: "WIDEXP: the constant-flow wide-exp kernel against the host form `exp_fixed_from_delta` \
                 and the gather kernel, with cut-prefix controls, the capacity refusal, the named table \
                 refusals and the R-SC3 scrub, the origin of a lazy host read, the private call truth table, the named abort, the hook result under a twin error, the byte-equal abort text of 2 faults, the 64-bit capacity guard, the device-view guard, the fixed probe line, the injected faults under hiding (gk_test only), the Secret download probe by site name, the structural private constant-flow guard, and the synthetic 128-bit high-word shifts 16..=31 device test with mutant and corrupted-table controls; `cfg(all(test, feature = \"cuda_kernels\"))`, so the whole \
                 file is compiled out of a default build and runs in both field builds. The ungated \
                 model is `gpu1to1::wexp_cf` (its 7 tests run here). The 20 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/fwd5.rs",
        count: 6,
        reason: "FWD5 device requant (FD-4), `cfg(all(test, feature = \"cuda_kernels\"))`: the kernel \
                 against the bounded host model `requant_round_div_bounded` cell by cell and the \
                 field quotient, and T-SC1 over 2 seeds. The ungated reference is the host model \
                 itself, and the forward module's attention ops against the K-ATTN twin and that model. The lean-decision table is the 6th; the 6 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu_pipeline.rs",
        count: 4,
        reason: "DRIVER seam gate `device_batch_seam_equals_the_host_prover`, `#[cfg(feature = \"cuda_kernels\")]` \
                 on the test itself: the device batched sum-check against the host prover's point, proof \
                 and transcript state (the host prover is the reference). The 4 `#[test]` functions (the seam gate, its setup-fault and run-fault cases, and the refusal by name under a hiding profile with the open profile as control) are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/p2dev_k3.rs",
        count: 23,
        reason: "P2GPU, field_k3 build: `Eng::copy_dev` overwrites every word of an unwritten block, \
                 and the 6 P2A tests of the private-safe twin refusal (the gate at the 4 profiles, \
                 the abort with its planted private fallback, `build_cast` under open and private, the texts with no bit of the word, the M_R count with a \
                 flipped-word control, the scrub of the abort path), \
                 `cfg(all(test, feature = \"cuda_kernels\", feature = \"field_k3\"))`, so the file is \
                 compiled out of a default build. The device copy is its own object. the P2K mixed-batch digest of the twin witness, its host-reference test of the honest and refused cells and its time probe. the P2B zero-at-free probe of the twin columns and the counted M_R copy. the P2B DEV byte 0xF4 key tests: the device build holds the same casts at 0xF4 as at version 4, the key helper moves 0xF4 only, `can_hold` equals at 55 sites, and the 4 `at_version` call sites of `p2dev.rs` take the key (with a reverted-call control). the P2B DEC-53 G-2 test: the host `SecretVec` of the M_R counts is scrubbed at its drop and at an unwind (debug form, with a plain-Vec control).                  the N-7 fail-closed scrub tests: clean scrub returns, injected failure panics fail closed with fixed witness-free text and silent-ignore control, plus DevCasts::scrub wiring check with revert control. W7E hardening (4 tests): device arena M_R bit-equality + flipped-word C2' verifier refusal, `phase1_dev` host-limb and nonempty-mr_part panics under `mr_on_dev`, `lie_range_root` with device M_R at v4 and v3 verifier refusal, and epilogue `up_mr` length guard (runtime dropped-`dev_mr` refusal on both v4/E1 and v3/fill arms + source-wiring revert controls + honest v4 device-M_R verify). The 23 `#[test]` \
                 functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/a8_pin_cast.rs",
        count: 4,
        reason: "`mod pin_cast_tests` inside `src/gpu1to1/a8.rs` (`cfg(feature = \"cuda_kernels\")`, runs in both default-field and `field_k3` builds): \
                 pinned `dev_cast_scratch` equality against pageable `dev_cast_into` + `cast_host_values` for FP8/BF16/>2 MiB, bad-flag refusal (`cast decode`) \
                 on pinned and large paths with full FP8 (576 B) / BF16 (1,088 B) error-exit scrub check (open control in `sc.cast_pin`) and direct async-D2H `PinSliceScrub` (`synced == false`) drop-sync check, \
                 and `PinSliceScrub` hiding wipe verified against open-path positive control plus observable `ak3_mem::trim_pool` release of both `A8_SCRATCH` and `ak3_mem::POOL`, plus W8A G-12 `trim_device_pool` retention of `cast_pin` and `Bf16DevCodes` live/fallback counters. \
                 The 4 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/k2_xfer.rs",
        count: 3,
        reason: "`mod xfer_tests` inside `src/gpu1to1/k2/xfer.rs` (`cfg(feature = \"cuda_kernels\")`, runs in both default-field and `field_k3` builds): \
                 `adopt_batch` bit-equality against `GpuMatrix::register` across aligned/unaligned/3-chunk (> 32 MiB) sizes with GPU alignment-pad zero check (`SKIP_PAD_ZERO` reused-slot leak control) and locked `slots_zero()` ring-slot wipe check, \
                 empty-item refusal plus real `restore_device_batch` -> `witness_gemm_scaled` (`witness_gemm: b shape`) short-item refusal control, and borrowed-slab `set_secret`/`mark_secret` panic guard with owned-matrix positive control. \
                 The 3 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/e1_ft_rag.rs",
        count: 4,
        reason: "`mod e1_ft` family is `cfg(all(feature = \"cuda_kernels\", any(test, feature = \"skel\")))`: the ragged \
                 levels A and B kernels against the RRAG separate-author KATs (needs RRAG_KAT_DIR), a tampered \
                 control, the state scrub with its positive control and the refusals by name. Box only. The \
                 4 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/ak3_b1_layer.rs",
        count: 5,
        reason: "Version-4 device layer with a form B1 `mlp.h` (lane AK3B1), `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 the AK3 layer prover against the host-staged harness layer on D1's B1 columns (bytes and \
                 digest equal; the honest cases include a 3-limb spread-18 row, split 4+3 across 2 tests), D2's verifier on both, a \
                 spread above 18 refused by name at MlpHSpread on both arms \
                 (`ak3_b1_layer_spread_over_bound_refused_by_name`), the proof-level B1 tampers refused at \
                 the same site, and proof-level T-SC1 (2 weight sets, equal launch lists). The ungated CPU \
                 model is the harness prover. The 5 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/ak3_b1_gate.rs",
        count: 7,
        reason: "B1 witness, cast legs and mlp.h cast DS twin (lane AK3B1), `cfg(all(test, feature = \"cuda_kernels\"))`: \
                 the device against D1's pinned KAT files (columns, legs, codes, POW rows, refusal names, \
                 every k = 3 DS transcript incl. the 11 bad-column cases). The KAT files are the CPU model \
                 (another author, Python oracle). The 3rd test runs the folded DS against the dense form \
                 (the ungated reference is the dense form on the same device) at random cells, with T-SC1; \
                 the 4th measures the wired cast unit's device peak; the 5th feeds k_fold0 non-canonical words \
                 and asserts the named refusal; the 6th checks the test lock of the process-wide B1 launch \
                 log (a bypassing launch lands in a held log, a normal one waits). The 7th runs the KAT \
                 transcripts and the folded-against-dense run with every fold in place (S-6: \
                 `ak3::fold_test::MIN` is 0, the count of first and later in-place folds is above 0). \
                 The 7 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/ak3_fold.rs",
        count: 8,
        reason: "S-6 in-place fold with no copy-back, `cfg(all(test, feature = \"cuda_kernels\"))`, built with and \
                 without `field_k3`: both sum-check loops (host loop, device loop) against the generic CPU prover \
                 `harness::prove_rounds` (another author) on tables of 1 to 17, 3 to 9 variables, degrees 2 to 4 and \
                 0, 1, 2, 3, 4 and all folds in place (a thread-local threshold, with the exact count of first and \
                 later in-place folds as the control that the branch ran); tables of all 0 and all p - 1; the default \
                 threshold folds nowhere in place; every freed block is zero after a clean and an aborted in-place \
                 loop, with the scrub-off canary; the 9 refusals of `fold_inplace` by name before any launch, \
                 with the consistent calls as controls; T-SC1: the engine launch list is equal for 3 data \
                 sets of 1 shape on both loops (control: another shape differs); the 7th checks fused `k_sc_plan` \
                 across degrees 0..4 and unused tables against `harness::prove_rounds` plus shape refusals; the 8th \
                 checks fused Ozaki resident decompose/recombine on unpadded/padded vec4 and scalar shapes, off-grid, \
                 chunked accumulate, and -77 fixed refusals on both operands against `ozaki_grad::resident_dev_gemm_model`. \
                 The ungated CPU models are `model::fold_plan`, `harness::prove_rounds`, and \
                 `ozaki_grad::resident_dev_gemm_model`. The 8 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/ak3_mem_k3.rs",
        count: 6,
        reason: "Merged pool tests of `gpu1to1::ak3_mem` and the engine pools, `cfg(all(test, \
                 feature = \"cuda_kernels\", feature = \"field_k3\"))`: flag refusals (a pure \
                 parser), a forced allocation failure with both pools full, class, sum cap and \
                 zero at reuse. The parser needs no device; the allocator is a device object. \
                 Added A1 (row 18): the D2H counter hold and the log hold exclude other threads \
                 (bypass controls), and a source scan that every logged launch fn holds the read \
                 side (planted control). The 6 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/committed_cast_lean/tests.rs",
        count: 2,
        reason: "k = 3 gates of the lean cast fold with lambda, mu in GF(p^3): the base-lambda \
                 forgery (`cfg(feature = \"field_k3\")`; at k = 2 the fold is the pin's base fold, \
                 whose tests in this file run ungated) and the H24b in-place device twin \
                 (`cfg(all(feature = \"cuda_kernels\", feature = \"field_k3\"))`), whose CPU model \
                 is the same prover's host fold `lookup_wvals`, ungated at k = 3.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/kattn.rs",
        count: 2,
        reason: "K-ATTN FFI device tests, `cfg(any(feature = \"gk_test\", feature = \"field_k3\"))`: the FFI against D1 \
                 `build_head` and the port's `Fp8::dyadic` (other authors), and 1 row per FFI \
                 refusal with its name. Ungated model: the host reference `kattn_ref.h` runs \
                 in the box avgate, not in `cargo test`. The 2 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/req_dev.rs",
        count: 6,
        reason: "REQDEV device requant witness tests, `cfg(all(feature = \"cuda_kernels\", any(feature = \"gk_test\", feature = \"field_k3\")))`: \
                 the device columns, the `M_R` counts and the consumers' views against \
                 `req_witness_honest` and D1 `cast_exact_ref::req_legs` (other authors), and the \
                 named refusals, the refusal under a hiding profile and the hold keyed by instance. The 6 `#[test]` functions (5 in the gated module, and MT14's hiding refusal outside it) are pinned. At field_k3 the 3 refusal tests do not build here: they run as the _k3 copies of `tests/k3p_req_dev.rs`.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/k3p_req_dev.rs",
        count: 11,
        reason: "K3 port of the REQDEV refusal and privacy hardening tests, `cfg(all(feature = \"cuda_kernels\", feature = \"field_k3\", feature = \"skel\"))`: \
                 the named device refusal bits and the shape refusals of `build_head`, `allowed()` refusing \
                 each private profile by name with the open profile as control, and the order of the \
                 profile guard and the REQDEV guard in `build()`; the private abort of a refused head \
                 (fixed text, no host rebuild, open control) and the scan that every host rebuild in \
                 `build()` goes through the profile gate, with a bypass control; plus `allowed_at` lift-table \
                 gate, T-SC1 2-secret launch-log equality, D2H copy probe with leak control, and constant-flow \
                 `rcp64_cf` edge equality + `ReqHold::finish()` source gate; plus (W5_PRV_ATTN) `build_heads_av_matches_honest_and_refuses` (device `k_witness_av` against `req_witness_honest`, 5 refusal controls) and `ak3_dot_batch_matches_dot` (batched dot against the single dot over 70 columns). The 11 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/wit_dev.rs",
        count: 28,
        reason: "WX device exp witness tests, `cfg(all(feature = \"cuda_kernels\", feature = \"gk_test\"))`: \
                 the device witness against D1 `build_head` and the port's `Fp8::dyadic` (other \
                 authors), the K-ATTN path, the R-201 held guard (Secret slots keyed by layer, kind, instance; planted Work slot and guard-off control) and the D2H probe (0 Secret host copies, planted copy), the T-SC1 launch lists of 2 secret sets with a planted launch (exp witness and wf attention, k_pass2 and k_av), and the named refusals. Ungated model: \
                 Two T-SC1 tests (refusal by name, flip and LIFTED row) carry their own cuda_kernels cfg line so the scan counts them; added with the held-workspace control, the release-scrub test and the raw D2H source scan (planted controls). D1 `build_head` runs in its own lib tests. Added A1: device X0 equals host `prove_smax` on the held column (perturbed-cell control), the held smax column and cells against the host, the den copy gone (planted control); ungated model of the X0 chain: `exp_prove::prove_smax` in the reduction lib tests. Added W25: the P2 end of a non-kept layer clears its held workspace (x2 order). Added A1 lift: the T-SC1 gate by name (unrecorded, recorded with and without a LIFTED row), the flip and the row together, the private-profile D2H probe with its planted control. Added C: the private probe runs the production hold (skel full exp_dev_hold) and asserts the named Secret copies. Added L1: the non-held host path refused by name under each private profile: both tests carry their own feature cfg line so the scan counts them (the runtime test field_k3, the gate test cuda_kernels); the gate test has an UNGATED CPU model in the pure gate function `host_path_gate_at` and a source check of the 3 leaves, and runs without a GPU. Added K3PORT of the T-SC1 pair: wx_exp_tsc1_secrets_equal_launches_k3 and wx_attn_tsc1_secrets_equal_launches_k3 run the same bodies in the field_k3 build of record (each carries its own feature cfg line). Added Y3: wx_exp_kattn_equals_d1_k3 runs the K-ATTN equality and the high-word refusal in the field_k3 build (own feature cfg line). Added A1 F-4: wx_exp_device_witness_equals_d1_k3 runs the mode 1 twin in the field_k3 build (own feature cfg line). Added A1 F-2: the device-held arm of the exp prover (dev_exp_head, dev_smax, commit_ys) equals the host arm on D1's witness for the honest run and 7 forger classes, with the named refusal of the index-shift class and a changed-cell control. Added A1: wx_held_error_texts_hold_no_witness_value (3 error sites of the held path print no D_b or smax value; the old text form as the control). Added W5_ATTN_HEAD_BATCH: `expf_fast_matches_generic_and_mle_cols_fast` (fast vs generic exp sumcheck + mle_cols_fast + mle_cols_batch_fast on held and host, small and large column splits, with 1-bit flip control) and `expf_tsc1_two_secret_launch_log_equal_and_controls_k3` (T-SC1 launch-list equality over all 16 ak3expf ids 50..=65 incl. mle3_dot across 2 secret inputs with shape, force_off flag, and planted-launch divergence controls). Added T23 polish: `tab_cache_guard_clears_on_drop_and_unwind` (R9 `TabCacheGuard` normal drop and unwind clear with inactive-cache and populated-cache controls). The 28 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/wit_dev_oracle.rs",
        count: 7,
        reason: "Separate-author oracles O-1 to O-6 of A1 (P-1 to P-5), mounted `cfg(all(test, feature = \"cuda_kernels\", feature = \"field_k3\"))`: \
                 the D_b mismatch text, the T-SC1 gate table, the fallback table and its 3 sites, the K-ATTN out scrub, \
                 the heads guard scrub on unwind (also `skel`), the class audit names. Ungated model: the gate and table \
                 tests are pure functions and run without a GPU. The 7 `#[test]` functions are pinned.",
    },
    CompiledOut {
        file: "src/gpu1to1/tests/p2c_b1.rs",
        count: 9,
        reason: "Constant-flow GPU B1 staging and P2C device Y/cells tests (`mod p2c_b1_tests`, per-test \
                 `cfg(feature = \"cuda_kernels\")`): device B1 cells/witness/operand+frac check + refusal controls \
                 (including planted wrong block frac catching `opf_cf` and unattained `F`/`F_lo` catching `saw_hi`/`saw_lo`), \
                 device E3 deinterleave Y cells matching `c2p_cells_forged` + non-canonical refusal, device \
                 Montgomery-to-canonical matching `field::canon` + non-canonical refusal, private fixed refusal \
                 text with open control, and 2 `stream0_order` cross-stream event-wait tests. Ungated CPU models: \
                 `b1_ledger_scalars_check`, `y_pack_slots`, `coalesce_runs`, and `check_mont_repr` run in every \
                 build. The 9 device tests are pinned.",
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
    /// Tests only a `field_k3` build compiles, so the default build leaves them out. Kept here,
    /// not in `COMPILED_OUT`, so the non-test region of this file stays as it is.
    const K3_ONLY_COMPILED_OUT: &[CompiledOut] = &[
        CompiledOut {
            file: "src/committed_cast.rs",
            count: 1,
            reason: "per-test `#[cfg(feature = \"field_k3\")]`: `the_prototype_prover_refuses_an_honest_batch_at_k3` is the k = 3 refusal of the prototype and has no k = 2 form, because at k = 2 the prototype is the live path and its 24 properties run there. Not built at k = 2; at k = 3 it runs and is in the listed count.",
        },
    ];

    /// Tests declared under `src/` that the `field_k3` build of record (features
    /// `cuda_kernels,skel,stmt_dev,c2p_test_seed`) still does not compile, beyond
    /// the `not(field_k3)` ones the scan counts. Each with its reason.
    const K3_RECORD_UNBUILT: &[CompiledOut] = &[
        CompiledOut {
            file: "src/skel/v4.rs",
            count: 1,
            reason: "inside `#[cfg(all(test, not(any(feature = \"cuda\", feature = \"cuda_kernels\"))))]` (:939): \
                     `the_provers_record_and_the_verifiers_rs14_record_are_the_same_bytes` (:964) never builds with cuda_kernels.",
        },
        #[cfg(not(feature = "gk_test"))]
        CompiledOut {
            file: "src/gpu1to1/tests/s2a1.rs",
            count: 1,
            reason: "`#[cfg(feature = \"gk_test\")]`: `s2a1_gk_fallback` runs in the `gk_test` build.",
        },
        #[cfg(not(feature = "gk_test"))]
        CompiledOut {
            file: "src/gpu1to1/tests/wit_dev.rs",
            count: 4,
            reason: "`#[cfg(feature = \"gk_test\")]`: `wx_exp_tsc1_secrets_equal_launches`, `wx_attn_tsc1_secrets_equal_launches`, \
                     `wx_exp_kattn_equals_d1`, `wx_exp_device_witness_equals_d1` run in the `gk_test` / `wx` sanitizer build.",
        },
        #[cfg(not(feature = "gk_test"))]
        CompiledOut {
            file: "src/gpu1to1/tests/wexp_cf_dev.rs",
            count: 1,
            reason: "`#[cfg(feature = \"gk_test\")]`: `wexp_private_fault_aborts_with_a_fixed_text` (injected device faults under \
                     hiding) runs in the `gk_test` build only; the other 19 tests of the file build at field_k3.",
        },
        #[cfg(not(feature = "gk_test"))]
        CompiledOut {
            file: "src/gpu1to1/tests/wf_acc_priv.rs",
            count: 1,
            reason: "`#[cfg(feature = \"gk_test\")]`: `wf_acc_priv_fault_logs_fixed_private_probe_line` (injected Launch fault under \
                     hiding) runs in the `gk_test` build only; the other 5 tests of the file build at field_k3.",
        },
    ];

    /// The part of the record build's unbuilt tests that the train's build (which turns
    /// `msc_test_hooks` on) compiles in: counted only when that feature is off.
    const K3_UNBUILT_WITHOUT_MSC_HOOKS: &[CompiledOut] = &[CompiledOut {
        file: "src/gpu_ntt.rs",
        count: 2,
        reason: "`#[cfg(feature = \"msc_test_hooks\")]`: `msc_device_pub_buffer_is_scrubbed_and_counted` (:7357) and \
                 `msc3_mutant_mu0_every_round_is_caught` (:8003), the d_pub scrub and the mu0 mutant control.",
    }];

    /// Tests the `field_k3` record build lists that no textual `#[test]` declares:
    /// `msc1cl_tests.rs` expands 10 source `#[test]`s to 42 (this file is compiled
    /// out at k = 2, where its 10 are in [`COMPILED_OUT`]). `field_bound!` is in
    /// [`MACRO_EXPANSIONS`].
    const K3_MACRO_EXTRA: usize = 32;

    /// The scan count of tests the record build leaves out only because of
    /// `not(field_k3)` (a gated mod, gated file, gated attr; `#[path]` files an
    /// ungated mod re-includes are live). PINNED: a new `not(field_k3)` suite, or a
    /// moved one, changes it and the census fails until this line is read and moved
    /// with the reason in the commit.
    // Retiring the unmounted copy of two E1 tests leaves their live versions in e1_ft.rs.
    const K3_NOT_FIELD_K3_SCAN_PIN: usize = 258;

    /// Tests a `field_k3` build compiles (`k2_only` false) or a non-`field_k3`
    /// build compiles (`k2_only` true) and the other one does not: own `cfg`
    /// attribute, `cfg`-gated inline module, or a gated `mod x;` and its files.
    /// Same scan as `zkml-reduction` `tcb_scan` (a crate boundary keeps it a copy).
    fn gated_tests(files: &[PathBuf], k2_only: bool) -> usize {
        use std::collections::HashSet;
        let gate = |attrs: &[&str]| {
            attrs.iter().any(|a| {
                if k2_only {
                    a.contains("not(feature = \"field_k3\")")
                } else {
                    a.contains("feature = \"field_k3\"") && !a.contains("not(feature = \"field_k3\")")
                }
            })
        };
        let attrs_above = |lines: &[&str], i: usize| -> Vec<String> {
            let mut v = Vec::new();
            let mut j = i;
            while j > 0 {
                let p = lines[j - 1].trim();
                if p.starts_with("#[") || p.starts_with("///") {
                    if p.starts_with("#[cfg") {
                        v.push(p.to_string());
                    }
                    j -= 1;
                } else {
                    break;
                }
            }
            v
        };
        let mod_name = |t: &str, tail: &str| -> Option<String> {
            let t = t.strip_prefix("pub").map(str::trim_start).unwrap_or(t);
            let t = ["(crate)", "(super)"].iter().find_map(|v| t.strip_prefix(v)).map(str::trim_start).unwrap_or(t);
            let r = t.strip_prefix("mod ")?;
            let n = r.strip_suffix(tail)?.trim();
            (!n.is_empty() && n.chars().all(|c| c.is_alphanumeric() || c == '_')).then(|| n.to_string())
        };
        let path_above = |lines: &[&str], i: usize| -> Option<String> {
            let mut j = i;
            while j > 0 {
                let p = lines[j - 1].trim();
                if p.starts_with("#[") || p.starts_with("///") {
                    if let Some(pa) = p.strip_prefix("#[path = \"").and_then(|r| r.strip_suffix("\"]")) {
                        return Some(pa.to_string());
                    }
                    j -= 1;
                } else {
                    break;
                }
            }
            None
        };
        fn line_stmts(l: &str) -> Vec<&str> {
            let b = l.as_bytes();
            let (mut out, mut start, mut i, mut in_str, mut esc) = (Vec::new(), 0usize, 0usize, false, false);
            while i < b.len() {
                if in_str {
                    if esc {
                        esc = false;
                    } else if b[i] == b'\\' {
                        esc = true;
                    } else if b[i] == b'"' {
                        in_str = false;
                    }
                    i += 1;
                    continue;
                }
                if b[i] == b'/' && i + 1 < b.len() && b[i + 1] == b'/' {
                    break;
                }
                if b[i] == b'"' {
                    in_str = true;
                } else if b[i] == b';' {
                    out.push(l[start..i].trim());
                    start = i + 1;
                }
                i += 1;
            }
            out
        }
        fn split_inline_attrs(mut s: &str) -> (Vec<String>, Option<String>, &str) {
            let (mut cfgs, mut pa) = (Vec::new(), None);
            loop {
                s = s.trim_start();
                if !s.starts_with("#[") {
                    break;
                }
                let b = s.as_bytes();
                let (mut depth, mut in_str, mut esc, mut end) = (0i32, false, false, None);
                for (k, &ch) in b.iter().enumerate().skip(1) {
                    if in_str {
                        if esc {
                            esc = false;
                        } else if ch == b'\\' {
                            esc = true;
                        } else if ch == b'"' {
                            in_str = false;
                        }
                        continue;
                    }
                    match ch {
                        b'"' => in_str = true,
                        b'[' => depth += 1,
                        b']' => {
                            depth -= 1;
                            if depth == 0 {
                                end = Some(k + 1);
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                let Some(e) = end else { break };
                let attr = s[..e].trim();
                if attr.starts_with("#[cfg") {
                    cfgs.push(attr.to_string());
                } else if let Some(p) = attr.strip_prefix("#[path = \"").and_then(|r| r.strip_suffix("\"]")) {
                    pa = Some(p.to_string());
                }
                s = &s[e..];
            }
            (cfgs, pa, s.trim())
        }
        let texts: Vec<(PathBuf, String)> =
            files.iter().map(|f| (f.clone(), std::fs::read_to_string(f).unwrap_or_default())).collect();
        // gated `mod x;` -> the file(s) of x; an ungated `#[path]` mod keeps its
        // file live in both builds even under a gated directory
        let mut gated_files: HashSet<PathBuf> = HashSet::new();
        let mut live_pairs: Vec<(PathBuf, PathBuf)> = Vec::new();
        for (f, text) in &texts {
            let lines: Vec<&str> = text.lines().collect();
            let stem = f.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let dir = f.parent().map(|d| d.to_path_buf()).unwrap_or_default();
            let base = if matches!(stem, "mod" | "lib" | "main") { dir.clone() } else { dir.join(stem) };
            for (i, l) in lines.iter().enumerate() {
                for (si, stmt) in line_stmts(l).into_iter().enumerate() {
                    let (mut a, mut pa, head) = split_inline_attrs(stmt);
                    let Some(n) = mod_name(head, "") else { continue };
                    if si == 0 {
                        a.extend(attrs_above(&lines, i));
                        if pa.is_none() {
                            pa = path_above(&lines, i);
                        }
                    }
                    let refs: Vec<&str> = a.iter().map(|s| s.as_str()).collect();
                    let at = |p: &str| {
                        let mut out = dir.clone();
                        for c in p.split('/') {
                            if c == ".." {
                                out.pop();
                            } else {
                                out.push(c);
                            }
                        }
                        out
                    };
                    let files: Vec<PathBuf> = match &pa {
                        Some(p) => vec![at(p)],
                        None => vec![base.join(format!("{n}.rs")), base.join(&n).join("mod.rs")],
                    };
                    for g in files {
                        if gate(&refs) {
                            gated_files.insert(g);
                        } else if pa.is_some() {
                            live_pairs.push((f.clone(), g));
                        }
                    }
                }
            }
        }
        let under_raw = |f: &PathBuf| {
            gated_files.iter().any(|g| {
                f == g || g.file_stem().is_some_and(|s| f.starts_with(g.with_file_name(s)) && f != g)
            })
        };
        let live_files: HashSet<PathBuf> =
            live_pairs.iter().filter(|(d, _)| !under_raw(d)).map(|(_, t)| t.clone()).collect();
        let under_gated = |f: &PathBuf| !live_files.contains(f) && under_raw(f);
        let mut n = 0usize;
        for (f, text) in &texts {
            let tests = |ls: &[&str]| ls.iter().filter(|l| l.trim() == "#[test]").count();
            let lines: Vec<&str> = text.lines().collect();
            if under_gated(f) {
                n += tests(&lines);
                continue;
            }
            let mut skip = vec![false; lines.len()];
            for i in 0..lines.len() {
                if let Some(_) = mod_name(lines[i].trim(), "{") {
                    let a = attrs_above(&lines, i);
                    let refs: Vec<&str> = a.iter().map(|s| s.as_str()).collect();
                    if gate(&refs) {
                        let mut depth = 0i32;
                        for k in i..lines.len() {
                            depth += lines[k].matches('{').count() as i32 - lines[k].matches('}').count() as i32;
                            if lines[k].trim() == "#[test]" && !skip[k] {
                                n += 1;
                            }
                            skip[k] = true;
                            if depth <= 0 {
                                break;
                            }
                        }
                    }
                }
            }
            for i in 0..lines.len() {
                if lines[i].trim() == "#[test]" && !skip[i] {
                    let a = attrs_above(&lines, i);
                    let refs: Vec<&str> = a.iter().map(|s| s.as_str()).collect();
                    if gate(&refs) {
                        n += 1;
                    }
                }
            }
        }
        n
    }

    use super::*;

    /// **THE MEMORY INSTRUMENT IS REACHED BY THE PRODUCT PROVER.**
    ///
    /// Same accounting failure as the rest of this module, one level up: a
    /// `pub fn` with no call site on the path that matters is declared-and-not-
    /// executed, and a passing suite says nothing about it. `print_rss_timeline`
    /// and `rss_sampler_start` had exactly one call site each and both were in
    /// `examples/resident_sound_inference_bench.rs`, so a `ZKML_RSS_MS=50` run of
    /// `zkml_prove_to_file` printed nothing and #74's memory falsifiers could not
    /// be evaluated (#80; same family as `ZKML_LAZY_MIRROR` at `fba938e` and
    /// `gpu_dispatch::print_report` at `cf182b2`).
    ///
    /// Textual, and deliberately so: the thing being asserted is the EXISTENCE
    /// OF A CALL SITE in a binary this suite cannot link, which is the same
    /// reason `gpu_ref_models` reads its sources with `include_str!`. `::name(`
    /// and not `name` so a mention in prose does not satisfy it — the exact
    /// failure mode being guarded against.
    #[test]
    fn the_product_prover_reaches_the_memory_instruments() {
        let src = std::fs::read_to_string(manifest_dir().join("src/bin/zkml_prove_to_file.rs"))
            .expect("the prove binary's source");
        for f in ["rss_sampler_start", "print_rss_timeline", "print_mem_marks"] {
            assert!(
                src.contains(&format!("::{f}(")),
                "`{f}` has no call site in zkml_prove_to_file.rs — the memory instrument is \
                 declared and unreached on the only path that allocates (#80)"
            );
        }
    }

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

        // k = 3: the k = 2-only suites are scanned out (a number, never 0) and
        // the table holds only what the build of record still leaves out
        let compiled_out: usize = if cfg!(feature = "field_k3") {
            let files = rust_files(&root.join("src"));
            let k2 = gated_tests(&files, true);
            assert!(k2 > 0, "field_k3 build: the scan found 0 compiled-out k = 2-only tests; vacuous");
            assert_eq!(
                k2, K3_NOT_FIELD_K3_SCAN_PIN,
                "the not(field_k3) scan count moved: a suite was compiled out or moved at k = 3; read it, \
                 then move K3_NOT_FIELD_K3_SCAN_PIN"
            );
            let hooks_off: usize = if cfg!(feature = "msc_test_hooks") {
                0
            } else {
                K3_UNBUILT_WITHOUT_MSC_HOOKS.iter().map(|c| c.count).sum()
            };
            k2 + K3_RECORD_UNBUILT.iter().map(|c| c.count).sum::<usize>() + hooks_off
        } else {
            COMPILED_OUT.iter().chain(K3_ONLY_COMPILED_OUT).map(|c| c.count).sum()
        };

        let mut macro_delta: isize = 0;
        for m in MACRO_EXPANSIONS {
            let invocations = count_macro_invocations(m.invocation_token, m.defined_in);
            macro_delta -= m.textual_in_definition as isize;
            macro_delta += (invocations * m.emitted_per_invocation) as isize;
        }
        if cfg!(feature = "field_k3") {
            macro_delta += K3_MACRO_EXTRA as isize;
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

        eprintln!(
            "CENSUS proto build={} declared={declared} compiled_out={compiled_out} macro_delta={macro_delta} expected={expected} listed={listed}",
            if cfg!(feature = "field_k3") { "field_k3" } else { "k2" }
        );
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
            // (`docs/findings/exp-histogram-channel.md`). Non-local (the flag is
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
            // and unlike `embed_scatter::membership_soundness_bits` (which exists
            // because wire::VERSION 20 found the identical defect) nothing in the
            // tree computes or gates it. Non-local: the fix is a narrower alpha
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
            // per-block causal exponents land; see the flag row for ZKML_KV_GEN.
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
            // 29 -> 44, with a reason: device gates of the GPU paths, each named
            // with its reason in its attribute:
            // `gpu_ntt::xfer_pinned_tests::the_pinned_copy_is_the_pageable_copy_position_for_position`,
            // `gpu_ntt::xfer_pinned_tests::a_failed_pin_takes_the_pageable_copy_before_any_launch`
            // (a bus copy has no CPU model);
            // `sumcheck_ext::tests::zc_tail_matches_cpu` (the device zero-check tail);
            // `gpu_ntt::kernel_geom_tests::kernel_geom_ntt_matches_row_kernel_arkworks_and_model`,
            // `gpu_ntt::kernel_geom_tests::kernel_geom_ntt_matches_row_kernel_on_long_rows`,
            // `gpu_ntt::kernel_geom_tests::kernel_geom_ligero_commit_keeps_codeword_and_leaves`
            // (hardware geometry gates);
            // `gpu_ntt::kernel_geom_tests::ligero_commit_ignores_a_stale_cuda_error`;
            // `gpu_ntt::tests::d2h_into_a_fresh_dest_is_bit_identical` (D2H, 1 GiB rate).
            // 1:1 port edge self-tests, box only (GiB-sized cases through the pin):
            // `gpu1to1::edges::a1b::selftest::box_big_cases_follow_the_classes`,
            // `gpu1to1::edges::a1c::selftest::box_big_cases_run_through_the_pin`,
            // `gpu1to1::edges::a2c::selftest::box_big_cases_run_through_the_pin`,
            // `gpu1to1::edges::a6::selftest::box_big_cases_run_through_the_pin`,
            // `gpu1to1::edges::a2a::selftest::big_cases_box`,
            // `gpu1to1::edges::a2b::selftest::big_cases_box`;
            // and `gpu1to1::edges::selftest::print_cast_routing_table` (a print).
            // The bare count stays at 29: no new test is ignored without a reason.
            // 44 -> 47, with a reason: the MSC device gate
            // `gpu_ntt::msc_masked_tests::masked_resident_run_is_accepted_by_the_separate_verifier`
            // and 2 CHILD helpers of the seed tests (`zk_seed_lifecycle::child_exit_after_draw`,
            // `zk_seed_legacy::child_master_seed`).
            // 47 -> 48, with a reason: the B2 door test in `1bf9a283`
            // (`the_forward_refuses_the_u_domain_by_name_at_version_4`, adopts statement
            // version 4 process-wide, run alone with `--ignored --exact`).
            // 48 -> 63, with a reason (MSCDEV c0327f64, in `gpu_ntt.rs`, device gates, run
            // with `--ignored` on a box; counted by rg at the merge): the 9 of a834cbc7 plus the
            // 6 of the c0327f64 chain (the D2H probe, the poison test, the mu0 mutant and the
            // maskeffs scrub test among them).
            // 64 -> 67, with a reason (RSOFFT): `c1a_tests::rowscale_port_arm_child_marks`,
            // `rsoff_f2::rsoff_f2_link_off_line_count_and_refusal_names` and `rsoff_f2::rsoff_link_child_proof`.
            // 67 -> 68, with a reason (INTG d2cc625d7): `rsoff_f2::rsoff_f2_prover_spill_roundtrip_0xf4`
            // (the spill census keys the masked tail on the adopted statement byte; `skel::adopt`
            // is process-global, so it runs alone with `--ignored --test-threads=1 rsoff_f2`).
            // 68 -> 76 (MSCWIRE): the MSCDEV4 device gates `msc_atom_device_sigma_equals_s_of_r`,
            // `msc_atom_refuses_a_low_degree_round`, the Ozaki l_min=0 refusal,
            // `msc_atom_device_equals_mref3_zl7`, `msc_law_kat_dump_zl7`, and 3 MSCWIRE device tests
            // (`msc_atom_drop_control_fails_the_mref3_classes_with_nonzero_m`,
            // `msc_atom_op0_last_round_needs_the_raised_table`,
            // `msc_atoms_are_scrubbed_on_overwrite_and_early_returns`); run with --ignored on a box.
            // 76 -> 77: `masked_atom_run_has_masked_final_and_the_clear_final_moves_sigma` (MSC1CL site 6).
            // 77 -> 78: `msc3_rcopy_one_atom_and_one_limb_controls` (KREAD12 Y3, `#[ignore = "..."]`).
            // 78 -> 83 (MSCWIRE-18): the 5 RCOPY2 mm device gates in `gpu_ntt/msc_dev_kat.rs`
            // (honest k4/k5, c1 and c3 controls, planted limb, one-atom mutant), run with
            // --ignored on a box with MM_KAT_DIR.
            // 83 -> 84 (MSCWIRE-22): `msc_device_pub_buffer_is_scrubbed_and_counted`
            // (msc_test_hooks device gate, run with --ignored on a box).
            // 84 -> 85: `wexp_cf_time_4096` (timing of the wide-exp kernels, run by hand under nsys).
            // 85 -> 86 (W8B-core G-6/G-7): `msc_w8b_cutoff_4096_band_and_coalesced_d2h` (device gate at 2^13/2^14).
            (86, 29),
            "the `#[ignore]` population changed: {with_reason} with a reason, {without_reason} \
             without (pinned at 22/29; see the comment above the pin, \
             `commitment_link::tests::a_link_at_the_reference_widths_is_measured` — two 2^28 \
             hiding commitments are ~20 GiB, and it is the test that produces the L=16 \
             per-rotation byte figure). Ignoring a test is fine and sometimes necessary — doing it \
             invisibly is not. Bump these numbers in the same commit that adds or removes an \
             `#[ignore]`, and prefer `#[ignore = \"why\"]`: 29 of the current 50 say nothing about \
             why they are parked."
        );
    }

    /// The integration-test binaries, ACROSS BOTH CRATES, and the lib census
    /// cannot see any of them.
    ///
    /// Each `tests/*.rs` is its own crate, so `listed_test_count()` above —
    /// which asks *this* binary — is blind to them. They are also where the
    /// ported tamper gates live, i.e. exactly the population that was
    /// release-only. Pin them per file: a count that moves without the pin
    /// moving is a test that appeared or vanished unnoticed.
    ///
    /// This pin DID its job on the very first merge that followed: the
    /// proof-serialization work added `out_of_process_verify.rs` with 5 tests,
    /// and nothing else in the tree would have said so. The predicted values
    /// were written here before the merge and matched exactly — a census that
    /// only reports after the fact is an audit; one that predicts is a gate.
    ///
    /// **AND IT DID IT AGAIN**, which is why the walk now covers
    /// `zkml-reduction/tests` as well. The TCB split moved
    /// `the_verifier_binary_does_not_link_the_prover` out of
    /// `out_of_process_verify.rs` and into the auditor crate — that file went
    /// 5 -> 4 and this pin went red. Had the walk stayed one-crate the honest
    /// repair would have been "write 4", and the gate would have recorded a test
    /// as DELETED when it had been promoted to the strongest handle Cargo offers.
    /// A census scoped to one crate of a two-crate workspace cannot tell those
    /// apart.
    #[test]
    fn the_integration_test_binaries_are_pinned() {
        let root = manifest_dir();
        let expected: &[(&str, usize)] = &[
            ("ak3_mem_k3.rs", 1),
            // NEW, 11: `chained_run_artefact.rs`. The out-of-process gate for a
            // TRAINING run — the twin of `out_of_process_verify.rs`, and an
            // INTEGRATION target for the same reason: it drives two real
            // executables through `std::process::Command`, which needs
            // `CARGO_BIN_EXE_*`, which cargo exports for bin targets to
            // integration tests only. Twelve of the fourteen are refusals
            // (replay, reorder, broken link, both anchors, substituted batch,
            // unscheduled shard, missing shard, prefix, malformed input, and the
            // three obligation-(1) gates: a consistently relabelled output root,
            // a tampered proof, and a statement with no proof); the other two are
            // the positive controls that keep those from being satisfied by a
            // verifier which refuses everything.
            //
            // 11 -> 12 (red-team round 13): the degenerate dataset binding, swept
            // through the real auditor binary. `seq_len == 0` killed that process
            // — round 12 fixed the same defect in `as_sequences` and the BINARY
            // still chunked inline — and an abort in the program an auditor points
            // at an untrusted file is exactly what an out-of-process gate exists
            // to catch.
            //
            // 12 -> 15 (2026-08-16, TRAINSTEP_WIRE.md): the step ARGUMENT now
            // crosses the process boundary, and none of the three added gates was
            // EXPRESSIBLE before it did. The relabelled-root one is the executed
            // form of what CHAINED_RUN_ARTEFACT.md §5.1a said was accepted.
            ("chained_run_artefact.rs", 15),
            ("fsaudit_guard_v4.rs", 3),
            ("grad_cap.rs", 1),
            // 5 -> 4: the TCB split PROMOTED
            // `the_verifier_binary_does_not_link_the_prover` into
            // `verifier_binary.rs` below. The count fell because the gate got
            // stronger, which is precisely the case a one-crate walk would
            // have misread as a deletion.
            // 4 -> 5: `four_layers_at_the_mid_shape_prove_and_verify`. The
            // prover binary handed every RMSNorm site `r = 1` — a divergent
            // model — so the residual stream grew about twenty bits a layer and
            // the third layer's cast blew the 62-bit mantissa budget. Both arms
            // of the new gate are load-bearing: L=4 must prove, and
            // `ZKML_R_FRAC=0` must still be refused by the budget.
            // 5 -> 6: `the_auditor_supplies_its_own_expectation_or_gets_no_bound_verdict`.
            // The auditor had NO INPUT CHANNEL — `zkml_verify_file` read the
            // statement AND the proof out of one prover-written file, so every
            // field marked "(I) — an auditor must supply its own" was supplied by
            // the party being audited. The gate needs a THIRD binary
            // (`zkml_expect_from_model`) and so has to be an integration target:
            // `CARGO_BIN_EXE_*` is exported for bin targets only.
            // 6 -> 7 (#13, the committed wide-exp wire codec): the arm now
            // has a wire form, so `the_committed_wide_exp_arm_verifies_out_of_
            // process` drives the three real binaries end to end. Before the
            // codec the arm verified IN PROCESS ONLY, which is precisely the
            // thing an out-of-process target exists to refuse to accept as
            // evidence.
            // 7 -> 8 (2026-09-14, wire v15): the PADDED arm out of process, which
            // this file has owed since the pad landed and could not pay while the
            // pad width came from the environment — a hiding prover and a default
            // auditor disagreed about `v.len()` and the auditor refused an honest
            // proof. `a_hiding_proof_verifies_out_of_process_and_defeats_the_
            // expectation` needs all three binaries: the prover hides, the
            // verifier derives the pad from `SoundInferenceStatement::hiding` with
            // no hiding environment of its own, and the producer's independently
            // derived expectation must then be REFUSED BY NAME.
            // 8 -> 9 (2026-09-14, wire v16): the committed REQUANT out of
            // process, on BOTH lookup arms. `HeadProof::requant_c` rode nowhere
            // until v16, so the arm verified in process only — the same state
            // `wide_exp_c` was in before the 6 -> 7 entry above, closed the same
            // way: a codec, and a gate that drives the three real binaries and
            // the six-way refusal matrix (reveal/committed × LogUp/ftree).
            // 9 -> 10 (2026-09-15, wire v16): the committed CAST's tree arm out
            // of process, AT A SHAPE WHERE THE GATE ENGAGES. Unlike the requant
            // and wide-exp arms it cannot ride the default toy shape:
            // `COMMITTED_CAST_MIN_VARS = 18` and no default-shape cast site has
            // 2^18 elements, so a flagged run there IS the reveal proof. The
            // test proves at seq 2^6 × d_model 2^12 (`attn.n1_wide` at exactly
            // n_vars 18), asserts engagement off the decoded artefact — empty
            // reveal, payload present, `lookup.is_ftree()` — and runs the same
            // six-way refusal matrix. No test-only knob lowers the gate.
            // 10 -> 11 (2026-09-16, Route 2 steps 3+4): the REGISTERED pin,
            // out of process and across FOUR binaries — the owner's registrar,
            // the prover under a seeded pad, the closed-weights auditor that
            // commits nothing, and the verifier. It is the first gate in this
            // file where a hiding proof is `VERIFIED … BOUND` rather than
            // refused, and it needs all four: the registration and the proof
            // agree on every root only because the pad is derived from a shared
            // seed, and the same proof under a DIFFERENT seed must be refused by
            // the first registration. The `hiding.weights` refusal of
            // `a_hiding_proof_verifies_out_of_process_and_defeats_the_expectation`
            // is unchanged and re-asserted there — the two pin modes are
            // exclusive in both directions.
            // 11 -> 12 (2026-09-16, Route 2 step 5): the ROTATION CHAIN out of
            // process. A registered commitment runs out of openings, so the
            // owner rotates and publishes one `commitment_link` per tensor;
            // `zkml_verify_file --links` walks from the registered roots to the
            // statement's. Five processes, and the CONTROL is the point: the
            // same proof WITHOUT the chain is refused on a root, so the chain is
            // what carries the registration rather than decoration beside it.
            // 12 -> 15 (2026-09-16, `ZKML_PRIVACY_PROFILE`): the `open` profile is
            // byte-identical to a flag-off run (`cmp` out of process), a profile
            // mismatch between expectation and proof/shell is refused BY NAME, and an
            // override on top of a profile prints the `[PROFILE]` line.
            // 15 -> 16 (2026-09-16, `ZKML_COMMITTED_ROWSCALE`): the committed row
            // scales verify out of process, both arm-screen directions refused.
            // 16 -> 17 (2026-09-16): `a_private_prompt_proof_verifies_out_of_
            // process_and_its_statement_names_no_prompt` — wire v19's arm, both
            // expectation mismatches named, and the statement's `token_ids ==
            // None` asserted on the decoded bytes.
            // 17 -> 19 (2026-09-16, RED TEAM `redteam-route2-0916`): the two
            // Route 2 configuration errors no in-process gate can reach —
            // a rotation whose OLD and NEW seed files live in DIFFERENT
            // directories, and `--links` without `--expect`, which must be exit 2
            // rather than a weaker verdict. The first is now the PROPERTY that
            // replaced that guard (`route2-fixes-0916`): the ledger is
            // `ZKML_HIDE_LEDGER`, so the seeds' paths do not enter the question
            // and both openings land in the one named directory — and a rotation
            // with no ledger at all is refused by name, in the same test.
            // 19 -> 20 (2026-09-16, RED TEAM `redteam-prompt-0916`): the auditor's
            // SHELL may not downgrade the bundle its expectation's profile names —
            // `adopt` compared the profile's name and left its nine flags to the
            // process, so one stale `ZKML_*_FTREE=0` checked a different protocol.
            // 23 -> 25 (2026-09-21, `genprover-0921`): the GENERATING half of
            // the whole-response statement — `ZKML_GENERATE=1` makes the prover
            // produce the response it proves, so the round trip is now
            // generate -> prove -> pin -> BOUND rather than prove a sequence
            // somebody handed it. Two tests: the toy shape, with BOTH refusal
            // arms of a moved response token (the last one, which only the
            // `response` comparison can catch, and an earlier one, which moves
            // the auditor's DERIVED window and is refused at `x0_root`); and the
            // same round trip on the real checkpoint, `#[ignore]`d for the 1.7
            // GiB export it needs.
            // 25 -> 26 (2026-09-22, `chatdemo-0922`): the OPERATOR'S OWN PROMPT
            // reaching both binaries through `ZKML_TOKEN_IDS`
            // (`a_prompt_handed_in_by_zkml_token_ids_is_proved_and_pinned_out_of
            // _process`), including the half that matters — an expectation over
            // a DIFFERENT prompt is refused by name, so the auditor is not
            // reading the prompt off the `.zkp`.
            // 26 -> 27 (2026-09-22, `logitrow-0922`): the committed logit-row arm
            // round-trips out of process, BOUND, with both arm-screen directions
            // refused (`the_committed_logit_row_arm_verifies_out_of_process`).
            // 27 -> 28 (2026-09-22, `riw-0922`): the generating prover writes the
            // same bytes as the two-program path at two shapes
            // (`the_generating_prover_writes_the_same_bytes_as_the_two_program_path`).
            // 28 -> 29 (2026-09-22, `eos-0922`): THE EOS STOP round-trips out
            // of process — generate twice (once to learn what the shape says,
            // once with a token from the middle of it declared EOS), the span
            // ends at the FIRST occurrence, the stream stops with it, and the
            // expectation refuses BY NAME both a different set and no set at
            // all (`an_eos_stopped_response_round_trips_through_the_three_binaries`).
            // 31 -> 32 (2026-09-23, `profile4-0923`): the fourth profile's file
            // out of process — a DERIVED pin over re-derived weight roots and no
            // prompt, `check` agreeing with a private-prompt-shaped proof, a
            // public one refused by profile
            // (`a_private_prompt_open_expectation_pins_the_weights_by_rederivation_out_of_process`).
            // 33 -> 34 (2026-09-23, `suffix-build-0923`, wire v30): THE SUFFIX
            // TIE out of process — a private-prompt response generated from a
            // SHORT prompt verifies, publishes its exact `prompt_len`, is BOUND
            // by a `--private-prompt` expectation and refused by one over a
            // different response
            // (`a_private_prompt_response_from_a_short_prompt_round_trips_through_the_three_binaries`).
            // BUMPED 2026-09-25 by the first full-suite run since `8a39280`.
            // Three moves landed without touching this pin, which is exactly
            // what it exists to catch: `leaf_reading_differential.rs` (2) and
            // `quantized_frac_differential.rs` (4) are new binaries, and
            // `out_of_process_verify.rs` went 34 -> 35 when the KV-cached
            // generator's real-width gate landed with `6e3dc528`.
            ("leaf_reading_differential.rs", 2),
            ("msc_kat.rs", 7),
            // 35 -> 37 (2026-10-02, `acthide-1002`, issue #99 D1): both
            // directions of the `hiding.x0` pin — a RE-DERIVED expectation
            // refuses a hiding `x0` by name
            // (`a_rederived_expectation_refuses_a_hiding_x0_by_name_out_of_process`),
            // and a genuine `private-weights` proof VERIFIES BOUND against a
            // registration
            // (`a_private_weights_proof_with_a_hiding_x0_verifies_bound_against_a_registration_out_of_process`).
            // 37 -> 38 (2026-10-03, `acthide-d2-1003`, issue #99 D2): the MLP
            // gate LogUp hides out of process — masked openings asserted off
            // the artefact, VERIFIED, and a bit-cleared statement refused
            // (`the_mlp_gate_logup_hides_out_of_process`).
            // 38 -> 39 (2026-10-03, `acthide-d3d4-1003`, issue #99 D3): the
            // fused requant arm verifies out of process and a statement that
            // clears the activation bit is refused
            // (`the_fused_requant_arm_verifies_out_of_process`).
            // 39 -> 40 (2026-10-04, `cast-gate-privacy-1003`, issue #123):
            // a private-weights run is REFUSED by name below seq 128 and, at
            // 128, commits every cast site incl. `mlp.normed` and refuses four
            // forged exhibits
            // (`a_private_weights_run_is_refused_below_seq_128_and_reveals_no_cast_site_at_128`).
            ("out_of_process_verify.rs", 40),
            ("p4a_form_b_common.rs", 0),
            ("p4a_form_b_dev_v4.rs", 3),
            ("p4a_form_b_v3.rs", 1),
            ("p4a_form_b_v4.rs", 7),
            ("quantized_frac_differential.rs", 4),
            // 13 -> 0: `redteam_auditor_gates.rs` was PROMOTED WHOLE. The
            // auditor-crate red team's nine gates and their `..._is_not_vacuous`
            // twins are statements about the TCB, and the TCB could not run
            // them: they lived in the prover crate, which is the crate the split
            // exists to make untrusted (REDTEAM_AUDITOR_CRATE.md F6). They are
            // now `zkml_reduction::tcb_scan::tests` (the boundary and source
            // scans) and `zkml_verifier::sound_inference::codec_census` (the
            // wire-coverage tripwire and the bit-flip totality sweep), where
            // `cargo test -p zkml-reduction -p zkml-verifier` runs them. This
            // pin going red on a whole-file DELETION that is really a promotion
            // is exactly the case the paragraph above describes; the promotion
            // shows up as a rise in `zkml_reduction`'s lib count.
            ("redteam_edges.rs", 8),
            // NEW, 4: `rmsnorm_in_frac_budget.rs`. An INTEGRATION target on
            // purpose. `examples/stark_train_model_bench` — the harness behind
            // the published training overhead — panicked on the real checkpoint
            // for eleven days because the standing check was `--lib`, and a fifth
            // `--lib` test would have been coverage in the one place already
            // being watched. See `TRAIN_BENCH_REVIVED.md`.
            ("rmsnorm_in_frac_budget.rs", 4),
            ("st_v14_expect_tool.rs", 4),
            ("st_v14_leak_gate_full.rs", 1),
            ("st_v14_leak_gate_seed.rs", 4),
            ("st_v14_prover_refusals.rs", 8),
            ("st_v14_seed_sites.rs", 6),
            ("st_v14_test_seed_refusal.rs", 4),
            ("t4_cc34.rs", 3),
            ("train_profile_residue.rs", 1),
            ("tranche2_ported_tamper.rs", 17),
            // The 2026-08-06 residue-keying gate. ONE test on purpose: it turns
            // `ZKML_PROFILE` on and off and reads the process-global profile
            // registries, so a second test in the same binary would race it —
            // the same reason `train_profile_residue.rs` has exactly one.
            ("transcript_keying_is_a_timer.rs", 1),
            // `zkml-reduction/tests` — the auditor crate's own integration tests.
            ("verifier_binary.rs", 1),
            ("verifier_door.rs", 2),
            ("verifier_stage_bench.rs", 2),
            ("verifier_threads.rs", 3),
            // The seed lifecycle tests (T-SEED-1/3/10, K-S2) and their scanner (T-SEED-4).
            ("zk_seed_legacy.rs", 4),
            ("zk_seed_lifecycle.rs", 12),
            ("zkseed_scan.rs", 2),
        ];
        let mut actual: Vec<(String, usize)> = Vec::new();
        // EVERY WORKSPACE CRATE'S `tests/`, FROM THE MANIFEST. The hand-written
        // list above had to be extended by hand when the second crate grew an
        // integration test; the next crate does not.
        let _ = &root;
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
             cannot see them — this pin is the only accounting they have, and `tranche2_ported_tamper.rs` \
             is where the ported tamper gates live. The walk covers BOTH crates' `tests/`: a count \
             that drops here because a gate crossed into `zkml-reduction` is a MOVE, not a deletion, \
             and a one-crate census cannot tell those apart."
        );
    }

    /// CONTROL: the scan counts a planted `not(field_k3)` suite, and a census
    /// that subtracted nothing would diverge from the k = 3 listing.
    #[test]
    fn the_k3_census_scan_counts_a_planted_compiled_out_suite() {
        let dir = std::env::temp_dir().join(format!("k3w1_proto_census_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("fixture dir");
        assert!(dir.starts_with(std::env::temp_dir()));
        let f = dir.join("planted.rs");
        let body = [
            "#[cfg(not(feature = \"field_k3\"))]",
            "mod gone {",
            "    #[test]",
            "    fn a() {}",
            "    #[test]",
            "    fn b() {}",
            "}",
            "#[cfg(feature = \"field_k3\")]",
            "#[test]",
            "fn c() {}",
            "#[test]",
            "fn d() {}",
            "",
        ]
        .join("\n");
        std::fs::write(&f, body).expect("fixture file");
        let files = vec![f.clone()];
        let (k2_only, k3_only) = (gated_tests(&files, true), gated_tests(&files, false));
        std::fs::remove_file(&f).expect("rm fixture file");
        std::fs::remove_dir(&dir).expect("rm fixture dir");
        assert_eq!(k2_only, 2, "the planted k = 2-only module is not counted");
        assert_eq!(k3_only, 1, "the planted k = 3-only test is not counted");
        assert_ne!(4usize, 4 - k2_only, "control: a census that subtracts nothing must differ");
    }

    /// CONTROL: a file under a gated dir that an ungated `#[path]` mod
    /// re-includes is live (not counted); a gated `#[path]` mod is counted.
    #[test]
    fn the_k3_census_scan_treats_a_path_reinclusion_as_live() {
        let dir = std::env::temp_dir().join(format!("k3w1_proto_path_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("tests")).expect("fixture dir");
        assert!(dir.starts_with(std::env::temp_dir()));
        let t = "#[test]\nfn t1() {}\n#[test]\nfn t2() {}\n";
        let wr = |n: &str, c: &str| std::fs::write(dir.join(n), c).expect("fixture file");
        wr("mod.rs", "#[cfg(not(feature = \"field_k3\"))]\nmod tests;\n#[cfg(test)]\n#[path = \"tests/live.rs\"]\nmod live;\n#[cfg(feature = \"field_k3\")]\n#[path = \"tests/k3only.rs\"]\nmod k3only;\n");
        wr("tests/mod.rs", "");
        wr("tests/dead.rs", t);
        wr("tests/live.rs", t);
        wr("tests/k3only.rs", &format!("{t}#[test]\nfn t3() {{}}\n"));
        let files: Vec<PathBuf> = ["mod.rs", "tests/mod.rs", "tests/dead.rs", "tests/live.rs", "tests/k3only.rs"]
            .iter()
            .map(|n| dir.join(n))
            .collect();
        let (k2_only, k3_only) = (gated_tests(&files, true), gated_tests(&files, false));
        std::fs::remove_dir_all(&dir).expect("rm fixture dir");
        assert_eq!(k2_only, 2, "dead.rs (2) is counted, live.rs and the k3-only file are not");
        assert_eq!(k3_only, 3, "the gated #[path] file is counted");
    }

    /// CONTROL: two `mod ...;` statements on one line (as in `src/gpu1to1/mod.rs`)
    /// each keep their own `#[cfg]` and `#[path]` attributes without bleeding.
    #[test]
    fn the_k3_census_scan_reads_two_mod_statements_on_one_line() {
        let dir = std::env::temp_dir().join(format!("z15_proto_2mod_{}", std::process::id()));
        std::fs::create_dir_all(dir.join("tests")).expect("fixture dir");
        assert!(dir.starts_with(std::env::temp_dir()));
        let t2 = "#[test]\nfn t1() {}\n#[test]\nfn t2() {}\n";
        let t3 = "#[test]\nfn t1() {}\n#[test]\nfn t2() {}\n#[test]\nfn t3() {}\n";
        let t1 = "#[test]\nfn t1() {}\n";
        let wr = |n: &str, c: &str| std::fs::write(dir.join(n), c).expect("fixture file");
        wr("tests/mod.rs", "");
        wr("tests/dead.rs", t2);
        wr("tests/first.rs", t2);
        wr("tests/second.rs", t3);
        wr("extra_k2.rs", t1);
        wr(
            "mod.rs",
            "#[cfg(not(feature = \"field_k3\"))]\nmod tests;\n\
             #[cfg(all(test, feature = \"cuda_kernels\", feature = \"field_k3\"))]\n\
             #[path = \"tests/first.rs\"]\n\
             mod first; #[cfg(all(test, feature = \"cuda_kernels\", feature = \"field_k3\"))] #[path = \"tests/second.rs\"] mod second;\n",
        );
        let files: Vec<PathBuf> =
            ["mod.rs", "tests/mod.rs", "tests/dead.rs", "tests/first.rs", "tests/second.rs", "extra_k2.rs"]
                .iter()
                .map(|n| dir.join(n))
                .collect();
        let (k2_only, k3_only) = (gated_tests(&files, true), gated_tests(&files, false));
        assert_eq!(k2_only, 2, "only dead.rs (2) is compiled out at k3; both on-line #[path] mods are live");
        assert_eq!(k3_only, 5, "both k3-only #[path] mods on one line (2 + 3) are counted");
        // Planted control: 2nd mod on the same line carries not(field_k3) and must be counted,
        // while 1st mod keeps its field_k3 attr from lines above (no attr bleed across statements).
        wr(
            "mod.rs",
            "#[cfg(not(feature = \"field_k3\"))]\nmod tests;\n\
             #[cfg(all(test, feature = \"cuda_kernels\", feature = \"field_k3\"))]\n\
             #[path = \"tests/first.rs\"]\n\
             mod first; #[cfg(not(feature = \"field_k3\"))] #[path = \"extra_k2.rs\"] mod extra_k2;\n",
        );
        let (k2_ctl, k3_ctl) = (gated_tests(&files, true), gated_tests(&files, false));
        std::fs::remove_dir_all(&dir).expect("rm fixture dir");
        assert_eq!(k2_ctl, 6, "dead.rs (2) + unmounted second.rs (3) + planted extra_k2.rs (1)");
        assert_eq!(k3_ctl, 2, "only first.rs (2) is k3-only; extra_k2.rs did not inherit field_k3");
    }

    /// A feature cfg line that keeps the next `#[test]` out of the default build.
    fn hides_from_default(a: &str) -> bool {
        a.starts_with("#[cfg(") && a.contains("feature") && a != "#[cfg(not(feature = \"field_k3\"))]"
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
            if COMPILED_OUT.iter().chain(K3_ONLY_COMPILED_OUT).any(|c| c.file == rel) {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&f) else { continue };
            let lines: Vec<&str> = text.lines().collect();
            let gated = lines
                .windows(2)
                .filter(|w| {
                    hides_from_default(w[0].trim()) && w[1].trim() == "#[test]"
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

        for c in COMPILED_OUT.iter().chain(K3_ONLY_COMPILED_OUT) {
            let path = root.join(c.file);
            assert!(path.exists(), "allowlist names {} which does not exist", c.file);
            let text = std::fs::read_to_string(&path).unwrap();
            let declared = declared_tests_in(&text);
            if c.file == "src/gpu_ntt.rs" || WHOLE_FILE_GATED.contains(&c.file) {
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
                        hides_from_default(w[0].trim()) && w[1].trim() == "#[test]"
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

    /// True when `name` sits in a `tests/` dir whose `mod tests;` is cfg(test).
    fn in_cfg_test_dir(files: &[(String, String)], name: &str) -> bool {
        let Some(i) = name.rfind("/tests/") else { return false };
        let parent = &name[..i];
        let decl = files.iter().find(|(n, _)| *n == format!("{parent}/mod.rs") || *n == format!("{parent}.rs"));
        let Some((_, src)) = decl else { return false };
        let lines: Vec<&str> = src.lines().collect();
        lines.iter().enumerate().any(|(k, l)| {
            let t = l.trim();
            (t == "mod tests;" || t == "pub mod tests;")
                && k > 0
                && lines[k - 1].trim().starts_with("#[cfg(")
                && lines[k - 1].contains("test")
        })
    }

    /// Env writes found outside test code: (file, 1-based line). A test-only
    /// site is one after the file's first `cfg(...test...)` line, in a file of
    /// a cfg(test) `tests/` dir, or in a cfg(test) `#[path]` module file.
    fn env_writes_outside_tests(files: &[(String, String)], test_only: &[&str]) -> Vec<(String, usize)> {
        let mut out = Vec::new();
        for (name, src) in files {
            if test_only.iter().any(|t| name.ends_with(t)) || in_cfg_test_dir(files, name) {
                continue;
            }
            let first_test = src
                .lines()
                .position(|l| l.trim_start().starts_with("#[cfg(") && l.contains("test"))
                .unwrap_or(usize::MAX);
            for (i, l) in src.lines().enumerate() {
                let code = l.split("//").next().unwrap_or("");
                let hit = code.contains("env::set_var(") || code.contains("env::remove_var(");
                if hit && i < first_test {
                    out.push((name.clone(), i + 1));
                }
            }
        }
        out
    }

    /// `env::set_var` races any concurrent `getenv` (UB, a segfault in the
    /// restore tests at 4 threads). The prover path must never write the env.
    #[test]
    fn no_env_write_outside_test_code() {
        let test_only = ["src/skel/full_restore_test.rs", "src/resident/reduce/msc1cl_tests.rs"];
        let dir = manifest_dir().join("src");
        let files: Vec<(String, String)> = rust_files(&dir)
            .into_iter()
            .filter(|p| !p.ends_with("test_census.rs"))
            .map(|p| (p.display().to_string(), std::fs::read_to_string(&p).unwrap()))
            .collect();
        let scanned_sites = files
            .iter()
            .map(|(_, s)| s.matches("env::set_var(").count() + s.matches("env::remove_var(").count())
            .sum::<usize>();
        assert!(files.len() > 100, "scanned only {} files", files.len());
        assert!(scanned_sites > 0, "0 env write sites seen: the scan reads nothing");
        let bad = env_writes_outside_tests(&files, &test_only);
        assert!(bad.is_empty(), "env writes outside test code: {bad:?}");
        let m1 = files.iter().find(|(n, _)| n.ends_with("src/resident/reduce/msc1cl_tests.rs"));
        assert!(
            m1.is_some_and(|(_, s)| s.contains("#![cfg(all(test, ")),
            "msc1cl_tests.rs is exempt from this scan only while its file-level cfg(all(test, ..)) stands"
        );
        let planted = vec![(
            "src/planted.rs".to_string(),
            "fn f() { unsafe { std::env::set_var(\"K\", \"1\") } }\n#[cfg(test)]\nmod t {}\n".to_string(),
        )];
        assert_eq!(env_writes_outside_tests(&planted, &test_only).len(), 1, "control not caught");
        let body = "fn f() { unsafe { std::env::set_var(\"K\", \"1\") } }\n";
        let dir = |decl: &str| {
            vec![
                ("src/p/mod.rs".to_string(), format!("{decl}\nmod tests;\n")),
                ("src/p/tests/a.rs".to_string(), body.to_string()),
            ]
        };
        assert!(env_writes_outside_tests(&dir("#[cfg(test)]"), &test_only).is_empty(), "cfg(test) dir flagged");
        assert_eq!(env_writes_outside_tests(&dir("// no cfg"), &test_only).len(), 1, "ungated tests/ dir passed");
        eprintln!("env_write_scan files={} sites={} outside_tests=0 control=caught", files.len(), scanned_sites);
    }
}
