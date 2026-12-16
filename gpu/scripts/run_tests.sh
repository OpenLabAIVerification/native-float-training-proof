#!/usr/bin/env bash
# Organized test suite runner for the GPU training package (CPU verifier/baseline + GPU prover).
# Author: Deepak Buddha.
#
# Usage:
#   bash scripts/run_tests.sh --cpu     # Runs on any Linux/macOS laptop (no GPU needed)
#   bash scripts/run_tests.sh --gpu     # Runs H100 sm_90 Rust GPU tests + SASS taint self-test
#   bash scripts/run_tests.sh --all     # Runs both --cpu and --gpu
set -euo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/.." && pwd)
PROVER="$ROOT/prover"
MODE="cpu"

while [ $# -gt 0 ]; do
  case "$1" in
    --cpu) MODE="cpu"; shift;;
    --gpu) MODE="gpu"; shift;;
    --all) MODE="all"; shift;;
    -h|--help) sed -n '2,8p' "$0"; exit 0;;
    *) echo "unknown option: $1" >&2; exit 2;;
  esac
done

# Cargo exits successfully even when a filter selects zero tests. Require at
# least one passing test for every requested filter, including module filters.
required_tests() {
  local -a cargo_args=()
  local report filter
  while [[ "$1" != -- ]]; do
    cargo_args+=("$1")
    shift
  done
  shift
  report=$(cargo test --locked "${cargo_args[@]}" -- --color never --format pretty "$@") || {
    printf '%s\n' "$report"
    return 1
  }
  printf '%s\n' "$report"
  for filter in "$@"; do
    if ! grep -F ' ... ok' <<< "$report" | grep -F "$filter" >/dev/null; then
      echo "Missing passing Rust test for filter $filter" >&2
      return 1
    fi
  done
}

run_cpu() {
  echo "=== [CPU 1/7] Script self-tests (lint, results lint, SASS taint) ==="
  python3 "$HERE/lint_stdout_recipe.py" --self-test | tail -3
  python3 "$HERE/lint_results_bundle.py" --self-test
  python3 "$HERE/lint_results_bundle.py" --bundle-dir "$ROOT/experimental_results/02_proved_training_h100_sxm"
  python3 "$PROVER/scripts/tv/sass_taint.py" --self-test

  echo "=== [CPU 2/7] Offline Nano reference, receipts and repository hygiene ==="
  python3 -B "$HERE/test_compare_nano_m1.py"
  python3 -B "$HERE/test_control_receipts.py"
  python3 -B "$ROOT/experimental_setup/nano_m1_reference/test_reference.py"
  # A standalone GPU source package excludes the top-level tools and CPU tree.
  # In a full checkout, missing scripts or fixtures must fail the check.
  if [[ -f "$ROOT/../cpu/Cargo.toml" || -f "$ROOT/../tools/test_release_hygiene.py" || "${GITHUB_ACTIONS:-}" == true ]]; then
    python3 -B "$ROOT/../tools/test_release_hygiene.py"
    python3 -B "$ROOT/../tools/public_export_check.py"
    diff -u <(grep -v '^#' "$ROOT/../cpu/python/fp8_vectors.tsv") \
            <(grep -v '^#' "$ROOT/verifier/zkml-reduction/tests/fixtures/fp8_vectors.tsv")
  else
    echo "Standalone GPU package. Repository-wide checks require the full checkout."
  fi

  echo "=== [CPU 3/7] Experimental setup deterministic smoke tests ==="
  local td
  td=$(mktemp -d)
  python3 "$ROOT/experimental_setup/setup_data.py" --dataset synthetic --smoke --out-dir "$td/data"
  python3 "$ROOT/experimental_setup/setup_model.py" --out-dir "$td/model" --verify
  rm -rf "$td"

  echo "=== [CPU 4/7] Clean-room K1 PyTorch baseline unit tests (28 tests) ==="
  bash "$ROOT/experimental_setup/baseline/run_baseline.sh" --mode unit-tests

  echo "=== [CPU 5/7] Zero-prover auditor boundary crate tests (zkml-verifier) ==="
  (cd "$ROOT" && cargo test --locked -p zkml-verifier && cargo test --locked -p zkml-verifier --features field_k3,stmt_dev)

  echo "=== [CPU 6/7] Library regressions, registration and prover controls ==="
  (
    cd "$ROOT"
    required_tests -p zkml-reduction --features field_k3,stmt_dev --lib -- \
      run_registration::tests:: f8_step_wire::tests:: \
      f8_step_wire::tests::registered_archive_requires_both_formats_at_each_step \
      f8_step_wire::tests::f8_step_assembly_requires_s6_gradient_binding \
      f8_step_wire::tests::joined_archive_roundtrip_preserves_all_consumption_messages \
      tv::b3_ce_denom:: tv::b3_forward_operands:: runtime::tests:: \
      cross_language_golden_vectors_match_python the_flags_md_profile_table_matches_the_bundle \
      every_s_and_c_flag_has_a_row_in_flags_md recorded_training_results_bundle_is_consistent \
      env_var_names_in_docs_are_read_by_something every_zkml_knob_read_by_source_is_classified
    required_tests -p zkml-proto --lib -- w8ab_exact_one_added_global_kernel_in_cuda_tree
    # Enable fixture helpers only for the prover library. The verifier runs
    # in separate cargo invocations, without test-support or CUDA.
    required_tests -p zkml-proto --features field_k3,stmt_dev,test-support --lib -- \
      mlp_bwd_layer_chain_port_units_match_bwd_port_units legacy_mlp_port_units_retain_their_eight_unit_layout \
      tv::b3_fwd_extract::tests:: nano_8m_round_trip_is_exact nano_8m_v26_form_is_exact
    required_tests -p zkml-proto --features field_k3,stmt_dev --bin tv_f8_m2_prove -- controls::tests::
  )

  echo "=== [CPU 7/7] Standalone verifier binary & integration tests (zkml-reduction) ==="
  (cd "$ROOT" && cargo test --locked -p zkml-reduction --features field_k3,stmt_dev \
    --bin tv_opt19_verify --bin tv_m2_verify \
    --test verifier_door --test verifier_binary --test verifier_threads \
    --test fsaudit_guard_v4 --test zkseed_scan --test t4_cc34)
  echo "CPU_TESTS PASS"
}

run_gpu() {
  [ "$(uname -s)" = "Linux" ] && command -v nvidia-smi >/dev/null 2>&1 \
    || { echo "REFUSED: --gpu tests require a Linux host with NVIDIA H100 (sm_90)." >&2; exit 2; }
  export ZKML_CUDA_ARCH="${ZKML_CUDA_ARCH:-sm_90}"
  echo "=== [GPU 1/2] Rust OOP & layout integration tests (tv_m1_oop, tv_nano_layout) ==="
  (cd "$ROOT" && cargo test --profile mutants --features cuda_kernels,skel,field_k3,stmt_dev,test-support --test tv_m1_oop --test tv_nano_layout)
  echo "=== [GPU 2/2] CUDA sanitizer positive controls ==="
  local td
  td=$(mktemp -d)
  bash "$PROVER/scripts/tv/sanitize.sh" --control sm_90 --out "$td/ctl"
  rm -rf "$td"
  echo "GPU_TESTS PASS"
}

case "$MODE" in
  cpu) run_cpu;;
  gpu) run_gpu;;
  all) run_cpu; run_gpu;;
esac
