# Standalone Verifier Crates

This directory groups two separate Cargo packages in the GPU workspace:

- [`zkml-verifier/`](zkml-verifier/): dependency-free public statements, wire codecs and expectation schemas. It has no verifier executable.
- [`zkml-reduction/`](zkml-reduction/): shared arithmetic and transcript code plus the standalone CPU verifier binaries `tv_m1_verify`, `tv_m2_verify`, `tv_opt19_verify` and `zkml_verify_file`.

The dependency direction remains `zkml-verifier <-- zkml-reduction <-- zkml-proto`. Neither verifier package depends on the prover or CUDA. All four entry points reject builds with test hooks or transcript tracing and refuse skeleton and test environment overrides. The B.2 diagnostic `tv_m1_verify` covers a backward proof only. Use `tv_m2_verify` for the composed Nano step or chain.

The virtual workspace manifest and lockfile are [`../Cargo.toml`](../Cargo.toml) and [`../Cargo.lock`](../Cargo.lock). Run the existing CPU check wrapper from `gpu/`:

```bash
uv run --no-sync bash scripts/run_tests.sh --cpu
```

Follow [`../README.md#requirements-and-setup`](../README.md#requirements-and-setup) to install the locked environment first. CUDA sources live in `../prover/cuda/`.

## Registered verification and historical replay

- `tv_m2_verify --f8-epoch DIR --registration FILE` checks every step against
  the separately retained registration. Each step must use the `TVF8STPC`
  step archive and `TVOPT19v5` optimizer archive. The verifier checks the
  corresponding coverage receipt before printing `TV_F8_EPOCH VERIFIED`.
  The first step is checked against the prover's root recorded in the
  registration. Linkage to the public seed-42 initializer is outside this check.
- `tv_m2_verify --f8-replay-epoch DIR --steps N --expect-start-or14 HEX`
  checks supported historical archives, including `TVF8STPB`, under their original proof rules.
  Supply `--expect-dataset-root HEX` when replay should also check dataset
  openings. Use the final `TV_F8_EPOCH RETROSPECTIVE REPLAY` banner to identify
  the CLI result. The CLI replaces the library's generic epoch verdict
  with this replay label before printing it.
- `tv_m2_verify --f8-step` checks a single archive using its format's proof
  coverage. Supply `--expect-or14-in` to check a caller-supplied start root.
  Without it, the verifier warns that the starting state is unpinned.
  `TV_F8_STEP VERIFIED` receipts also occur for older archives and during
  retrospective replay, so the invocation and final epoch verdict determine
  whether a run passed registered verification.

The [saved-archive integration tests](zkml-reduction/tests/registered_nano_archives.rs)
cover current registered acceptance, historical refusal under registered
policy, and retrospective replay. They are opt-in because they need private
proof archives. The CPU CI wrapper runs the registration and format guard
library tests, including the required format pair at each step. It also runs
selected binary and integration tests. Replaying an actual proof still
requires the private archives and an independently retained registration
for the registered path.

The [registered M2 boundary regressions](../scripts/README.md#registered-m2-boundary-regressions)
use the same private archive layout. They test an incorrect numerator or
denominator on the masked loss row and a mismatch between a weight gradient and the slot
the optimizer reads. These alternate expectations exist only in the Rust
library test build.

See the [registered `TVF8STPC` M2 results](../experimental_results/05_registered_nano_m2_stpc/README.md)
for the two step receipts and checkpoint checks. The [earlier `TVF8STPB` results](../experimental_results/04_registered_nano_m1_m2/README.md)
include the M1 numerical comparison and historical replay instructions.
