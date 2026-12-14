# Standalone Verifier Crates

This directory groups two separate Cargo packages in the GPU workspace:

- [`zkml-verifier/`](zkml-verifier/): dependency-free public statements, wire codecs and expectation schemas. It has no verifier executable.
- [`zkml-reduction/`](zkml-reduction/): shared arithmetic and transcript code plus the standalone CPU verifier binaries `tv_m2_verify`, `tv_opt19_verify` and `zkml_verify_file`.

The dependency direction remains `zkml-verifier <-- zkml-reduction <-- zkml-proto`. Neither verifier package depends on the prover or CUDA. The `tv_m2_verify`, `tv_opt19_verify`, and `zkml_verify_file` entry points refuse builds with test hooks or transcript tracing. The standalone B.2 diagnostic `tv_m1_verify` lacks that guard and has a narrower proof scope.

The virtual workspace manifest and lockfile are [`../Cargo.toml`](../Cargo.toml) and [`../Cargo.lock`](../Cargo.lock). Run the existing CPU check wrapper from `gpu/`:

```bash
uv run --no-sync bash scripts/run_tests.sh --cpu
```

Follow [`../README.md#requirements-and-setup`](../README.md#requirements-and-setup) to install the locked environment first. CUDA remains in `../prover/cuda/`; it is not part of these verifier packages.

## Registered verification and historical replay

- `tv_m2_verify --f8-epoch DIR --registration FILE` checks every step against
  the separately retained registration. Each step must use the `TVF8STPB`
  step archive and `TVOPT19v5` optimizer archive. The verifier checks the
  corresponding coverage receipt before printing `TV_F8_EPOCH VERIFIED`.
  The first step is checked against the prover's root recorded in the
  registration. Linkage to the public seed-42 initializer is outside this check.
- `tv_m2_verify --f8-replay-epoch DIR --steps N --expect-start-or14 HEX`
  checks supported historical archives under their original proof rules.
  Supply `--expect-dataset-root HEX` when replay should also check dataset
  openings. Use the final `TV_F8_EPOCH RETROSPECTIVE REPLAY` banner to identify
  the CLI result. The historical library report uses the generic
  `TV_F8_EPOCH VERIFIED` banner before the CLI adds the replay label.
- `tv_m2_verify --f8-step` checks a single archive using its format's proof
  coverage. Supply `--expect-or14-in` to check a caller-supplied start root.
  `TV_F8_STEP VERIFIED` receipts also occur for older archives and during
  retrospective replay, so the invocation and final epoch verdict determine
  whether a run passed registered verification.

The [saved-archive integration tests](zkml-reduction/tests/registered_nano_archives.rs)
cover current registered acceptance, historical refusal under registered
policy, and retrospective replay. They are opt-in because they need private
proof archives. The CPU CI wrapper selects specific binary and integration
tests and omits both the saved-archive tests and the library unit test of
the format guard. The unit test checks accepted format pairs at individual
steps. A fixture-free check of the CLI dispatch remains open.

See the [saved Nano run evidence](../experimental_results/04_registered_nano_m1_m2/README.md)
for replay instructions and verification results.
