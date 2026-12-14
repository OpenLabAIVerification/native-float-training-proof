# CPU training and validation scripts

Run the commands from `cpu/`. The [full CPU quickstart](../docs/training/full_quickstart.md)
gives the pinned runtime, input policy, and Cargo build commands.

## Layout

```text
scripts/
├── run_full_training.sh    Fixture preparation, preflight, and full run
├── time_command.py         Optional wall-clock timing
├── box_suite_open.sh       Linux workspace test suite
├── gate.sh                 Maintainer validation entry point
├── mutants.sh              Mutation test runner
├── mutants_gate.py         Mutation result checker
├── mutation_targets.txt    Source selection for mutation tests
├── dscale_sweep.sh         Earlier model-width benchmark
├── residency_preflight.sh  Optional CUDA benchmark check
└── perf_log_render.py      Reader for archived benchmark rows
```

## Run the two-step prototype

| Entry point | What it does |
| --- | --- |
| [`run_full_training.sh prepare-fixture`](run_full_training.sh) | Prepares a local private vault using the source configuration. |
| [`run_full_training.sh --preflight`](run_full_training.sh) | Checks the runtime identity, private inputs and paths, and built helpers. It reports readiness without launching training or proving. |
| [`run_full_training.sh`](run_full_training.sh) | Registers the run, trains and records both updates, then streams the proofs to the standalone verifier. |
| [`time_command.py`](time_command.py) | Optional wrapper that reports elapsed wall time and returns the wrapped command's exit status. |

Follow the [input preparation instructions](../docs/training/full_quickstart.md#prepare-private-inputs)
and [preflight and launch sequence](../docs/training/full_quickstart.md#check-readiness-then-run).
Check the [standalone verifier receipt](../docs/training/full_quickstart.md#verification-and-retained-files)
for the final result. Keep the run directory and its diagnostics private.

For a smaller run, use the [component quickstart](../docs/training/quickstart.md).
It uses Cargo to generate a token and label proof and runs the component verifier
separately.

## Validation and optional tooling

- [CPU tests and CI](../docs/CI.md) lists the self-hosted checks and the optional Linux suite provided by [`box_suite_open.sh`](box_suite_open.sh).
- [`gate.sh`](gate.sh), [`mutants.sh`](mutants.sh), and [`mutants_gate.py`](mutants_gate.py) support maintainer validation. See the [verification test guidelines](../docs/maintenance/GATE_DISCIPLINE.md) for their scope.
- The `dscale_*` scripts, `sound_train_*` scripts, and [`residency_preflight.sh`](residency_preflight.sh) reproduce or analyze earlier benchmark workflows. The residency check is for an optional CUDA path. [`perf_log_render.py`](perf_log_render.py) reads an explicitly supplied directory of archived benchmark rows. The two CPU quickstarts run independently of these tools.
