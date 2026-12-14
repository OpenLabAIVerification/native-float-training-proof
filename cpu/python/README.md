# CPU Python runtime

This directory contains the Marin-based Python reference, private-input tools
and recorder for the 792-parameter CPU prototype. Start with the
[full CPU quickstart](../docs/training/full_quickstart.md) for the supported
two-update training, proving and standalone-verification flow. The current Nano
and H100 workflow lives in the [GPU workspace](../../gpu/README.md).

## Layout

Selected current paths, relative to the CPU workspace:

```text
python/
├── marin_fp8_cpu/
│   ├── deepseek_cpu/                          Active private CPU workflow
│   │   ├── full_quickstart.py                 Full launcher and read-only preflight
│   │   ├── private_runner.py                  Compiled updates and live commitment owners
│   │   ├── reference.py                       Current numerical recipe
│   │   ├── backend.py                         CPU Ozaki projection helper
│   │   ├── private_fixture_prepare.py         Prepare an external private vault
│   │   ├── private_fixture.py                 Private source and initial-state format
│   │   ├── private_data_words.py              Dataset, batch and loader encodings
│   │   ├── private_registration.py            Typed commitments and step history
│   │   ├── private_verifier.py                Separate durable history recorder
│   │   ├── private_pipe_verifier.py           Pinned standalone Rust verifier channel
│   │   ├── tests_private_training_pipe.py     Synthetic transport checks
│   │   ├── tests_private_actual_training.py   Opt-in real-training integration
│   │   └── tests_private_numerical_pilots.py  Opt-in bounded proofs
│   ├── tiny_transformer/                      Original Transformer reference and tools
│   │   └── CPU_REFERENCE.json                 Pinned runtime/source identity
│   ├── compiled_reference.py                  Earlier single-layer compiled reference
│   └── validate_compiled_model.py             Earlier numerical comparison
└── tests/
    └── test_deepseek_private_data_words.py    Synthetic encoding checks
```

## Runtime and entry point

Run workspace commands from `cpu/`, the parent of this directory. Set `PYTHON`
to the approved interpreter and retain the upstream Marin/Haliax/Levanter
`PYTHONPATH` entries described in the full quickstart. The recorded runtime is
Python 3.12.7 on Apple Silicon macOS. Other runtimes need a reviewed reference
profile. The [provenance guard](marin_fp8_cpu/deepseek_cpu/provenance.py) checks
source, package and native-runtime identities against the pinned
[Transformer reference](marin_fp8_cpu/tiny_transformer/CPU_REFERENCE.json).

The earlier [single-layer CPU profile](marin_fp8_cpu/CPU_REFERENCE.json)
publishes `cpu_sha256`, the hash of the CPU model label used by its
[runtime check](marin_fp8_cpu/reference_profile.py). That label is drawn from a
small set of hardware names and can be inferred from the digest. The pin is
compatibility metadata. The active two-step launcher uses the Tiny Transformer
profile linked above.

Use [scripts/run_full_training.sh](../scripts/run_full_training.sh), which
prepends this Python source directory and sets the pinned CPU, four-thread and
cache policy before importing the runtime. Its `prepare-fixture` command
prepares inputs without training or proving. Its `--preflight` mode checks
readiness without running helper binaries, model compilation, training or
proofs, and creates no output directory. The full quickstart documents the
required binaries and `--vault`, `--output` and `--bin-dir` arguments.

## Active private flow

All paths in this table are under `marin_fp8_cpu/deepseek_cpu/`.

| Code | Role |
| --- | --- |
| [full_quickstart.py](marin_fp8_cpu/deepseek_cpu/full_quickstart.py) | Full-run launcher, source/binary pins, numerical precheck and independent-verifier receipt checks. |
| [private_runner.py](marin_fp8_cpu/deepseek_cpu/private_runner.py) | Executes two compiled CPU updates, registers commitments and retains their original owners through proving. |
| [reference.py](marin_fp8_cpu/deepseek_cpu/reference.py), [backend.py](marin_fp8_cpu/deepseek_cpu/backend.py) | Current DeepSeek-inspired numerical profile and CPU Ozaki projection helper. |
| [private_contract.py](marin_fp8_cpu/deepseek_cpu/private_contract.py), [private_fixture_prepare.py](marin_fp8_cpu/deepseek_cpu/private_fixture_prepare.py), [private_fixture.py](marin_fp8_cpu/deepseek_cpu/private_fixture.py) | Public architecture/policy, private source configuration, record selection and given-initial-state vault preparation. |
| [private_data_words.py](marin_fp8_cpu/deepseek_cpu/private_data_words.py) | Fixed word encodings for the private dataset, batches and loader state. |
| [trace_capture.py](marin_fp8_cpu/deepseek_cpu/trace_capture.py), [trace_commitment.py](marin_fp8_cpu/deepseek_cpu/trace_commitment.py) | Structured same-step replay and trace-page layout, with replay endpoints checked against the compiled update. |
| [private_registration.py](marin_fp8_cpu/deepseek_cpu/private_registration.py), [private_verifier.py](marin_fp8_cpu/deepseek_cpu/private_verifier.py), [private_pipe_verifier.py](marin_fp8_cpu/deepseek_cpu/private_pipe_verifier.py) | Commitment lifecycle, separate durable public-history recorder and its pinned standalone Rust verifier process. |

The local recorder supplies the approved history. Complete acceptance comes
from the standalone verifier checking the actual proof stream and physical EOF.
The declared relation starts from given initial FP32 weights. Its limits
are listed in the full quickstart.

## Tests

Set `PYTHON` as described above and run the synthetic encoder suite from `cpu/`.

```sh
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}" \
  "$PYTHON" -m unittest discover -s python/tests \
  -p 'test_deepseek_private_data_words.py'
```

- [Contract tests](marin_fp8_cpu/deepseek_cpu/tests_private_contract.py),
  [output-policy tests](marin_fp8_cpu/deepseek_cpu/tests_private_output.py) and
  [registration tests](marin_fp8_cpu/deepseek_cpu/tests_private_training_registration.py)
  use synthetic inputs. [Pipe tests](marin_fp8_cpu/deepseek_cpu/tests_private_training_pipe.py)
  check transport and authority with a test verifier.
- [Actual-training integration](marin_fp8_cpu/deepseek_cpu/tests_private_actual_training.py)
  and [bounded numerical pilots](marin_fp8_cpu/deepseek_cpu/tests_private_numerical_pilots.py)
  are opt-in. Their configuration covers the training or proof work they start
  and the private output locations they require.
- [Bit-exactness checks](marin_fp8_cpu/deepseek_cpu/tests_cpu_bit_exactness.py)
  analyze existing captures against independent numerical helpers. They also
  offer opt-in diagnostics for native handling of subnormal numbers.

## Earlier reference and capture paths

[tiny_transformer/](marin_fp8_cpu/tiny_transformer/) preserves the original
Marin Transformer reference, runtime pins, fresh-state reproduction and carried
two-update capture tools. Its pinned identities are still used by the active
provenance guard. The recorded reproduction notes retain historical paths.
Use the full quickstart for current workspace setup and launcher commands.

[compiled_reference.py](marin_fp8_cpu/compiled_reference.py) and
[validate_compiled_model.py](marin_fp8_cpu/validate_compiled_model.py) retain the
earlier single-linear-layer compiled CPU numerical experiment and its arithmetic
helpers.
The earlier public-fixture [runner.py](marin_fp8_cpu/deepseek_cpu/runner.py) and
[trace_runner.py](marin_fp8_cpu/deepseek_cpu/trace_runner.py) also remain; their
capture and pilot modes are distinct from the private full launcher above.
These older tools retain historical fixture and environment assumptions.

## Private artifacts

Keep source configurations, vaults, captures, traces and diagnostics outside
every Git checkout, including ignored paths. Use fresh owned `0700` directories
and `0600` files, with absolute non-symlink paths as required by the helpers.
Treat the entire run bundle as private, including files named `public`.
Do not copy private values, per-run identities or raw diagnostics into issues,
commits or terminal summaries.

The full launcher streams proofs directly to the verifier and saves its receipt.
A second cryptographic verification requires regenerating the stream.
Preserve failed attempts and choose a new output name for a retry.
See the [private-output policy](marin_fp8_cpu/deepseek_cpu/private_output.py),
[setup index](../experimental_setup/README.md) and
[results index](../experimental_results/README.md).
