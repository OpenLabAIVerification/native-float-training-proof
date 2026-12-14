# CPU training verification documentation

The CPU prototype trains a 792-parameter Transformer for two updates under a
pinned compiled reference. The guides below cover the full run and a smaller
proof of its token and label inputs.

## Layout

```text
docs/
├── CI.md                          Workspace test coverage and commands
├── OZAKI_VARIANT.md               Exact integer matmul design notes
├── maintenance/
│   ├── FLAGS.md                   Shared runtime and benchmark settings
│   ├── GATE_DISCIPLINE.md         Verification test guidelines
│   └── MUTATION_LEDGER.md         Recorded mutation results
└── training/
    ├── quickstart.md              Token and label proof demo
    └── full_quickstart.md         Two-step train, prove, and verify guide
```

## Start here

| Guide | What it covers |
| --- | --- |
| [Component quickstart](training/quickstart.md) | Generate a proof from a synthetic token and label fixture and verify the saved proof in a separate process. |
| [Two-step CPU quickstart](training/full_quickstart.md) | Set up the pinned runtime, prepare private inputs, register and record training, generate proofs after both updates, and check the standalone verifier receipt. |
| [CPU tests and CI](CI.md) | Run the checks used by CI and find the optional integration suite. |
| [Experimental results](../experimental_results/README.md) | Find the recorded two-step result and earlier Tiny792 evidence. |

## Training and verification workflow

The CPU prover creates the run ID and keeps the private intermediate values.
The recorder logs the registration and step commitments. After both updates,
the standalone verifier checks the proof stream and the state handoff against
those records.

[Repository overview](../../README.md) ·
[Verified scope and retained files](training/full_quickstart.md#verification-and-retained-files)

For the implementation, see the [pinned recipe](../python/marin_fp8_cpu/deepseek_cpu/reference.py),
[training recorder](../python/marin_fp8_cpu/deepseek_cpu/private_runner.py), and
[standalone verifier](../verifier/zkml-reduction/src/bin/deepseek_private_training_verify.rs).
The [scripts guide](../scripts/README.md) maps the launch and test commands to
their entry points.

## Maintainer references

- [Verification test guidelines](maintenance/GATE_DISCIPLINE.md) describe the
  maintainer checks. The [mutation ledger](maintenance/MUTATION_LEDGER.md)
  preserves earlier measurements, including inference tests removed from this
  training checkout. See the [CI guide](CI.md) for current job coverage.
- The [flag reference](maintenance/FLAGS.md) and [Ozaki variant notes](OZAKI_VARIANT.md)
  describe shared proof and benchmark paths, including historical configurations.
  Use the full quickstart for the pinned CPU run settings.
