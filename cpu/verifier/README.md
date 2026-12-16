# Standalone CPU verifier crates

The CPU workspace contains two verifier packages. The reduction crate depends
on the statement crate, and the prover depends on both. The verifier builds
independently of the prover and CUDA. [Workspace manifest](../Cargo.toml)

## Layout

```text
cpu/verifier/
├── zkml-verifier/                                   Dependency-free statements and encodings
│   ├── Cargo.toml
│   └── src/
│       ├── private_training.rs                      Public types for private-training proofs
│       ├── tiny_transformer.rs                      Tiny Transformer statements and encodings
│       └── wire.rs                                  Shared wire-format helpers
└── zkml-reduction/                                  Verification relations and proof arithmetic
    ├── Cargo.toml
    └── src/
        ├── bin/
        │   ├── deepseek_private_training_verify.rs  Full two-step verifier
        │   └── tiny_transformer_input_verify.rs     Token and label component verifier
        └── private_training/
            ├── deepseek_private_registration.rs     Approved run and step records
            ├── deepseek_private_training.rs         Required training relations
            └── deepseek_private_training_stream.rs  Proof stream reader
```

## Verification entry points

- `tiny_transformer_input_verify` reads the saved proof and expected statement for the synthetic token and label component. [Source](zkml-reduction/src/bin/tiny_transformer_input_verify.rs) · [Component quickstart](../docs/training/quickstart.md#verify-the-saved-proof)
- `deepseek_private_training_verify` checks the full two-step proof against the approved run registration and step records. It verifies the required components, their connections, and the state handoff, then checks that the stream has ended before accepting. [Source](zkml-reduction/src/bin/deepseek_private_training_verify.rs) · [Proof stream reader](zkml-reduction/src/private_training/deepseek_private_training_stream.rs)

## Full-run evidence

The full quickstart sends the proof through a pipe to the standalone verifier
and saves its final receipt. The receipt records the outcome of that
verification. To verify the full proof again, regenerate the proof stream.
The local recorder supplies the approved run history.
[Verification and retained files](../docs/training/full_quickstart.md#verification-and-retained-files)

## Scope and maintenance

- The [private-state circuit](zkml-reduction/src/private_training/deepseek_private_state/machine.rs)
  enforces the same learning rate at initialization and across both updates.
  The allowed FP32 interval is `[2^-126, 1]`. This excludes zero and subnormal
  rates. A positive rate alone cannot guarantee that rounding changes a weight
  or that training improves the model.
- The generic builder refuses unused inputs. Adding the same check to the
  [streaming machine builder](zkml-reduction/src/private_training/deepseek_trace_binding/coordinator/machine.rs)
  remains open.
- The [older sound-training verifier](../prover/src/resident/model/train_sound.rs)
  still lives in the prover crate. The current two-step standalone verifier
  uses the separate reduction crate.
- The CPU and [GPU verifier libraries](../../gpu/verifier/README.md) maintain
  separate code. Review fixes to shared relations in both workspaces.
- The documentation test checks citations for measured byte counts. A historical
  `archive:<label>` alone does not count as evidence. If the source is unavailable,
  explain why with an `unsourced:` note next to the figure.
