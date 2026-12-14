# CPU prover package

`zkml-proto` builds the prover and its helpers for the 792-parameter CPU
training prototype. The standalone verifier has its own Cargo packages.
[CPU workspace](../README.md) · [Verifier guide](../verifier/README.md)

## Layout

```text
cpu/prover/                                 zkml-proto package
├── Cargo.toml                              Prover dependencies and features
├── build.rs                                Builds CUDA kernels when enabled
├── cuda/                                   Optional GPU acceleration kernels
├── examples/                               Rust helpers used by the Python launcher
│   ├── deepseek_ozaki_server.rs            Exact projection dot products
│   ├── deepseek_private_trace_pcs.rs       Hiding commitments and streamed proving
│   └── deepseek_private_training_check.rs  Prover-side numerical checks
├── src/
│   └── private_training/                   Training proof construction and witness handling
└── tests/
    └── tiny_transformer_inputs.rs          Token and label proof used by the component quickstart
```

Both CPU quickstarts use the default CPU features.

## Training entry points

The full quickstart uses three Rust helpers during training and proving.

- `deepseek_ozaki_server` computes exact E4M3FN dot products for the pinned CPU training callback. [Source](examples/deepseek_ozaki_server.rs)
- `deepseek_private_trace_pcs` creates hiding commitments and retains their private opening state. After both updates it generates and streams the proof. [Source](examples/deepseek_private_trace_pcs.rs)
- `deepseek_private_training_check` checks captured numerical values against the proof relation on the prover side. Final acceptance comes from the standalone verifier. [Source](examples/deepseek_private_training_check.rs)

Build the helpers and run the launcher from `cpu/` with Rust 1.97.0 and the
pinned Python reference. The full run streams proofs to the verifier and
retains receipts and private run evidence. The component demo writes a proof
file and expected statement for separate verification.
[Full CPU quickstart](../docs/training/full_quickstart.md) ·
[Component quickstart](../docs/training/quickstart.md)
