# GPU Prover Package

This directory is the `zkml-proto` GPU prover package in the virtual Cargo workspace at [`../Cargo.toml`](../Cargo.toml). CUDA sources and `build.rs` remain together here. The standalone verifier crates are siblings under [`../verifier/`](../verifier/README.md); they never depend on this package or CUDA.

The workspace keeps the existing three package names and one-way dependency graph:

```text
zkml-verifier (statement schemas) <-- zkml-reduction (CPU verifier + shared math) <-- zkml-proto (GPU prover)
```

## Layout

```text
gpu/
├── Cargo.toml / Cargo.lock    Virtual workspace, profiles and dependency lock
├── prover/                   zkml-proto package (this directory)
│   ├── Cargo.toml
│   ├── build.rs              CUDA compilation when cuda_kernels is enabled
│   ├── src/
│   │   ├── bin/              tv_f8_m2_prove and tv_opt19_prove
│   │   └── tv/               Training proof and witness engines
│   ├── cuda/                 CUDA sources and KAT harnesses
│   ├── tests/                Integration and forgery tests
│   └── scripts/tv/           SASS taint analyzer and sanitizer runner
├── verifier/
│   ├── zkml-verifier/        Dependency-free public schemas
│   └── zkml-reduction/       CPU verifier binaries and shared arithmetic
└── target/                   Shared build output for these workspace members
```

## Training entry points

- `src/bin/tv_f8_m2_prove.rs` orchestrates a `0xF9` training step and multi-step `OR14` chains.
- [`../verifier/zkml-reduction/src/bin/tv_m2_verify.rs`](../verifier/zkml-reduction/src/bin/tv_m2_verify.rs) is the standalone CPU step/chain verifier. Its statement and wire checks retain the disclosed open-conditions banner.
- [`../verifier/zkml-reduction/src/bin/tv_opt19_verify.rs`](../verifier/zkml-reduction/src/bin/tv_opt19_verify.rs) and `src/bin/tv_opt19_prove.rs` implement the optimizer proof path.
- [`cuda/README.md`](cuda/README.md) and [`cuda/tv/README.md`](cuda/tv/README.md) describe the CUDA kernels and harnesses.

## Build and operation

Run the wrappers from the `gpu/` root, following [`../scripts/README.md`](../scripts/README.md). They use the workspace target directory `gpu/target` unless `CARGO_TARGET_DIR` or an explicit binary directory overrides it. Versions, features and compiler flags are documented in [`../README.md#requirements-and-setup`](../README.md#requirements-and-setup).

The complete `gpu/` directory is the deployment unit. Keep both `prover/` and `verifier/` when copying it to a GPU host.
