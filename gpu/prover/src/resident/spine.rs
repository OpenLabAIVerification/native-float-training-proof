//! The GPU-residency SPINE — the staged refactor of `RESIDENT_PROVER_ARCH.md`:
//! Stage 1 `witness` (the witness GEMM), Stage 2 `cast` (the layer-boundary
//! cast), Stage 3 `chain` (the whole per-token block as one chain), Stage 4
//! `reveal` (batched cast-reveal SHA-256); `whole_model` generalises the chain
//! across layers and `backward` models the training backward pass + SGD update.
pub mod backward;
pub mod cast;
pub mod chain;
pub mod reveal;
pub mod whole_model;
pub mod witness;
