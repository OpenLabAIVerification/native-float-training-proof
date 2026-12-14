//! **The GPU-RESIDENT prover** — the port of the STARK-bet arguments onto a
//! pipeline whose witness tensors never re-cross the bus (`RESIDENT_PROVER_ARCH.md`).
//!
//! Grouped by the op each argument is about:
//!
//! | group | what is in it |
//! |---|---|
//! | [`spine`] | the residency Stages 1-4 of the arch doc — `witness` (GEMM), `cast`, `chain` (the per-token block), `reveal` (batched SHA-256), plus `whole_model` and `backward` |
//! | [`attn`], [`mlp`] | the per-op pieces: `ops` (non-spine witness ops), `block` (the faithful device block), `sound` (the SOUND resident half), attention's `backward_sound` |
//! | [`model`] | whole-model assembly: `faithful`, `faithful_inference`, `sound`, `train_sound` (T14, the deliverable) |
//! | [`head`] | the LM-head: `sound`, `backward_sound` |
//! | [`layer_sound`], [`embed_scatter_sound`], [`reduce`] | the layer reduction, the embedding-gradient scatter, and the resident claim-plumbing toolkit |
//!
//! Every `*::sound` leaf has an auditor-side half at the SAME path in
//! `zkml_reduction::resident`, re-exported from the leaf here.
//!
//! Convention: import the GROUP and spell the leaf — `use crate::resident;` then
//! `resident::reduce::cast_reduce_scaled` — never `use crate::resident::reduce;`
//! or `use crate::resident::spine::cast;` bare, which would collide with
//! `crate::reduce` and `crate::cast`. Where a file wants a short name, alias it
//! (`use crate::resident::reduce;` is the established spelling).

pub mod attn;
pub mod bwd;
pub mod early_free;
pub mod embed_scatter_sound;
pub mod head;
pub mod layer_sound;
pub mod mlp;
pub mod model;
pub mod reduce;
pub mod spine;
