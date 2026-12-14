//! **The auditor's halves of the RESIDENT (GPU-resident, sound) arguments.**
//!
//! Every leaf here is the VERIFIER half of a `zkml_proto::resident::…` module
//! with the same path: `resident::attn::sound` here checks what
//! `zkml_proto::resident::attn::sound` proves. Keeping the two trees spelled
//! identically is what lets a reader (and the twin-pin gates that
//! `include_str!` both sides) find the other half without a table.
//!
//! Grouped by the op the argument is about — `attn`, `mlp`, `model`, `head` —
//! with the two that span ops (`layer_sound`, `reduce`) at this level.
//! Convention: import the GROUP (`use crate::resident;`) and spell the leaf
//! (`resident::reduce::verify_cast_reduce`), never `use crate::resident::reduce;`
//! bare — it would shadow nothing here, but in `zkml-proto` the same spelling
//! collides with `crate::reduce` and `crate::cast`.

pub mod attn;
pub mod head;
pub mod layer_sound;
pub mod mlp;
pub mod model;
pub mod reduce;
