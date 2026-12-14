//! **The auditor's halves of the commit-nothing STARK-bet arguments.**
//!
//! Same rule as [`crate::resident`]: each leaf is the VERIFIER half of the
//! `zkml_proto::stark::…` module at the same path. Grouped by op — `attn`,
//! `mlp`, `train` — with `base` the field-generic (base-field) family and `ext`
//! the extension-challenge twin, exactly as the `_ext` suffix used to say. The
//! op-independent leaves (`norm`, `requant_ext`, `wide_exp_ext`, `layer_ext`)
//! sit at this level.

pub mod attn;
pub mod layer_ext;
pub mod mlp;
pub mod norm;
pub mod requant_ext;
pub mod train;
pub mod wide_exp_ext;
