//! **The STARK bet** — the commit-nothing sum-check arguments over Goldilocks,
//! the family the resident prover ports.
//!
//! Grouped by op; inside a group `base` is the field-generic (base-field)
//! family and `ext` its extension-challenge twin, exactly what the old `_ext`
//! suffix said:
//!
//! | group | leaves |
//! |---|---|
//! | [`attn`] | `base`, `ext`, `faithful_ext` (the faithful GQA half), `decode_ext`, `backward_ext` |
//! | [`mlp`] | `base`, `ext`, `faithful_ext`, `backward_ext` |
//! | [`model`] | `faithful_ext` (the forward spine + the real-checkpoint HF-argmax gate), `decode_ext`, `backward_ext` (the full-model backward spine) |
//! | [`train`] | `numeric` (the SGD de-risk, no proof), `ext` (the proven backward/SGD argument) |
//! | [`norm`], [`requant_ext`], [`wide_exp_ext`], [`layer_ext`] | RMSNorm+RoPE, the softmax division-requant, the faithful wide-exp softmax, the canonical exponential spec |
//! | [`weights`], [`forward`], [`block`] | the curve-free `ZKLL3C` loader, the numeric Llama forward, the end-to-end attention sub-block gate |
//!
//! Verifier halves live at the SAME path in `zkml_reduction::stark` and are
//! re-exported from the leaf here. Import the group (`use crate::stark;`) and
//! spell the leaf (`stark::attn::ext::prove_batch_n_multi_ext`).

pub mod attn;
pub mod block;
pub mod forward;
pub mod layer_ext;
pub mod mlp;
pub mod model;
pub mod norm;
pub mod requant_ext;
pub mod train;
pub mod weights;
#[cfg(test)]
#[path = "stark/weights_oracle.rs"]
mod weights_oracle;
pub mod wide_exp_ext;
