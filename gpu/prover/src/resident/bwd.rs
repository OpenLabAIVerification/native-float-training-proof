//! Training verification: private-safe (masked) backward layer reductions.
//! Author: Deepak Buddha
//!
//! Lane 3 owns `mlp_masked` and `attn_masked`. Lane 4's modules are left as
//! commented hooks for the Lead to uncomment during integration once merged.

pub mod attn_masked;
pub mod embed_masked;
pub mod gain_masked;
pub mod head_masked;
pub mod mlp_masked;
