//! Shared CPU AdamW arithmetic, private proof relations and verifier support.

pub mod adamw_gkr_encoding;
pub mod adamw_native_gradient;
#[cfg(test)]
mod adamw_native_malicious_root_tests;
pub mod adamw_native_private_pcs;
pub mod adamw_native_soundness;
pub mod adamw_native_sumcheck;
pub mod adamw_ssa;
pub mod adamw_ssa_sha256;
pub mod adamw_ssa_sqrt;

pub mod adamw_logup_gkr;
#[cfg(test)]
mod adamw_pcs_privacy_tests;

pub mod adamw_gkr_masking;

pub mod adamw_ssa_gkr;

pub mod adamw_wire_logup;

pub mod adamw_ssa_layout;

pub mod adamw_pcs_wire;

pub mod adamw_ssa_handoff;

pub mod adamw_ssa_root_policy;

pub mod adamw_committed_inverse_logup;

pub mod adamw_committed_inverse_wire_logup;
