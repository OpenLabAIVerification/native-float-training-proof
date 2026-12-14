//! CPU AdamW proving, verification and training integration.

pub mod adamw_logup_gkr;
pub mod adamw_native_gradient;
pub mod adamw_native_private_pcs;
pub mod adamw_native_private_sumcheck;
pub mod adamw_native_sparse_update;
pub mod adamw_native_sumcheck;
pub mod adamw_native_training;

pub mod adamw_ssa_gkr;

pub mod adamw_wire_logup;

pub mod adamw_ssa_handoff;

pub mod adamw_ssa_full_training;
pub mod adamw_ssa_training_chain;

#[cfg(test)]
mod adamw_ssa_component_tests;

#[cfg(test)]
mod adamw_ssa_training_tests;

pub mod adamw_committed_recipe;
#[cfg(test)]
mod adamw_recipe_security_tests;

#[cfg(test)]
mod adamw_ssa_adversarial_tests;

#[cfg(test)]
mod adamw_lr_policy_tests;

pub mod adamw_committed_inverse_logup;

pub mod adamw_committed_inverse_wire_logup;
