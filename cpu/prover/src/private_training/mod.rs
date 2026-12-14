//! Prover-side private training components, using the existing native backend.
pub mod token_binding;

pub mod masked_inner_product;

pub mod indexed_embedding;

pub mod matmul;

pub mod head_relations;

#[cfg(test)]
mod head_tests;

pub mod head;

#[cfg(test)]
mod step_tests;

pub mod step;

pub mod argument;

#[cfg(test)]
mod argument_tests;

pub mod checkpoint;

pub mod fp32_backward;

pub mod numeric_step;

pub mod raw_optimizer;

pub mod numerical_gradient;

pub mod numerical_handoff;

pub mod global_word_join;

pub mod full_checkpoint;

pub mod full_backward;

pub mod native_optimizer_full;

pub mod full_handoff;

pub mod public_export;

pub mod compiled_complete;
pub mod compiled_optimizer;
pub mod compiled_prefix;
pub mod fp8_conversion;

#[cfg(test)]
mod full_stream_tests;

#[cfg(test)]
mod full_substitution_tests;

pub mod tiny_transformer_inputs;

pub mod tiny_transformer_model;

pub mod tiny_transformer_word_join;

pub mod tiny_transformer_package;

pub mod inverse_argument;
