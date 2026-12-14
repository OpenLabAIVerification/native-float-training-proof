//! Private training components. These do not make the original training transcript private.
pub mod token_binding;
pub mod token_binding_circuit;

pub mod masked_inner_product;

pub mod indexed_embedding_circuit;

pub mod indexed_embedding;

pub mod matmul;

pub mod head_probability_circuit;

pub mod head_relations;

pub mod head;

pub mod loss_circuit;

pub mod numeric_circuit;

pub mod norm_circuit;

pub mod attention_circuit;

pub mod mlp_circuit;

pub mod step_circuit;

pub mod private_mlp_scale_circuit;

pub mod step_layout;

pub mod step;

pub mod argument;
pub mod argument_root_policy;
pub mod arithmetic;

pub mod fp32_graph;
pub mod fp32_layers;

pub mod fp32_backward;

pub mod numeric_step;

pub mod raw_optimizer;

pub mod numerical_gradient;

pub mod numerical_handoff;

pub mod global_word_join;

pub mod fp32_full_layout;

pub mod full_backward;

pub mod native_optimizer_full;

pub mod full_handoff;

pub mod compiled_backward;
pub mod compiled_complete;
pub mod compiled_forward;
pub mod compiled_initial;
pub mod compiled_input;
pub mod compiled_layer;
pub mod compiled_loss;
pub mod compiled_metadata;
pub mod compiled_metadata_budget;
pub mod compiled_norm;
pub mod compiled_optimizer;
pub mod compiled_prefix;
pub mod fp8_conversion;

pub mod tiny_transformer;

pub mod tiny_transformer_inputs;

pub mod tiny_transformer_optimizer_graph;

pub mod tiny_transformer_native_math;

pub mod tiny_transformer_embedding_graph;

pub mod tiny_transformer_fp8;

pub mod tiny_transformer_norm_graph;

pub mod tiny_transformer_mlp_graph;

pub mod tiny_transformer_dot_graph;

pub mod tiny_transformer_head_loss_graph;

pub mod tiny_transformer_attention_graph;

pub mod tiny_transformer_linear_graph;

pub mod tiny_transformer_norm_backward_graph;

pub mod tiny_transformer_metadata_graph;

pub mod tiny_transformer_rope_graph;

pub mod tiny_transformer_model_graph;

pub mod tiny_transformer_layout;

pub mod tiny_transformer_word_join;

pub mod tiny_transformer_package;

pub mod inverse_argument;

pub mod deepseek_exact_fp8;

pub mod deepseek_trace_binding;

pub mod deepseek_native_s8;

pub mod deepseek_trace_native_binding;

pub mod deepseek_state_rules;

pub mod deepseek_trace_state_binding;

pub mod deepseek_trace_training;

pub mod deepseek_trace_training_binding;
pub mod deepseek_private_registration;
pub mod deepseek_private_state;
pub mod deepseek_private_data;
pub mod deepseek_private_training;
pub mod deepseek_private_training_stream;
pub mod deepseek_private_numerical_pilot;
