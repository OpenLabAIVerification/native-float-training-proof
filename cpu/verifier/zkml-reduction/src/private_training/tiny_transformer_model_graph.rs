//! Verifier-owned numerical graphs for the pinned fresh and carried-second
//! tiny-transformer steps. The fresh graph retains its original digest.
//! This builder connects native forward, shifted CE, backward, all 792
//! gradients, whole-tree clipping, AdamW and the FP8 metadata overwrite.
//! Graph construction/evaluation alone does not accept a cryptographic proof.
//! `tiny_transformer_stream_verify` checks the complete packet stream, joins,
//! lifetime opening inventory and actual stream EOF before accepting the step.
use super::{
    fp32_graph::{Error, Graph, NodeId, Op},
    tiny_transformer::{self as tiny, Role},
    tiny_transformer_attention_graph as attention,
    tiny_transformer_dot_graph::{self as dot, YnnProfile},
    tiny_transformer_embedding_graph as embedding, tiny_transformer_head_loss_graph as head,
    tiny_transformer_linear_graph::{self as linear, Projection},
    tiny_transformer_metadata_graph as metadata, tiny_transformer_mlp_graph as mlp,
    tiny_transformer_norm_backward_graph::{self as norm_backward, Kind},
    tiny_transformer_norm_graph as norm, tiny_transformer_optimizer_graph as optimizer,
    tiny_transformer_rope_graph as rope,
};

pub const INPUT_WORDS: usize = 4 + 3 * 792 + 4 + 8 * 3075;

#[derive(Clone, Debug)]
pub struct Inputs {
    pub tokens: [NodeId; 4],
    pub masters: Vec<NodeId>,
    pub m0: Vec<NodeId>,
    pub v0: Vec<NodeId>,
    pub counters: [NodeId; 3],
    pub learning_rate: NodeId,
    pub fp8: Vec<Vec<NodeId>>,
    /// Each actual source word is authenticated against this endpoint role.
    pub groups: Vec<(Role, Vec<NodeId>)>,
}

impl Inputs {
    fn new() -> Self {
        let tokens = std::array::from_fn(|i| i);
        let masters = (4..796).collect::<Vec<_>>();
        let m0 = (796..1588).collect::<Vec<_>>();
        let v0 = (1588..2380).collect::<Vec<_>>();
        let counters = [2380, 2381, 2382];
        let learning_rate = 2383;
        let fp8 = (0..8)
            .map(|module| (2384 + module * 3075..2384 + (module + 1) * 3075).collect::<Vec<_>>())
            .collect::<Vec<_>>();
        let mut groups = vec![
            (Role::Tokens, tokens.to_vec()),
            (Role::InitialMasters, masters.clone()),
            (Role::InitialAdamM, m0.clone()),
            (Role::InitialAdamV, v0.clone()),
            (Role::InitialCounters, counters.to_vec()),
            (Role::InitialLearningRate, vec![learning_rate]),
        ];
        groups.extend(
            fp8.iter()
                .enumerate()
                .map(|(i, words)| (Role::InitialFp8State(i as u8), words.clone())),
        );
        Self {
            tokens,
            masters,
            m0,
            v0,
            counters,
            learning_rate,
            fp8,
            groups,
        }
    }
    fn parameter(&self, index: usize) -> &[NodeId] {
        let parameter = &tiny::parameters()[index];
        &self.masters[parameter.offset..parameter.offset + parameter.words]
    }
    fn scales(&self, index: usize) -> [NodeId; 3] {
        self.fp8[index][..3].try_into().unwrap()
    }
}

#[derive(Clone, Debug)]
pub struct Recipe {
    pub step: tiny::ExecutionStep,
    pub graph: Graph,
    pub inputs: Inputs,
    /// Raw logical outputs in the approved statement role/word ordering.
    /// Training-key split is a separate integer component, not an FP32 graph.
    pub outputs: Vec<(Role, Vec<NodeId>)>,
    /// Private diagnostic locations. Never export their values by default.
    pub stages: Vec<(&'static str, Vec<NodeId>)>,
}

fn transpose(values: &[NodeId], rows: usize, columns: usize) -> Vec<NodeId> {
    (0..columns)
        .flat_map(|column| (0..rows).map(move |row| values[row * columns + column]))
        .collect()
}
fn bf16_add(graph: &mut Graph, a: &[NodeId], b: &[NodeId]) -> Result<Vec<NodeId>, Error> {
    if a.len() != b.len() {
        return Err(Error::Graph("model residual shape"));
    }
    Ok(a.iter()
        .zip(b)
        .map(|(&a, &b)| {
            let a = graph.flush(a);
            let b = graph.flush(b);
            let value = graph.operation_simplified(Op::Add, a, Some(b), None);
            let value = graph.flush(value);
            graph.bf16_cast(value)
        })
        .collect())
}
fn project(
    graph: &mut Graph,
    inputs: &Inputs,
    which: Projection,
    index: usize,
    x: &[NodeId],
    step: tiny::ExecutionStep,
) -> Result<linear::Forward, Error> {
    match step {
        tiny::ExecutionStep::Fresh => linear::append_forward(
            graph,
            which,
            x,
            inputs.parameter(index),
            inputs.scales(index),
        ),
        tiny::ExecutionStep::CarriedSecond => {
            let scales = metadata::append_carried_scales(
                graph,
                &inputs.fp8[index],
                metadata::Mode::Active(which),
            )?;
            linear::append_forward_carried_second(graph, which, x, inputs.parameter(index), scales)
        }
    }
}
fn matmul(
    graph: &mut Graph,
    a: &[NodeId],
    b: &[NodeId],
    fusion: usize,
) -> Result<Vec<NodeId>, Error> {
    dot::append(
        graph,
        a,
        b,
        YnnProfile::for_fusion(fusion).ok_or(Error::Graph("model dot profile"))?,
    )
}

pub fn recipe() -> Result<Recipe, Error> {
    recipe_for(tiny::ExecutionStep::Fresh)
}
pub fn recipe_for(step: tiny::ExecutionStep) -> Result<Recipe, Error> {
    let inputs = Inputs::new();
    let mut graph = Graph::new(INPUT_WORDS);
    let embed = embedding::append(
        &mut graph,
        &inputs.tokens,
        inputs.parameter(10).try_into().unwrap(),
    )?;
    let input_norm = norm::append(&mut graph, &embed.activations, inputs.parameter(7))?;
    let q = project(
        &mut graph,
        &inputs,
        Projection::Query,
        0,
        &input_norm.output_bf16,
        step,
    )?;
    let k = project(
        &mut graph,
        &inputs,
        Projection::Key,
        1,
        &input_norm.output_bf16,
        step,
    )?;
    let v = project(
        &mut graph,
        &inputs,
        Projection::Value,
        2,
        &input_norm.output_bf16,
        step,
    )?;
    let rotated = rope::append_forward(&mut graph, &q.output, &k.output)?;
    let scores = matmul(
        &mut graph,
        &rotated.q_rot_scaled,
        &transpose(&rotated.k_rot, 4, 8),
        30,
    )?;
    let probabilities = attention::append_forward(&mut graph, &scores)?;
    let pv = matmul(&mut graph, &probabilities.probability, &v.output, 28)?;
    let out = project(
        &mut graph,
        &inputs,
        Projection::AttentionOutput,
        3,
        &pv,
        step,
    )?;
    let post_norm = norm::append_residual(
        &mut graph,
        &embed.activations,
        &out.output,
        inputs.parameter(8),
    )?;
    let gate = project(
        &mut graph,
        &inputs,
        Projection::Gate,
        4,
        &post_norm.output_bf16,
        step,
    )?;
    let up = project(
        &mut graph,
        &inputs,
        Projection::Up,
        5,
        &post_norm.output_bf16,
        step,
    )?;
    let activation = mlp::append_forward(&mut graph, &gate.output, &up.output)?;
    let down = project(
        &mut graph,
        &inputs,
        Projection::Down,
        6,
        &activation.hidden,
        step,
    )?;
    let residual = post_norm
        .input_fp32
        .iter()
        .map(|&id| graph.bf16_cast(id))
        .collect::<Vec<_>>();
    let decoder_output = bf16_add(&mut graph, &residual, &down.output)?;
    let final_norm = norm::append(&mut graph, &decoder_output, inputs.parameter(9))?;
    let head = head::append(
        &mut graph,
        &final_norm.output_bf16,
        inputs.parameter(11),
        &inputs.tokens,
    )?;

    let final_vjp = norm_backward::append(
        &mut graph,
        &final_norm,
        &head.hidden_grad,
        Kind::Final,
        None,
    )?;
    let down_vjp = linear::append_backward(&mut graph, &down, &final_vjp.dx)?;
    let activation_vjp = mlp::append_backward(&mut graph, &activation, &down_vjp.input_gradient)?;
    let gate_vjp = linear::append_backward(&mut graph, &gate, &activation_vjp.gate_gradient)?;
    let up_vjp = linear::append_backward(&mut graph, &up, &activation_vjp.up_gradient)?;
    let post_dy = bf16_add(&mut graph, &up_vjp.input_gradient, &gate_vjp.input_gradient)?;
    let post_vjp = norm_backward::append(
        &mut graph,
        &post_norm,
        &post_dy,
        Kind::PostAttention,
        Some(&final_vjp.dx),
    )?;
    let out_vjp = linear::append_backward(&mut graph, &out, &post_vjp.dx)?;
    let dp = matmul(
        &mut graph,
        &out_vjp.input_gradient,
        &transpose(&v.output, 4, 8),
        13,
    )?;
    let dv_t = matmul(
        &mut graph,
        &transpose(&out_vjp.input_gradient, 4, 8),
        &probabilities.probability,
        8,
    )?;
    let dv = transpose(&dv_t, 8, 4);
    let ds = attention::append_backward(&mut graph, &probabilities, &dp)?;
    let dq = matmul(&mut graph, &ds, &rotated.k_rot, 12)?;
    let dk = matmul(&mut graph, &transpose(&ds, 4, 4), &rotated.q_rot_scaled, 10)?;
    let rope_vjp = rope::append_backward(&mut graph, &rotated, &dq, &dk)?;
    let q_vjp = linear::append_backward(&mut graph, &q, &rope_vjp.dq32)?;
    let k_vjp = linear::append_backward(&mut graph, &k, &rope_vjp.dk32)?;
    let v_vjp = linear::append_backward(&mut graph, &v, &dv)?;
    let vk = bf16_add(&mut graph, &v_vjp.input_gradient, &k_vjp.input_gradient)?;
    let qkv = bf16_add(&mut graph, &vk, &q_vjp.input_gradient)?;
    let input_vjp = norm_backward::append(
        &mut graph,
        &input_norm,
        &qkv,
        Kind::Input,
        Some(&post_vjp.dx),
    )?;
    let embed_vjp = embedding::append_backward(
        &mut graph,
        &inputs.tokens,
        input_vjp.dx.as_slice().try_into().unwrap(),
    )?;
    let gradients = [
        &q_vjp.master_gradient,
        &k_vjp.master_gradient,
        &v_vjp.master_gradient,
        &out_vjp.master_gradient,
        &gate_vjp.master_gradient,
        &up_vjp.master_gradient,
        &down_vjp.master_gradient,
        &input_vjp.dgain,
        &post_vjp.dgain,
        &final_vjp.dgain,
        &embed_vjp,
        &head.head_grad,
    ]
    .into_iter()
    .flatten()
    .copied()
    .collect::<Vec<_>>();
    if gradients.len() != 792 {
        return Err(Error::Graph("model gradient coverage"));
    }
    let optimized = match step {
        tiny::ExecutionStep::Fresh => optimizer::append,
        tiny::ExecutionStep::CarriedSecond => optimizer::append_carried_second,
    }(
        &mut graph,
        &optimizer::Inputs {
            weights: inputs.masters.clone(),
            gradients: gradients.clone(),
            m0: inputs.m0.clone(),
            v0: inputs.v0.clone(),
            counters: inputs.counters,
            learning_rate: inputs.learning_rate,
        },
    )?;
    let mut outputs = vec![
        (Role::Loss, vec![head.loss]),
        (Role::RawParameterGradients, gradients.clone()),
        (Role::UpdatedMasters, optimized.weights1.clone()),
        (Role::NextAdamM, optimized.m1.clone()),
        (Role::NextAdamV, optimized.v1.clone()),
        (Role::NextCounters, optimized.counters.to_vec()),
        (Role::NextLearningRate, vec![optimized.learning_rate]),
        (Role::Updates, optimized.update.clone()),
        (Role::Labels, embed.labels.clone()),
        (Role::GradientNorm, vec![optimized.norm]),
        (Role::ClippedGradients, optimized.clipped.clone()),
    ];
    for (module, (forward, dy)) in [
        (&q, rope_vjp.dq32.as_slice()),
        (&k, rope_vjp.dk32.as_slice()),
        (&v, dv.as_slice()),
        (&out, post_vjp.dx.as_slice()),
        (&gate, activation_vjp.gate_gradient.as_slice()),
        (&up, activation_vjp.up_gradient.as_slice()),
        (&down, final_vjp.dx.as_slice()),
    ]
    .into_iter()
    .enumerate()
    {
        let state = if step == tiny::ExecutionStep::Fresh {
            metadata::append(
                &mut graph,
                &inputs.fp8[module],
                &forward.input,
                &forward.weight,
                dy,
                metadata::Mode::Active(forward.projection),
            )?
        } else {
            metadata::append_carried_second_with_scales(
                &mut graph,
                &inputs.fp8[module],
                &forward.input,
                &forward.weight,
                dy,
                metadata::Mode::Active(forward.projection),
                forward.scales,
            )?
        };
        outputs.push((Role::RawFp8Overwrite(module as u8), state.overwrite));
    }
    let inactive = match step {
        tiny::ExecutionStep::Fresh => metadata::append,
        tiny::ExecutionStep::CarriedSecond => metadata::append_carried_second,
    }(
        &mut graph,
        &inputs.fp8[7],
        &[],
        &[],
        &[],
        metadata::Mode::InactiveHead,
    )?;
    outputs.push((Role::RawFp8Overwrite(7), inactive.overwrite));
    outputs.sort_by_key(|(role, _)| {
        tiny::role_specs()
            .iter()
            .position(|spec| spec.role == *role)
            .unwrap()
    });
    let stages = vec![
        ("embedding", embed.activations),
        ("input-norm", input_norm.output_bf16),
        ("q", q.output),
        ("k", k.output),
        ("v", v.output),
        ("q-rotated-scaled", rotated.q_rot_scaled),
        ("k-rotated", rotated.k_rot),
        ("scores", scores),
        ("probabilities", probabilities.probability),
        ("pv", pv),
        ("attention-output", out.output),
        ("post-norm", post_norm.output_bf16),
        ("gate", gate.output),
        ("up", up.output),
        ("silu", activation.silu),
        ("mlp-hidden", activation.hidden),
        ("down", down.output),
        ("decoder-output", decoder_output),
        ("final-norm", final_norm.output_bf16),
        ("logits", head.logits),
        ("dlogits", head.logits_grad),
        ("final-dx", final_vjp.dx),
        ("post-dx", post_vjp.dx),
        ("context-gradient", out_vjp.input_gradient),
        ("dp", dp),
        ("ds", ds),
        ("qkv-gradient", qkv),
        ("embedding-gradient-input", input_vjp.dx),
        ("parameter-gradients", gradients),
    ];
    graph.outputs = outputs.iter().flat_map(|(_, ids)| ids).copied().collect();
    graph.validate()?;
    Ok(Recipe {
        step,
        graph,
        inputs,
        outputs,
        stages,
    })
}
