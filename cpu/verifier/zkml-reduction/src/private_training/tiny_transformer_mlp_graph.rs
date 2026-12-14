//! Native BF16 SiLU/product and their declared autodiff operations.
//! Linear projections are separate components. Each BF16 boundary below is
//! present in the frozen CPU kernels, including inside the SiLU adjoint.
use super::{
    fp32_graph::{Error, Graph, NodeId, Op},
    tiny_transformer_native_math::append_exp,
};

#[derive(Clone, Debug)]
pub struct Outputs {
    pub sigmoid: Vec<NodeId>,
    pub silu: Vec<NodeId>,
    pub hidden: Vec<NodeId>,
    pub gate_gradient: Vec<NodeId>,
    pub up_gradient: Vec<NodeId>,
}

#[derive(Clone, Debug)]
pub struct Forward {
    pub gate: Vec<NodeId>,
    pub up: Vec<NodeId>,
    pub sigmoid: Vec<NodeId>,
    pub silu: Vec<NodeId>,
    pub hidden: Vec<NodeId>,
    one: NodeId,
}

#[derive(Clone, Debug)]
pub struct Backward {
    pub gate_gradient: Vec<NodeId>,
    pub up_gradient: Vec<NodeId>,
}

fn arithmetic(graph: &mut Graph, op: Op, a: NodeId, b: NodeId) -> NodeId {
    let a = graph.flush(a);
    let b = graph.flush(b);
    let value = graph.operation_simplified(op, a, Some(b), None);
    graph.flush(value)
}
fn bf16_arithmetic(graph: &mut Graph, op: Op, a: NodeId, b: NodeId) -> NodeId {
    let value = arithmetic(graph, op, a, b);
    graph.bf16_cast(value)
}

pub fn append_forward(graph: &mut Graph, gate: &[NodeId], up: &[NodeId]) -> Result<Forward, Error> {
    if gate.len() != 64 || up.len() != 64 || gate.iter().chain(up).any(|&i| i >= graph.nodes.len())
    {
        return Err(Error::Graph("tiny MLP activation shape"));
    }
    let one = graph.constant(1f32.to_bits());
    let negative_one = graph.constant((-1f32).to_bits());
    let mut output = Forward {
        gate: Vec::with_capacity(64),
        up: Vec::with_capacity(64),
        sigmoid: Vec::with_capacity(64),
        silu: Vec::with_capacity(64),
        hidden: Vec::with_capacity(64),
        one,
    };
    for i in 0..64 {
        let x = graph.bf16_cast(gate[i]);
        let u = graph.bf16_cast(up[i]);
        // Native FNEG preserves the input bit pattern apart from its sign.
        // Multiplication by exactly -1 without FTZ has the same finite bits,
        // including both signed zeros and subnormals.
        let negative = graph.operation_simplified(Op::Mul, negative_one, Some(x), None);
        let negative = graph.bf16_cast(negative);
        let exponential = append_exp(graph, negative)?;
        let exponential = graph.bf16_cast(exponential);
        let denominator = bf16_arithmetic(graph, Op::Add, one, exponential);
        let sigmoid = bf16_arithmetic(graph, Op::Div, one, denominator);
        let silu = bf16_arithmetic(graph, Op::Mul, x, sigmoid);
        let hidden = bf16_arithmetic(graph, Op::Mul, silu, u);

        output.gate.push(x);
        output.up.push(u);
        output.sigmoid.push(sigmoid);
        output.silu.push(silu);
        output.hidden.push(hidden);
    }
    Ok(output)
}

/// Called after the down-projection VJP has constructed the actual incoming
/// adjoints. Reuses this forward instance's saved gate/up/sigmoid/silu nodes.
pub fn append_backward(
    graph: &mut Graph,
    forward: &Forward,
    incoming: &[NodeId],
) -> Result<Backward, Error> {
    if incoming.len() != 64 || incoming.iter().any(|&i| i >= graph.nodes.len()) {
        return Err(Error::Graph("tiny MLP activation backward shape"));
    }
    let mut output = Backward {
        gate_gradient: Vec::with_capacity(64),
        up_gradient: Vec::with_capacity(64),
    };
    for i in 0..64 {
        let dy = graph.bf16_cast(incoming[i]);
        let x = forward.gate[i];
        let u = forward.up[i];
        let sigmoid = forward.sigmoid[i];
        let silu = forward.silu[i];
        let grad_silu = bf16_arithmetic(graph, Op::Mul, dy, u);
        let direct = bf16_arithmetic(graph, Op::Mul, grad_silu, sigmoid);
        let through_sigmoid = bf16_arithmetic(graph, Op::Mul, x, grad_silu);
        let one_minus_sigmoid = bf16_arithmetic(graph, Op::Sub, forward.one, sigmoid);
        let sigmoid_prime = bf16_arithmetic(graph, Op::Mul, sigmoid, one_minus_sigmoid);
        let through_sigmoid = bf16_arithmetic(graph, Op::Mul, through_sigmoid, sigmoid_prime);
        output
            .gate_gradient
            .push(bf16_arithmetic(graph, Op::Add, direct, through_sigmoid));
        output
            .up_gradient
            .push(bf16_arithmetic(graph, Op::Mul, dy, silu));
    }
    Ok(output)
}

pub fn append(
    graph: &mut Graph,
    gate: &[NodeId],
    up: &[NodeId],
    incoming: &[NodeId],
) -> Result<Outputs, Error> {
    let forward = append_forward(graph, gate, up)?;
    let backward = append_backward(graph, &forward, incoming)?;
    Ok(Outputs {
        sigmoid: forward.sigmoid,
        silu: forward.silu,
        hidden: forward.hidden,
        gate_gradient: backward.gate_gradient,
        up_gradient: backward.up_gradient,
    })
}

pub fn recipe() -> (Graph, Outputs) {
    let mut graph = Graph::new(192);
    let gate = (0..64).collect::<Vec<_>>();
    let up = (64..128).collect::<Vec<_>>();
    let incoming = (128..192).collect::<Vec<_>>();
    let outputs = append(&mut graph, &gate, &up, &incoming).expect("fixed MLP layout");
    graph.outputs = outputs
        .sigmoid
        .iter()
        .chain(&outputs.silu)
        .chain(&outputs.hidden)
        .chain(&outputs.gate_gradient)
        .chain(&outputs.up_gradient)
        .copied()
        .collect();
    (graph, outputs)
}
