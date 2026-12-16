//! The original FP32 optimizer DAG with only its fixed-LR assertion replaced by
//! an authenticated private LR source. This does not change reference.py or any
//! arithmetic/FTZ/rounding operation. LR admission is a separate private clause.
use crate::private_training::{
    deepseek_exact_fp8::optimizer_fp32::{self, Outputs, Recipe},
    fp32_graph::{Graph, Node},
};

pub const POLICY:&[u8]=b"tiny792-private-dynamic-lr-optimizer-v1;original-FP32-optimizer-DAG-except-single-fixed-LR-assertion;private-LR-input-bound-to-original-recipe-and-state;all-FMA-FTZ-rounding-unchanged;known-beta-eps-decay-clip-public;count0or1\0";

pub fn recipe(completed_steps: usize, decay: &[bool]) -> Result<Recipe, String> {
    let old =
        optimizer_fp32::recipe(completed_steps, decay).map_err(|_| "private LR optimizer shape")?;
    let lr_input = 4 * decay.len() + 3;
    let rate = old.output.learning_rate;
    let constant = match old.graph.nodes[rate] {
        Node::AssertEqual { a, b }
            if a == lr_input
                && old.graph.nodes[b]
                    == (Node::Const {
                        bits: 0.0006f32.to_bits(),
                    }) =>
        {
            b
        }
        _ => return Err("original optimizer fixed LR assertion changed".into()),
    };
    if old
        .graph
        .nodes
        .iter()
        .enumerate()
        .any(|(i, node)| i != rate && node.dependencies().contains(&constant))
    {
        return Err("original LR constant has another consumer".into());
    }
    let mut graph = Graph::new(old.graph.input_len);
    let mut remap = vec![usize::MAX; old.graph.nodes.len()];
    for (i, v) in remap.iter_mut().enumerate().take(old.graph.input_len) {
        *v = i;
    }
    for i in old.graph.input_len..old.graph.nodes.len() {
        if i == constant {
            continue;
        }
        if i == rate {
            remap[i] = lr_input;
            continue;
        }
        remap[i] = graph
            .append_node_remapped(old.graph.nodes[i], &remap)
            .map_err(|_| "private LR optimizer DAG remap")?;
    }
    let map = |v: &[usize]| v.iter().map(|&n| remap[n]).collect::<Vec<_>>();
    let output = Outputs {
        masters: map(&old.output.masters),
        m: map(&old.output.m),
        v: map(&old.output.v),
        updates: map(&old.output.updates),
        norm: remap[old.output.norm],
        clipped: map(&old.output.clipped),
        counters: old.output.counters.map(|n| remap[n]),
        learning_rate: lr_input,
    };
    graph.outputs = output.ordered();
    graph.validate().map_err(|_| "private LR optimizer graph")?;
    Ok(Recipe {
        graph,
        coordinates: old.coordinates,
        completed_steps,
        decay: old.decay,
        output,
    })
}

/// Public controls are a synthetic valid witness used only to compile the same
/// Program. They reveal no run-specific LR, seed, weights, data or moments.
pub fn public_controls(completed_steps: usize, n: usize) -> Result<Vec<u32>, String> {
    if !(1..=792).contains(&n) || completed_steps > 1 {
        return Err("private optimizer controls shape".into());
    }
    let mut v = vec![0; 4 * n + 4];
    for x in &mut v[4 * n..4 * n + 3] {
        *x = completed_steps as u32;
    }
    v[4 * n + 3] = super::CONTROL_LR_BITS;
    Ok(v)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_training::fp32_graph::Fp32Lowering;
    #[test]
    fn fixed_lr_matches_original_all_outputs_and_dag_except_guard() {
        for step in 0..2 {
            let old = optimizer_fp32::recipe(step, &[true, false]).unwrap();
            let new = recipe(step, &[true, false]).unwrap();
            let mut input = vec![
                1f32.to_bits(),
                (-2f32).to_bits(),
                3f32.to_bits(),
                4f32.to_bits(),
                0,
                0,
                0,
                0,
                step as u32,
                step as u32,
                step as u32,
                0.0006f32.to_bits(),
            ];
            if step == 1 {
                input[4] = 0.125f32.to_bits() + 1;
                input[6] = 0.25f32.to_bits() + 3;
            }
            let a = old.graph.eval(&input).unwrap();
            let b = new.graph.eval(&input).unwrap();
            assert_eq!(
                old.output
                    .ordered()
                    .iter()
                    .map(|&i| a[i])
                    .collect::<Vec<_>>(),
                new.output
                    .ordered()
                    .iter()
                    .map(|&i| b[i])
                    .collect::<Vec<_>>()
            );
            assert_eq!(new.graph.nodes.len() + 2, old.graph.nodes.len());
        }
    }
    #[test]
    fn changing_private_rate_changes_update_and_program_stays_fixed() {
        let r = recipe(0, &[true]).unwrap();
        let a = [
            1f32.to_bits(),
            0.25f32.to_bits(),
            0,
            0,
            0,
            0,
            0,
            0.0006f32.to_bits(),
        ];
        let mut b = a;
        b[7] = 0.001f32.to_bits();
        let av = r.graph.eval(&a).unwrap();
        let bv = r.graph.eval(&b).unwrap();
        assert_ne!(av[r.output.masters[0]], bv[r.output.masters[0]]);
        assert_eq!(av[r.output.m[0]], bv[r.output.m[0]]);
        assert_eq!(av[r.output.v[0]], bv[r.output.v[0]]);
        let ac = r
            .graph
            .compile_with_lowering(&a, Fp32Lowering::SharedDecodeV1)
            .unwrap();
        let bc = r
            .graph
            .compile_with_lowering(&b, Fp32Lowering::SharedDecodeV1)
            .unwrap();
        ac.circuit.check().unwrap();
        bc.circuit.check().unwrap();
        assert_eq!(ac.circuit.program, bc.circuit.program);
    }
    #[test]
    fn full_optimizer_geometry_admitted_without_fullproof() {
        for step in 0..2 {
            let mask = (0..792).map(|i| i < 640 || i >= 728).collect::<Vec<_>>();
            let r = recipe(step, &mask).unwrap();
            assert_eq!(r.graph.input_len, 3172);
            assert_eq!(r.output.masters.len(), 792);
            assert_eq!(r.output.learning_rate, 3171);
            assert_eq!(
                r.graph.eval(&public_controls(step, 792).unwrap()).unwrap()[r.output.learning_rate],
                f32::MIN_POSITIVE.to_bits()
            );
        }
    }
}
