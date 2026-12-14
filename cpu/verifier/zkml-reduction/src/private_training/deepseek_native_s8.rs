//! S8 native nonprojection numerical graphs for the separately versioned CPU
//! profile. These builders do not change the compiled CPU reference or accept
//! a training proof. Every trace connection is verifier-owned and bit-checked.
//!
//! The old S4 helpers are reused only across independent rows/elements. In
//! particular, no S4 reduction across positions is silently reused for S8.
//! A complete transformer relation is NOT supplied by this module yet.
pub mod attention;
pub mod boundary;
pub mod composition;
pub mod dot;
pub mod embedding;
pub mod loss;
pub mod mlp;
pub mod norm;
pub mod reduction;
pub mod rope;
pub mod trace;
pub const PROFILE: &str = "deepseek-v3-inspired-ozaki-cpu-fp32-moments-s8-v2";
pub const POLICY: &str = "deepseek-native-s8-boundaries-v2;rows8;width8;mlp16;native-input-ftz;exact-nonzero-magnitude-below-2^-126-flushed-before-rne;bf16-rne;no-s4-position-reduction-substitution;numeric-correspondence-only";

/// Reuse the historical row/element helper without changing its original
/// semantics or graph identity. Only arithmetic nodes appended by this native
/// S8 call receive the separately tagged before-rounding tininess policy.
fn append_native<T>(
    graph: &mut super::fp32_graph::Graph,
    append: impl FnOnce(&mut super::fp32_graph::Graph) -> Result<T, super::fp32_graph::Error>,
) -> Result<T, super::fp32_graph::Error> {
    let start = graph.nodes.len();
    let output = append(graph)?;
    graph.native_arithmetic_since(start)?;
    Ok(output)
}

#[cfg(test)]
mod native_ftz_builder_tests {
    use super::*;
    use crate::private_training::fp32_graph::{Graph, Node, Op};

    fn assert_native_tiny_operations(graph: &Graph) {
        assert!(graph.nodes.iter().any(|node| matches!(
            node,
            Node::Operation {
                op: Op::NativeMul | Op::NativeDiv | Op::NativeFma,
                ..
            }
        )));
        assert!(!graph.nodes.iter().any(|node| matches!(
            node,
            Node::Operation {
                op: Op::Mul | Op::Div | Op::Fma,
                ..
            }
        )));
    }

    #[test]
    fn historical_helper_prefix_is_unchanged_by_native_s8_reuse() {
        use crate::private_training::tiny_transformer_norm_graph as historical;
        let mut graph = Graph::new(72);
        let input: Vec<_> = (0..64).collect();
        let gain: Vec<_> = (64..72).collect();
        historical::append_fp32(&mut graph, &input[..32], &gain).unwrap();
        let prefix = graph.nodes.clone();
        assert!(prefix.iter().any(|node| matches!(
            node,
            Node::Operation {
                op: Op::Mul | Op::Div | Op::Fma,
                ..
            }
        )));
        norm::append_fp32(&mut graph, &input, &gain).unwrap();
        assert_eq!(&graph.nodes[..prefix.len()], &prefix);
        assert!(!graph.nodes[prefix.len()..].iter().any(|node| matches!(
            node,
            Node::Operation {
                op: Op::Mul | Op::Div | Op::Fma,
                ..
            }
        )));
    }

    #[test]
    fn native_s8_builders_use_separately_tagged_tininess_operations() {
        let mut graph = Graph::new(200);
        let f = norm::append_fp32(
            &mut graph,
            &(0..64).collect::<Vec<_>>(),
            &(64..72).collect::<Vec<_>>(),
        )
        .unwrap();
        norm::append_backward(
            &mut graph,
            &f,
            &(72..136).collect::<Vec<_>>(),
            norm::Kind::Input,
            Some(&(136..200).collect::<Vec<_>>()),
        )
        .unwrap();
        assert_native_tiny_operations(&graph);
        assert_native_tiny_operations(&norm::row_recipe().unwrap().0);

        let mut graph = Graph::new(384);
        let f = mlp::append_forward(
            &mut graph,
            &(0..128).collect::<Vec<_>>(),
            &(128..256).collect::<Vec<_>>(),
        )
        .unwrap();
        mlp::append_backward(&mut graph, &f, &(256..384).collect::<Vec<_>>()).unwrap();
        assert_native_tiny_operations(&graph);

        assert_native_tiny_operations(&attention::recipe().0);
        let mut graph = Graph::new(72);
        loss::append_loss(
            &mut graph,
            &(0..64).collect::<Vec<_>>(),
            &std::array::from_fn(|i| 64 + i),
        )
        .unwrap();
        assert_native_tiny_operations(&graph);

        let mut graph = Graph::new(256);
        let f = rope::append_forward(
            &mut graph,
            &(0..64).collect::<Vec<_>>(),
            &(64..128).collect::<Vec<_>>(),
        )
        .unwrap();
        rope::append_backward(
            &mut graph,
            &f,
            &(128..192).collect::<Vec<_>>(),
            &(192..256).collect::<Vec<_>>(),
        )
        .unwrap();
        assert_native_tiny_operations(&graph);

        let mut graph = Graph::new(128);
        dot::append(
            &mut graph,
            &(0..64).collect::<Vec<_>>(),
            &(64..128).collect::<Vec<_>>(),
            dot::Tail::Ynn,
            false,
        )
        .unwrap();
        assert_native_tiny_operations(&graph);
    }

    #[test]
    fn native_dot_does_not_round_tiny_exact_product_up_to_minimum_normal() {
        let mut graph = Graph::new(128);
        let output = dot::append(
            &mut graph,
            &(0..64).collect::<Vec<_>>(),
            &(64..128).collect::<Vec<_>>(),
            dot::Tail::Ynn,
            false,
        )
        .unwrap();
        graph.outputs = vec![output[0]];
        let mut words = vec![0; 128];
        words[0] = 0x3f7f_ffff;
        words[64] = 0x0080_0000;
        let values = graph.eval(&words).unwrap();
        assert_eq!(values[output[0]], 0);
    }
}
