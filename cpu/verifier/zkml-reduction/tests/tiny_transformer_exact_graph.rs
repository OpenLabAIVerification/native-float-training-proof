//! Exact finite unit products in the current tiny CPU graph, no native-policy changes.
use ark_ff::One;
use zkml_reduction::{
    goldilocks::Goldilocks as B,
    private_training::{
        fp32_graph::{Graph, NativeUnary, Node, Op},
        tiny_transformer_layout::{self as layout, Shape},
    },
};
fn graph(sign: u32, optimized: bool, wrapped: bool, reversed: bool) -> Graph {
    let mut g = Graph::new(1);
    let mut unit = g.constant(sign);
    if wrapped {
        unit = g.bf16_cast(unit);
        unit = g.flush(unit);
    }
    let (a, b) = if reversed { (unit, 0) } else { (0, unit) };
    let output = if optimized {
        g.operation_simplified(Op::Mul, a, Some(b), None)
    } else {
        g.operation(Op::Mul, a, Some(b), None)
    };
    g.outputs = vec![output];
    g
}
fn finite_cases() -> Vec<u32> {
    let mut words = vec![
        0,
        0x8000_0000,
        1,
        0x8000_0001,
        0x007f_ffff,
        0x807f_ffff,
        0x0080_0000,
        0x8080_0000,
        0x3f80_0000,
        0xbf80_0000,
        0x7f7f_ffff,
        0xff7f_ffff,
    ];
    let mut random = 0x7920_2611u32;
    for exponent in 0..255u32 {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        words.push((exponent << 23) | (random & 0x007f_ffff) | (random & 0x8000_0000));
    }
    words
}
#[test]
fn exact_unit_products_match_rounded_reference_on_all_exponents_and_signs() {
    for sign in [0x3f80_0000, 0xbf80_0000] {
        for wrapped in [false, true] {
            for reversed in [false, true] {
                let g = graph(sign, true, wrapped, reversed);
                let original = graph(sign, false, wrapped, reversed);
                let mut program = None;
                for input in finite_cases() {
                    let want = original.eval(&[input]).unwrap()[original.outputs[0]];
                    assert_eq!(g.eval(&[input]).unwrap()[g.outputs[0]], want);
                    let compiled = g.compile(&[input]).unwrap();
                    compiled.circuit.check().unwrap();
                    if let Some(ref p) = program {
                        assert_eq!(&compiled.circuit.program, p);
                    } else {
                        program = Some(compiled.circuit.program.clone());
                    }
                }
            }
        }
    }
}
#[test]
fn negation_output_and_unit_alias_keep_finite_domain_constraints() {
    for sign in [0x3f80_0000, 0xbf80_0000] {
        let g = graph(sign, true, false, false);
        for nonfinite in [0x7f80_0000, 0xff80_0000, 0x7fc0_0000, 0xff80_0001] {
            assert!(g.eval(&[nonfinite]).is_err());
            let mut compiled = g.compile(&[1f32.to_bits()]).unwrap();
            let word = &compiled.input_words[0];
            compiled.circuit.witness[word.raw] = B::from(nonfinite);
            for (i, &wire) in word.bits.iter().enumerate() {
                compiled.circuit.witness[wire] = B::from((nonfinite >> i) & 1);
            }
            assert!(compiled.circuit.check().is_err());
        }
    }
    let g = graph(0xbf80_0000, true, false, false);
    for input in [0, 0x8000_0000, 1, 0x807f_ffff, 0x3f80_0000] {
        let good = g.compile(&[input]).unwrap();
        good.circuit.check().unwrap();
        let mut bad = good.circuit.clone();
        bad.witness[good.output_words[0].raw] += B::one();
        assert!(bad.check().is_err());
        let mut bad = good.circuit.clone();
        let altered = (input ^ 0x8000_0000) ^ 1;
        let word = &good.output_words[0];
        bad.witness[word.raw] = B::from(altered);
        for (i, &wire) in word.bits.iter().enumerate() {
            bad.witness[wire] = B::from((altered >> i) & 1);
        }
        assert!(bad.check().is_err());
    }
}
#[test]
fn exact_nodes_are_opt_in_versioned_and_conservatively_costed() {
    let old = graph(0xbf80_0000, false, false, false);
    let new = graph(0xbf80_0000, true, false, false);
    assert!(matches!(
        old.nodes[*old.outputs.first().unwrap()],
        Node::Operation { op: Op::Mul, .. }
    ));
    assert!(matches!(
        new.nodes[*new.outputs.first().unwrap()],
        Node::NativeUnary {
            op: NativeUnary::Negate,
            ..
        }
    ));
    assert_ne!(old.digest().unwrap(), new.digest().unwrap());
    let compiled = new.compile(&[0x8000_0001]).unwrap();
    let estimated = new
        .nodes
        .iter()
        .map(|&n| layout::node_cost(n))
        .fold(layout::BASE_COST, Shape::plus);
    assert!(estimated.bounds(Shape::of(&compiled.circuit.program)));
    let mut dynamic = Graph::new(2);
    let out = dynamic.operation_simplified(Op::Mul, 0, Some(1), None);
    dynamic.outputs = vec![out];
    assert!(matches!(
        dynamic.nodes[out],
        Node::Operation { op: Op::Mul, .. }
    ));
    let sub = new.subgraph(&new.outputs).unwrap();
    assert_eq!(
        sub.graph.eval(&[1]).unwrap()[sub.graph.outputs[0]],
        0x8000_0001
    );
}
