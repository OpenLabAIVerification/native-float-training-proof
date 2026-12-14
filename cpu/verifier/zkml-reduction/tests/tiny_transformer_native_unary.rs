//! Constraints for instruction-level helpers, not a transformer proof.
use ark_ff::One;
use zkml_reduction::{
    goldilocks::Goldilocks as B,
    private_training::fp32_graph::{Graph, NativeUnary, native_unary_hint},
};

#[test]
fn flush_preserves_zero_sign_and_rejects_changed_magnitudes_with_real_gates() {
    let mut graph = Graph::new(1);
    let out = graph.flush(0);
    graph.outputs = vec![out];
    let mut expected_program = None;
    for (raw, expected) in [
        (0, 0),
        (0x80000000, 0x80000000),
        (1, 0),
        (0x807fffff, 0x80000000),
        (0x00800000, 0x00800000),
        (0xbf800000, 0xbf800000),
    ] {
        let values = graph.eval(&[raw]).unwrap();
        assert_eq!(values[out], expected);
        let compiled = graph.compile(&[raw]).unwrap();
        compiled.circuit.check().unwrap();
        if let Some(ref p) = expected_program {
            assert_eq!(&compiled.circuit.program, p);
        } else {
            expected_program = Some(compiled.circuit.program.clone());
        }
        let mut bad = compiled.circuit.clone();
        bad.witness[compiled.output_words[0].raw] += B::one();
        assert!(bad.check().is_err());
        let mut bad = compiled.circuit.clone();
        bad.witness[compiled.output_words[0].bits[31]] += B::one();
        assert!(bad.check().is_err());
    }
}

#[test]
fn bounded_floor_checks_integrality_and_both_interval_endpoints() {
    let mut graph = Graph::new(1);
    let out = graph.native_unary(NativeUnary::FloorSmall, 0);
    graph.outputs = vec![out];
    let mut expected_program = None;
    for (input, expected) in [
        (-128.0f32, -128.0f32),
        (-127.1, -128.0),
        (-1.5, -2.0),
        (-0.1, -1.0),
        (0.0, 0.0),
        (0.1, 0.0),
        (0.999, 0.0),
        (1.0, 1.0),
        (128.5, 128.0),
    ] {
        assert_eq!(
            native_unary_hint(NativeUnary::FloorSmall, input.to_bits()).unwrap(),
            expected.to_bits()
        );
        let compiled = graph.compile(&[input.to_bits()]).unwrap();
        compiled.circuit.check().unwrap();
        assert_eq!(
            graph.eval(&[input.to_bits()]).unwrap()[out],
            expected.to_bits()
        );
        if let Some(ref p) = expected_program {
            assert_eq!(&compiled.circuit.program, p);
        } else {
            expected_program = Some(compiled.circuit.program.clone());
        }
        let mut bad = compiled.circuit.clone();
        bad.witness[compiled.output_words[0].raw] += B::one();
        assert!(bad.check().is_err());
    }
    for raw in [
        (-0.0f32).to_bits(),
        (-128.25f32).to_bits(),
        129f32.to_bits(),
        f32::INFINITY.to_bits(),
        f32::NAN.to_bits(),
    ] {
        assert!(graph.eval(&[raw]).is_err());
    }
}

#[test]
fn exponent_and_mantissa_are_linked_to_input_bits_not_host_hints() {
    for op in [NativeUnary::MantissaHalf, NativeUnary::ExponentAsFloat] {
        let mut graph = Graph::new(1);
        let out = graph.native_unary(op, 0);
        graph.outputs = vec![out];
        let mut expected_program = None;
        for raw in [
            0u32, 1, 0x00800000, 0x3f000000, 0x3f800000, 0x40000000, 0x7f7fffff, 0xbf812345,
        ] {
            let expected = match op {
                NativeUnary::MantissaHalf => 0x3f000000 | (raw & 0x7fffff),
                NativeUnary::ExponentAsFloat => {
                    ((((raw >> 23) & 255) as i32 - 127) as f32).to_bits()
                }
                _ => unreachable!(),
            };
            assert_eq!(graph.eval(&[raw]).unwrap()[out], expected);
            let compiled = graph.compile(&[raw]).unwrap();
            compiled.circuit.check().unwrap();
            if let Some(ref p) = expected_program {
                assert_eq!(&compiled.circuit.program, p);
            } else {
                expected_program = Some(compiled.circuit.program.clone());
            }
            let mut bad = compiled.circuit.clone();
            bad.witness[compiled.output_words[0].raw] += B::one();
            assert!(bad.check().is_err());
        }
    }
}

#[test]
fn new_helpers_have_distinct_digests_and_survive_subgraph_remapping() {
    let mut ids = std::collections::HashSet::new();
    for op in [
        NativeUnary::FloorSmall,
        NativeUnary::MantissaHalf,
        NativeUnary::ExponentAsFloat,
    ] {
        let mut g = Graph::new(2);
        let out = g.native_unary(op, 1);
        g.outputs = vec![out];
        assert!(ids.insert(g.digest().unwrap()));
        let sub = g.subgraph(&[out]).unwrap();
        assert_eq!(sub.input_indices, vec![1]);
        let vals = sub.graph.eval(&[1.5f32.to_bits()]).unwrap();
        assert_eq!(
            vals[*sub.graph.outputs.first().unwrap()],
            g.eval(&[0, 1.5f32.to_bits()]).unwrap()[out]
        );
    }
}
