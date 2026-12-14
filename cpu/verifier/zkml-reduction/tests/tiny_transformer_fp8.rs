//! Exact standard FP8 conversion tests against the pinned CPU dtype reference.
use ark_ff::One;
use sha2::{Digest, Sha256};
use zkml_reduction::{
    adamw_ssa::WordWires,
    goldilocks::Goldilocks as B,
    private_training::{
        arithmetic::Circuit,
        fp32_graph::{Graph, Node, Op},
        tiny_transformer_fp8::{
            self as fp8,
            Fp8Format::{E4M3Fn, E5M2},
        },
    },
};

fn raw_word(c: &mut Circuit, raw: u32) -> WordWires {
    let value = c.alloc(B::from(raw));
    let bits = std::array::from_fn(|shift| {
        let bit = c.alloc(B::from(raw >> shift & 1));
        c.assert_product(
            vec![(bit, B::one())],
            vec![(bit, B::one()), (0, -B::one())],
            vec![],
        );
        bit
    });
    let mut equation = vec![(value, -B::one())];
    equation.extend(
        bits.iter()
            .enumerate()
            .map(|(shift, &bit)| (bit, B::from(1u64 << shift))),
    );
    c.assert_zero(equation);
    WordWires { raw: value, bits }
}
fn cast(format: fp8::Fp8Format, raw: u32, expected: u32) -> (Circuit, WordWires, WordWires) {
    let mut circuit = Circuit::new();
    let input = raw_word(&mut circuit, raw);
    let output = fp8::append_cast(&mut circuit, &input, format, raw, expected).unwrap();
    (circuit, input, output)
}

#[test]
fn every_bf16_encoding_matches_pinned_ml_dtypes_standard_saturating_conversion() {
    // Generated with pinned NumPy2.3.5/ml_dtypes0.5.4: enumerate raw16=0..65535,
    // expand to FP32, np.clip(x,-finfo(format).max,+max).astype(format).view(u8).
    // Nonfinite FP32 inputs are replaced by sentinel255 after conversion.
    // The digest binds every ordered conversion, including all finite values,
    // FP8 subnormals, signed zeros, saturation, and the rejected nonfinite words.
    for (format, expected) in [
        (
            E4M3Fn,
            "214a1ee6302149302746b790079c970a603ae59656bd1ee4cff108095c8a6736",
        ),
        (
            E5M2,
            "0c6619d63f8442fb0039db268432aa3a6431d46197563b9802e0a9e90f3205c0",
        ),
    ] {
        let codes = (0..=u16::MAX)
            .map(|raw| fp8::code_hint(format, u32::from(raw) << 16).unwrap_or(255))
            .collect::<Vec<_>>();
        let observed = Sha256::digest(codes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        assert_eq!(observed, expected, "{format:?}");
    }
}

#[test]
fn all_finite_codepoints_and_every_exact_midpoint_neighbor_obey_rne_and_signed_zero() {
    for format in [E4M3Fn, E5M2] {
        for magnitude in 0..=format.maximum_code() {
            for sign in [0u8, 128] {
                let code = magnitude | sign;
                let raw = fp8::decode_bits(format, code).unwrap();
                assert_eq!(fp8::code_hint(format, raw).unwrap(), code);
                assert_eq!(raw & 0xffff, 0, "all FP8 expansions are exact BF16");
                cast(format, raw, raw).0.check().unwrap();
            }
            if magnitude == format.maximum_code() {
                continue;
            }
            let low = f32::from_bits(fp8::decode_bits(format, magnitude).unwrap());
            let high = f32::from_bits(fp8::decode_bits(format, magnitude + 1).unwrap());
            // These public adjacent FP8 dyadics and their midpoint are exact
            // FP32 operations; no private floating host value is trusted.
            let midpoint = ((low + high) * 0.5).to_bits();
            let even = if magnitude & 1 == 0 {
                magnitude
            } else {
                magnitude + 1
            };
            for sign in [0u8, 128] {
                for (raw, expected) in [
                    (midpoint - 1, magnitude),
                    (midpoint, even),
                    (midpoint + 1, magnitude + 1),
                ] {
                    let raw = raw | (u32::from(sign) << 24);
                    assert_eq!(fp8::code_hint(format, raw).unwrap(), expected | sign);
                    if magnitude % 13 == 0 {
                        let output = fp8::decode_bits(format, expected | sign).unwrap();
                        cast(format, raw, output).0.check().unwrap();
                        let wrong = fp8::decode_bits(
                            format,
                            (if expected == magnitude {
                                magnitude + 1
                            } else {
                                magnitude
                            }) | sign,
                        )
                        .unwrap();
                        assert!(cast(format, raw, wrong).0.check().is_err());
                    }
                }
            }
        }
        for raw in [0u32, 1, 0x007f_ffff] {
            assert_eq!(fp8::cast_hint(format, raw).unwrap(), 0);
            assert_eq!(
                fp8::cast_hint(format, raw | 0x8000_0000).unwrap(),
                0x8000_0000
            );
        }
    }
}

#[test]
fn native_clip_saturates_finite_overflow_but_nonfinite_inputs_fail_real_gates() {
    for format in [E4M3Fn, E5M2] {
        for sign in [0, 0x8000_0000] {
            for raw in [
                format.maximum_bits(),
                format.maximum_bits() + 1,
                0x7f7f_ffff,
            ] {
                let raw = raw | sign;
                let expected = format.maximum_bits() | sign;
                assert_eq!(fp8::cast_hint(format, raw).unwrap(), expected);
                cast(format, raw, expected).0.check().unwrap();
            }
            for raw in [0x7f80_0000, 0x7fc0_0000, 0x7fff_ffff] {
                assert!(fp8::cast_hint(format, raw | sign).is_err());
                assert!(cast(format, raw | sign, format.maximum_bits() | sign)
                    .0
                    .check()
                    .is_err());
            }
        }
    }
    assert_eq!(fp8::decode_bits(E4M3Fn, 126).unwrap(), 448f32.to_bits());
    assert_eq!(fp8::decode_bits(E5M2, 123).unwrap(), 57344f32.to_bits());
    for code in [127, 255] {
        assert!(fp8::decode_bits(E4M3Fn, code).is_err());
    }
    for code in [124, 125, 126, 127, 252, 253, 254, 255] {
        assert!(fp8::decode_bits(E5M2, code).is_err());
    }
}

#[test]
fn every_allocated_cast_wire_is_bound_and_programs_are_independent_of_private_hints() {
    for format in [E4M3Fn, E5M2] {
        let raw = (-1.0625f32).to_bits();
        let (circuit, input, output) = cast(format, raw, fp8::cast_hint(format, raw).unwrap());
        circuit.check().unwrap();
        assert!(!circuit.program.byte_queries.is_empty());
        for wire in 0..circuit.witness.len() {
            let mut altered = circuit.clone();
            altered.witness[wire] += B::one();
            assert!(altered.check().is_err(), "{format:?}: unbound wire {wire}");
        }
        assert_eq!(circuit.program, cast(format, 0, 0).0.program);
        assert_eq!(
            circuit.program,
            cast(format, 0x7f7f_ffff, format.maximum_bits()).0.program
        );
        assert_eq!(circuit.program, cast(format, raw, 0).0.program);
        let mut bad = circuit.clone();
        bad.witness[output.raw] += B::one();
        assert!(bad.check().is_err());
        let other = raw_word(&mut bad, 0);
        let forged = WordWires {
            raw: input.raw,
            bits: other.bits,
        };
        fp8::append_cast(&mut bad, &forged, format, 0, 0).unwrap();
        assert!(bad.check().is_err());
    }
}

#[test]
fn optimized_cpu_recipe_keeps_reciprocal_multiply_bf16_and_positive_scale_obligations() {
    for (format, input, scale, expected) in [
        (E4M3Fn, 1.0625f32, 1.0f32, 1.0625f32),
        (E4M3Fn, 448.0, 0.5, 448.0),
        (E5M2, -65536.0, 1.0, -57344.0),
        (E5M2, 0.25, 2.0, 0.125),
    ] {
        let mut graph = Graph::new(2);
        let ready = fp8::append_scaled_input(&mut graph, 0, 1, format);
        graph.outputs = vec![ready];
        let values = graph.eval(&[input.to_bits(), scale.to_bits()]).unwrap();
        assert_eq!(values[ready], expected.to_bits());
        assert_eq!(
            graph
                .nodes
                .iter()
                .filter(|node| matches!(node, Node::Operation { op: Op::Div, .. }))
                .count(),
            1
        );
        assert_eq!(
            graph
                .nodes
                .iter()
                .filter(|node| matches!(node, Node::Operation { op: Op::Mul, .. }))
                .count(),
            1
        );
        let compiled = graph.compile(&[input.to_bits(), scale.to_bits()]).unwrap();
        compiled.circuit.check().unwrap();
        let pruned = graph.subgraph(&[ready]).unwrap();
        assert!(pruned
            .graph
            .nodes
            .iter()
            .any(|node| matches!(node, Node::AssertEqual { .. })));
        for bad_scale in [0, 0x8000_0000, (-1f32).to_bits(), 1u32] {
            assert!(graph.eval(&[input.to_bits(), bad_scale]).is_err());
            assert!(pruned.graph.eval(&[input.to_bits(), bad_scale]).is_err());
        }
    }
}

#[test]
fn graph_fp8_nodes_are_versioned_remappable_and_bind_quantized_outputs() {
    for format in [E4M3Fn, E5M2] {
        let mut graph = Graph::new(2);
        let output = fp8::append_quantize(&mut graph, 0, 1, format);
        graph.outputs = vec![output];
        let values = graph.eval(&[1.0625f32.to_bits(), 1f32.to_bits()]).unwrap();
        assert_eq!(
            values[output],
            fp8::cast_hint(format, 1.0625f32.to_bits()).unwrap()
        );
        let compiled = graph
            .compile(&[1.0625f32.to_bits(), 1f32.to_bits()])
            .unwrap();
        compiled.circuit.check().unwrap();
        let mut altered = compiled.circuit.clone();
        altered.witness[compiled.output_words[0].raw] += B::one();
        assert!(altered.check().is_err());
        let subgraph = graph.subgraph(&[output]).unwrap();
        assert_eq!(
            subgraph
                .graph
                .eval(&[1.0625f32.to_bits(), 1f32.to_bits()])
                .unwrap()
                .last(),
            Some(&values[output])
        );
        let other = if format == E4M3Fn { E5M2 } else { E4M3Fn };
        let mut changed = graph.clone();
        changed.nodes[output] = Node::Fp8Cast {
            a: graph.nodes[output].dependencies()[0],
            format: other,
        };
        assert_ne!(graph.digest().unwrap(), changed.digest().unwrap());
    }
}

fn scalar_and_batched_quantizers(format: fp8::Fp8Format, count: usize) -> (Graph, Graph) {
    let mut scalar = Graph::new(count + 1);
    scalar.outputs = (0..count)
        .map(|input| fp8::append_quantize(&mut scalar, input, count, format))
        .collect();
    let mut batched = Graph::new(count + 1);
    batched.outputs =
        fp8::append_quantize_batch(&mut batched, &(0..count).collect::<Vec<_>>(), count, format)
            .unwrap();
    (scalar, batched)
}

#[test]
fn shared_quantizer_setup_matches_scalar_rounding_signed_zero_and_admission() {
    for format in [E4M3Fn, E5M2] {
        let inputs = [
            0,
            0x8000_0000,
            1,
            0x007f_ffff,
            0x0080_0000,
            1.0625f32.to_bits(),
            (-1.0625f32).to_bits(),
            format.maximum_bits(),
            format.maximum_bits() | 0x8000_0000,
            0x7f7f_ffff,
        ];
        let (scalar, batched) = scalar_and_batched_quantizers(format, inputs.len());
        for scale in [
            0,
            0x8000_0000,
            1,
            0x007f_ffff,
            0x0080_0000,
            (-1f32).to_bits(),
            0.5f32.to_bits(),
            1f32.to_bits(),
            2f32.to_bits(),
            0x7f00_0000,
            0x7f7f_ffff,
            0x7f80_0000,
            0x7fc0_0000,
        ] {
            // A largest-finite input rounds to nonfinite BF16, so exercise it
            // separately from the otherwise admitted vectors as well.
            for use_maximum in [false, true] {
                let mut words = inputs.to_vec();
                if !use_maximum {
                    *words.last_mut().unwrap() = (-0.25f32).to_bits();
                }
                words.push(scale);
                let old = scalar.eval(&words);
                let new = batched.eval(&words);
                assert_eq!(old.is_ok(), new.is_ok(), "{format:?}, scale {scale:08x}");
                if let (Ok(old), Ok(new)) = (old, new) {
                    assert_eq!(
                        scalar.outputs.iter().map(|&id| old[id]).collect::<Vec<_>>(),
                        batched
                            .outputs
                            .iter()
                            .map(|&id| new[id])
                            .collect::<Vec<_>>(),
                        "{format:?}, scale {scale:08x}"
                    );
                }
            }
        }
    }
}

#[test]
fn shared_quantizer_setup_has_one_reciprocal_and_guards_every_extracted_output() {
    let count = 4;
    let (scalar, batched) = scalar_and_batched_quantizers(E4M3Fn, count);
    let divisions = |graph: &Graph| {
        graph
            .nodes
            .iter()
            .filter(|node| matches!(node, Node::Operation { op: Op::Div, .. }))
            .count()
    };
    assert_eq!(divisions(&scalar), count);
    assert_eq!(divisions(&batched), 1);
    // Nine shared scale-setup nodes plus two identical clipping constants.
    assert_eq!(scalar.nodes.len() - batched.nodes.len(), 11 * (count - 1));
    for (input, &output) in batched.outputs.iter().enumerate() {
        let subgraph = batched.subgraph(&[output]).unwrap();
        assert_eq!(subgraph.input_indices, vec![input, count]);
        assert_eq!(
            subgraph
                .graph
                .nodes
                .iter()
                .filter(|node| matches!(node, Node::AssertEqual { .. }))
                .count(),
            1
        );
        for invalid in [0, 0x8000_0000, 1, (-1f32).to_bits(), 0x7f80_0000] {
            let mut words = vec![1f32.to_bits(); count + 1];
            words[count] = invalid;
            assert!(subgraph
                .graph
                .eval(&subgraph.project_inputs(&words).unwrap())
                .is_err());
        }
        let words = vec![1f32.to_bits(); count + 1];
        let mut compiled = subgraph
            .graph
            .compile(&subgraph.project_inputs(&words).unwrap())
            .unwrap();
        compiled.circuit.check().unwrap();
        compiled.circuit.witness[compiled.output_words[0].raw] += B::one();
        assert!(compiled.circuit.check().is_err());
    }
}

#[test]
fn shared_quantizer_setup_is_hint_independent_and_empty_batches_add_no_nodes() {
    let (_, batched) = scalar_and_batched_quantizers(E5M2, 2);
    let first = batched
        .compile(&[1f32.to_bits(), (-0.25f32).to_bits(), 1f32.to_bits()])
        .unwrap();
    let second = batched
        .compile(&[0x8000_0000, 57344f32.to_bits(), 2f32.to_bits()])
        .unwrap();
    first.circuit.check().unwrap();
    second.circuit.check().unwrap();
    assert_eq!(first.circuit.program, second.circuit.program);
    assert_ne!(first.circuit.witness, second.circuit.witness);

    let mut graph = Graph::new(1);
    let original = graph.nodes.len();
    assert!(
        fp8::append_quantize_batch(&mut graph, &[], usize::MAX, E4M3Fn)
            .unwrap()
            .is_empty()
    );
    assert_eq!(graph.nodes.len(), original);
    assert!(fp8::append_quantize_batch(&mut graph, &[0], 1, E4M3Fn).is_err());
    assert_eq!(graph.nodes.len(), original);
}

#[test]
fn shared_quantizer_reuses_only_an_existing_bf16_cast_and_retains_its_domain() {
    for format in [E4M3Fn, E5M2] {
        let mut scalar = Graph::new(3);
        let old_inputs = [scalar.bf16_cast(0), scalar.bf16_cast(1)];
        scalar.outputs = old_inputs
            .iter()
            .map(|&input| fp8::append_quantize(&mut scalar, input, 2, format))
            .collect();
        let mut batched = Graph::new(3);
        let new_inputs = [batched.bf16_cast(0), batched.bf16_cast(1)];
        batched.outputs = fp8::append_quantize_batch(&mut batched, &new_inputs, 2, format).unwrap();
        assert_eq!(scalar.nodes.len() - batched.nodes.len(), 11 + 2);
        for input in [
            0,
            0x8000_0000,
            1,
            0x007f_ffff,
            0x0080_0000,
            1.0625f32.to_bits(),
            0x7f7f_ffff,
            0x7f80_0000,
            0x7fc0_0000,
        ] {
            let words = [input, input ^ 0x8000_0000, 1f32.to_bits()];
            let old = scalar.eval(&words);
            let new = batched.eval(&words);
            assert_eq!(old.is_ok(), new.is_ok());
            if let (Ok(old), Ok(new)) = (old, new) {
                assert_eq!(
                    scalar.outputs.iter().map(|&id| old[id]).collect::<Vec<_>>(),
                    batched
                        .outputs
                        .iter()
                        .map(|&id| new[id])
                        .collect::<Vec<_>>()
                );
            }
            for &output in &batched.outputs {
                let pruned = batched.subgraph(&[output]).unwrap();
                assert_eq!(
                    pruned
                        .graph
                        .eval(&pruned.project_inputs(&words).unwrap())
                        .is_ok(),
                    batched.eval(&words).is_ok()
                );
            }
        }
    }
}
