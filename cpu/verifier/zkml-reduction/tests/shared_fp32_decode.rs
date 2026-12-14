//! Same numerical graphs with explicitly selected compiled FP32 decode reuse.
use ark_ff::{One, PrimeField};
use zkml_reduction::{
    goldilocks::Goldilocks as B,
    private_training::fp32_graph::{Compiled, Fp32Lowering, Graph, Op},
};
fn raw_words(c: &Compiled) -> Vec<u32> {
    c.node_words
        .iter()
        .map(|w| {
            let x = c.circuit.witness[w.raw].into_bigint().0[0];
            assert!(x <= u32::MAX as u64);
            x as u32
        })
        .collect()
}
fn compare(g: &Graph, input: &[u32]) -> (Compiled, Compiled) {
    let old = g.compile(input).unwrap();
    let explicit = g
        .compile_with_lowering(input, Fp32Lowering::IndependentV1)
        .unwrap();
    assert_eq!(old.circuit.program, explicit.circuit.program);
    assert_eq!(old.circuit.witness, explicit.circuit.witness);
    let new = g
        .compile_with_lowering(input, Fp32Lowering::SharedDecodeV1)
        .unwrap();
    old.circuit.check().unwrap();
    new.circuit.check().unwrap();
    assert_eq!(raw_words(&old), raw_words(&new));
    assert_eq!(g.eval(input).unwrap(), raw_words(&new));
    (old, new)
}
fn reuse_graph() -> Graph {
    let mut g = Graph::new(2);
    let add = g.operation(Op::Add, 0, Some(1), None);
    let mul = g.operation(Op::Mul, 0, Some(add), None);
    let last = g.operation(Op::Fma, mul, Some(0), Some(1));
    g.outputs = vec![add, mul, last];
    g
}
#[test]
fn shared_decode_reuses_existing_word_identity_and_reduces_constraints() {
    let g = reuse_graph();
    let (old, new) = compare(&g, &[1.25f32.to_bits(), (-0.75f32).to_bits()]);
    assert!(new.circuit.program.wires < old.circuit.program.wires);
    assert!(new.circuit.program.linear.len() < old.circuit.program.linear.len());
    assert!(new.circuit.program.mul.len() < old.circuit.program.mul.len());
    assert!(new.circuit.program.byte_queries.len() < old.circuit.program.byte_queries.len());
    assert_ne!(new.circuit.program.digest(), old.circuit.program.digest());
    println!(
        "old wires={} linear={} mul={} bytes={}; shared wires={} linear={} mul={} bytes={}",
        old.circuit.program.wires,
        old.circuit.program.linear.len(),
        old.circuit.program.mul.len(),
        old.circuit.program.byte_queries.len(),
        new.circuit.program.wires,
        new.circuit.program.linear.len(),
        new.circuit.program.mul.len(),
        new.circuit.program.byte_queries.len()
    );
}
#[test]
fn shared_decode_topology_does_not_depend_on_equal_private_values() {
    let g = reuse_graph();
    let (_, equal) = compare(&g, &[1f32.to_bits(), 1f32.to_bits()]);
    let (_, different) = compare(&g, &[2f32.to_bits(), 3f32.to_bits()]);
    let (_, zeros) = compare(&g, &[0, 0x8000_0000]);
    assert_eq!(equal.circuit.program, different.circuit.program);
    assert_eq!(equal.circuit.program, zeros.circuit.program);
    assert_ne!(equal.input_words[0].raw, equal.input_words[1].raw);
    assert_eq!(equal.input_words, different.input_words);
    assert_eq!(equal.output_words, different.output_words);
}
#[test]
fn shared_decode_retains_finite_domains_signed_zeros_subnormals_and_virtual_maxfinite() {
    let mut g = Graph::new(1);
    let nz = g.constant(0x8000_0000);
    let one = g.constant(1f32.to_bits());
    let half = g.constant(0.5f32.to_bits());
    let a = g.operation(Op::Add, 0, Some(nz), None);
    let b = g.operation(Op::Mul, a, Some(one), None);
    let c = g.operation(Op::Fma, b, Some(half), Some(nz));
    let d = g.flush(c);
    let e = g.bf16_cast(c);
    let f = g.operation(Op::Add, e, Some(d), None);
    g.outputs = vec![a, b, c, d, e, f];
    // f can overflow for the largest inputs, so compare refusal as well as values.
    let mut cases = vec![
        0,
        0x8000_0000,
        1,
        0x8000_0001,
        0x007f_ffff,
        0x807f_ffff,
        0x0080_0000,
        0x8080_0000,
        0x7f7f_ffff,
        0xff7f_ffff,
    ];
    for exponent in 0..255u32 {
        cases.push(
            (exponent << 23)
                | ((exponent * 7919) & 0x007f_ffff)
                | if exponent & 1 == 0 { 0 } else { 0x8000_0000 },
        );
    }
    for raw in cases {
        match g.eval(&[raw]) {
            Ok(_) => {
                compare(&g, &[raw]);
            }
            Err(_) => {
                assert!(g.compile(&[raw]).is_err());
                assert!(
                    g.compile_with_lowering(&[raw], Fp32Lowering::SharedDecodeV1)
                        .is_err()
                );
            }
        }
    }
    // Force virtual successor2^128 in the legacy midpoint interval without a
    // later overflow, then use the ordinary maxfinite output as a cached operand.
    let mut h = Graph::new(1);
    let zero = h.constant(0);
    let one = h.constant(1f32.to_bits());
    let a = h.operation(Op::Add, 0, Some(zero), None);
    let b = h.operation(Op::Mul, a, Some(one), None);
    h.outputs = vec![a, b];
    compare(&h, &[0x7f7f_ffff]);
    for raw in [0x7f80_0000, 0xff80_0000, 0x7fc0_0001] {
        assert!(h.compile(&[raw]).is_err());
        assert!(
            h.compile_with_lowering(&[raw], Fp32Lowering::SharedDecodeV1)
                .is_err()
        );
    }
}
#[test]
fn shared_decode_preserves_fused_rounding_and_explicit_cast_boundaries() {
    let mut g = Graph::new(3);
    let mul = g.operation(Op::Mul, 0, Some(1), None);
    let separate = g.operation(Op::Add, mul, Some(2), None);
    let fused = g.operation(Op::Fma, 0, Some(1), Some(2));
    let rounded = g.bf16_cast(fused);
    let flushed = g.flush(fused);
    g.outputs = vec![separate, fused, rounded, flushed];
    let (_, new) = compare(&g, &[0x3f80_0001, 0x3f7f_fffe, 0xbf80_0000]);
    let values = raw_words(&new);
    assert_ne!(values[separate], values[fused]);
}
#[test]
fn shared_decode_rejects_altered_inputs_outputs_bits_and_nonfinite_words() {
    let g = reuse_graph();
    let (_, c) = compare(&g, &[1.25f32.to_bits(), 0.5f32.to_bits()]);
    for wire in [
        c.input_words[0].raw,
        c.input_words[0].bits[0],
        c.output_words[0].raw,
        c.output_words[1].bits[31],
    ] {
        let mut bad = c.circuit.clone();
        bad.witness[wire] += B::one();
        assert!(bad.check().is_err(), "unbound shared wire {wire}");
    }
    let mut bad = c.circuit.clone();
    let w = &c.input_words[0];
    let raw = 0x7f80_0000u32;
    bad.witness[w.raw] = B::from(raw);
    for (i, &bit) in w.bits.iter().enumerate() {
        bad.witness[bit] = B::from((raw >> i) & 1);
    }
    assert!(bad.check().is_err());
    let mut bad = c.circuit.clone();
    bad.witness[c.input_words[0].bits[0]] = B::from(2u32);
    assert!(bad.check().is_err());
}
#[test]
fn shared_decode_keeps_division_and_sqrt_domain_checks() {
    let mut g = Graph::new(2);
    let d = g.operation(Op::Div, 0, Some(1), None);
    let s = g.operation(Op::Sqrt, d, None, None);
    let last = g.operation(Op::Mul, s, Some(s), None);
    g.outputs = vec![d, s, last];
    compare(&g, &[2f32.to_bits(), 3f32.to_bits()]);
    compare(&g, &[0x8000_0000, 1f32.to_bits()]);
    for input in [
        [0, 0],
        [1f32.to_bits(), 0],
        [(-1f32).to_bits(), 1f32.to_bits()],
    ] {
        assert!(g.compile(&input).is_err());
        assert!(
            g.compile_with_lowering(&input, Fp32Lowering::SharedDecodeV1)
                .is_err()
        );
    }
}
