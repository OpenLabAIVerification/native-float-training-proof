//! Native arithmetic differential checks; no cryptographic proof acceptance.
use std::io::Write;
use std::process::{Command, Stdio};
use zkml_reduction::goldilocks::Goldilocks as B;
use zkml_reduction::private_training::{
    fp32_graph::{Graph, Node, Op},
    tiny_transformer_native_math::{LogTail, append_exp, append_log_positive},
};

fn exp_graph() -> Graph {
    let mut g = Graph::new(1);
    let y = append_exp(&mut g, 0).unwrap();
    g.outputs = vec![y];
    g
}
fn log_graph(tail: LogTail) -> Graph {
    let mut g = Graph::new(1);
    let y = append_log_positive(&mut g, 0, tail).unwrap();
    g.outputs = vec![y];
    g
}
fn value(g: &Graph, raw: u32) -> u32 {
    g.eval(&[raw]).unwrap()[g.outputs[0]]
}

#[test]
fn native_math_constrains_domains_and_handles_the_underflow_branch() {
    let exp = exp_graph();
    assert_eq!(value(&exp, 0), 0x3f80_0000);
    assert_eq!(value(&exp, (-100f32).to_bits()), 0);
    assert!(exp.eval(&[16f32.to_bits()]).is_ok());
    assert!(exp.eval(&[16f32.to_bits() + 1]).is_ok());
    // Removing the old x<=16 premise must not remove finite-result admission.
    // The eager final scaling overflows for these native-clamped inputs.
    for raw in [89f32.to_bits(), 100f32.to_bits(), f32::MAX.to_bits()] {
        assert!(exp.eval(&[raw]).is_err(), "overflowing exp {raw:08x}");
    }
    for raw in [f32::INFINITY.to_bits(), f32::NAN.to_bits()] {
        assert!(exp.eval(&[raw]).is_err(), "nonfinite exp {raw:08x}");
    }
    let log = log_graph(LogTail::Separate);
    assert_eq!(value(&log, 1f32.to_bits()), 0);
    for raw in [0, 0x8000_0000, 1, (-1f32).to_bits()] {
        assert!(log.eval(&[raw]).is_err(), "invalid log domain {raw:08x}");
    }
    // This compiles both sides of the select: the inactive power-of-two
    // branch must stay inside its own normal-exponent domain.
    exp.compile(&[(-100f32).to_bits()])
        .unwrap()
        .circuit
        .check()
        .unwrap();
}

#[test]
fn native_exp_above_sixteen_is_constrained_without_the_old_assertion() {
    let graph = exp_graph();
    assert!(
        !graph
            .nodes
            .iter()
            .any(|n| matches!(n, Node::AssertEqual { .. }))
    );
    for x in [f32::from_bits(16f32.to_bits() + 1), 17.0, 32.0, 64.0, 88.0] {
        let expected = value(&graph, x.to_bits());
        assert!(f32::from_bits(expected).is_finite());
        assert!(f32::from_bits(expected) > 0.0);
        let mut compiled = graph.compile(&[x.to_bits()]).unwrap();
        compiled.circuit.check().unwrap();
        let word = &compiled.output_words[0];
        let altered = expected ^ 1;
        compiled.circuit.witness[word.raw] = B::from(altered);
        for (i, &wire) in word.bits.iter().enumerate() {
            compiled.circuit.witness[wire] = B::from((altered >> i) & 1);
        }
        assert!(compiled.circuit.check().is_err(), "unbound exp({x})");
    }
}

#[test]
fn declared_round_then_flush_boundary_is_explicitly_not_native_equivalence() {
    // These exact dyadic products are below minimum normal but round upward
    // to minimum normal before our explicit Flush node. The pinned ARM native
    // scalar probe flushes them to signed zero instead. Preserve this declared
    // relation rather than silently changing it to fit native test output.
    let mut graph = Graph::new(2);
    let a = graph.flush(0);
    let b = graph.flush(1);
    let product = graph.operation(Op::Mul, a, Some(b), None);
    let out = graph.flush(product);
    graph.outputs = vec![out];
    for (a, b, declared, native) in [
        (0x3f7f_ffff, 0x0080_0000, 0x0080_0000, 0),
        (0x3f00_0001, 0x00ff_fffe, 0x0080_0000, 0),
        (0xbf7f_ffff, 0x0080_0000, 0x8080_0000, 0x8000_0000),
        (0x3f80_0000, 0x0080_0000, 0x0080_0000, 0x0080_0000),
    ] {
        assert_eq!(graph.eval(&[a, b]).unwrap()[out], declared);
        let compiled = graph.compile(&[a, b]).unwrap();
        compiled.circuit.check().unwrap();
        assert_eq!(
            compiled.circuit.witness[compiled.output_words[0].raw],
            B::from(declared)
        );
        if a != 0x3f80_0000 {
            assert_ne!(declared, native);
        }
    }
}

#[test]
fn native_math_results_are_constrained_by_the_arithmetic_gates() {
    for graph in [
        exp_graph(),
        log_graph(LogTail::Separate),
        log_graph(LogTail::Fused),
    ] {
        let mut compiled = graph.compile(&[1.25f32.to_bits()]).unwrap();
        compiled.circuit.check().unwrap();
        let output = &compiled.output_words[0];
        let expected = value(&graph, 1.25f32.to_bits());
        let altered = expected ^ 1;
        compiled.circuit.witness[output.raw] = B::from(altered);
        for (i, &wire) in output.bits.iter().enumerate() {
            compiled.circuit.witness[wire] = B::from((altered >> i) & 1);
        }
        assert!(compiled.circuit.check().is_err());
    }
}

/// Run explicitly with MARIN_TINY_NATIVE_MATH_ORACLE pointing at the diagnostic
/// executable linked to unchanged frozen Mach-O objects. This oracle is solely
/// a differential test and is never used to construct or verify the graph.
#[test]
#[ignore = "requires the local pinned arm64 native-object diagnostic executable"]
fn native_math_matches_the_recorded_machine_instructions() {
    let path = std::env::var_os("MARIN_TINY_NATIVE_MATH_ORACLE")
        .expect("set MARIN_TINY_NATIVE_MATH_ORACLE");
    let exp = exp_graph();
    let separate = log_graph(LogTail::Separate);
    let fused = log_graph(LogTail::Fused);
    let mut cases = Vec::new();
    for raw in [
        0,
        0x8000_0000,
        1,
        0x8000_0001,
        0x0080_0000,
        0x8080_0000,
        (-100f32).to_bits(),
        (-87.8f32).to_bits(),
        (-0.5f32).to_bits(),
        0.5f32.to_bits(),
        16f32.to_bits(),
        17f32.to_bits(),
        32f32.to_bits(),
        64f32.to_bits(),
        88f32.to_bits(),
    ] {
        cases.push(('e', 0, raw, value(&exp, raw)));
    }
    // Broad intervals, exponent reconstruction boundaries and neighboring
    // binary32 words exercise rounding and exponent selection independently
    // of the canonical training fixtures.
    for i in 0..513 {
        let x = (-90.0 + 178.0 * i as f64 / 512.0) as f32;
        cases.push(('e', 0, x.to_bits(), value(&exp, x.to_bits())));
    }
    for k in -126..=126 {
        let boundary = ((k as f64 + 0.5) * std::f64::consts::LN_2) as f32;
        for raw in [
            boundary.to_bits().wrapping_sub(1),
            boundary.to_bits(),
            boundary.to_bits().wrapping_add(1),
        ] {
            cases.push(('e', 0, raw, value(&exp, raw)));
        }
    }
    let mut random = 0x7920_2611u32;
    for exponent in 1..255u32 {
        random ^= random << 13;
        random ^= random >> 17;
        random ^= random << 5;
        let raw = (exponent << 23) | (random & 0x007f_ffff);
        for row in 0..4 {
            let graph = if row == 0 { &separate } else { &fused };
            cases.push(('l', row, raw, value(graph, raw)));
        }
    }
    for raw in [
        1f32.to_bits(),
        2f32.to_bits(),
        8f32.to_bits(),
        0x3f35_04f2,
        0x3f35_04f3,
        0x3f35_04f4,
    ] {
        for row in 0..4 {
            let graph = if row == 0 { &separate } else { &fused };
            cases.push(('l', row, raw, value(graph, raw)));
        }
    }
    let request: String = cases
        .iter()
        .map(|(kind, row, raw, _)| format!("{kind} {row} {raw:08x}\n"))
        .collect();
    let mut child = Command::new(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(request.as_bytes()).unwrap());
    let output = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(
        output.status.success(),
        "native oracle failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let actual: Vec<u32> = String::from_utf8(output.stdout)
        .unwrap()
        .lines()
        .map(|s| u32::from_str_radix(s, 16).unwrap())
        .collect();
    assert_eq!(actual.len(), cases.len());
    for ((kind, row, input, expected), actual) in cases.into_iter().zip(actual) {
        assert_eq!(
            actual, expected,
            "native mismatch {kind} row {row}, input {input:08x}"
        );
    }
}
