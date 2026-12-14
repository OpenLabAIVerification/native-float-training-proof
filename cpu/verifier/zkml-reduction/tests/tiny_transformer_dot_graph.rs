//! Local native correspondence and arithmetic-gate checks, not proof acceptance.
use std::io::Write;
use std::process::{Command, Stdio};
use zkml_reduction::goldilocks::Goldilocks as B;
use zkml_reduction::private_training::{
    fp32_graph::Graph,
    tiny_transformer_dot_graph::{append, append_raw_head_gradient, YnnProfile},
};
fn graph(profile: YnnProfile) -> Graph {
    let (m, n, k) = profile.dimensions();
    let mut g = Graph::new(m * k + k * n);
    let lhs: Vec<_> = (0..m * k).collect();
    let rhs: Vec<_> = (m * k..m * k + k * n).collect();
    g.outputs = append(&mut g, &lhs, &rhs, profile).unwrap();
    g
}
#[test]
fn profiles_cover_only_the_33_approved_ynn_fusions() {
    for i in 0..33 {
        let profile = YnnProfile::for_fusion(i).unwrap();
        assert_eq!(profile.fusion_index(), i);
        let g = graph(profile);
        g.validate().unwrap();
        let (_, n, k) = profile.dimensions();
        let values = g.eval(&vec![1f32.to_bits(); g.input_len]).unwrap();
        assert!(g
            .outputs
            .iter()
            .all(|&id| values[id] == (k as f32).to_bits()));
        assert_eq!(g.outputs.len() % n, 0);
    }
    assert!(YnnProfile::for_fusion(33).is_none());
    assert!(YnnProfile::for_fusion(78).is_none());
    let profile = YnnProfile::for_fusion(23).unwrap();
    let mut g = Graph::new(1);
    assert!(append(&mut g, &[0], &[0], profile).is_err());
}
#[test]
fn dot_outputs_are_constrained_and_not_a_final_unrounded_sum() {
    let profile = YnnProfile::for_fusion(10).unwrap(); // M4 N8 K4
    let (m, n, k) = profile.dimensions();
    let g = graph(profile);
    let mut input = vec![1f32.to_bits(); g.input_len];
    // Sequential FMA yields one: rounding the first half-ulp at one happens
    // before the second half-ulp arrives. A single final rounding differs.
    for row in 0..m {
        for i in 0..k {
            input[row * k + i] = [
                1f32.to_bits(),
                (2f32.powi(-24)).to_bits(),
                (2f32.powi(-24)).to_bits(),
                0,
            ][i];
        }
    }
    let values = g.eval(&input).unwrap();
    assert_eq!(values[g.outputs[0]], 1f32.to_bits());
    assert_ne!(
        values[g.outputs[0]],
        ((1.0f64 + 2f64.powi(-23)) as f32).to_bits()
    );
    let mut compiled = g.compile(&input).unwrap();
    compiled.circuit.check().unwrap();
    let out = &compiled.output_words[0];
    let altered = values[g.outputs[0]] ^ 1;
    compiled.circuit.witness[out.raw] = B::from(altered);
    for (i, &wire) in out.bits.iter().enumerate() {
        compiled.circuit.witness[wire] = B::from((altered >> i) & 1);
    }
    assert!(compiled.circuit.check().is_err());
    assert_eq!(n, 8);
}
/// The executable queries the unchanged pinned runtime selector and directly
/// invokes its selected original microkernel. It is test-only and contributes
/// no witness values, lookup tables or proof acceptance rules.
#[test]
#[ignore = "requires the local pinned arm64 YNN diagnostic executable"]
fn dots_match_the_original_runtime_microkernels() {
    let oracle =
        std::env::var_os("MARIN_TINY_NATIVE_DOT_ORACLE").expect("set MARIN_TINY_NATIVE_DOT_ORACLE");
    let mut cases = Vec::new();
    let mut state = 0x792d_07f0u32;
    for fusion in [0, 3, 4, 6, 8, 10, 13, 15, 16] {
        let profile = YnnProfile::for_fusion(fusion).unwrap();
        let g = graph(profile);
        for case in 0..4 {
            let mut input = Vec::new();
            for index in 0..g.input_len {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                let raw = match case {
                    0 => 1f32.to_bits(),
                    1 => (state & 0x807f_ffff) | ((124 + (state % 7)) << 23),
                    2 => [0x0080_0000, 0x8080_0000, 0x3f00_0000, 0xbf00_0000][index % 4],
                    _ => [0, 0x8000_0000, 1, 0x8000_0001, 0x3f80_0001, 0xbf7f_fffe][index % 6],
                };
                input.push(raw);
            }
            let values = g.eval(&input).unwrap();
            let expected: Vec<_> = g.outputs.iter().map(|&id| values[id]).collect();
            cases.push((profile, input, expected));
        }
    }
    let mut request = String::new();
    for (profile, input, _) in &cases {
        let (m, n, k) = profile.dimensions();
        request.push_str(&format!("{m} {n} {k}"));
        for raw in input {
            request.push_str(&format!(" {raw:08x}"));
        }
        request.push('\n');
    }
    let mut child = Command::new(oracle)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(request.as_bytes()).unwrap());
    let out = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(
        out.status.success(),
        "native dot diagnostic failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<_> = text.lines().collect();
    assert_eq!(lines.len(), cases.len());
    for ((profile, _, expected), line) in cases.into_iter().zip(lines) {
        let actual: Vec<u32> = line
            .split_whitespace()
            .map(|s| u32::from_str_radix(s, 16).unwrap())
            .collect();
        assert_eq!(actual, expected, "native dot mismatch {:?}", profile);
    }
}

fn raw_head_graph() -> Graph {
    let mut g = Graph::new(64);
    let hidden: Vec<_> = (0..32).collect();
    let dlogits: Vec<_> = (32..64).collect();
    g.outputs = append_raw_head_gradient(&mut g, &hidden, &dlogits).unwrap();
    g
}

#[test]
fn raw_head_dot_preserves_cotangent_precision_and_constrains_output() {
    let g = raw_head_graph();
    let mut input = vec![1f32.to_bits(); 64];
    for token in 0..4 {
        for vocab in 0..8 {
            input[32 + token * 8 + vocab] = if token == 0 { 0x3f80_0001 } else { 0 };
        }
    }
    let values = g.eval(&input).unwrap();
    assert!(g.outputs.iter().all(|&id| values[id] == 0x3f80_0001));
    // Prove one coordinate's complete dependency closure within the graph
    // compiler's per-circuit budget; all 64 coordinates are evaluated above.
    let closure = g.subgraph(&[g.outputs[0]]).unwrap();
    let projected = closure.project_inputs(&input).unwrap();
    let mut compiled = closure.graph.compile(&projected).unwrap();
    compiled.circuit.check().unwrap();
    let output = &compiled.output_words[0];
    let altered = values[g.outputs[0]] ^ 1;
    compiled.circuit.witness[output.raw] = B::from(altered);
    for (i, &wire) in output.bits.iter().enumerate() {
        compiled.circuit.witness[wire] = B::from((altered >> i) & 1);
    }
    assert!(compiled.circuit.check().is_err());

    for token in 0..4 {
        for vocab in 0..8 {
            input[32 + token * 8 + vocab] = [0x3f80_0000, 0x3380_0000, 0x3380_0000, 0][token];
        }
    }
    let values = g.eval(&input).unwrap();
    assert!(g.outputs.iter().all(|&id| values[id] == 0x3f80_0000));
    let mut bad_shape = Graph::new(64);
    assert!(append_raw_head_gradient(&mut bad_shape, &[0; 31], &[32; 32]).is_err());
    assert!(append_raw_head_gradient(&mut bad_shape, &[64; 32], &[32; 32]).is_err());
}

/// This invokes the original Eigen DefaultDevice template directly. It is
/// complementary to the separate public-shape dispatch derivation, not a claim
/// that the canonical DotThunk has been observed to receive a null device.
#[test]
#[ignore = "requires the local pinned arm64 Eigen diagnostic executable"]
fn raw_head_dot_matches_original_eigen_arithmetic() {
    let oracle = std::env::var_os("MARIN_TINY_NATIVE_RAW_DOT_ORACLE")
        .expect("set MARIN_TINY_NATIVE_RAW_DOT_ORACLE");
    let g = raw_head_graph();
    let mut state = 0x7920_0078u32;
    let mut cases = Vec::new();
    for case in 0..40 {
        let mut input = Vec::new();
        for index in 0..64 {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            let raw = match case {
                0 => 0x3f80_0000,
                1 => [0, 0x8000_0000, 0x0080_0000, 0x8080_0000][index % 4],
                2 => [0x0001_0000, 0x8001_0000, 0x3f80_0001, 0xbf7f_ffff][index % 4],
                _ => (state & 0x807f_ffff) | ((119 + state % 15) << 23),
            };
            input.push(if index < 32 { raw & 0xffff_0000 } else { raw });
        }
        let values = g.eval(&input).unwrap();
        cases.push((
            input,
            g.outputs.iter().map(|&id| values[id]).collect::<Vec<_>>(),
        ));
    }
    let mut request = String::new();
    for (input, _) in &cases {
        for (i, raw) in input.iter().enumerate() {
            if i != 0 {
                request.push(' ');
            }
            request.push_str(&format!("{raw:08x}"));
        }
        request.push('\n');
    }
    let mut child = Command::new(oracle)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let writer = std::thread::spawn(move || stdin.write_all(request.as_bytes()).unwrap());
    let out = child.wait_with_output().unwrap();
    writer.join().unwrap();
    assert!(
        out.status.success(),
        "native raw dot failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let text = String::from_utf8(out.stdout).unwrap();
    let lines: Vec<_> = text.lines().collect();
    assert_eq!(lines.len(), cases.len());
    for (case, ((_, expected), line)) in cases.into_iter().zip(lines).enumerate() {
        let actual: Vec<u32> = line
            .split_whitespace()
            .map(|word| u32::from_str_radix(word, 16).unwrap())
            .collect();
        assert_eq!(actual, expected, "original Eigen raw head dot case {case}");
    }
}
