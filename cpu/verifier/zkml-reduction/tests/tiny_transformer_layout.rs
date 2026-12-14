//! Public layout sizing and canonical packet checks; no proof generation.
use zkml_reduction::private_training::fp32_graph::{Fp8Format, Graph, NativeUnary, Node, Op};
use zkml_reduction::private_training::{
    tiny_transformer_layout as layout, tiny_transformer_model_graph as model,
};

#[derive(Clone, Copy, Debug)]
struct Shape {
    wires: usize,
    linear: usize,
    mul: usize,
    bytes: usize,
}
fn shape(g: &Graph, values: &[u32]) -> Shape {
    let c = g.compile(values).unwrap();
    Shape {
        wires: c.circuit.program.wires,
        linear: c.circuit.program.linear.len(),
        mul: c.circuit.program.mul.len(),
        bytes: c.circuit.program.byte_queries.len(),
    }
}
fn delta(a: Shape, b: Shape) -> Shape {
    Shape {
        wires: a.wires - b.wires,
        linear: a.linear - b.linear,
        mul: a.mul - b.mul,
        bytes: a.bytes - b.bytes,
    }
}

#[test]
fn public_single_node_cost_calibration() {
    let zero = Shape {
        wires: 2,
        linear: 1,
        mul: 0,
        bytes: 0,
    };
    let mut input_graph = Graph::new(1);
    input_graph.outputs.push(0);
    let word = delta(shape(&input_graph, &[1f32.to_bits()]), zero);
    eprintln!("COST base={zero:?} input={word:?}");
    let mut cases = Vec::new();
    cases.push((
        "Const",
        0,
        Node::Const {
            bits: 1f32.to_bits(),
        },
        vec![],
    ));
    for (name, op, arity) in [
        ("Add", Op::Add, 2),
        ("Sub", Op::Sub, 2),
        ("Mul", Op::Mul, 2),
        ("Div", Op::Div, 2),
        ("Sqrt", Op::Sqrt, 1),
        ("Fma", Op::Fma, 3),
    ] {
        cases.push((
            name,
            arity,
            Node::Operation {
                op,
                a: 0,
                b: (arity > 1).then_some(1),
                c: (arity > 2).then_some(2),
            },
            vec![1f32.to_bits(); arity],
        ));
    }
    cases.extend([
        (
            "Less",
            2,
            Node::Less { a: 0, b: 1 },
            vec![1f32.to_bits(); 2],
        ),
        (
            "EqBits",
            2,
            Node::EqBits { a: 0, b: 1 },
            vec![1f32.to_bits(); 2],
        ),
        (
            "Select",
            3,
            Node::Select {
                condition: 0,
                when_true: 1,
                when_false: 2,
            },
            vec![1f32.to_bits(); 3],
        ),
        (
            "AssertEqual",
            2,
            Node::AssertEqual { a: 0, b: 1 },
            vec![1f32.to_bits(); 2],
        ),
        (
            "AssertEqualReversed",
            2,
            Node::AssertEqual { a: 1, b: 0 },
            vec![1f32.to_bits(); 2],
        ),
        ("Bf16Cast", 1, Node::Bf16Cast { a: 0 }, vec![1f32.to_bits()]),
        (
            "Pow2Floor",
            1,
            Node::Pow2Half { a: 0, ceil: false },
            vec![1f32.to_bits()],
        ),
        (
            "Pow2Ceil",
            1,
            Node::Pow2Half { a: 0, ceil: true },
            vec![1f32.to_bits()],
        ),
        ("Flush", 1, Node::Flush { a: 0 }, vec![1f32.to_bits()]),
        (
            "FloorSmall",
            1,
            Node::NativeUnary {
                op: NativeUnary::FloorSmall,
                a: 0,
            },
            vec![1f32.to_bits()],
        ),
        (
            "MantissaHalf",
            1,
            Node::NativeUnary {
                op: NativeUnary::MantissaHalf,
                a: 0,
            },
            vec![1f32.to_bits()],
        ),
        (
            "ExponentAsFloat",
            1,
            Node::NativeUnary {
                op: NativeUnary::ExponentAsFloat,
                a: 0,
            },
            vec![1f32.to_bits()],
        ),
        (
            "TokenId3Bits",
            1,
            Node::NativeUnary {
                op: NativeUnary::TokenId3Bits,
                a: 0,
            },
            vec![1],
        ),
        (
            "Fp8E4M3",
            1,
            Node::Fp8Cast {
                a: 0,
                format: Fp8Format::E4M3Fn,
            },
            vec![1f32.to_bits()],
        ),
        (
            "Fp8E5M2",
            1,
            Node::Fp8Cast {
                a: 0,
                format: Fp8Format::E5M2,
            },
            vec![1f32.to_bits()],
        ),
    ]);
    for (name, arity, node, values) in cases {
        let mut graph = Graph::new(arity);
        graph.nodes.push(node);
        graph.outputs.push(arity);
        let measured = shape(&graph, &values);
        let baseline = Shape {
            wires: zero.wires + word.wires * arity,
            linear: zero.linear + word.linear * arity,
            mul: zero.mul + word.mul * arity,
            bytes: zero.bytes + word.bytes * arity,
        };
        eprintln!("COST {name}={:?}", delta(measured, baseline));
        let actual = delta(measured, baseline);
        assert!(
            layout::node_cost(node).bounds(layout::Shape {
                wires: actual.wires,
                linear: actual.linear,
                mul: actual.mul,
                bytes: actual.bytes
            }),
            "{name}"
        );
    }
}

#[test]
fn canonical_public_weighted_plan_covers_every_node_and_role() {
    let recipe = model::recipe().unwrap();
    let plan = layout::plan(&recipe).unwrap();
    assert_eq!(plan.graph_nodes, recipe.graph.nodes.len());
    assert_eq!(plan.source_words, model::INPUT_WORDS);
    assert_eq!(
        plan.page_count,
        plan.graph_nodes.div_ceil(layout::PAGE_WORDS)
    );
    let mut cursor = plan.source_words;
    for part in &plan.parts {
        assert_eq!(part.first_node, cursor);
        assert!(part.end_node > part.first_node);
        assert_eq!(part.graph.input_len, part.input_nodes.len());
        assert_eq!(part.graph.outputs.len(), part.end_node - part.first_node);
        assert_eq!(
            part.port_nodes.len(),
            part.input_nodes.len() + part.graph.outputs.len()
        );
        assert!(part.port_nodes.len() <= layout::MAX_PORT_WORDS);
        assert!(part.estimated.supported());
        assert!(part.input_nodes.windows(2).all(|p| p[0] < p[1]));
        assert!(part.input_nodes.iter().all(|&n| n < part.first_node));
        assert_eq!(&part.port_nodes[..part.input_nodes.len()], part.input_nodes);
        assert_eq!(
            &part.port_nodes[part.input_nodes.len()..],
            &(part.first_node..part.end_node).collect::<Vec<_>>()
        );
        assert!(part
            .port_map()
            .iter()
            .zip(&part.port_nodes)
            .all(|(&address, &node)| address.node() == node));
        let local_input = part
            .input_nodes
            .iter()
            .map(|&n| plan.control_values()[n])
            .collect::<Vec<_>>();
        let local = part.graph.eval(&local_input).unwrap();
        assert_eq!(
            part.graph
                .outputs
                .iter()
                .map(|&id| local[id])
                .collect::<Vec<_>>(),
            plan.control_values()[part.first_node..part.end_node]
        );
        cursor = part.end_node;
    }
    assert_eq!(cursor, plan.graph_nodes);
    let mut source_ids = plan
        .sources
        .iter()
        .flat_map(|map| map.words.iter().map(|w| w.node()))
        .collect::<Vec<_>>();
    source_ids.sort_unstable();
    assert_eq!(source_ids, (0..plan.source_words).collect::<Vec<_>>());
    for (actual, (role, ids)) in plan.outputs.iter().zip(&recipe.outputs) {
        assert_eq!(actual.role, *role);
        assert_eq!(
            actual.words.iter().map(|w| w.node()).collect::<Vec<_>>(),
            *ids
        );
    }
    for page in 0..plan.page_count {
        let values = layout::page_values(&plan, page, plan.control_values()).unwrap();
        let logical = plan.page_logical_words(page).unwrap();
        assert_eq!(values.len(), layout::PAGE_WORDS);
        assert!(values[logical..]
            .iter()
            .all(|x| *x == zkml_reduction::goldilocks::Goldilocks::from(0u64)));
    }
    let max = |f: fn(&layout::Part) -> usize| plan.parts.iter().map(f).max().unwrap();
    eprintln!("TINY792_LAYOUT nodes={} inputs={} pages={} packets={} maxports={} maxwires={} maxlinear={} maxmul={} maxbytes={} maxchunks={} maxpagefanout={}",
        plan.graph_nodes,plan.source_words,plan.page_count,plan.parts.len(),max(|p|p.port_nodes.len()),
        max(|p|p.estimated.wires),max(|p|p.estimated.linear),max(|p|p.estimated.mul),max(|p|p.estimated.bytes),
        max(|p|p.estimated.kernel_chunks()),max(|p|p.pages().len()));
    if let Some(path) = std::env::var_os("TINY_TRANSFORMER_LAYOUT_REPORT") {
        let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
        let parts=plan.parts.iter().enumerate().map(|(i,p)|serde_json::json!({
            "index":i,"first_node":p.first_node,"end_node":p.end_node,"inputs":p.input_nodes,
            "ports":p.port_nodes.len(),"pages":p.pages(),"estimated":{"wires":p.estimated.wires,
            "linear":p.estimated.linear,"mul":p.estimated.mul,"bytes":p.estimated.bytes,
            "kernel_chunks":p.estimated.kernel_chunks()},"local_graph_sha256":hex(&p.graph.digest().unwrap())
        })).collect::<Vec<_>>();
        let maps = |m: &[layout::RoleMap]| {
            m.iter()
                .map(|x| {
                    serde_json::json!({"role":format!("{:?}",x.role),
            "words":x.words.iter().map(|w|[w.page,w.offset]).collect::<Vec<_>>() })
                })
                .collect::<Vec<_>>()
        };
        let report = serde_json::json!({"status":"public_weighted_layout_plan_checked_no_proof_generated",
            "graph_sha256":hex(&plan.graph_sha256),"layout_sha256":hex(&plan.digest()),
            "graph_nodes":plan.graph_nodes,"source_words":plan.source_words,"page_words":layout::PAGE_WORDS,
            "page_count":plan.page_count,"parts":parts,"sources":maps(&plan.sources),"outputs":maps(&plan.outputs),
            "private_fixture_used_for_layout":false,"templates":"zero weights, gains1, scales1, fresh moments/history/counters, fixedLR, tokens0..3"});
        std::fs::write(path, serde_json::to_vec_pretty(&report).unwrap()).unwrap();
    }
}

#[test]
fn layout_rejects_changed_recipe_or_public_part_maps() {
    let mut recipe = model::recipe().unwrap();
    let mut plan = layout::plan(&recipe).unwrap();
    plan.parts[0].port_nodes[0] ^= 1;
    assert_eq!(plan.validate(), Err(layout::Error::Modified));
    let mut plan = layout::plan(&recipe).unwrap();
    plan.parts[0].graph.outputs.swap(0, 1);
    assert_eq!(plan.validate(), Err(layout::Error::Modified));
    recipe.graph.outputs.swap(0, 1);
    assert_eq!(layout::plan(&recipe), Err(layout::Error::Modified));
}

#[test]
#[ignore = "compiles representative bounded packets one at a time; no proof"]
fn representative_packet_programs_match_public_control_and_both_native_fixtures() {
    use std::{
        collections::{BTreeSet, HashMap},
        fs::OpenOptions,
        io::Write,
        path::Path,
        time::{Duration, Instant},
    };
    use zkml_reduction::private_training::tiny_transformer::{self as tiny, BindingValue};
    let root = std::env::var_os("TINY_TRANSFORMER_NATIVE_ROOT").unwrap();
    let recipe = model::recipe().unwrap();
    let plan = layout::plan(&recipe).unwrap();
    let mut selected = BTreeSet::from([0, plan.parts.len() - 1]);
    selected.insert(
        plan.parts
            .iter()
            .enumerate()
            .max_by_key(|(_, p)| p.estimated.wires)
            .unwrap()
            .0,
    );
    for wanted in ["fp8", "unary"] {
        selected.insert(
            plan.parts
                .iter()
                .position(|p| {
                    p.graph.nodes.iter().any(|node| match (wanted, node) {
                        ("fp8", Node::Fp8Cast { .. }) => true,
                        (
                            "unary",
                            Node::NativeUnary {
                                op: NativeUnary::FloorSmall,
                                ..
                            },
                        ) => true,
                        _ => false,
                    })
                })
                .unwrap(),
        );
    }
    if let Ok(indices) = std::env::var("TINY_TRANSFORMER_LAYOUT_PARTS") {
        selected = if indices == "all" {
            (0..plan.parts.len()).collect()
        } else {
            indices
                .split(',')
                .map(|index| index.parse::<usize>().unwrap())
                .collect()
        };
        assert!(!selected.is_empty() && selected.iter().all(|&i| i < plan.parts.len()));
    }
    let started = Instant::now();
    let deadline = Duration::from_secs(
        std::env::var("TINY_TRANSFORMER_LAYOUT_DEADLINE_SECONDS")
            .map(|s| s.parse::<u64>().unwrap())
            .unwrap_or(1800)
            .min(1800),
    );
    let mut results = std::env::var_os("TINY_TRANSFORMER_LAYOUT_RESULTS").map(|path| {
        OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(path)
            .unwrap()
    });
    let mut record = |value: serde_json::Value| {
        if let Some(file) = results.as_mut() {
            serde_json::to_writer(&mut *file, &value).unwrap();
            writeln!(file).unwrap();
            file.flush().unwrap();
        }
    };
    let hex = |bytes: &[u8]| bytes.iter().map(|b| format!("{b:02x}")).collect::<String>();
    record(
        serde_json::json!({"status":"started","graph_sha256":hex(&plan.graph_sha256),
        "layout_sha256":hex(&plan.digest()),"parts":selected.iter().copied().collect::<Vec<_>>(),
        "fixture_count":2,"public_control_template":true,"proof_generated":false}),
    );
    let mut completed = 0;
    for fixture in ["ordinary-final-001", "repeated-final-001"] {
        let initial = Path::new(&root).join(fixture).join("initial");
        let manifest: serde_json::Value =
            serde_json::from_slice(&std::fs::read(initial.join("tree.json")).unwrap()).unwrap();
        let mut roles = HashMap::new();
        for binding in tiny::initial_bindings() {
            if let BindingValue::Committed(view) = binding.value {
                let leaf = manifest["leaves"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .find(|x| x["path"].as_str() == Some(&binding.path))
                    .unwrap();
                let bytes = std::fs::read(initial.join(leaf["file"].as_str().unwrap())).unwrap();
                let words = bytes
                    .chunks_exact(4)
                    .map(|b| u32::from_le_bytes(b.try_into().unwrap()))
                    .collect::<Vec<_>>();
                let entry = roles.entry(view.role).or_insert_with(|| {
                    vec![
                        0u32;
                        tiny::role_specs()
                            .iter()
                            .find(|x| x.role == view.role)
                            .unwrap()
                            .words
                    ]
                });
                entry[view.offset..view.offset + view.words].copy_from_slice(&words);
            }
        }
        let mut inputs = vec![0; model::INPUT_WORDS];
        for (role, ids) in &recipe.inputs.groups {
            for (&id, &raw) in ids.iter().zip(&roles[role]) {
                inputs[id] = raw;
            }
        }
        let words = recipe.graph.eval(&inputs).unwrap();
        for &index in &selected {
            if started.elapsed() >= deadline {
                record(
                    serde_json::json!({"status":"deadline","fixture":fixture,"part":index,
                    "completed":completed,"elapsed_ms":started.elapsed().as_millis()}),
                );
                panic!("layout host comparison reached its bounded deadline before {fixture} packet{index}");
            }
            let packet_started = Instant::now();
            let mut packet = match layout::compile_part(&plan, index, &words) {
                Ok(packet) => packet,
                Err(error) => {
                    let part = &plan.parts[index];
                    let control = part
                        .input_nodes
                        .iter()
                        .map(|&id| plan.control_values()[id])
                        .collect::<Vec<_>>();
                    let diagnostic = match part.graph.compile(&control) {
                        Ok(compiled) => {
                            let shape = layout::Shape::of(&compiled.circuit.program);
                            serde_json::json!({"public_template_compiles":true,"wires":shape.wires,
                                "linear":shape.linear,"mul":shape.mul,"byte_queries":shape.bytes,
                                "estimated_bounds_actual":part.estimated.bounds(shape),"backend_supported":shape.supported()})
                        }
                        Err(public_error) => {
                            serde_json::json!({"public_template_compiles":false,"public_control_error":format!("{public_error:?}")})
                        }
                    };
                    record(
                        serde_json::json!({"status":"failed","stage":"compile_and_template_program_port_map",
                        "fixture":fixture,"part":index,"error":format!("{error:?}"),"public_template_diagnostic":diagnostic}),
                    );
                    panic!("{fixture} packet{index}: compile/template/port-map comparison failed");
                }
            };
            if packet.compiled.circuit.check().is_err() {
                record(
                    serde_json::json!({"status":"failed","stage":"actual_constraints","fixture":fixture,"part":index}),
                );
                panic!("{fixture} packet{index}: actual constraints failed");
            }
            let actual = layout::Shape::of(&packet.compiled.circuit.program);
            if !plan.parts[index].estimated.bounds(actual) || !actual.supported() {
                record(
                    serde_json::json!({"status":"failed","stage":"public_resource_bound","fixture":fixture,"part":index}),
                );
                panic!("{fixture} packet{index}: public resource bound failed");
            }
            // Prefer a numerical operation's result, rather than merely
            // modifying the first constant in the packet. Every local node
            // is also an authenticated output of this interval.
            let numerical = plan.parts[index]
                .graph
                .nodes
                .iter()
                .rposition(|n| matches!(n, Node::Operation { .. }));
            let raw = numerical
                .map(|local| packet.compiled.node_words[local].raw)
                .unwrap_or(packet.compiled.output_words[0].raw);
            let original = packet.compiled.circuit.witness[raw];
            packet.compiled.circuit.witness[raw] +=
                zkml_reduction::goldilocks::Goldilocks::from(1u64);
            if packet.compiled.circuit.check().is_ok() {
                record(
                    serde_json::json!({"status":"failed","stage":"altered_output_not_rejected","fixture":fixture,"part":index}),
                );
                panic!("{fixture} packet{index}: altered output was accepted");
            }
            packet.compiled.circuit.witness[raw] = original;
            completed += 1;
            record(
                serde_json::json!({"status":"passed","fixture":fixture,"part":index,
                "first_node":plan.parts[index].first_node,"end_node":plan.parts[index].end_node,
                "port_words":plan.parts[index].port_nodes.len(),"program_sha256":hex(&packet.compiled.circuit.program.digest()),
                "wires":actual.wires,"linear":actual.linear,"mul":actual.mul,"byte_queries":actual.bytes,
                "kernel_chunks":actual.kernel_chunks(),"program_matches_public_template":true,"port_map_matches_public_template":true,
                "actual_constraints_checked":true,"changed_output_rejected":true,"changed_node_is_operation":numerical.is_some(),
                "packet_elapsed_ms":packet_started.elapsed().as_millis(),"elapsed_ms":started.elapsed().as_millis()}),
            );
            eprintln!("PACKET_PROGRAM_MATCH {fixture} part={index} shape={actual:?}");
        }
    }
    record(
        serde_json::json!({"status":"complete","completed":completed,
        "selected_parts":selected.len(),"fixture_count":2,"elapsed_ms":started.elapsed().as_millis(),
        "proof_generated":false}),
    );
}
