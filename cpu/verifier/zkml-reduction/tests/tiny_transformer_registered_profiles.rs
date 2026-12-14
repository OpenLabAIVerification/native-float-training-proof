//! Public registration/parser/admission contracts; no cryptographic proving.
//! Synthetic roots below test public metadata, not valid openings or training.
use serde_json::json;
use sha2::{Digest, Sha256};
use std::{collections::HashSet, ffi::OsString, sync::OnceLock};
use zkml_reduction::{
    adamw_logup_gkr::MaskProfile,
    adamw_native_private_pcs::{self as pcs, OpeningMode, Root},
    adamw_ssa::Program,
    adamw_ssa_gkr as kernel,
    hash_pcs::LigeroCommitment,
    private_training::{
        argument::{self, LookupProfile},
        fp32_graph::{Fp32Lowering, Graph, Op},
        tiny_transformer as tiny, tiny_transformer_inputs as inputs,
        tiny_transformer_layout as layout, tiny_transformer_model_graph as model,
        tiny_transformer_package::{
            self as package, Event, Header, Plan,
            codec::{JoinPacket, ProofCodec, ProofOptions},
            frame_limits,
        },
        tiny_transformer_word_join as join,
    },
};

fn hex(x: &[u8]) -> String {
    x.iter().map(|b| format!("{b:02x}")).collect()
}
fn layouts() -> &'static [layout::Layout; 2] {
    static VALUE: OnceLock<[layout::Layout; 2]> = OnceLock::new();
    VALUE.get_or_init(|| {
        [
            tiny::ExecutionStep::Fresh,
            tiny::ExecutionStep::CarriedSecond,
        ]
        .map(|kind| layout::plan(&model::recipe_for(kind).unwrap()).unwrap())
    })
}
fn root(id: usize, variables: usize) -> Root {
    let mut digest = [0xa7; 32];
    digest[..8].copy_from_slice(&(id as u64 + 1).to_le_bytes());
    Root {
        variables,
        commitment: LigeroCommitment::with_hiding(digest, true),
    }
}
fn header(l: &layout::Layout, plan: &Plan) -> Header {
    let expected = tiny::statement_for_step_with_roots(
        l.step,
        [0xa8; 32],
        &(0..tiny::role_specs().len())
            .map(|i| root(i, pcs::MIN_VARIABLES))
            .collect::<Vec<_>>(),
    )
    .unwrap();
    Header::new(
        &expected,
        plan,
        (0..plan.helpers.len())
            .map(|i| root(10_000 + i, pcs::MIN_VARIABLES))
            .collect(),
    )
    .unwrap()
}
fn options(bits: usize, codec: ProofCodec) -> ProofOptions {
    let mut out = ProofOptions::new(codec, MaskProfile::PackedV1);
    if bits & 1 != 0 {
        out = out.with_fp32_lowering(Fp32Lowering::SharedDecodeV1);
    }
    if bits & 2 != 0 {
        out = out.with_lookup_profile(LookupProfile::CommittedInverseV1);
    }
    if bits & 4 != 0 {
        out = out.with_native_opening_mode(OpeningMode::Multiproof);
    }
    out
}
fn argv(values: &[&str]) -> Vec<OsString> {
    values.iter().map(OsString::from).collect()
}

#[test]
fn legacy_default_and_packed_plan_identities_match_recorded_before_receipts() {
    // Goldens from docs/tiny792-packed-stream/pilots/matched/{fresh,carried}-
    // {separate,packed}-r1/PROFILE.json, retained before this registration work.
    let old_layouts = [
        "bbb835923845b0adcf892a13969a290cb743b26e0241687ed4208be0ae267a24",
        "ffa634517c0c67c1ac291c0e4ab4106f7cf29b94772c8050790a2f2e52774c64",
    ];
    let old_plans = [
        [
            "97c522b499f2ae2b5fc7cb0136d1bbfeaacb4e326e82db448306ac5a98301c81",
            "8dba1554aa8bd9b1e0673ba020ab64db0d0951dd581ce75fe89c5b29b9c1f513",
        ],
        [
            "a9d020d987d19b7b9be71516f99eb63ad7d6f33f2e2e9314c55cbbba2087bf19",
            "928e5bfd401837702c874775f4dd2f22ceaa7ce0de0e3feff72382d6303fdbeb",
        ],
    ];
    assert_eq!(
        ProofOptions::default(),
        ProofOptions::new(ProofCodec::Legacy, MaskProfile::SeparateV1)
    );
    for (step, l) in layouts().iter().enumerate() {
        assert_eq!(hex(&l.digest()), old_layouts[step]);
        for (profile, mask) in [MaskProfile::SeparateV1, MaskProfile::PackedV1]
            .into_iter()
            .enumerate()
        {
            let old = Plan::from_layout_with_profile(l, mask).unwrap();
            assert_eq!(hex(&old.digest()), old_plans[step][profile]);
            if mask == MaskProfile::SeparateV1 {
                assert_eq!(Plan::from_layout(l).unwrap().digest(), old.digest());
            }
            for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
                let opts = ProofOptions::new(codec, mask);
                let current = Plan::from_layout_with_options(l, opts).unwrap();
                assert_eq!(current.digest(), old.digest());
                assert!(!opts.is_registered_variant());
                assert_eq!(
                    opts.bind_context(b"old-caller-context"),
                    b"old-caller-context"
                );
                let h = header(l, &current);
                let first_input = Event::Input(0);
                let old_input_context = inputs::context_with_profile(
                    &h.statement,
                    inputs::components_for(l.step)[0],
                    mask,
                )
                .unwrap();
                assert_eq!(
                    package::event_context(&h, &current, first_input).unwrap(),
                    old_input_context
                );
                let mut old_arithmetic = Sha256::new();
                old_arithmetic.update(package::DOMAIN);
                old_arithmetic.update(h.digest());
                old_arithmetic.update(old.digest());
                old_arithmetic.update([2]);
                old_arithmetic.update(0u64.to_le_bytes());
                assert_eq!(
                    package::event_context(&h, &current, Event::Arithmetic(0)).unwrap(),
                    old_arithmetic.finalize().to_vec()
                );
                let (fresh, chain) = match (mask, codec) {
                    (MaskProfile::SeparateV1, ProofCodec::Legacy) => (b"T792ST01", b"T792CS01"),
                    (MaskProfile::SeparateV1, ProofCodec::Compact) => (b"T792ST02", b"T792CS02"),
                    (MaskProfile::PackedV1, ProofCodec::Legacy) => (b"T792ST03", b"T792CS03"),
                    (MaskProfile::PackedV1, ProofCodec::Compact) => (b"T792ST04", b"T792CS04"),
                };
                assert_eq!(opts.fresh_magic(), fresh);
                assert_eq!(opts.chain_magic(), chain);
            }
        }
    }
}

#[test]
fn all_registered_subsets_bind_plans_contexts_and_receipts_without_repartitioning() {
    for l in layouts() {
        let baseline = Plan::from_layout_with_profile(l, MaskProfile::PackedV1).unwrap();
        let mut plans = HashSet::new();
        let mut input_contexts = HashSet::new();
        let mut arithmetic_contexts = HashSet::new();
        for bits in 0..8 {
            let opts = options(bits, ProofCodec::Compact);
            opts.validate().unwrap();
            let plan = Plan::from_layout_with_options(l, opts).unwrap();
            assert!(plans.insert(plan.digest()));
            assert_eq!(plan.helpers, baseline.helpers);
            assert_eq!(plan.events, baseline.events);
            assert_eq!(plan.expected_openings, baseline.expected_openings);
            assert_eq!(plan.layout_sha256, baseline.layout_sha256);
            assert_eq!(plan.graph_sha256, baseline.graph_sha256);
            let h = header(l, &plan);
            assert!(
                input_contexts.insert(package::event_context(&h, &plan, Event::Input(0)).unwrap())
            );
            assert!(
                arithmetic_contexts
                    .insert(package::event_context(&h, &plan, Event::Arithmetic(0)).unwrap())
            );
            // Transport is explicit but is not a different mathematical Plan.
            let legacy = options(bits, ProofCodec::Legacy);
            assert_eq!(
                Plan::from_layout_with_options(l, legacy).unwrap().digest(),
                plan.digest()
            );
            assert_eq!(legacy.bind_context(b"caller"), opts.bind_context(b"caller"));
            let receipt =
                opts.receipt(json!({"whole_chain_verified":false,"whole_stream_verified":false}));
            opts.check_receipt(&receipt).unwrap();
            assert_eq!(receipt["whole_chain_verified"], false);
            for other in 0..8 {
                if other != bits {
                    assert!(
                        options(other, ProofCodec::Compact)
                            .check_receipt(&receipt)
                            .is_err()
                    );
                }
            }
            if bits != 0 {
                assert_eq!(opts.fresh_magic(), b"T792ST05");
                assert_eq!(opts.chain_magic(), b"T792CS05");
                for key in ["fp32_lowering", "lookup_profile", "pcs_auth"] {
                    let mut missing = receipt.clone();
                    missing.as_object_mut().unwrap().remove(key);
                    assert!(opts.check_receipt(&missing).is_err());
                }
            }
        }
        assert_eq!(plans.len(), 8);
        assert_eq!(input_contexts.len(), 8);
        assert_eq!(arithmetic_contexts.len(), 8);
    }
}

#[test]
fn options_cli_is_explicit_unique_order_independent_and_coherent() {
    for bits in 0..8 {
        for codec in [ProofCodec::Legacy, ProofCodec::Compact] {
            let expected = options(bits, codec);
            let mut command = argv(&["expected"]);
            command.extend(expected.cli_args().into_iter().map(OsString::from));
            let (positional, actual) = ProofOptions::parse_cli(&command, 1).unwrap();
            assert_eq!(positional, &command[..1]);
            assert_eq!(actual, expected);
            let mut reverse = argv(&["expected"]);
            for pair in command[1..].chunks_exact(2).rev() {
                reverse.extend_from_slice(pair);
            }
            assert_eq!(ProofOptions::parse_cli(&reverse, 1).unwrap().1, expected);
        }
    }
    for bad in [
        argv(&[]),
        argv(&["expected", "--fp32-lowering"]),
        argv(&["expected", "--fp32-lowering", "auto"]),
        argv(&[
            "expected",
            "--fp32-lowering",
            "shared",
            "--fp32-lowering",
            "shared",
        ]),
        argv(&["expected", "--lookup-profile", "inverse"]),
        argv(&[
            "expected",
            "--mask-profile",
            "separate",
            "--lookup-profile",
            "inverse",
        ]),
        argv(&[
            "expected",
            "--pcs-auth",
            "multiproof",
            "--pcs-auth",
            "paths",
        ]),
        argv(&[
            "expected",
            "--lookup-profile",
            "fraction-tree",
            "--lookup-profile",
            "inverse",
        ]),
    ] {
        assert!(ProofOptions::parse_cli(&bad, 1).is_err(), "{bad:?}");
    }
    assert!(ProofOptions::parse_cli(&[], usize::MAX).is_err());
    let selected = ProofOptions::parse_cli(
        &argv(&[
            "expected",
            "--mask-profile",
            "packed",
            "--fp32-lowering",
            "shared",
            "--pcs-auth",
            "multiproof",
        ]),
        1,
    )
    .unwrap()
    .1;
    assert_eq!(
        selected.lookup_profile,
        LookupProfile::FractionTree(MaskProfile::PackedV1)
    );
    for bad in [
        ProofOptions::default().with_lookup_profile(LookupProfile::CommittedInverseV1),
        ProofOptions::new(ProofCodec::Compact, MaskProfile::PackedV1)
            .with_lookup_profile(LookupProfile::FractionTree(MaskProfile::SeparateV1)),
    ] {
        assert!(bad.validate().is_err());
        assert!(Plan::from_layout_with_options(&layouts()[0], bad).is_err());
    }
}

#[test]
fn plan_public_selector_mutations_cannot_reuse_a_canonical_seal() {
    for l in layouts() {
        let sealed = Plan::from_layout_with_options(l, options(0, ProofCodec::Compact)).unwrap();
        let mut changed = sealed.clone();
        changed.fp32_lowering = Fp32Lowering::SharedDecodeV1;
        assert_ne!(changed.digest(), sealed.digest());
        assert!(changed.validate().is_err());
        let mut changed = sealed.clone();
        changed.lookup_profile = LookupProfile::CommittedInverseV1;
        assert_ne!(changed.digest(), sealed.digest());
        assert!(changed.validate().is_err());
        let mut changed = sealed.clone();
        changed.native_opening_mode = OpeningMode::Multiproof;
        assert_ne!(changed.digest(), sealed.digest());
        assert!(changed.validate().is_err());
    }
}

fn numerical_graph() -> Graph {
    let mut graph = Graph::new(2);
    let add = graph.operation(Op::Add, 0, Some(1), None);
    let mul = graph.operation(Op::Mul, 0, Some(add), None);
    let fma = graph.operation(Op::Fma, mul, Some(0), Some(1));
    graph.outputs = vec![add, mul, fma];
    graph
}
fn kernel_statement(program: &Program) -> kernel::Statement {
    let nw = program.wires.max(2).next_power_of_two().trailing_zeros() as usize;
    let n = kernel::trace_variables(program).unwrap();
    kernel::Statement {
        shape_sha256: program.digest(),
        context: b"registered-program-admission".to_vec(),
        witness: root(70, nw.max(pcs::MIN_VARIABLES)),
        operands: root(71, (n + 3).max(pcs::MIN_VARIABLES)),
        wires: program.wires,
        operations: program.linear.len() + program.mul.len(),
    }
}
#[test]
fn independent_and_shared_programs_are_not_interchangeable_at_kernel_admission() {
    let graph = numerical_graph();
    let old = graph
        .compile(&[1.25f32.to_bits(), 0.5f32.to_bits()])
        .unwrap();
    let explicit = graph
        .compile_with_lowering(
            &[1.25f32.to_bits(), 0.5f32.to_bits()],
            Fp32Lowering::IndependentV1,
        )
        .unwrap();
    let shared = graph
        .compile_with_lowering(
            &[1.25f32.to_bits(), 0.5f32.to_bits()],
            Fp32Lowering::SharedDecodeV1,
        )
        .unwrap();
    assert_eq!(old.circuit.program, explicit.circuit.program);
    old.circuit.check().unwrap();
    shared.circuit.check().unwrap();
    assert_ne!(
        old.circuit.program.digest(),
        shared.circuit.program.digest()
    );
    let old_statement = kernel_statement(&old.circuit.program);
    let shared_statement = kernel_statement(&shared.circuit.program);
    kernel::validate(&old.circuit.program, &old_statement).unwrap();
    kernel::validate(&shared.circuit.program, &shared_statement).unwrap();
    assert_eq!(
        kernel::validate(&shared.circuit.program, &old_statement),
        Err(kernel::Error::Shape)
    );
    assert_eq!(
        kernel::validate(&old.circuit.program, &shared_statement),
        Err(kernel::Error::Shape)
    );
}

#[test]
fn registered_public_frame_bounds_cover_explicit_profiles_and_reject_bad_dimensions() {
    let graph = numerical_graph();
    let c = graph
        .compile(&[1.25f32.to_bits(), 0.5f32.to_bits()])
        .unwrap();
    let shape = layout::Shape::of(&c.circuit.program);
    let packed = options(0, ProofCodec::Compact);
    let old = frame_limits::argument_limit_with_profile(
        shape,
        &[5],
        ProofCodec::Compact,
        MaskProfile::PackedV1,
    )
    .unwrap();
    assert_eq!(
        frame_limits::argument_limit_with_options(shape, &[5], packed).unwrap(),
        old
    );
    let inverse =
        frame_limits::argument_limit_with_options(shape, &[5], options(2, ProofCodec::Compact))
            .unwrap();
    assert!(inverse > 0 && inverse < old);
    for bits in 0..8 {
        let bound = frame_limits::argument_limit_with_options(
            shape,
            &[5],
            options(bits, ProofCodec::Compact),
        )
        .unwrap();
        assert!(bound > 0 && bound <= argument::MAX_PROOF_BYTES);
        let auth_paths = frame_limits::argument_limit_with_options(
            shape,
            &[5],
            options(bits & !4, ProofCodec::Compact),
        )
        .unwrap();
        if bits & 4 != 0 {
            assert!(bound >= auth_paths);
        } // Conservative bound, not measured payload size.
    }
    let unsupported = layout::Shape {
        wires: usize::MAX,
        linear: 1,
        mul: 0,
        bytes: 0,
    };
    assert!(frame_limits::argument_limit_with_options(unsupported, &[1], packed).is_err());
    for lengths in [Vec::new(), vec![0], vec![usize::MAX]] {
        assert!(frame_limits::argument_limit_with_options(shape, &lengths, packed).is_err());
    }
}

#[test]
fn registered_envelopes_and_frontier_lengths_reject_before_large_allocation() {
    let selected = options(7, ProofCodec::Compact);
    let plan = join::Plan {
        slots: vec![
            join::RootSlot {
                role: "left".into(),
                words: 1,
            },
            join::RootSlot {
                role: "right".into(),
                words: 1,
            },
        ],
        pairs: vec![join::Pair {
            left_slot: 0,
            left_index: 0,
            right_slot: 1,
            right_index: 0,
        }],
    };
    let st = join::Statement::new(
        &plan,
        vec![root(81, pcs::MIN_VARIABLES), root(82, pcs::MIN_VARIABLES)],
        vec![1; 32],
    )
    .unwrap();
    let paths = options(3, ProofCodec::Compact);
    let old = frame_limits::join_limit_with_options(&plan, &st, paths).unwrap();
    let multi = frame_limits::join_limit_with_options(&plan, &st, selected).unwrap();
    assert!(multi >= old && multi <= join::MAX_PROOF_BYTES);
    for magic in [b"T792AMP1", b"T792JMP1"] {
        let mut huge = magic.to_vec();
        huge.extend(u64::MAX.to_le_bytes());
        if magic == b"T792AMP1" {
            assert!(selected.decode_argument(&huge).is_err());
        } else {
            assert!(selected.decode_join(&plan, &st, &huge).is_err());
        }
        // Body has zero bytes; a claimed oversized opaque bundle must also fail
        // framing before either semantic decoder or any frontier allocation.
        let mut huge_bundle = magic.to_vec();
        huge_bundle.extend(0u64.to_le_bytes());
        huge_bundle.extend(u64::MAX.to_le_bytes());
        if magic == b"T792AMP1" {
            assert!(selected.decode_argument(&huge_bundle).is_err());
        } else {
            assert!(selected.decode_join(&plan, &st, &huge_bundle).is_err());
        }
    }
    let limits = pcs::BundleLimits {
        max_calls: 1,
        max_responses: 1,
        max_bytes: 128,
    };
    let mut huge_calls = b"OP3BND01".to_vec();
    huge_calls.extend(u64::MAX.to_le_bytes());
    assert!(pcs::OpeningBundle::from_bytes(&huge_calls, limits).is_err());
    let mut huge_frontier = b"OP3BND01".to_vec();
    huge_frontier.extend(1u64.to_le_bytes());
    huge_frontier.extend(1u64.to_le_bytes());
    huge_frontier.extend(u64::MAX.to_le_bytes());
    huge_frontier.extend([0; 16]); // Preserve the three-length minimum before the enormous first frontier.
    assert!(pcs::OpeningBundle::from_bytes(&huge_frontier, limits).is_err());
}

#[test]
fn explicit_paths_refuse_frontiers_and_multiproof_refuses_unused_bundle_metadata() {
    let extra = pcs::OpeningBundle {
        calls: vec![vec![pcs::multiproof::Frontiers {
            original: vec![],
            mask: vec![],
            code_blind: vec![],
        }]],
    };
    assert!(pcs::VerifierBackend::new(OpeningMode::Paths, &extra).is_err());
    let backend = pcs::VerifierBackend::new(OpeningMode::Multiproof, &extra).unwrap();
    assert_eq!(backend.calls_used(), 0);
    assert!(backend.finish().is_err());
    let packet = JoinPacket {
        data: join::Proof {
            opening: pcs::Proof { responses: vec![] },
        },
        native_frontiers: extra,
    };
    assert!(
        options(0, ProofCodec::Compact)
            .encode_join(&packet)
            .is_err()
    );
}
