//! Numerical checking only. This module neither constructs nor accepts proofs.
use crate::private_training::arithmetic::Circuit;

/// Keep the same actual/control witness checks and exact Program/port equality
/// in both compatibility and exhaustive modes. No approximate comparison occurs.
pub(super) fn check_packets<F>(
    selected: &[usize],
    mut compile: F,
    progress: &mut dyn FnMut(usize, usize),
) -> Result<(), String>
where
    F: FnMut(usize, bool) -> Result<(Circuit, Vec<usize>), String>,
{
    progress(0, selected.len());
    for (checked, &part) in selected.iter().enumerate() {
        let (actual, ports) = compile(part, false)?;
        let (control, cports) = compile(part, true)?;
        actual
            .check()
            .map_err(|_| "private complete numerical constraint failure")?;
        control
            .check()
            .map_err(|_| "private complete public control constraint failure")?;
        if actual.program != control.program || ports != cports {
            return Err("private-dependent complete Program or port topology".into());
        }
        progress(checked + 1, selected.len());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        goldilocks::Goldilocks as B,
        hash_pcs::LigeroCommitment,
        private_training::{
            deepseek_private_training::PreparedPrivateTrainingBundle,
            deepseek_trace_binding::{
                Origin,
                coordinator::{Anchor, Statement, streaming},
            },
            fp32_graph::{Graph, Op},
        },
    };
    use ark_ff::One;
    use serde_json::json;

    fn packet(value: u64, invalid: bool) -> (Circuit, Vec<usize>) {
        let mut c = Circuit::new();
        let source = c.alloc(B::from(value));
        c.assert_zero(vec![(source, B::one()), (0, -B::from(value))]);
        if invalid {
            c.witness[source] += B::one();
        }
        (c, vec![source])
    }

    #[test]
    fn exhaustive_checks_detect_a_real_constraint_failure_outside_legacy_samples() {
        let compile = |part: usize, control: bool| -> Result<(Circuit, Vec<usize>), String> {
            Ok(packet(7, part == 1 && !control))
        };
        check_packets(&[0, 2, 4], compile, &mut |_, _| {}).unwrap();
        let mut progress = Vec::new();
        let error = check_packets(&[0, 1, 2, 3, 4], compile, &mut |done, total| {
            progress.push((done, total))
        })
        .unwrap_err();
        assert_eq!(error, "private complete numerical constraint failure");
        assert_eq!(progress, vec![(0, 5), (1, 5)]);
    }

    #[test]
    fn exhaustive_checks_reject_an_invalid_control_assignment() {
        let error =
            check_packets(&[0], |_, control| Ok(packet(7, control)), &mut |_, _| {}).unwrap_err();
        assert_eq!(error, "private complete public control constraint failure");
    }

    #[test]
    fn exact_program_and_port_identity_are_both_required() {
        for changed_program in [true, false] {
            let error = check_packets(
                &[0],
                |_, control| {
                    let (c, mut ports) =
                        packet(if control && changed_program { 8 } else { 7 }, false);
                    if control && !changed_program {
                        ports.push(0);
                    }
                    // Keep every assignment independently valid in this test.
                    c.check().unwrap();
                    Ok((c, ports))
                },
                &mut |_, _| {},
            )
            .unwrap_err();
            assert_eq!(error, "private-dependent complete Program or port topology");
        }
    }

    fn tiny_bundle() -> (PreparedPrivateTrainingBundle, Vec<Vec<u32>>) {
        let mut graph = Graph::new(2);
        let out = graph.operation(Op::Add, 0, Some(1), None);
        graph.outputs = vec![out];
        let controls = [1f32.to_bits(), 2f32.to_bits()];
        let child = Statement::new_streaming(
            &graph,
            vec![Origin {
                root: crate::adamw_native_private_pcs::Root {
                    variables: 15,
                    commitment: LigeroCommitment::with_hiding([91; 32], true),
                },
                prefix: vec![100; 24],
                label: "SYNTHETIC-numerical-only-not-a-PCS-proof".into(),
            }],
            vec![
                Anchor {
                    id: "a".into(),
                    node: 0,
                    origin: 0,
                    index: 24,
                },
                Anchor {
                    id: "b".into(),
                    node: 1,
                    origin: 0,
                    index: 25,
                },
                Anchor {
                    id: "out".into(),
                    node: out,
                    origin: 0,
                    index: 26,
                },
            ],
            &controls,
            json!({"scope":"synthetic-unit-numerical-only"}),
            streaming::Limits {
                max_total_bytes: 1 << 30,
                max_events: 128,
            },
        )
        .unwrap();
        let required = vec!["synthetic-unit-component".to_owned()];
        let s = Statement::new_bundle_streaming(
            &required,
            vec![(required[0].clone(), child)],
            json!({"scope":"synthetic-unit-aggregate-numerical-only"}),
            streaming::Limits {
                max_total_bytes: 1 << 30,
                max_events: 128,
            },
        )
        .unwrap();
        assert_eq!(
            s.plan.parts.len(),
            2,
            "one arithmetic packet and aggregate ONE"
        );
        let mut words = vec![0; 16384];
        words[..24].fill(100);
        words[24..27].copy_from_slice(&[controls[0], controls[1], 3f32.to_bits()]);
        (
            PreparedPrivateTrainingBundle {
                statement: s,
                required_components: required,
                coverage: json!({"required_interfaces_closed":true}),
                component_census: json!([]),
                numerical_constraint_parts: vec![0],
            },
            vec![words],
        )
    }

    #[test]
    fn opt_in_checks_final_one_and_preserves_default_report_semantics() {
        let (bundle, words) = tiny_bundle();
        let before = bundle.statement.packet_plan_digest().unwrap();
        let default = bundle.check_original_words(&words).unwrap();
        assert_eq!(default["compiled_constraint_packets_checked"], 1);
        assert_eq!(
            default["FP32_constraint_packets_checked"],
            "fixed-first-middle-last-per-numerical-component"
        );
        assert!(default.get("constraint_check_mode").is_none());
        let mut progress = Vec::new();
        let all = bundle
            .check_original_words_all_packets(&words, &mut |done, total| {
                progress.push((done, total))
            })
            .unwrap();
        assert_eq!(all["compiled_constraint_packets_checked"], 2);
        assert_eq!(all["actual_constraint_packets_checked"], 2);
        assert_eq!(all["control_constraint_packets_checked"], 2);
        assert_eq!(all["all_compiled_constraint_packets_checked"], true);
        assert_eq!(all["different_words"], 0);
        assert_eq!(all["whole_training_verified"], false);
        assert_eq!(all["cryptographic_proof_verified"], false);
        assert_eq!(all["original_messages_PCS_authenticated"], false);
        assert_eq!(progress, vec![(0, 2), (1, 2), (2, 2)]);
        assert_eq!(before, bundle.statement.packet_plan_digest().unwrap());
    }

    #[test]
    fn anchor_mismatch_rejects_before_any_packet_progress() {
        let (bundle, mut words) = tiny_bundle();
        words[0][26] ^= 1;
        let mut called = false;
        assert!(
            bundle
                .check_original_words_all_packets(&words, &mut |_, _| called = true)
                .is_err()
        );
        assert!(!called);
    }
}
