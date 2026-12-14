use super::*;
use crate::private_training::step_tests;
use ark_ff::PrimeField;

fn assert_trace_equal(actual: &step::Trace, expected: &step::Trace) {
    assert_eq!(actual.tokens, expected.tokens);
    assert_eq!(actual.weights, expected.weights);
    assert_eq!(actual.gradients, expected.gradients);
    assert_eq!(actual.attention, expected.attention);
    assert_eq!(actual.mlp, expected.mlp);
    assert_eq!(actual.norms, expected.norms);
    assert_eq!(actual.logits, expected.logits);
    assert_eq!(actual.probabilities, expected.probabilities);
    assert_eq!(actual.logit_gradient, expected.logit_gradient);
    assert_eq!(actual.grad_normalized, expected.grad_normalized);
    assert_eq!(actual.head_gradient, expected.head_gradient);
    assert_eq!(actual.scatter, expected.scatter);
    assert_eq!(actual.scalar_loss, expected.scalar_loss);
}
#[test]
fn supplied_unit_gain_checkpoint_matches_the_original_complete_cpu_trace() {
    for repeated in [false, true] {
        let (profile, reference) =
            step_tests::capture_with_gains(repeated, LabelRule::ShiftedNextToken);
        let checkpoint = ExecutionCheckpoint {
            weights: reference.weights.clone(),
        };
        let ids = reference
            .tokens
            .iter()
            .map(|x| x.into_bigint().0[0] as usize)
            .collect::<Vec<_>>();
        let actual = execute(&profile, &checkpoint, &ids).unwrap();
        assert_trace_equal(&actual, &reference);
    }
}

/// Explicit correctness fixture, not a numerical profile selected from secret
/// updates. Zero decoder matrices leave the residual stream equal to the FP8
/// embedding rows (denominator at most2^4), so all three RMSNorm input grids are
/// fixed at4. Nonunit gains still participate in every norm's actual output,
/// and the head's signed fractional gains affect logits/loss/backward.
fn fractional_gain_fixture() -> (step::Profile, ExecutionCheckpoint, Vec<usize>) {
    let (mut profile, reference) =
        step_tests::capture_with_gains(false, LabelRule::ShiftedNextToken);
    for n in &mut profile.norms {
        n.params.in_frac = 4;
        n.params.r_frac = 6;
    }
    // This fixed fixture admits half-integer gains: input F4 times row
    // scale F6 times gain F1 is exactly representable on the F11 source
    // grid. Source and target fractions rise together, so the numerical FP8
    // cast is unchanged; no private value is rounded onto the old F10 grid.
    profile.attention.n1_frac = 11;
    let mut weights = reference.weights;
    for matrix in &mut weights[1..8] {
        matrix.fill(B::zero());
    }
    let half = B::from(2u64).inverse().unwrap();
    weights[8] = vec![B::from(3u64) * half, -half, B::from(2u64), -B::one()];
    weights[9] = vec![-half, B::from(3u64) * half, -B::one(), B::from(2u64)];
    weights[10] = vec![B::from(3u64) * half, -half, B::from(2u64), -B::one()];
    (profile, ExecutionCheckpoint { weights }, vec![1, 0, 3, 2])
}
#[test]
fn signed_fractional_gains_are_recomputed_in_both_passes_and_all_eleven_tensors() {
    let (profile, checkpoint, ids) = fractional_gain_fixture();
    let actual = execute(&profile, &checkpoint, &ids).unwrap();
    let compiled = step::compile(&profile, &actual).unwrap();
    compiled.circuit.check().unwrap();
    assert_eq!(actual.weights.len(), 11);
    assert_eq!(actual.gradients.len(), 11);
    assert_eq!(actual.weights.iter().map(Vec::len).sum::<usize>(), 116);
    assert_eq!(compiled.groups.len(), 24);
    let mut unit = ExecutionCheckpoint {
        weights: checkpoint.weights.clone(),
    };
    for gain in &mut unit.weights[8..] {
        gain.fill(B::one());
    }
    let original = execute(&profile, &unit, &ids).unwrap();
    assert_ne!(actual.logits, original.logits);
    assert_ne!(actual.grad_normalized, original.grad_normalized);
    assert_ne!(actual.gradients[10], original.gradients[10]);
    for index in 0..3 {
        assert_ne!(actual.norms[index][2], original.norms[index][2]);
        assert_eq!(actual.norms[index][5], checkpoint.weights[index + 8]);
        assert_eq!(actual.norms[index][6], actual.gradients[index + 8]);
    }
    // Check actual CPU-produced nonunit-gain gradients, including zero-valued
    // gradient tensors; no parameter may disappear from the approved relation.
    for name in step::weight_names(&profile) {
        let mut witness = compiled.circuit.witness.clone();
        witness[compiled.nodes[&format!("g-{name}")][0]] += B::one();
        assert!(
            compiled.circuit.program.check(&witness).is_err(),
            "missing gradient {name}"
        );
    }
}
#[test]
fn changed_checkpoint_values_drive_a_new_forward_loss_and_backward() {
    let (profile, mut checkpoint, ids) = fractional_gain_fixture();
    let previous = execute(&profile, &checkpoint, &ids).unwrap();
    // Swapping two embedding features changes supplied values but preserves
    // every row's sum of squares and this fixture's preapproved norm grids.
    checkpoint.weights[0].swap(4, 5);
    checkpoint.weights[10].swap(0, 1);
    let next = execute(&profile, &checkpoint, &ids).unwrap();
    step::compile(&profile, &next)
        .unwrap()
        .circuit
        .check()
        .unwrap();
    assert_eq!(next.weights, checkpoint.weights);
    assert_ne!(next.attention[0], previous.attention[0]);
    assert_ne!(next.logits, previous.logits);
    assert_ne!(next.gradients, previous.gradients);
    // The supplied updated gain is used, not a vector of appended ones.
    assert_eq!(next.norms[2][5], checkpoint.weights[10]);
}
#[test]
fn unsupported_checkpoint_shapes_ids_and_private_grid_values_fail_closed() {
    let (profile, mut checkpoint, ids) = fractional_gain_fixture();
    assert!(matches!(
        execute(&profile, &checkpoint, &[1, 0, 3, 4]),
        Err(Error::Token)
    ));
    assert!(matches!(
        execute(&profile, &checkpoint, &[1, 0, 3]),
        Err(Error::Shape)
    ));
    checkpoint.weights.pop();
    assert!(matches!(
        execute(&profile, &checkpoint, &ids),
        Err(Error::Shape)
    ));
    let (_, mut checkpoint, _) = fractional_gain_fixture();
    checkpoint.weights[0][0] = B::from(3u64).inverse().unwrap();
    assert!(matches!(
        execute(&profile, &checkpoint, &ids),
        Err(Error::Weight)
    ));
    let (_, mut checkpoint, _) = fractional_gain_fixture();
    checkpoint.weights[10][0] = wide::pow2::<B>(-50);
    // This finer private gain cannot be represented by the fixed public head
    // profile. The executor must refuse it instead of retuning that profile.
    assert!(execute(&profile, &checkpoint, &ids).is_err());
}
