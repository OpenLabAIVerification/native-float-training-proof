//! Host witness preparation for a complete eleven-tensor numerical CPU handoff.
//!
//! These are private prover values, never a public proof or a substitute for
//! authenticated full_backward/native_optimizer_full/commitment joins. Both
//! executions use one fixed public profile; unsupported checkpoints fail closed.
use super::{checkpoint, fp32_backward};
use crate::goldilocks::Goldilocks as B;
use checkpoint::ExecutionCheckpoint;
use zkml_reduction::adamw_ssa::{
    AdamwInput,
    private_recipe::{LogicalTensorChunk, Recipe, execute_private_recipe_chunk},
    private_updated_shadow::{updated_fp8_shadow, updated_gain_proxy},
};
use zkml_reduction::private_training::{fp32_backward as backward, step_circuit as step};

pub const LENGTHS: [usize; 11] = [16, 16, 16, 16, 16, 8, 8, 8, 4, 4, 4];
pub const PARAMETERS: usize = 116;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Profile,
    Conversion,
    Execution(checkpoint::Error),
    Backward,
    Optimizer,
    Continuity,
}
pub struct ExecutedPair {
    pub first: step::Trace,
    pub second: step::Trace,
    pub execution: [ExecutionCheckpoint; 2],
    pub initial_masters: Vec<Vec<u32>>,
    pub gradients: [Vec<Vec<u32>>; 2],
    /// Per tensor [w1,m1,v1,w2,m2,v2], each vector in its original logical order.
    pub optimizer_outputs: Vec<Vec<u32>>,
}
/// Widen ONLY exact source-grid declarations for existing casts. The quantum,
/// rounding rules, adaptive scale recipe, RMSNorm input grids/scales/epsilon and
/// three shifted loss targets are unchanged. The head exp profile is explicitly
/// fixed at F46/six digits to admit F20 gain products; it is a declared bounded
/// CPU approximation, not an assertion about any stock native softmax.
pub fn full_gain_profile(base: &step::Profile) -> Result<step::Profile, Error> {
    base.validate().map_err(|_| Error::Profile)?;
    if !base.norms.iter().all(|n| n.trainable_gains) {
        return Err(Error::Profile);
    }
    let mut p = base.clone();
    p.attention.n1_frac = p.norms[0].params.in_frac + p.norms[0].params.r_frac + 20;
    p.attention.rope_out_frac = 27;
    p.attention.v_pre_frac = 18;
    p.attention.attn_frac = 22;
    p.mlp.x2_frac = 21;
    p.mlp.gate_frac = p.norms[1].params.in_frac + p.norms[1].params.r_frac + 20 + 9;
    p.mlp.h_frac = p.mlp.gate_frac + 9;
    p.mlp.out_frac = base.mlp.out_frac;
    p.mlp.x3_frac = 21;
    p.probability.config.frac_bits = p.norms[2].params.in_frac + p.norms[2].params.r_frac + 20 + 9;
    p.probability.config.num_digits = 6;
    p.validate().map_err(|_| Error::Profile)?;
    backward::build(&p).map_err(|_| Error::Profile)?;
    Ok(p)
}
fn shape(values: &[Vec<u32>]) -> Result<(), Error> {
    if values.len() != 11 || values.iter().zip(LENGTHS).any(|(v, n)| v.len() != n) {
        return Err(Error::Shape);
    }
    Ok(())
}
pub fn execution_checkpoint(masters: &[Vec<u32>]) -> Result<ExecutionCheckpoint, Error> {
    shape(masters)?;
    let mut weights = Vec::with_capacity(11);
    for (role, tensor) in masters.iter().enumerate() {
        let values = tensor
            .iter()
            .map(|&w| {
                if role < 8 {
                    updated_fp8_shadow(w).map(|q| B::from(q.field_word))
                } else {
                    updated_gain_proxy(w).map(B::from)
                }
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| Error::Conversion)?;
        weights.push(values);
    }
    Ok(ExecutionCheckpoint { weights })
}
pub fn numeric_gradients(
    profile: &step::Profile,
    trace: &step::Trace,
    checkpoint: &ExecutionCheckpoint,
) -> Result<Vec<Vec<u32>>, Error> {
    let collected =
        fp32_backward::collect(profile, trace, checkpoint).map_err(|_| Error::Backward)?;
    let recipe = backward::build(profile).map_err(|_| Error::Backward)?;
    let g = recipe
        .gradient_words(&collected.fp32_inputs)
        .map_err(|_| Error::Backward)?;
    shape(&g)?;
    Ok(g)
}
fn updates(
    masters: &[Vec<u32>],
    g1: &[Vec<u32>],
    g2: &[Vec<u32>],
    recipe: &Recipe,
) -> Result<Vec<Vec<u32>>, Error> {
    shape(masters)?;
    shape(g1)?;
    shape(g2)?;
    (0..11)
        .map(|role| {
            execute_private_recipe_chunk(
                &AdamwInput {
                    weights: masters[role].clone(),
                    gradients: [g1[role].clone(), g2[role].clone()],
                },
                recipe,
                LogicalTensorChunk::full(LENGTHS[role]),
            )
            .map_err(|_| Error::Optimizer)
        })
        .collect()
}
pub fn execute_pair(
    profile: &step::Profile,
    initial_masters: Vec<Vec<u32>>,
    ids: [&[usize]; 2],
    recipe: &Recipe,
) -> Result<ExecutedPair, Error> {
    shape(&initial_masters)?;
    let first_exec = execution_checkpoint(&initial_masters)?;
    let first = checkpoint::execute(profile, &first_exec, ids[0]).map_err(Error::Execution)?;
    let g1 = numeric_gradients(profile, &first, &first_exec)?;
    let zero = LENGTHS.iter().map(|&n| vec![0; n]).collect::<Vec<_>>();
    let preliminary = updates(&initial_masters, &g1, &zero, recipe)?;
    let next_masters = preliminary
        .iter()
        .zip(LENGTHS)
        .map(|(v, n)| v[..n].to_vec())
        .collect::<Vec<_>>();
    let second_exec = execution_checkpoint(&next_masters)?;
    let second = checkpoint::execute(profile, &second_exec, ids[1]).map_err(Error::Execution)?;
    let g2 = numeric_gradients(profile, &second, &second_exec)?;
    let optimizer_outputs = updates(&initial_masters, &g1, &g2, recipe)?;
    for ((before, after), n) in preliminary.iter().zip(&optimizer_outputs).zip(LENGTHS) {
        if before[..3 * n] != after[..3 * n] {
            return Err(Error::Continuity);
        }
    }
    Ok(ExecutedPair {
        first,
        second,
        execution: [first_exec, second_exec],
        initial_masters,
        gradients: [g1, g2],
        optimizer_outputs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_training::step_tests;
    use ark_ff::PrimeField;
    use zkml_reduction::private_training::token_binding_circuit::LabelRule;
    fn fixture() -> (step::Profile, Vec<Vec<u32>>, Vec<usize>) {
        let (base, t) = step_tests::capture_with_gains(false, LabelRule::ShiftedNextToken);
        let profile = full_gain_profile(&base).unwrap();
        let masters = t
            .weights
            .iter()
            .enumerate()
            .map(|(role, v)| {
                v.iter()
                    .map(|&x| {
                        backward::source_bits(
                            if role < 8 {
                                backward::SourceKind::Fp8
                            } else {
                                backward::SourceKind::ExactDyadic { frac: 20, bits: 22 }
                            },
                            x,
                        )
                        .unwrap()
                    })
                    .collect()
            })
            .collect();
        let ids = t
            .tokens
            .iter()
            .map(|x| x.into_bigint().0[0] as usize)
            .collect();
        (profile, masters, ids)
    }
    #[test]
    fn full_checkpoint_recomputes_all_tensors_after_real_adamw_updates() {
        let (profile, masters, ids) = fixture();
        let recipe = Recipe {
            beta1: 0.5f32.to_bits(),
            beta2: 0.75f32.to_bits(),
            epsilon: 2f32.powi(-40).to_bits(),
            weight_decay: 0.01f32.to_bits(),
            learning_rates: [2f32.powi(-16).to_bits(), 2f32.powi(-17).to_bits()],
        };
        let executed = execute_pair(&profile, masters, [&ids, &ids], &recipe);
        if let Err(e) = &executed {
            eprintln!("FULL_CHECKPOINT_PROFILE {profile:?} ERROR {e:?}");
        }
        let executed = executed.unwrap();
        for (trace, index) in [(&executed.first, 0), (&executed.second, 1)] {
            let c = step::compile(&profile, trace).unwrap();
            c.circuit.check().unwrap();
            let chunks=zkml_reduction::private_training::argument::program_chunks(&c.circuit.program).unwrap();
            eprintln!("FULL_CHECKPOINT_CIRCUIT step={index} wires={} linear={} mul={} chunks={}",c.circuit.program.wires,c.circuit.program.linear.len(),c.circuit.program.mul.len(),chunks.len());
            assert_eq!(trace.weights, executed.execution[index].weights);
            assert_eq!(trace.weights.iter().map(Vec::len).sum::<usize>(), 116);
        }
        let mut changed = 0;
        for (role, &n) in LENGTHS.iter().enumerate() {
            assert_eq!(executed.optimizer_outputs[role].len(), 6 * n);
            assert_eq!(executed.gradients[0][role].len(), n);
            for i in 0..n {
                changed += usize::from(
                    executed.initial_masters[role][i] != executed.optimizer_outputs[role][i],
                );
            }
        }
        assert!(changed > 1);
        for role in 8..11 {
            assert_ne!(
                executed.execution[0].weights[role], executed.execution[1].weights[role],
                "gainrole{role} remained entirely unchanged"
            );
        }
        assert_ne!(executed.first.logits, executed.second.logits);
        assert_ne!(executed.gradients[0], executed.gradients[1]);
        eprintln!("FULL_CHECKPOINT_CHANGED_RAW {changed}/116 profile={profile:?}");
    }
}
