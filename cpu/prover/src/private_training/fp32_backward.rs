//! Private forward-leaf witness collection for the declared FP32 backward graph.
//! This is NOT proof orchestration. The outer argument must authenticate every
//! field leaf, its bounded conversion, and token selectors against the forward
//! proof. No old FIELD backward gradient is used as a numerical oracle.
use super::checkpoint::ExecutionCheckpoint;
use crate::dyadic::Dyadic;
use crate::goldilocks::Goldilocks as B;
use ark_ff::{PrimeField, Zero};
use std::collections::BTreeMap;
use zkml_reduction::private_training::{
    attention_circuit as attention, fp32_backward as shared, mlp_circuit as mlp,
    numeric_circuit::{self as numeric, CastProfile, Format},
    step_circuit as step,
};
use zkml_reduction::stark::{layer_ext, requant_ext::round_div_i128};
use zkml_reduction::{wide, wide_exp::WideExpTables};
pub struct Collected {
    pub field_values: Vec<B>,
    pub fp32_inputs: Vec<u32>,
    pub recipe_digest: [u8; 32],
}
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Error {
    Shape,
    Checkpoint,
    Token,
    Numeric,
    Source(shared::Error),
}
fn mm(a: &[B], b: &[B], rows: usize, inner: usize, cols: usize) -> Vec<B> {
    (0..rows * cols)
        .map(|ij| {
            (0..inner)
                .map(|k| a[(ij / cols) * inner + k] * b[k * cols + ij % cols])
                .sum()
        })
        .collect()
}
fn trans(a: &[B], rows: usize, cols: usize) -> Vec<B> {
    (0..a.len())
        .map(|i| a[(i % rows) * cols + i / rows])
        .collect()
}
fn cast(values: &[B], fraction: u32) -> Result<Vec<B>, Error> {
    numeric::cast_values(
        &CastProfile {
            format: Format::Fp8,
            source_frac: fraction,
            target_frac: fraction,
        },
        values,
    )
    .map_err(|_| Error::Numeric)
}
fn signed(value: B, frac: u32, bits: u32) -> Result<i128, Error> {
    let (sign, m) = wide::decompose_exact_dyadic(value, frac, bits).ok_or(Error::Numeric)?;
    Ok(if sign { -(m as i128) } else { m as i128 })
}
fn rotate(value: &[B], cos: &[B], sin: &[B]) -> Vec<B> {
    (0..value.len())
        .map(|j| value[j] * cos[j] + value[j ^ 1] * sin[j])
        .collect()
}
fn attention_leaves(
    p: &attention::Profile,
    normalized: &[B],
    weights: &[Vec<B>],
) -> Result<[Vec<B>; 5], Error> {
    let operand = cast(normalized, p.n1_frac)?;
    let q_pre = mm(&operand, &weights[1], 4, 4, 4);
    let k_pre = mm(&operand, &weights[3], 4, 4, 4);
    let v_pre = mm(&operand, &weights[4], 4, 4, 4);
    let (cos, sin) = p.rope.tables::<B>();
    let q = cast(&rotate(&q_pre, &cos.evals, &sin.evals), p.rope_out_frac)?;
    let k = cast(&rotate(&k_pre, &cos.evals, &sin.evals), p.rope_out_frac)?;
    let v = cast(&v_pre, p.v_pre_frac)?;
    let scores = mm(&q, &trans(&k, 4, 4), 4, 4, 4);
    let cfg = p.exp_config().map_err(|_| Error::Numeric)?;
    let tables = WideExpTables::<B>::new(cfg);
    let mask = -wide::pow2::<B>(layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    let scaled = scores
        .iter()
        .enumerate()
        .map(|(i, &x)| {
            signed(
                x * wide::pow2::<B>(-1) + if i % 4 > i / 4 { mask } else { B::zero() },
                cfg.frac_bits,
                55,
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut probabilities = Vec::with_capacity(16);
    for row in 0..4 {
        let maximum = *scaled[row * 4..row * 4 + 4].iter().max().unwrap();
        let exp = scaled[row * 4..row * 4 + 4]
            .iter()
            .map(|&x| {
                let delta = maximum - x;
                if !(0..1i128 << 56).contains(&delta) {
                    Err(Error::Numeric)
                } else {
                    Ok(tables.exp_fixed_from_delta(delta as u64))
                }
            })
            .collect::<Result<Vec<_>, _>>()?;
        let den = exp.iter().sum::<u64>();
        if den == 0 || den >= 1 << 23 {
            return Err(Error::Numeric);
        }
        for n in exp {
            let q = round_div_i128((n as i128) << 16, den as i128);
            probabilities.push(B::from(q as u64) * wide::pow2::<B>(-16));
        }
    }
    Ok([operand, q, k, v, probabilities])
}
/// Collect the exact ordered field-leaf vector and its host FP32 conversion.
/// Correct bindings are a proof obligation of the caller, not established by
/// this successful executor call. Full FIELD backward tensors are ignored.
pub fn collect(
    p: &step::Profile,
    t: &step::Trace,
    checkpoint: &ExecutionCheckpoint,
) -> Result<Collected, Error> {
    let recipe = shared::build(p).map_err(Error::Source)?;
    if t.weights != checkpoint.weights {
        return Err(Error::Checkpoint);
    }
    if t.weights.len() != 11
        || t.weights
            .iter()
            .zip(step::weight_lengths(p))
            .any(|(v, n)| v.len() != n)
        || t.norms
            .iter()
            .any(|n| n.len() < 3 || n[0].len() != 16 || n[1].len() != 4 || n[2].len() != 16)
        || t.attention.len() < 2
        || t.attention[1].len() != 16
        || t.mlp.len() < 11
        || [6, 7, 8, 10].iter().any(|&i| t.mlp[i].len() != 8)
        || t.probabilities.len() != 16
        || t.tokens.len() != 4
    {
        return Err(Error::Shape);
    }
    let mut values = BTreeMap::<String, Vec<B>>::new();
    for (name, w) in step::weight_names(p).iter().zip(&checkpoint.weights) {
        values.insert(format!("weight/{name}"), w.clone());
    }
    for (i, name) in ["norm-attention", "norm-mlp", "norm-head"]
        .iter()
        .enumerate()
    {
        values.insert(format!("{name}/x"), t.norms[i][0].clone());
        values.insert(format!("{name}/r"), t.norms[i][1].clone());
        if i > 0 {
            values.insert(format!("{name}/y"), t.norms[i][2].clone());
        }
    }
    values.insert("mlp/up".into(), t.mlp[7].clone());
    values.insert("mlp/silu".into(), t.mlp[8].clone());
    values.insert("mlp/h-operand".into(), t.mlp[10].clone());
    // Rebuild the derivative from the actual FORWARD gate and approved table;
    // do not trust a value copied from any old backward numerical trace.
    let alphabet = (0..256)
        .map(|code| crate::fp8::Fp8::from_bits(code).to_field::<B>())
        .collect::<Vec<_>>();
    let bins = cast(&t.mlp[6], p.mlp.gate_frac)?;
    let table = mlp::silu_table(true);
    let prime = bins
        .iter()
        .map(|x| {
            alphabet
                .iter()
                .position(|v| v == x)
                .map(|i| table[i])
                .ok_or(Error::Numeric)
        })
        .collect::<Result<Vec<_>, _>>()?;
    values.insert("mlp/silu-prime".into(), prime);
    let leaves = attention_leaves(&p.attention, &t.attention[1], &checkpoint.weights)?;
    for (name, value) in [
        "attention/operand",
        "attention/q",
        "attention/k",
        "attention/v",
        "attention/p16",
    ]
    .into_iter()
    .zip(leaves)
    {
        values.insert(name.into(), value);
    }
    values.insert("head/probabilities".into(), t.probabilities.clone());
    let mut selectors = vec![B::zero(); 16];
    for (i, token) in t.tokens.iter().enumerate() {
        let id = token.into_bigint().0[0] as usize;
        if id >= 4 {
            return Err(Error::Token);
        }
        selectors[i * 4 + id] = B::from(1u64);
    }
    values.insert("tokens/selectors".into(), selectors);
    let mut field_values = Vec::with_capacity(recipe.graph.input_len);
    let mut fp32_inputs = Vec::with_capacity(recipe.graph.input_len);
    for spec in &recipe.sources {
        let source = values.remove(&spec.name).ok_or(Error::Shape)?;
        if source.len() != spec.len || field_values.len() != spec.offset {
            return Err(Error::Shape);
        }
        for value in source {
            fp32_inputs.push(shared::source_bits(spec.kind, value).map_err(Error::Source)?);
            field_values.push(value);
        }
    }
    if !values.is_empty() || field_values.len() != recipe.graph.input_len {
        return Err(Error::Shape);
    }
    Ok(Collected {
        field_values,
        fp32_inputs,
        recipe_digest: recipe.digest().map_err(Error::Source)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::private_training::step_tests;
    #[test]
    fn collected_forward_inputs_are_independent_of_old_field_backward_values() {
        let (profile, mut trace) = step_tests::capture_with_gains(
            true,
            zkml_reduction::private_training::token_binding_circuit::LabelRule::ShiftedNextToken,
        );
        let checkpoint = ExecutionCheckpoint {
            weights: trace.weights.clone(),
        };
        let initial = collect(&profile, &trace, &checkpoint).unwrap();
        assert_eq!(initial.field_values.len(), 352);
        assert_eq!(initial.fp32_inputs.len(), 352);
        let recipe = shared::build(&profile).unwrap();
        let gradients = recipe.gradient_words(&initial.fp32_inputs).unwrap();
        assert_eq!(gradients.iter().map(Vec::len).sum::<usize>(), 116);
        for values in &mut trace.gradients {
            for value in values {
                *value += B::from(1u64);
            }
        }
        for norm in &mut trace.norms {
            // Preserve forward gain slot5; only gradient slots3,4,6 change.
            for index in [3, 4, 6] {
                for value in &mut norm[index] {
                    *value += B::from(1u64);
                }
            }
        }
        for values in &mut trace.mlp[15..] {
            for value in values {
                *value += B::from(1u64);
            }
        }
        for values in &mut trace.attention[3..5] {
            for value in values {
                *value += B::from(1u64);
            }
        }
        for values in &mut trace.attention[9..] {
            for value in values {
                *value += B::from(1u64);
            }
        }
        trace.logit_gradient.fill(B::from(7u64));
        trace.grad_normalized.fill(B::from(7u64));
        trace.head_gradient.fill(B::from(7u64));
        trace.scatter.fill(B::from(7u64));
        let changed = collect(&profile, &trace, &checkpoint).unwrap();
        assert_eq!(initial.field_values, changed.field_values);
        assert_eq!(initial.fp32_inputs, changed.fp32_inputs);
        assert_eq!(initial.recipe_digest, changed.recipe_digest);
    }
    #[test]
    fn source_collection_rejects_checkpoint_mismatch_and_out_of_bound_weights() {
        let (profile, trace) = step_tests::capture_with_gains(
            false,
            zkml_reduction::private_training::token_binding_circuit::LabelRule::ShiftedNextToken,
        );
        let mut checkpoint = ExecutionCheckpoint {
            weights: trace.weights.clone(),
        };
        checkpoint.weights[0][0] += B::from(1u64);
        assert!(matches!(
            collect(&profile, &trace, &checkpoint),
            Err(Error::Checkpoint)
        ));
        let mut checkpoint = ExecutionCheckpoint {
            weights: trace.weights.clone(),
        };
        checkpoint.weights[0][0] = B::from(4u64);
        let mut trace = trace;
        trace.weights = checkpoint.weights.clone();
        assert!(collect(&profile, &trace, &checkpoint).is_err());
    }
}
