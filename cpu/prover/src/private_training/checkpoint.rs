//! Checkpoint-aware witness execution for the declared bounded private CPU step.
//!
//! This computes the numerical recipe; it is not a proof or a stock GPU
//! reference. The caller supplies an already approved public profile. No grid,
//! scale or profile is inferred from secret checkpoint values and published.
//! Adaptive MLP scales remain witness-local through the shared private-scale
//! executor. Unsupported checkpoint/profile combinations fail closed.
use crate::dyadic::Dyadic;
use crate::goldilocks::Goldilocks as B;
use ark_ff::{Field, One, Zero};
use zkml_reduction::private_training::{
    attention_circuit as attention, head_probability_circuit as probability, loss_circuit as loss,
    mlp_circuit as mlp, norm_circuit as norm,
    numeric_circuit::{self as numeric, CastProfile, Format},
    private_mlp_scale_circuit as private_scale, step_circuit as step,
    token_binding_circuit::LabelRule,
};
use zkml_reduction::stark::requant_ext::round_div_i128;
use zkml_reduction::wide;
use zkml_reduction::wide_exp::WideExpTables;

/// Execution values, not raw optimizer master encodings. Canonical order is
/// `step::weight_names(profile)`: eight matrix tensors followed by three gains.
/// The outer chain must prove each optimizer-master to execution-value join.
pub struct ExecutionCheckpoint {
    pub weights: Vec<Vec<B>>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Profile,
    Shape,
    Token,
    Weight,
    Domain(&'static str),
    Cast,
    Probability,
    Loss,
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
fn transpose(a: &[B], rows: usize, cols: usize) -> Vec<B> {
    (0..a.len())
        .map(|i| a[(i % rows) * cols + i / rows])
        .collect()
}
fn add(a: &[B], b: &[B]) -> Vec<B> {
    a.iter().zip(b).map(|(&a, &b)| a + b).collect()
}
fn product(a: &[B], b: &[B]) -> Vec<B> {
    a.iter().zip(b).map(|(&a, &b)| a * b).collect()
}
fn cast(values: &[B], format: Format, source_frac: u32, target_frac: u32) -> Result<Vec<B>, Error> {
    numeric::cast_values(
        &CastProfile {
            format,
            source_frac,
            target_frac,
        },
        values,
    )
    .map_err(|_| Error::Cast)
}
fn integer(value: B, frac: u32, bits: u32, label: &'static str) -> Result<i128, Error> {
    let (negative, magnitude) =
        wide::decompose_exact_dyadic(value, frac, bits).ok_or(Error::Domain(label))?;
    Ok(if negative {
        -(magnitude as i128)
    } else {
        magnitude as i128
    })
}
fn field(value: i128) -> B {
    if value < 0 {
        -B::from(value.unsigned_abs() as u64)
    } else {
        B::from(value as u64)
    }
}
fn quotient(value: B, denominator: u64, fraction: u32) -> Result<B, Error> {
    if denominator == 0 || denominator >= 1 << 23 {
        return Err(Error::Domain("attention denominator"));
    }
    let n = integer(value, fraction, 59, "attention quotient numerator")?;
    let q = round_div_i128(n, denominator as i128);
    if q.unsigned_abs() >= 1u128 << 36 {
        return Err(Error::Domain("attention quotient magnitude"));
    }
    Ok(field(q) * wide::pow2::<B>(-(fraction as i32)))
}
fn rope(value: &[B], cos: &[B], sin: &[B], transposed: bool) -> Vec<B> {
    (0..value.len())
        .map(|j| value[j] * cos[j] + value[j ^ 1] * sin[if transposed { j ^ 1 } else { j }])
        .collect()
}
struct NormForward {
    input: Vec<B>,
    scale: Vec<B>,
    output: Vec<B>,
    gains: Vec<B>,
}
fn normalize(p: &norm::Profile, input: &[B], gains: &[B]) -> Result<NormForward, Error> {
    let params = &p.params;
    let magnitudes = input
        .iter()
        .map(|&x| {
            wide::decompose_exact_dyadic(x, params.in_frac, norm::INPUT_MAGNITUDE_BITS as u32)
                .map(|(_, m)| m)
                .ok_or(Error::Domain("normalization input grid"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Match the canonical source-grid obligation of the private norm circuit.
    if params.in_frac > 0 && !magnitudes.iter().any(|m| m & 1 == 1) {
        return Err(Error::Domain("normalization noncanonical input grid"));
    }
    let mut scales = Vec::with_capacity(4);
    for row in 0..4 {
        let sum = magnitudes[row * 4..row * 4 + 4]
            .iter()
            .try_fold(params.eps_magnitude as u128, |sum, &m| {
                sum.checked_add(m as u128 * m as u128)
            })
            .ok_or(Error::Domain("normalization integer sum"))?;
        if sum >= 1u128 << params.s_mag_bits::<B>() {
            return Err(Error::Domain("normalization integer bound"));
        }
        let s = B::from(sum as u64) * wide::pow2::<B>(-(params.ms_frac() as i32));
        let real = crate::resident::reduce::drmsnorm_s_real(s, params.ms_frac());
        if !real.is_finite() || real <= 0.0 {
            return Err(Error::Domain("normalization positive mean square"));
        }
        let magnitude = crate::reduce::rsqrt_magnitude(real, params.r_frac);
        if !params.check_rsqrt_at(s, magnitude, params.ms_frac()) {
            return Err(Error::Domain(
                "normalization reciprocal-square-root accuracy",
            ));
        }
        scales.push(B::from(magnitude) * wide::pow2::<B>(-(params.r_frac as i32)));
    }
    let output = (0..16)
        .map(|i| input[i] * scales[i / 4] * gains[i % 4])
        .collect();
    Ok(NormForward {
        input: input.to_vec(),
        scale: scales,
        output,
        gains: gains.to_vec(),
    })
}
fn norm_backward(n: &NormForward, incoming: &[B]) -> (Vec<B>, Vec<B>) {
    let mut gradient = vec![B::zero(); 16];
    let mut gains = vec![B::zero(); 4];
    for row in 0..4 {
        let r = n.scale[row];
        let dot = (0..4)
            .map(|d| incoming[row * 4 + d] * n.gains[d] * n.input[row * 4 + d])
            .sum::<B>();
        for d in 0..4 {
            let i = row * 4 + d;
            gradient[i] =
                r * incoming[i] * n.gains[d] - r * r * r * dot * n.input[i] * wide::pow2::<B>(-2);
            gains[d] += incoming[i] * n.input[i] * r;
        }
    }
    (gradient, gains)
}
fn norm_trace(
    n: NormForward,
    incoming: Vec<B>,
    gradient: Vec<B>,
    gain_gradient: Vec<B>,
    trainable: bool,
) -> Vec<Vec<B>> {
    let mut values = vec![n.input, n.scale, n.output, incoming, gradient];
    if trainable {
        values.extend([n.gains, gain_gradient]);
    }
    values
}

/// Recompute a complete forward/loss/backward witness from the supplied
/// checkpoint and ordered IDs. Normalization gains participate in BOTH passes.
/// All fixed-point grids are supplied in `profile`, never chosen from values.
pub fn execute(
    profile: &step::Profile,
    checkpoint: &ExecutionCheckpoint,
    token_ids: &[usize],
) -> Result<step::Trace, Error> {
    profile.validate().map_err(|_| Error::Profile)?;
    if !profile.mlp.private_h_scales || profile.loss.label_rule != LabelRule::ShiftedNextToken {
        return Err(Error::Profile);
    }
    let lengths = step::weight_lengths(profile);
    if token_ids.len() != 4
        || checkpoint.weights.len() != lengths.len()
        || checkpoint
            .weights
            .iter()
            .zip(&lengths)
            .any(|(values, &n)| values.len() != n)
    {
        return Err(Error::Shape);
    }
    if token_ids.iter().any(|&id| id >= 4) {
        return Err(Error::Token);
    }
    let weights = &checkpoint.weights;
    let alphabet = (0..256)
        .map(|code| crate::fp8::Fp8::from_bits(code).to_field::<B>())
        .collect::<Vec<_>>();
    if weights[..8].iter().flatten().any(|v| !alphabet.contains(v)) {
        return Err(Error::Weight);
    }
    let gain = |index: usize| {
        if profile.norms[0].trainable_gains {
            weights[8 + index].clone()
        } else {
            vec![B::one(); 4]
        }
    };
    let x0 = token_ids
        .iter()
        .flat_map(|&id| weights[0][id * 4..id * 4 + 4].iter().copied())
        .collect::<Vec<_>>();
    let n1 = normalize(&profile.norms[0], &x0, &gain(0))?;
    let a = &profile.attention;
    let operand = cast(&n1.output, Format::Fp8, a.n1_frac, a.n1_frac)?;
    let q_pre = mm(&operand, &weights[1], 4, 4, 4);
    let k_pre = mm(&operand, &weights[3], 4, 4, 4);
    let v_pre = mm(&operand, &weights[4], 4, 4, 4);
    let (cos, sin) = a.rope.tables::<B>();
    let q = cast(
        &rope(&q_pre, &cos.evals, &sin.evals, false),
        Format::Fp8,
        a.rope_out_frac,
        a.rope_out_frac,
    )?;
    let k = cast(
        &rope(&k_pre, &cos.evals, &sin.evals, false),
        Format::Fp8,
        a.rope_out_frac,
        a.rope_out_frac,
    )?;
    let v = cast(&v_pre, Format::Fp8, a.v_pre_frac, a.v_pre_frac)?;
    let scores = mm(&q, &transpose(&k, 4, 4), 4, 4, 4);
    let cfg = a.exp_config().map_err(|_| Error::Profile)?;
    let tables = WideExpTables::<B>::new(cfg);
    let mask =
        -wide::pow2::<B>(zkml_reduction::stark::layer_ext::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    let scaled = scores
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            integer(
                value * wide::pow2::<B>(-1)
                    + if index % 4 > index / 4 {
                        mask
                    } else {
                        B::zero()
                    },
                cfg.frac_bits,
                55,
                "attention score grid",
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut exponentials = Vec::with_capacity(16);
    let mut denominators = Vec::with_capacity(4);
    for row in 0..4 {
        let maximum = *scaled[row * 4..row * 4 + 4].iter().max().unwrap();
        let exp = scaled[row * 4..row * 4 + 4]
            .iter()
            .map(|&x| {
                let delta = maximum - x;
                if !(0..1i128 << 56).contains(&delta) {
                    return Err(Error::Domain("attention score difference"));
                }
                Ok(tables.exp_fixed_from_delta(delta as u64))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let denominator = exp.iter().sum::<u64>();
        if denominator == 0 || denominator >= 1 << 23 {
            return Err(Error::Domain("attention denominator"));
        }
        denominators.push(denominator);
        exponentials.extend(exp.into_iter().map(B::from));
    }
    let av = mm(&exponentials, &v, 4, 4, 4);
    let source = if a.head_domain {
        av
    } else {
        mm(&av, &weights[2], 4, 4, 4)
    };
    let quotient_values = source
        .iter()
        .enumerate()
        .map(|(i, &x)| quotient(x, denominators[i / 4], a.requant_frac))
        .collect::<Result<Vec<_>, _>>()?;
    let attention_output = if a.head_domain {
        mm(&quotient_values, &weights[2], 4, 4, 4)
    } else {
        quotient_values
    };
    let x2 = cast(
        &add(&x0, &attention_output),
        Format::Bf16,
        a.attn_frac,
        a.attn_frac,
    )?;
    let backward_p = exponentials
        .iter()
        .enumerate()
        .map(|(i, &x)| quotient(x, denominators[i / 4], attention::BACKWARD_PROBABILITY_FRAC))
        .collect::<Result<Vec<_>, _>>()?;

    let m = &profile.mlp;
    let xc = cast(&x2, Format::Bf16, m.x2_frac, m.x2_frac)?;
    let n2 = normalize(&profile.norms[1], &xc, &gain(1))?;
    let gate = mm(&n2.output, &weights[5], 4, 4, 2);
    let up = mm(&n2.output, &weights[6], 4, 4, 2);
    let bins = cast(&gate, Format::Fp8, m.gate_frac, m.gate_frac)?;
    let silu_table = mlp::silu_table(false);
    let prime_table = mlp::silu_table(true);
    let mut silu = Vec::with_capacity(8);
    let mut silu_prime = Vec::with_capacity(8);
    for value in bins {
        let code = alphabet
            .iter()
            .position(|&x| x == value)
            .ok_or(Error::Weight)?;
        silu.push(silu_table[code]);
        silu_prime.push(prime_table[code]);
    }
    let h = product(&silu, &up);
    let scale_profile = private_scale::Profile {
        h_frac: m.h_frac,
        out_frac: m.out_frac,
        h_elements: 8,
        out_elements: 16,
    };
    let h_operand = private_scale::operand_values(&scale_profile, &h)
        .map_err(|_| Error::Domain("private MLP operand scale"))?;
    let out = mm(&h_operand, &weights[7], 4, 2, 4);
    let out_cast = private_scale::evaluate(&scale_profile, &h, &out)
        .map_err(|_| Error::Domain("private MLP descale"))?
        .out_cast;
    let residual = add(&x2, &out_cast);
    let x3 = cast(&residual, Format::Bf16, m.x3_frac, m.x3_frac)?;
    let n3 = normalize(&profile.norms[2], &x3, &gain(2))?;
    let logits = mm(&n3.output, &transpose(&weights[0], 4, 4), 4, 4, 4);
    let probabilities = probability::probability_values(&profile.probability, &logits)
        .map_err(|_| Error::Probability)?;
    let tokens = token_ids
        .iter()
        .map(|&id| B::from(id as u64))
        .collect::<Vec<_>>();
    let evaluated =
        loss::evaluate(&profile.loss, &probabilities, &tokens).map_err(|_| Error::Loss)?;

    let grad_nf = mm(&evaluated.gradient, &weights[0], 4, 4, 4);
    let grad_head = mm(&transpose(&n3.output, 4, 4), &evaluated.gradient, 4, 4, 4);
    let (grad_x3, grad_gain3) = norm_backward(&n3, &grad_nf);
    let grad_h = mm(&grad_x3, &transpose(&weights[7], 2, 4), 4, 4, 2);
    let grad_silu = product(&grad_h, &up);
    let grad_up = product(&grad_h, &silu);
    let grad_gate = product(&grad_silu, &silu_prime);
    let grad_n2_gate = mm(&grad_gate, &transpose(&weights[5], 4, 2), 4, 2, 4);
    let grad_n2 = add(
        &grad_n2_gate,
        &mm(&grad_up, &transpose(&weights[6], 4, 2), 4, 2, 4),
    );
    let (grad_xc, grad_gain2) = norm_backward(&n2, &grad_n2);
    let grad_x2 = add(&grad_x3, &grad_xc);
    let grad_wgate = mm(&transpose(&n2.output, 4, 4), &grad_gate, 4, 4, 2);
    let grad_wup = mm(&transpose(&n2.output, 4, 4), &grad_up, 4, 4, 2);
    let grad_wdown = mm(&transpose(&h_operand, 4, 2), &grad_x3, 2, 4, 4);

    let grad_av = mm(&grad_x2, &transpose(&weights[2], 4, 4), 4, 4, 4);
    let grad_p = mm(&grad_av, &transpose(&v, 4, 4), 4, 4, 4);
    let grad_v = mm(&transpose(&backward_p, 4, 4), &grad_av, 4, 4, 4);
    let mut grad_scores = vec![B::zero(); 16];
    for row in 0..4 {
        let dot = (0..4)
            .map(|j| backward_p[row * 4 + j] * grad_p[row * 4 + j])
            .sum::<B>();
        for j in 0..4 {
            grad_scores[row * 4 + j] =
                backward_p[row * 4 + j] * (grad_p[row * 4 + j] - dot) * wide::pow2::<B>(-1);
        }
    }
    let grad_q = rope(&mm(&grad_scores, &k, 4, 4, 4), &cos.evals, &sin.evals, true);
    let grad_k = rope(
        &mm(&transpose(&grad_scores, 4, 4), &q, 4, 4, 4),
        &cos.evals,
        &sin.evals,
        true,
    );
    let grad_wq = mm(&transpose(&operand, 4, 4), &grad_q, 4, 4, 4);
    let grad_wk = mm(&transpose(&operand, 4, 4), &grad_k, 4, 4, 4);
    let grad_wv = mm(&transpose(&operand, 4, 4), &grad_v, 4, 4, 4);
    let normalized_av = mm(&backward_p, &v, 4, 4, 4);
    let grad_wo = mm(&transpose(&normalized_av, 4, 4), &grad_x2, 4, 4, 4);
    let grad_n1 = add(
        &add(
            &mm(&grad_q, &transpose(&weights[1], 4, 4), 4, 4, 4),
            &mm(&grad_k, &transpose(&weights[3], 4, 4), 4, 4, 4),
        ),
        &mm(&grad_v, &transpose(&weights[4], 4, 4), 4, 4, 4),
    );
    let (grad_norm_x0, grad_gain1) = norm_backward(&n1, &grad_n1);
    let grad_x0 = add(&grad_x2, &grad_norm_x0);
    let mut scatter = vec![B::zero(); 16];
    for (row, &id) in token_ids.iter().enumerate() {
        for d in 0..4 {
            scatter[id * 4 + d] += grad_x0[row * 4 + d];
        }
    }
    let tied = add(&scatter, &transpose(&grad_head, 4, 4));
    let mut gradients = vec![
        tied, grad_wq, grad_wo, grad_wk, grad_wv, grad_wgate, grad_wup, grad_wdown,
    ];
    let attention_values = vec![
        x0,
        n1.output.clone(),
        x2.clone(),
        grad_x2.clone(),
        grad_n1.clone(),
        weights[1].clone(),
        weights[3].clone(),
        weights[4].clone(),
        weights[2].clone(),
        gradients[1].clone(),
        gradients[3].clone(),
        gradients[4].clone(),
        gradients[2].clone(),
    ];
    let mlp_values = vec![
        x2,
        xc,
        n2.output.clone(),
        weights[5].clone(),
        weights[6].clone(),
        weights[7].clone(),
        gate,
        up,
        silu,
        h,
        h_operand,
        out,
        out_cast,
        residual,
        x3,
        grad_x3.clone(),
        grad_h,
        grad_silu,
        grad_up,
        silu_prime,
        grad_gate,
        grad_n2_gate,
        grad_n2.clone(),
        grad_xc.clone(),
        grad_x2,
        gradients[5].clone(),
        gradients[6].clone(),
        gradients[7].clone(),
    ];
    if profile.norms[0].trainable_gains {
        gradients.extend([grad_gain1.clone(), grad_gain2.clone(), grad_gain3.clone()]);
    }
    let norms = [
        norm_trace(
            n1,
            grad_n1,
            grad_norm_x0,
            grad_gain1,
            profile.norms[0].trainable_gains,
        ),
        norm_trace(
            n2,
            grad_n2,
            grad_xc,
            grad_gain2,
            profile.norms[1].trainable_gains,
        ),
        norm_trace(
            n3,
            grad_nf.clone(),
            grad_x3,
            grad_gain3,
            profile.norms[2].trainable_gains,
        ),
    ];
    Ok(step::Trace {
        tokens,
        weights: weights.clone(),
        gradients,
        attention: attention_values,
        mlp: mlp_values,
        norms,
        logits,
        probabilities,
        logit_gradient: evaluated.gradient,
        grad_normalized: grad_nf,
        head_gradient: grad_head,
        scatter,
        scalar_loss: evaluated.loss,
    })
}

#[cfg(test)]
#[path = "checkpoint_tests.rs"]
mod tests;
