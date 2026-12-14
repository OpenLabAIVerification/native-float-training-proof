#![cfg(test)]
use super::*;
use ark_ff::UniformRand;
use ark_std::test_rng;

/// De-risk a linear-head SGD step: the in-field backward matmul reproduces the
/// f64 gradient exactly (no field wrap), and the SGD update is representable.
#[test]
fn linear_ce_sgd_step_field_matches_f64() {
    let (n_s_vars, n_model_vars, n_vocab_vars) = (3usize, 6usize, 5usize); // S=8, dm=64, V=32
    let (s, dm, v) = (1usize << n_s_vars, 1usize << n_model_vars, 1usize << n_vocab_vars);
    let mut rng = test_rng();

    let x_bf16: Vec<Bf16> = (0..s * dm).map(|_| Bf16::quantize((f64::rand(&mut rng) - 0.5) * 2.0)).collect();
    let real: Vec<f64> = (0..dm * v).map(|_| (f64::rand(&mut rng) - 0.5) * 0.2).collect();
    let mx = real.iter().fold(0.0f64, |a, x| a.max(x.abs()));
    let s_w = (256.0 / mx).log2().floor() as i32;
    let w_fp8: Vec<Fp8> = real.iter().map(|x| Fp8::quantize(*x * 2f64.powi(s_w))).collect();
    let target: Vec<usize> = (0..s).map(|_| (u16::rand(&mut rng) as usize) % v).collect();

    let step = linear_ce_sgd_step(&x_bf16, &w_fp8, s_w, &target, 1e-3, n_s_vars, n_model_vars, n_vocab_vars);
    eprintln!(
        "TRAIN de-risk: loss={:.4} max|gradW|={:.3e} max|gradX|={:.3e} max|lr·grad|={:.3e} \
         gradW_int_bits={}/63 gradW_field_err={:.2e} update_underflow={:.1}%",
        step.loss, step.max_grad_w, step.max_grad_x, step.max_update, step.grad_w_int_bits,
        step.grad_w_field_err, step.update_underflow_frac * 100.0
    );
    // The in-field backward matmul matches f64 to the grad_logits quantization
    // (2^-24); the exact-dyadic recovery would panic on any Goldilocks wrap.
    assert!(step.grad_w_field_err < 1e-5, "in-field grad_W matches f64 (err {})", step.grad_w_field_err);
    // The backward matmul product embeds in Goldilocks with wide headroom.
    assert!(step.grad_w_int_bits < 60, "grad_W integer must fit ≤63 bits ({} used)", step.grad_w_int_bits);
    // Loss is a sane CE value (log V ≈ 3.47 for V=32 at init).
    assert!(step.loss > 0.0 && step.loss < 10.0, "loss sane");

    // THE NUMBER THE fp32-MASTER DESIGN RESTS ON, asserted instead of printed.
    //
    // It used to be computed, stored, printed — and never checked. The whole
    // reason `resident_*_sound`'s master-weight machinery exists is that
    // `lr·grad` underflows the bf16 mantissa at a production learning rate, so
    // if this fraction were small the masters would be unnecessary complexity
    // and nobody would find out from a test. At lr = 1e-3 it is 93.3 %.
    assert!(
        step.update_underflow_frac > 0.5,
        "at a PRODUCTION lr the bf16 SGD update must mostly round to a NO-OP — that is \
         the entire justification for the fp32 master weights (got {:.1} %)",
        step.update_underflow_frac * 100.0
    );

    // …and the metric is a real function of lr, not a constant. This is also
    // the executed half of the sweep's F9: the whole-model training gates run
    // at `lr = 7` (`resident/model/train_sound.rs:3857`,
    // `resident/mlp/sound/tests.rs:1468`), where the update is ~7x the gradient and
    // NOTHING can underflow — so those gates exercise the master-weight path
    // only in the regime where it is not needed. Measured here rather than
    // argued.
    let big = linear_ce_sgd_step(&x_bf16, &w_fp8, s_w, &target, 7.0, n_s_vars, n_model_vars, n_vocab_vars);
    eprintln!(
        "TRAIN de-risk (the training gates' lr = 7): update_underflow={:.1}%",
        big.update_underflow_frac * 100.0
    );
    assert!(
        big.update_underflow_frac < 0.05,
        "at the training gates' lr = 7 essentially NOTHING underflows ({:.1} %), which is \
         why those gates cannot detect a broken master-weight path; keep this contrast \
         executed so the fixture lr is never mistaken for a realistic one",
        big.update_underflow_frac * 100.0
    );
    assert!(
        step.update_underflow_frac > big.update_underflow_frac + 0.5,
        "the underflow fraction must MOVE with lr — otherwise it is measuring nothing"
    );
}
