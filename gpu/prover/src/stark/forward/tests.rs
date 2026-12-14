#![cfg(test)]
use super::*;
use crate::stark::weights::load_file;

/// `bf16_config`'s epsilon is written as a raw shift, so the only thing
/// keeping it at the documented "~2^-10 at the mean-square scale" is this
/// gate. PORTED VERBATIM from `src/rmsnorm.rs` when that file's last two
/// live items moved here.
#[test]
fn bf16_config_epsilon_sits_ten_bits_below_one_at_the_mean_square_scale() {
    for (nr, nc) in [(2usize, 3usize), (5, 11), (0, 6)] {
        let cfg = bf16_config(nr, nc);
        assert_eq!(cfg.ms_frac_bits(), 2 * LN_FRAC + nc as u32, "mean-square frac scale");
        // eps_magnitude / 2^ms_frac_bits == 2^-10, exactly.
        let unit_at_ms_scale = 1u128 << cfg.ms_frac_bits();
        assert_eq!(
            (cfg.eps_magnitude as u128) << 10,
            unit_at_ms_scale,
            "eps must be exactly 2^-10 at the mean-square scale (nr={nr}, nc={nc})"
        );
        assert_ne!(cfg.eps_field::<Goldilocks>(), Goldilocks::from(0u64), "eps must not vanish in-field");
    }
}

/// `out_frac_bits` is what `stark::forward` casts its normalized rows at, so
/// a drift here silently moves the real-Llama forward's numerics. PORTED
/// VERBATIM from `src/rmsnorm.rs`.
#[test]
fn out_frac_bits_is_the_input_scale_times_the_r_scale() {
    let cfg = bf16_config(5, 11);
    assert_eq!(cfg.in_frac_bits, LN_FRAC);
    assert_eq!(cfg.r_frac_bits, 24);
    assert_eq!(cfg.rsqrt_accuracy_bits, 16);
    assert_eq!(cfg.out_frac_bits(), LN_FRAC + 24);
}

/// The fidelity oracle for increment 4: the real Llama-3.2-1B numeric forward
/// over Goldilocks must reproduce HF's next-token argmax. Gated on the
/// exported checkpoint:
///   ZKML_LLAMA_ZKLL=~/llama32-1b.zkll cargo test --release --lib \
///     stark::forward -- --ignored --nocapture
#[test]
#[ignore]
fn real_llama_forward_matches_hf_argmax() {
    let path = std::env::var("ZKML_LLAMA_ZKLL").expect("set ZKML_LLAMA_ZKLL to the .zkll path");
    let m = load_file(&path).expect("read .zkll");
    // Capacity: smallest power of two >= real_len (keeps the numeric forward
    // cheap; the causal mask makes larger capacity irrelevant to the answer).
    let n_seq_vars = (usize::BITS - (m.real_len - 1).leading_zeros()) as usize;
    eprintln!(
        "forward: real_len={}, capacity=2^{n_seq_vars}={}, HF ref_argmax={}",
        m.real_len,
        1usize << n_seq_vars,
        m.ref_argmax
    );
    let logits = forward_logits(&m, n_seq_vars);
    let mut top: Vec<(usize, f64)> = logits.iter().copied().enumerate().collect();
    top.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    eprintln!("top-5 logits: {:?}", &top[..5.min(top.len())]);
    let got = top[0].0;
    assert_eq!(got, m.ref_argmax, "numeric forward argmax {got} != HF {}", m.ref_argmax);
}
