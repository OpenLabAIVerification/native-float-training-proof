//! Scale probe: per-stage cost of the matmul argument at increasing,
//! GPT-2-small-relevant matrix sizes, on whichever backend is active
//! (rayon-parallel CPU by default; ICICLE CUDA with `--features cuda` on
//! a GPU machine). Run:
//!   cargo run --release --example scale_probe
//!   cargo run --release --example scale_probe --features cuda   # GPU VM
//!
//! Stage breakdown per size:
//!   witness  - plain field matmul C = A*B (prover-side compute)
//!   commit   - Pedersen/Hyrax commitments to A, B, C (MSM-dominated;
//!              this is the stage the GPU accelerates)
//!   prove    - sumcheck + PCS openings
//!   verify   - verifier side (includes its own MSMs in pcs::verify)
//!
//! GPT-2-small reference shapes (seq len 128): activations 128x768
//! (2^17 entries), attention weights 768x768 (~2^19.2), MLP weights
//! 768x3072 (~2^21.2). The probe's power-of-2 shapes bracket these.

use ark_bn254::{Fr, G1Projective};
use ark_ff::UniformRand;
use ark_std::test_rng;
use std::time::Instant;
use zkml_proto::backend;
use zkml_proto::fp8::Fp8;
use zkml_proto::matmul::{self, Matrix};
use zkml_proto::pcs;
use zkml_proto::transcript::Transcript;

fn quantized_field_matrix<R: ark_std::rand::Rng>(rows: usize, cols: usize, rng: &mut R) -> Matrix<Fr> {
    let evals: Vec<Fr> = (0..(1usize << (rows + cols)))
        .map(|_| Fp8::quantize((f64::rand(rng) - 0.5) * 900.0).to_field::<Fr>())
        .collect();
    Matrix::new(evals, rows, cols)
}

fn probe(n_i: usize, n_k: usize, n_j: usize) {
    let mut rng = test_rng();
    let rows_a = 1usize << n_i;
    let cols_a = 1usize << n_k;
    let cols_b = 1usize << n_j;
    println!(
        "\n=== {}x{} * {}x{}  (A: 2^{} entries, B: 2^{} entries) ===",
        rows_a,
        cols_a,
        cols_a,
        cols_b,
        n_i + n_k,
        n_k + n_j
    );

    let a = quantized_field_matrix(n_i, n_k, &mut rng);
    let b = quantized_field_matrix(n_k, n_j, &mut rng);

    let t = Instant::now();
    let c = matmul::matmul(&a, &b);
    println!("witness matmul: {:?}", t.elapsed());

    let a_params = pcs::setup::<G1Projective, _>(n_k, &mut rng);
    let b_params = pcs::setup::<G1Projective, _>(n_j, &mut rng);
    let c_params = pcs::setup::<G1Projective, _>(n_j, &mut rng);

    let t = Instant::now();
    let a_commitment = pcs::commit(&a_params, &a.evals, n_i, n_k);
    let b_commitment = pcs::commit(&b_params, &b.evals, n_k, n_j);
    let c_commitment = pcs::commit(&c_params, &c.evals, n_i, n_j);
    let commit_time = t.elapsed();
    println!("commit (A+B+C): {commit_time:?}");

    let t = Instant::now();
    let mut prover_transcript = Transcript::new(b"scale-probe");
    let (_r_j, _r_i, proof) =
        matmul::prove(&a, &b, &c, &a_commitment, &b_commitment, &c_commitment, &mut prover_transcript);
    println!("prove (sumcheck + opens): {:?}", t.elapsed());

    let t = Instant::now();
    let mut verifier_transcript = Transcript::new(b"scale-probe");
    let result = matmul::verify(
        &a_commitment,
        &a_params,
        &b_commitment,
        &b_params,
        &c_commitment,
        &c_params,
        n_k,
        &mut verifier_transcript,
        &proof,
    );
    println!("verify: {:?}", t.elapsed());
    assert!(result.is_ok(), "proof must verify: {result:?}");
}

fn main() {
    // Must run before ANY rayon use (even current_num_threads(), which
    // instantiates the default global pool with 2MB worker stacks --
    // too small for our nested-parallel MSM; see backend.rs). The runtime
    // call goes first because it ALSO sizes the pool to the cgroup quota
    // instead of the host core count (see src/runtime.rs).
    zkml_proto::runtime::init_rayon_pool();
    backend::ensure_parallel_pool();
    println!("active MSM backend: {}", backend::active_backend_name());
    println!("rayon threads: {}", rayon::current_num_threads());

    // Bracketing GPT-2-small shapes, smallest to largest. The largest
    // case (2^21-entry B matrix) is the MLP-weight scale; add larger
    // cases on the GPU VM once the CUDA backend is confirmed working.
    probe(7, 10, 10); // 128x1024 * 1024x1024   -- attention-ish
    probe(7, 10, 12); // 128x1024 * 1024x4096   -- MLP up-projection-ish
    probe(9, 10, 11); // 512x1024 * 1024x2048   -- 2^21-entry B
}
