//! PCS primitive microbench (STARK_BET.md, experiment 1): the per-element
//! crypto cost that decides the STARK bet.
//!
//! Compares, at matmul-witness sizes, the DOMINANT commit cost of:
//!   - EC-MSM (our real Hyrax/Pedersen backend over BN254), and
//!   - Merkle hashing over Goldilocks-sized leaves with an RS rate-2 blowup
//!     (the Brakedown/Ligero commit cost model).
//! Both sides are rayon-parallel for a fair wall-clock ratio.
//!
//!   cargo run --release --example pcs_bench

use ark_bn254::{Fr, G1Projective};
use ark_ff::UniformRand;
use ark_std::test_rng;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::time::Instant;
use zkml_proto::{backend, pcs};

fn hash_leaf(x: u64) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(x.to_le_bytes());
    h.finalize().into()
}

fn hash_pair(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(a);
    h.update(b);
    h.finalize().into()
}

/// Merkle-commit `n_leaves` Goldilocks-sized (8-byte) leaves; return the root
/// build time. Models the dominant crypto cost of a Brakedown/Ligero commit.
fn merkle_commit(n_leaves: usize) -> f64 {
    let leaves: Vec<u64> = (0..n_leaves).map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)).collect();
    let t = Instant::now();
    let mut level: Vec<[u8; 32]> = leaves.par_iter().map(|x| hash_leaf(*x)).collect();
    while level.len() > 1 {
        level = level
            .par_chunks(2)
            .map(|p| if p.len() == 2 { hash_pair(&p[0], &p[1]) } else { p[0] })
            .collect();
    }
    t.elapsed().as_secs_f64() * 1e3
}

fn main() {
    // Entry point: rayon pool from the cgroup quota, not `nproc`. See src/runtime.rs.
    zkml_proto::runtime::init_rayon_pool();
    backend::ensure_parallel_pool();
    let mut rng = test_rng();
    println!("PCS primitive microbench (backend: {})\n", backend::active_backend_name());
    println!(
        "EC-MSM commit (Hyrax/BN254) vs Merkle-hash commit (Goldilocks leaves, RS rate-2)\n"
    );
    println!("{:>10} {:>12} {:>14} {:>9} {:>12} {:>12}", "n", "msm (ms)", "merkle (ms)", "ratio", "msm ns/elt", "hash ns/elt");

    for log_n in [16usize, 18, 20, 22] {
        let n = 1usize << log_n;

        // EC-MSM: Hyrax commits a width-n row as one n-scalar MSM (our backend).
        let params = pcs::setup::<G1Projective, _>(log_n, &mut rng);
        let evals: Vec<Fr> = (0..n).map(|_| Fr::rand(&mut rng)).collect();
        let _ = pcs::commit(&params, &evals, 0, log_n); // warm caches
        let t = Instant::now();
        let _c = pcs::commit(&params, &evals, 0, log_n);
        let msm_ms = t.elapsed().as_secs_f64() * 1e3;

        // Merkle hash with RS rate-2 blowup (2n leaves).
        let _ = merkle_commit(1 << 12); // warm
        let merkle_ms = merkle_commit(n * 2);

        println!(
            "{:>10} {:>12.2} {:>14.2} {:>8.1}x {:>12.1} {:>12.2}",
            n,
            msm_ms,
            merkle_ms,
            msm_ms / merkle_ms,
            msm_ms * 1e6 / n as f64,
            merkle_ms * 1e6 / (n as f64 * 2.0),
        );
    }

    println!("\nMSM = our real commit path. Merkle side models the dominant hash cost only;");
    println!("RS/linear-code field encode + tensor/FRI open overhead are additional (experiment 2).");
    println!("Ratio is the per-element commit-crypto floor that gates the STARK bet.");
}
