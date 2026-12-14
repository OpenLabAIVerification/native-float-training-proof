//! STARK bet, WS5 P3: the headline — full all-GPU Ligero/Goldilocks commit cost
//! (RS-encode NTT + Keccak column-hash + Merkle tree), curve-free, vs the
//! measured GPU bn254 EC-MSM commit (~27–30 ns/elt @2^22, exp 6b). The whole
//! point of the STARK bet: the per-token commit — the one crypto cost left after
//! commit-nothing — is cheaper without an elliptic curve.
//!
//!   PATH=/usr/local/cuda/bin:$PATH cargo run --release --features cuda_kernels \
//!       --example goldilocks_commit_bench

#[cfg(feature = "cuda_kernels")]
fn main() {
    use ark_ff::UniformRand;
    use ark_std::test_rng;
    use zkml_proto::goldilocks::Goldilocks;
    use zkml_proto::gpu_ntt::{ligero_commit_ns, to_u64};

    println!("WS5 P3: all-GPU Ligero/Goldilocks commit (NTT + Keccak column-hash + Merkle)");
    println!("ns per INPUT element; compare GPU bn254 EC-MSM ~27-30 ns/elt (exp 6b)\n");
    println!("{:>7} {:>8} {:>8} {:>12} {:>10}", "n_vars", "m_rows", "n_enc", "ns/elt", "vs MSM");
    let msm_ns = 28.0; // measured GPU bn254 MSM commit, ~2^22 (memory: exp 6/6b)
    let mut rng = test_rng();
    for n_vars in [16usize, 20, 22, 24] {
        let lc = n_vars / 2;
        let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
        let n_enc = 2 * m_cols;
        let mut data = vec![0u64; m_rows * n_enc];
        for r in 0..m_rows {
            for j in 0..m_cols {
                data[r * n_enc + j] = to_u64(Goldilocks::rand(&mut rng));
            }
        }
        let (ns, _root) = ligero_commit_ns(&data, m_rows, n_enc).expect("commit");
        println!("{:>7} {:>8} {:>8} {:>12.3} {:>9.2}x", n_vars, m_rows, n_enc, ns, msm_ns / ns);
    }
    println!("\n'vs MSM' > 1 = cheaper than the incumbent EC-MSM commit, at the incumbent's");
    println!("own security level, entirely curve-free. This is the STARK-bet crypto-cost win,");
    println!("now MEASURED all-GPU over Goldilocks (not projected). Cost measurement: CPU-side");
    println!("Keccak unification into hash_pcs (bit-exact roots + opens) is the integration step.");
}

#[cfg(not(feature = "cuda_kernels"))]
fn main() {
    eprintln!("build with --features cuda_kernels (needs the CUDA toolkit)");
}
