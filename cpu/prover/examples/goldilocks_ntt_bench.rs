//! STARK bet, WS5: throughput of the Goldilocks GPU NTT (RS-encode) kernel.
//!   PATH=/usr/local/cuda/bin:$PATH cargo run --release --features cuda_kernels \
//!       --example goldilocks_ntt_bench
//! ns per INPUT element (m_cols coeffs/row; the RS-rate-2 NTT is size 2*m_cols).

#[cfg(feature = "cuda_kernels")]
fn main() {
    use ark_ff::UniformRand;
    use ark_std::test_rng;
    use std::time::Instant;
    use zkml_proto::goldilocks::Goldilocks;
    use zkml_proto::gpu_ntt::{ntt_batch_u64, to_u64};

    println!("WS5 Goldilocks NTT (one-thread-per-row): batched RS-encode throughput");
    println!("{:>10} {:>8} {:>8} {:>12} {:>12}", "n_vars", "m_rows", "n_enc", "total_ms", "ns/in_elt");
    let mut rng = test_rng();
    // n_vars = commit poly log-size; reshape m_cols=2^(nv/2), n_enc=2*m_cols.
    for n_vars in [16usize, 20, 22, 24] {
        let lc = n_vars / 2;
        let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
        let n_enc = 2 * m_cols;
        // rows: m_cols real coeffs zero-padded to n_enc.
        let mut data = vec![0u64; m_rows * n_enc];
        for r in 0..m_rows {
            for j in 0..m_cols {
                data[r * n_enc + j] = to_u64(Goldilocks::rand(&mut rng));
            }
        }
        let _ = ntt_batch_u64(&mut data, m_rows, n_enc); // warm
        let t = Instant::now();
        ntt_batch_u64(&mut data, m_rows, n_enc).expect("ntt");
        let ms = t.elapsed().as_secs_f64() * 1e3;
        let ns_per_in = ms * 1e6 / (1usize << n_vars) as f64;
        println!("{:>10} {:>8} {:>8} {:>12.3} {:>12.3}", n_vars, m_rows, n_enc, ms, ns_per_in);
    }
}

#[cfg(not(feature = "cuda_kernels"))]
fn main() {
    eprintln!("build with --features cuda_kernels (needs the CUDA toolkit)");
}
