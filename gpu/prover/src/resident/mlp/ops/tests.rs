#![cfg(test)]
use super::*;
use crate::matmul::Matrix;
use ark_ff::UniformRand;
use ark_std::test_rng;

fn rand_vec(n: usize, rng: &mut impl ark_std::rand::Rng) -> Vec<Goldilocks> {
    (0..n).map(|_| Goldilocks::rand(rng)).collect()
}

// ── CPU-oracle gates (run in the DEFAULT build, no GPU) ────────────────
// Each pins the executable spec (== the .cu kernel) to the existing CPU
// witness math, so a formula error in the kernel model is caught locally.

/// hadamard_ref == `crate::hadamard::hadamard` (the existing CPU impl) AND ==
/// an independent elementwise product. This is the MLP forward `h = silu ⊙ up`.
#[test]
fn hadamard_ref_matches_cpu() {
    let mut rng = test_rng();
    for &(nr, nc) in &[(0usize, 3usize), (2, 3), (3, 4)] {
        let n = 1usize << (nr + nc);
        let a = rand_vec(n, &mut rng);
        let b = rand_vec(n, &mut rng);
        let got = hadamard_ref(&a, &b);
        // Tie to the shipped hadamard argument's plain product.
        let am = Matrix::new(a.clone(), nr, nc);
        let bm = Matrix::new(b.clone(), nr, nc);
        let want = crate::hadamard::hadamard(&am, &bm);
        assert_eq!(got, want.evals, "hadamard_ref != hadamard::hadamard");
        // Independent elementwise reference.
        let indep: Vec<Goldilocks> = (0..n).map(|i| a[i] * b[i]).collect();
        assert_eq!(got, indep, "hadamard_ref != independent product");
    }
}

/// dmul_ref reproduces the two backward products exactly.
#[test]
fn dmul_ref_matches_cpu() {
    let mut rng = test_rng();
    let n = 64usize;
    let grad_h = rand_vec(n, &mut rng);
    let up = rand_vec(n, &mut rng);
    let silu = rand_vec(n, &mut rng);
    let (gs, gu) = dmul_ref(&grad_h, &up, &silu);
    // The exact lines from stark/mlp/backward_ext.rs.
    let want_gs: Vec<Goldilocks> = (0..n).map(|i| grad_h[i] * up[i]).collect();
    let want_gu: Vec<Goldilocks> = (0..n).map(|i| grad_h[i] * silu[i]).collect();
    assert_eq!(gs, want_gs, "grad_silu != grad_h ⊙ up");
    assert_eq!(gu, want_gu, "grad_up != grad_h ⊙ silu");
}

/// gather_ref reproduces the lookup gather; a duplicate/reused index is fine
/// (silu tables are many-to-one over the value alphabet).
#[test]
fn gather_ref_matches_lookup() {
    let mut rng = test_rng();
    let table_len = 37usize;
    let table_out = rand_vec(table_len, &mut rng);
    let perm: Vec<usize> = (0..128).map(|i| (i * 7 + 3) % table_len).collect();
    let got = gather_ref(&table_out, &perm);
    let want: Vec<Goldilocks> = perm.iter().map(|&p| table_out[p]).collect();
    assert_eq!(got, want, "gather_ref != table_out[perm]");
    assert_eq!(got.len(), perm.len());
}

/// rmsnorm_ref reproduces `normed[r,c] = x[r,c]·rf[r]` for the per-row scalar.
#[test]
fn rmsnorm_ref_matches_cpu() {
    let mut rng = test_rng();
    let (rows, cols) = (5usize, 8usize);
    let x = rand_vec(rows * cols, &mut rng);
    let rf = rand_vec(rows, &mut rng);
    let got = rmsnorm_ref(&x, &rf, rows, cols);
    let mut want = vec![Goldilocks::from(0u64); rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            want[r * cols + c] = x[r * cols + c] * rf[r];
        }
    }
    assert_eq!(got, want, "rmsnorm_ref != x·rf");
}

/// drmsnorm_ref reproduces the CPU VJP loop exactly, with `coef = rf³·inv_n`.
#[test]
fn drmsnorm_ref_matches_cpu() {
    let mut rng = test_rng();
    let (rows, cols) = (4usize, 8usize); // nm = 3 → inv_n = 2^-3
    let inv_n = crate::wide::pow2::<Goldilocks>(-(3i32));
    let grad_normed = rand_vec(rows * cols, &mut rng);
    let x = rand_vec(rows * cols, &mut rng);
    let rf = rand_vec(rows, &mut rng);
    let coef = drmsnorm_coef(&rf, inv_n);
    let got = drmsnorm_ref(&grad_normed, &x, &rf, &coef, rows, cols);
    // The exact stark/mlp/backward_ext.rs loop (cr = rf³·inv_n·dot).
    let mut want = vec![Goldilocks::from(0u64); rows * cols];
    for r in 0..rows {
        let dot: Goldilocks = (0..cols).map(|c| grad_normed[r * cols + c] * x[r * cols + c]).sum();
        let cr = rf[r] * rf[r] * rf[r] * inv_n * dot;
        for c in 0..cols {
            want[r * cols + c] = rf[r] * grad_normed[r * cols + c] - cr * x[r * cols + c];
        }
    }
    assert_eq!(got, want, "drmsnorm_ref != CPU drmsnorm VJP");
}

/// The device buffers carry canonical-u64 Goldilocks; the spec's encoding must
/// round-trip through `Goldilocks::from` (what the GPU downloads decode as).
#[test]
fn canonical_roundtrips() {
    let mut rng = test_rng();
    for _ in 0..1000 {
        let f = Goldilocks::rand(&mut rng);
        assert_eq!(Goldilocks::from(canonical(f)), f);
    }
}

// ── Box gates (`--features cuda_kernels`): the real .cu vs the spec ─────
// Register host operands as resident GpuMatrix, run the device op, download,
// and compare to the CPU reference above. Cheap; validated on the CUDA box.

#[cfg(feature = "cuda_kernels")]
#[test]
fn resident_hadamard_gpu_matches_cpu() {
    use crate::gpu_ntt::{resident_hadamard_dev, GpuMatrix};
    let mut rng = test_rng();
    let n = 256usize;
    let a = rand_vec(n, &mut rng);
    let b = rand_vec(n, &mut rng);
    let au: Vec<u64> = a.iter().map(|&f| canonical(f)).collect();
    let bu: Vec<u64> = b.iter().map(|&f| canonical(f)).collect();
    let ga = GpuMatrix::register(&au).expect("register a");
    let gb = GpuMatrix::register(&bu).expect("register b");
    let out = resident_hadamard_dev(&ga, &gb, n).expect("gpu hadamard");
    let got = out.download_u64().expect("download");
    let want: Vec<u64> = hadamard_ref(&a, &b).iter().map(|&f| canonical(f)).collect();
    assert_eq!(got, want, "device hadamard != hadamard_ref");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn resident_dmul_gpu_matches_cpu() {
    use crate::gpu_ntt::{resident_dmul_dev, GpuMatrix};
    let mut rng = test_rng();
    let n = 256usize;
    let grad_h = rand_vec(n, &mut rng);
    let up = rand_vec(n, &mut rng);
    let silu = rand_vec(n, &mut rng);
    let reg = |v: &[Goldilocks]| GpuMatrix::register(&v.iter().map(|&f| canonical(f)).collect::<Vec<_>>());
    let gh = reg(&grad_h).expect("reg grad_h");
    let gu = reg(&up).expect("reg up");
    let gsi = reg(&silu).expect("reg silu");
    let (gs, gup) = resident_dmul_dev(&gh, &gu, &gsi, n).expect("gpu dmul");
    let (want_gs, want_gu) = dmul_ref(&grad_h, &up, &silu);
    let want_gs: Vec<u64> = want_gs.iter().map(|&f| canonical(f)).collect();
    let want_gu: Vec<u64> = want_gu.iter().map(|&f| canonical(f)).collect();
    assert_eq!(gs.download_u64().expect("dl gs"), want_gs, "device grad_silu != ref");
    assert_eq!(gup.download_u64().expect("dl gu"), want_gu, "device grad_up != ref");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn resident_gather_gpu_matches_cpu() {
    use crate::gpu_ntt::{resident_gather_dev, GpuMatrix};
    let mut rng = test_rng();
    let table_len = 256usize;
    let table_out = rand_vec(table_len, &mut rng);
    let tu: Vec<u64> = table_out.iter().map(|&f| canonical(f)).collect();
    let gt = GpuMatrix::register(&tu).expect("reg table");
    let n = 512usize;
    let perm: Vec<usize> = (0..n).map(|i| (i * 13 + 5) % table_len).collect();
    let perm_u32: Vec<u32> = perm.iter().map(|&p| p as u32).collect();
    let out = resident_gather_dev(&gt, &perm_u32, n).expect("gpu gather");
    let want: Vec<u64> = gather_ref(&table_out, &perm).iter().map(|&f| canonical(f)).collect();
    assert_eq!(out.download_u64().expect("dl"), want, "device gather != gather_ref");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn resident_rmsnorm_gpu_matches_cpu() {
    use crate::gpu_ntt::{resident_rmsnorm_dev, GpuMatrix};
    let mut rng = test_rng();
    let (rows, cols) = (7usize, 16usize);
    let x = rand_vec(rows * cols, &mut rng);
    let rf = rand_vec(rows, &mut rng);
    let xu: Vec<u64> = x.iter().map(|&f| canonical(f)).collect();
    let gx = GpuMatrix::register(&xu).expect("reg x");
    let out = resident_rmsnorm_dev(&gx, &rf, rows, cols).expect("gpu rmsnorm");
    let want: Vec<u64> = rmsnorm_ref(&x, &rf, rows, cols).iter().map(|&f| canonical(f)).collect();
    assert_eq!(out.download_u64().expect("dl"), want, "device rmsnorm != rmsnorm_ref");
}

#[cfg(feature = "cuda_kernels")]
#[test]
fn resident_drmsnorm_gpu_matches_cpu() {
    use crate::gpu_ntt::{resident_drmsnorm_dev, GpuMatrix};
    let mut rng = test_rng();
    let (rows, cols) = (6usize, 16usize); // nm = 4
    let inv_n = crate::wide::pow2::<Goldilocks>(-(4i32));
    let grad_normed = rand_vec(rows * cols, &mut rng);
    let x = rand_vec(rows * cols, &mut rng);
    let rf = rand_vec(rows, &mut rng);
    let coef = drmsnorm_coef(&rf, inv_n);
    let reg = |v: &[Goldilocks]| GpuMatrix::register(&v.iter().map(|&f| canonical(f)).collect::<Vec<_>>());
    let ggn = reg(&grad_normed).expect("reg grad_normed");
    let gx = reg(&x).expect("reg x");
    let out = resident_drmsnorm_dev(&ggn, &gx, &rf, &coef, rows, cols).expect("gpu drmsnorm");
    let want: Vec<u64> =
        drmsnorm_ref(&grad_normed, &x, &rf, &coef, rows, cols).iter().map(|&f| canonical(f)).collect();
    assert_eq!(out.download_u64().expect("dl"), want, "device drmsnorm != drmsnorm_ref");
}
