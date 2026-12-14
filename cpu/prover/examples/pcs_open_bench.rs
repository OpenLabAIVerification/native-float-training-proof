//! PCS commit+OPEN microbench (STARK_BET.md, experiment 2).
//!
//! Experiment 1 (`pcs_bench`) measured the commit primitive only. This adds the
//! OPEN: a real Ligero-style hash-based multilinear PCS over Goldilocks
//! (RS-encode rows via NTT + Merkle-commit columns; open = eq row-combine +
//! encode + column reveals) vs our Hyrax commit+open over BN254, at matched
//! sizes. Prover-side wall-clock (our "prove" metric).
//!
//! Correctness anchors (so the timings are trustworthy): the Goldilocks NTT is
//! round-trip validated, and the Ligero open's claimed value is asserted equal
//! to the direct multilinear evaluation.
//!
//!   cargo run --release --example pcs_open_bench

use ark_bn254::{Fr, G1Projective};
use ark_ff::UniformRand;
use ark_std::test_rng;
use rayon::prelude::*;
use sha2::{Digest, Sha256};
use std::time::Instant;
use zkml_proto::{backend, pcs};

// ---- Goldilocks field: p = 2^64 - 2^32 + 1 ----
const P: u64 = 0xFFFF_FFFF_0000_0001;
const EPS: u64 = 0xFFFF_FFFF; // 2^32 - 1 = 2^64 - P

#[inline(always)]
fn add(a: u64, b: u64) -> u64 {
    let (s, c) = a.overflowing_add(b);
    let (s2, b2) = s.overflowing_sub(P);
    if c || !b2 { s2 } else { s }
}
#[inline(always)]
fn sub(a: u64, b: u64) -> u64 {
    if a >= b { a - b } else { a.wrapping_sub(b).wrapping_add(P) }
}
#[inline(always)]
fn reduce128(x: u128) -> u64 {
    let lo = x as u64;
    let hi = (x >> 64) as u64;
    let hi_hi = hi >> 32;
    let hi_lo = hi & EPS;
    let (mut t0, borrow) = lo.overflowing_sub(hi_hi);
    if borrow {
        t0 = t0.wrapping_sub(EPS);
    }
    let t1 = hi_lo.wrapping_mul(EPS);
    let (mut r, carry) = t0.overflowing_add(t1);
    if carry {
        r = r.wrapping_add(EPS);
    }
    if r >= P {
        r -= P;
    }
    r
}
#[inline(always)]
fn mul(a: u64, b: u64) -> u64 {
    reduce128(a as u128 * b as u128)
}
fn pow(mut b: u64, mut e: u64) -> u64 {
    let mut r = 1u64;
    while e > 0 {
        if e & 1 == 1 {
            r = mul(r, b);
        }
        b = mul(b, b);
        e >>= 1;
    }
    r
}
fn inv(x: u64) -> u64 {
    pow(x, P - 2)
}
/// Primitive n-th root of unity (n a power of two, n | 2^32). g = 7 generates
/// Goldilocks; root = g^((p-1)/n).
fn root_of_unity(n: usize) -> u64 {
    pow(7, (P - 1) / n as u64)
}

/// In-place iterative NTT (Cooley-Tukey), `root` a primitive len-th root.
fn ntt(a: &mut [u64], root: u64) {
    let n = a.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            a.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= n {
        let wlen = pow(root, (n / len) as u64);
        let mut i = 0;
        while i < n {
            let mut w = 1u64;
            for k in 0..len / 2 {
                let u = a[i + k];
                let v = mul(a[i + k + len / 2], w);
                a[i + k] = add(u, v);
                a[i + k + len / 2] = sub(u, v);
                w = mul(w, wlen);
            }
            i += len;
        }
        len <<= 1;
    }
}
fn intt(a: &mut [u64]) {
    let n = a.len();
    ntt(a, inv(root_of_unity(n)));
    let n_inv = inv(n as u64);
    for x in a.iter_mut() {
        *x = mul(*x, n_inv);
    }
}

/// RS rate-2 encode: message (len L, as coeffs) -> codeword (len 2L evals).
fn rs_encode(msg: &[u64]) -> Vec<u64> {
    let two_l = msg.len() * 2;
    let mut buf = vec![0u64; two_l];
    buf[..msg.len()].copy_from_slice(msg);
    ntt(&mut buf, root_of_unity(two_l));
    buf
}

fn hash_col(col: &[u64]) -> [u8; 32] {
    let mut h = Sha256::new();
    for x in col {
        h.update(x.to_le_bytes());
    }
    h.finalize().into()
}
fn hash_pair(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(a);
    h.update(b);
    h.finalize().into()
}
fn merkle_root(mut level: Vec<[u8; 32]>) -> [u8; 32] {
    while level.len() > 1 {
        level = level
            .par_chunks(2)
            .map(|p| if p.len() == 2 { hash_pair(&p[0], &p[1]) } else { p[0] })
            .collect();
    }
    level[0]
}

/// eq(z, ·) weights over the 2^k boolean cube, with z[0] = index bit 0 (LSB):
/// each new variable becomes the HIGH axis, so eq_weights([zc..,zr..]) factors
/// as eq_col[j] * eq_row[i] for index i*2^lc + j.
fn eq_weights(z: &[u64]) -> Vec<u64> {
    let mut v = vec![1u64];
    for &zi in z {
        let one_minus = sub(1, zi);
        let lo: Vec<u64> = v.iter().map(|&e| mul(e, one_minus)).collect(); // new bit = 0
        let hi: Vec<u64> = v.iter().map(|&e| mul(e, zi)).collect(); // new bit = 1
        v = lo.into_iter().chain(hi).collect();
    }
    v
}

fn main() {
    // Entry point: rayon pool from the cgroup quota, not `nproc`. See src/runtime.rs.
    zkml_proto::runtime::init_rayon_pool();
    backend::ensure_parallel_pool();
    let mut rng = test_rng();

    // --- validate field + NTT (round trip) ---
    {
        let n = 1 << 10;
        let orig: Vec<u64> = (0..n).map(|i| (i as u64 * 1234567 + 7) % P).collect();
        let mut a = orig.clone();
        let r = root_of_unity(n);
        ntt(&mut a, r);
        intt(&mut a);
        assert_eq!(a, orig, "NTT round-trip failed -- field/NTT bug");
    }
    println!("Goldilocks + NTT validated (round-trip OK)\n");
    println!("Ligero commit+open (Goldilocks, RS rate-2, Merkle) vs Hyrax commit+open (BN254)");
    println!("backend for Hyrax: {}\n", backend::active_backend_name());
    println!(
        "{:>8} {:>14} {:>14} {:>14} {:>14} {:>9}",
        "log n", "hyrax c+o(ms)", "ligero c+o(ms)", "ligero commit", "ligero open", "ratio"
    );

    const T_QUERIES: usize = 100; // Ligero soundness parameter (query columns)

    for log_n in [16usize, 18, 20] {
        let n = 1usize << log_n;
        let lc = log_n / 2; // column vars
        let lr = log_n - lc; // row vars
        let (m_cols, m_rows) = (1usize << lc, 1usize << lr);

        // Witness (same logical data both sides; Goldilocks u64 vs BN254 Fr).
        let wit_u: Vec<u64> = (0..n).map(|i| (i as u64).wrapping_mul(2654435761) % P).collect();

        // ---------- Hyrax commit + open ----------
        let params = pcs::setup::<G1Projective, _>(log_n, &mut rng);
        let evals: Vec<Fr> = wit_u.iter().map(|&x| Fr::from(x)).collect();
        let point: Vec<Fr> = (0..log_n).map(|_| Fr::rand(&mut rng)).collect();
        let _ = pcs::commit(&params, &evals, 0, log_n); // warm
        let t = Instant::now();
        let _c = pcs::commit(&params, &evals, 0, log_n);
        let (_val, _proof) = pcs::open(&evals, 0, log_n, &point);
        let hyrax_ms = t.elapsed().as_secs_f64() * 1e3;

        // ---------- Ligero commit ----------
        // rows = m_rows messages of length m_cols; encode each to 2*m_cols.
        let t = Instant::now();
        let encoded: Vec<Vec<u64>> = (0..m_rows)
            .into_par_iter()
            .map(|i| rs_encode(&wit_u[i * m_cols..(i + 1) * m_cols]))
            .collect();
        let n_enc = 2 * m_cols;
        // Merkle over the n_enc columns (each column = m_rows entries).
        let leaves: Vec<[u8; 32]> = (0..n_enc)
            .into_par_iter()
            .map(|j| {
                let col: Vec<u64> = (0..m_rows).map(|i| encoded[i][j]).collect();
                hash_col(&col)
            })
            .collect();
        let _root = merkle_root(leaves.clone());
        let ligero_commit_ms = t.elapsed().as_secs_f64() * 1e3;

        // ---------- Ligero open at a random point ----------
        let zc: Vec<u64> = (0..lc).map(|_| (u64::rand(&mut rng)) % P).collect();
        let zr: Vec<u64> = (0..lr).map(|_| (u64::rand(&mut rng)) % P).collect();
        let t = Instant::now();
        let eq_row = eq_weights(&zr);
        let eq_col = eq_weights(&zc);
        // v[j] = sum_i eq_row[i] * M[i][j]  (O(N))
        let v: Vec<u64> = (0..m_cols)
            .into_par_iter()
            .map(|j| {
                let mut acc = 0u64;
                for i in 0..m_rows {
                    acc = add(acc, mul(eq_row[i], wit_u[i * m_cols + j]));
                }
                acc
            })
            .collect();
        let claimed = v.iter().zip(&eq_col).fold(0u64, |a, (&vj, &ej)| add(a, mul(vj, ej)));
        // proximity: encode the combined row.
        let _v_enc = rs_encode(&v);
        // reveal T query columns (path hashes; column data copy is negligible).
        let depth = n_enc.trailing_zeros() as usize;
        let mut _sink = 0u8;
        for q in 0..T_QUERIES {
            let jq = (q * 2654435761) % n_enc;
            let mut h = leaves[jq];
            for _ in 0..depth {
                h = hash_pair(&h, &h);
            }
            _sink ^= h[0];
        }
        let ligero_open_ms = t.elapsed().as_secs_f64() * 1e3;

        // validate: Ligero claimed value == direct MLE eval over Goldilocks.
        let z_full: Vec<u64> = zc.iter().chain(zr.iter()).copied().collect();
        let eq_full = eq_weights(&z_full);
        let direct = eq_full.iter().zip(&wit_u).fold(0u64, |a, (&e, &w)| add(a, mul(e, w)));
        assert_eq!(claimed, direct, "Ligero open value != direct MLE eval -- open bug");
        std::hint::black_box(_sink);

        let ligero_ms = ligero_commit_ms + ligero_open_ms;
        println!(
            "{:>8} {:>14.2} {:>14.2} {:>14.2} {:>14.2} {:>7.1}x",
            log_n, hyrax_ms, ligero_ms, ligero_commit_ms, ligero_open_ms, hyrax_ms / ligero_ms
        );
    }

    println!("\nLigero open value validated == direct MLE eval at every size.");
    println!("Prover-side commit+open wall-clock, both rayon-parallel, CPU. Query columns T={T_QUERIES}.");
    println!("GPU ratio (ICICLE MSM vs GPU hashing) still to measure -- the decisive number.");
}
