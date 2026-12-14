//! STARK bet, experiment 3: does our sumcheck / EvalClaim machinery COMPOSE
//! with a hash-based PCS over a small field, end-to-end and verifying, with
//! ZERO elliptic curve?
//!
//! We prove a matmul C = A·B exactly as `matmul::prove_chained` does -- restrict
//! A/B by the C-claim point, run OUR `sumcheck::prove` VERBATIM to reduce the
//! C-claim to (a_final, b_final) -- but over **Goldilocks** (an ark PrimeField
//! via Fp64/MontConfig), and bind b_final with a real **Ligero** opening
//! (RS rate-2 via arkworks FFT + Merkle columns + T-query proximity), not
//! Hyrax/Pedersen. If it verifies (and rejects tampering), the PCS swap
//! composes with the whole stack -- the core hypothesis of STARK_BET.md.
//!
//!   cargo run --release --example stark_compose

use ark_ff::{BigInteger, FftField, Field, Fp64, MontBackend, MontConfig, One, PrimeField, UniformRand, Zero};
use ark_poly::{DenseMultilinearExtension, EvaluationDomain, Polynomial, Radix2EvaluationDomain};
use ark_std::test_rng;
use sha2::{Digest, Sha256};
use zkml_proto::sumcheck;
use zkml_proto::transcript::Transcript;

// ---- Goldilocks p = 2^64 - 2^32 + 1 as a real ark PrimeField + FftField ----
#[derive(MontConfig)]
#[modulus = "18446744069414584321"]
#[generator = "7"]
pub struct GlConfig;
pub type F = Fp64<MontBackend<GlConfig, 1>>;

const T_QUERIES: usize = 32; // proximity queries (production: ~100+)

// eq(z, ·) weights, z[0] = LSB; a full tensor product, so it factors at ANY
// prefix/suffix split -- which is what lets Ligero reshape into a matrix.
fn eq_weights(z: &[F]) -> Vec<F> {
    let mut v = vec![F::one()];
    for &zi in z {
        let om = F::one() - zi;
        let lo: Vec<F> = v.iter().map(|&e| e * om).collect();
        let hi: Vec<F> = v.iter().map(|&e| e * zi).collect();
        v = lo.into_iter().chain(hi).collect();
    }
    v
}

fn dot(a: &[F], b: &[F]) -> F {
    a.iter().zip(b).fold(F::zero(), |s, (x, y)| s + *x * *y)
}

/// RS rate-2 encode: message (as coeffs) -> 2L evaluations (linear code).
fn rs_encode(msg: &[F]) -> Vec<F> {
    let domain = Radix2EvaluationDomain::<F>::new(msg.len() * 2).unwrap();
    domain.fft(msg)
}

fn hash_col(col: &[F]) -> [u8; 32] {
    let mut h = Sha256::new();
    for x in col {
        h.update(x.into_bigint().to_bytes_le());
    }
    h.finalize().into()
}
fn hash_pair(a: &[u8; 32], b: &[u8; 32]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(a);
    h.update(b);
    h.finalize().into()
}
fn build_tree(leaves: Vec<[u8; 32]>) -> Vec<Vec<[u8; 32]>> {
    let mut levels = vec![leaves];
    while levels.last().unwrap().len() > 1 {
        let cur = levels.last().unwrap();
        let next = cur.chunks(2).map(|p| hash_pair(&p[0], &p[1])).collect();
        levels.push(next);
    }
    levels
}
fn merkle_path(levels: &[Vec<[u8; 32]>], mut idx: usize) -> Vec<[u8; 32]> {
    let mut p = Vec::new();
    for lvl in &levels[..levels.len() - 1] {
        p.push(lvl[idx ^ 1]);
        idx >>= 1;
    }
    p
}
fn verify_path(mut h: [u8; 32], mut idx: usize, path: &[[u8; 32]], root: &[u8; 32]) -> bool {
    for s in path {
        h = if idx & 1 == 0 { hash_pair(&h, s) } else { hash_pair(s, &h) };
        idx >>= 1;
    }
    &h == root
}
fn challenge_index(t: &mut Transcript, n: usize) -> usize {
    let f: F = t.challenge_field_element();
    (f.into_bigint().as_ref()[0] as usize) % n
}

struct Ligero {
    levels: Vec<Vec<[u8; 32]>>,
    encoded: Vec<Vec<F>>,
    m_rows: usize,
    n_enc: usize,
}
struct LigeroProof {
    v: Vec<F>,
    cols: Vec<(usize, Vec<F>, Vec<[u8; 32]>)>,
}

impl Ligero {
    fn commit(evals: &[F], n_vars: usize) -> Self {
        let lc = n_vars / 2;
        let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
        let encoded: Vec<Vec<F>> =
            (0..m_rows).map(|i| rs_encode(&evals[i * m_cols..(i + 1) * m_cols])).collect();
        let n_enc = 2 * m_cols;
        let leaves: Vec<[u8; 32]> =
            (0..n_enc).map(|j| hash_col(&(0..m_rows).map(|i| encoded[i][j]).collect::<Vec<_>>())).collect();
        Ligero { levels: build_tree(leaves), encoded, m_rows, n_enc }
    }
    fn root(&self) -> [u8; 32] {
        self.levels.last().unwrap()[0]
    }
    fn open(&self, evals: &[F], point: &[F], transcript: &mut Transcript) -> (F, LigeroProof) {
        let lc = point.len() / 2;
        let m_cols = 1usize << lc;
        let eq_col = eq_weights(&point[..lc]);
        let eq_row = eq_weights(&point[lc..]);
        let v: Vec<F> = (0..m_cols)
            .map(|j| (0..self.m_rows).fold(F::zero(), |s, i| s + eq_row[i] * evals[i * m_cols + j]))
            .collect();
        let value = dot(&v, &eq_col);
        transcript.absorb_bytes(&self.root());
        let cols = (0..T_QUERIES)
            .map(|_| {
                let jq = challenge_index(transcript, self.n_enc);
                let col: Vec<F> = (0..self.m_rows).map(|i| self.encoded[i][jq]).collect();
                (jq, col, merkle_path(&self.levels, jq))
            })
            .collect();
        (value, LigeroProof { v, cols })
    }
    fn verify(root: [u8; 32], point: &[F], value: F, proof: &LigeroProof, n_vars: usize, transcript: &mut Transcript) -> bool {
        let lc = n_vars / 2;
        let m_cols = 1usize << lc;
        let m_rows = 1usize << (n_vars - lc);
        let n_enc = 2 * m_cols;
        let eq_col = eq_weights(&point[..lc]);
        let eq_row = eq_weights(&point[lc..]);
        if proof.v.len() != m_cols || dot(&proof.v, &eq_col) != value {
            return false;
        }
        let v_enc = rs_encode(&proof.v);
        transcript.absorb_bytes(&root);
        for (jq, col, path) in &proof.cols {
            let q = challenge_index(transcript, n_enc);
            if *jq != q || col.len() != m_rows {
                return false;
            }
            if !verify_path(hash_col(col), *jq, path, &root) {
                return false;
            }
            // linearity: encode(v)[jq] must equal the eq_row-combination of the
            // committed encoded column.
            let combined = (0..m_rows).fold(F::zero(), |s, i| s + eq_row[i] * col[i]);
            if v_enc[*jq] != combined {
                return false;
            }
        }
        true
    }
}

/// Prove/verify C = A·B with our sumcheck (reduces the C-claim to a_final,
/// b_final) + a Ligero opening of B at b_final's point. Returns whether it
/// verifies. `tamper` corrupts the C-claim value to check soundness.
fn run(la: usize, lk: usize, lb: usize, tamper: bool) -> bool {
    let mut rng = test_rng();
    let (a_rows, k, b_cols) = (1usize << la, 1usize << lk, 1usize << lb);
    let a: Vec<F> = (0..a_rows * k).map(|_| F::rand(&mut rng)).collect();
    let b: Vec<F> = (0..k * b_cols).map(|_| F::rand(&mut rng)).collect();
    // C[i][j] = sum_kk A[i][kk] B[kk][j]
    let mut c = vec![F::zero(); a_rows * b_cols];
    for i in 0..a_rows {
        for j in 0..b_cols {
            let mut acc = F::zero();
            for kk in 0..k {
                acc += a[i * k + kk] * b[kk * b_cols + j];
            }
            c[i * b_cols + j] = acc;
        }
    }

    // C-claim at random (r_j cols, r_i rows), point in [col ++ row] order.
    let r_i: Vec<F> = (0..la).map(|_| F::rand(&mut rng)).collect();
    let r_j: Vec<F> = (0..lb).map(|_| F::rand(&mut rng)).collect();
    let c_point: Vec<F> = r_j.iter().chain(&r_i).copied().collect();
    let mut c_value = DenseMultilinearExtension::from_evaluations_slice(la + lb, &c).evaluate(&c_point);
    if tamper {
        c_value += F::one();
    }

    // Prover: restrict A by r_i (rows) and B by r_j (cols) -> f, g over k vars.
    let eq_row = eq_weights(&r_i);
    let eq_bcol = eq_weights(&r_j);
    let f: Vec<F> =
        (0..k).map(|kk| (0..a_rows).fold(F::zero(), |s, i| s + eq_row[i] * a[i * k + kk])).collect();
    let g: Vec<F> =
        (0..k).map(|kk| (0..b_cols).fold(F::zero(), |s, j| s + eq_bcol[j] * b[kk * b_cols + j])).collect();
    let f_mle = DenseMultilinearExtension::from_evaluations_vec(lk, f);
    let g_mle = DenseMultilinearExtension::from_evaluations_vec(lk, g);

    let mut pt = Transcript::new(b"stark-compose");
    let (sum, sc_proof, k_point, a_final, b_final) = sumcheck::prove(&f_mle, &g_mle, &mut pt);
    if !tamper {
        assert_eq!(sum, c_value, "sumcheck sum must equal the honest C-claim");
    }
    // Bind b_final with Ligero (B opened at [r_j ++ k_point]).
    let lig = Ligero::commit(&b, lk + lb);
    let b_point: Vec<F> = r_j.iter().chain(&k_point).copied().collect();
    let (b_val, b_proof) = lig.open(&b, &b_point, &mut pt);
    assert_eq!(b_val, b_final, "Ligero eval must equal sumcheck's b_final (open convention check)");
    let _a_claim = (k_point.clone(), a_final); // A-claim: chained upstream / opened elsewhere.

    // Verifier (mirror): sumcheck reduces c_value, then Ligero binds b_final.
    let mut vt = Transcript::new(b"stark-compose");
    let (k_point_v, expected) = match sumcheck::verify(c_value, lk, &sc_proof, &mut vt) {
        Ok(x) => x,
        Err(_) => return false,
    };
    if expected != a_final * b_final {
        return false;
    }
    let b_point_v: Vec<F> = r_j.iter().chain(&k_point_v).copied().collect();
    Ligero::verify(lig.root(), &b_point_v, b_final, &b_proof, lk + lb, &mut vt)
}

fn main() {
    // Entry point: rayon pool from the cgroup quota, not `nproc`. See src/runtime.rs.
    zkml_proto::runtime::init_rayon_pool();
    // Field sanity: a * a^{-1} == 1, and a 2^k-th root of unity exists (FftField).
    let mut rng = test_rng();
    let a = F::rand(&mut rng);
    assert_eq!(a * a.inverse().unwrap(), F::one());
    let w = F::get_root_of_unity(1 << 10).expect("Goldilocks 2-adic root");
    assert_eq!(w.pow([1u64 << 10]), F::one());
    println!("Goldilocks as ark PrimeField+FftField: OK (a*a^-1==1, 2^10 root of unity found)\n");

    for &(la, lk, lb) in &[(2usize, 4usize, 3usize), (3, 6, 4), (4, 8, 5)] {
        let ok = run(la, lk, lb, false);
        let rejected = !run(la, lk, lb, true);
        println!(
            "matmul 2^{la} x 2^{lk} x 2^{lb}  (sumcheck/Goldilocks + Ligero open, NO EC):  verify={}  tampered_rejected={}",
            if ok { "PASS" } else { "FAIL" },
            if rejected { "PASS" } else { "FAIL" },
        );
        assert!(ok && rejected, "composition must verify and reject tampering");
    }
    println!("\nComposition holds: our sumcheck reduces the C-claim over Goldilocks and a hash-based");
    println!("Ligero opening binds the weight -- the PCS swap composes with the stack, curve-free.");
    println!("(T={T_QUERIES} proximity queries; production soundness ~100+.)");
}
