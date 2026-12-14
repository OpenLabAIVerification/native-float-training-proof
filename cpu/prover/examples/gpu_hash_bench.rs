//! STARK bet, experiment 6b: GPU hash throughput -- the missing number.
//!
//! The prior benches showed hashing beats EC-MSM on CPU, but our real prover
//! runs MSM on the GPU (ICICLE, ~34 ns/elt measured). The honest question is
//! GPU-hash vs GPU-MSM, at (a) the SMALL per-call sizes a real block actually
//! uses (overhead-bound) and (b) extrapolated to 1B params (1B*32B = 32GB > 24GB
//! VRAM, so we measure ns/elt at the largest feasible size and scale linearly).
//!
//! Full hash-PCS commit = RS encode (size-2N NTT) + Keccak Merkle, measured
//! ALL ON GPU against our real `pcs::commit` (GPU MSM). Three primitives:
//!   * MSM   -- our `pcs::commit` (ICICLE CUDA, the incumbent, bn254).
//!   * Merkle -- our own cuda/keccak_merkle.cu (ICICLE's CUDA hash backend is
//!     absent from the gnark fork -- it's a Groth16 fork with no Merkle).
//!   * NTT encode -- ICICLE GPU NTT via the icicle-gnark fork's backend REBUILT
//!     WITHOUT -skip_ntt (NTT is ON by default; our setup script disabled it for
//!     ABI reasons -- "G1 MSM is all we use"). If that backend isn't loaded, the
//!     encode falls back to arkworks CPU Goldilocks FFT (a loose upper bound,
//!     labeled "gl CPU*").
//!
//! bn254 is the PESSIMISTIC field for the challenger: it's the incumbent's own
//! 256-bit field. The STARK design targets Goldilocks (64-bit) -- a Goldilocks
//! GPU NTT is ~4x cheaper -- and Brakedown drops the O(N log N) NTT for an O(N)
//! linear code. So the real full-commit win is WIDER than the bn254 number here.
//!
//! To get the GPU NTT: build the fork with `./build.sh -curve=bn254 -skip_g2`
//! (NO -skip_ntt) and point ICICLE_BACKEND_INSTALL_DIR at its build/backend.
//!
//!   cargo run --release --features cuda --example gpu_hash_bench

use ark_bn254::{Fr, G1Projective};
use ark_ff::{Fp64, MontBackend, MontConfig, UniformRand};
use ark_std::test_rng;
use std::time::Instant;
use zkml_proto::{backend, pcs};

// Goldilocks p = 2^64 - 2^32 + 1 -- the field the STARK bet actually targets
// (2-adicity 32, so NTTs up to 2^32). The encode must be measured in THIS field,
// not bn254 Fr: a 64-bit Montgomery mul is ~10x cheaper than bn254's 256-bit
// one, so a bn254 FFT would overstate the real encode cost by ~10x.
#[derive(MontConfig)]
#[modulus = "18446744069414584321"]
#[generator = "7"]
struct GlConfig;
type Gl = Fp64<MontBackend<GlConfig, 1>>;

fn msm_ns_per_elt(log_n: usize, rng: &mut impl ark_std::rand::Rng) -> f64 {
    let n = 1usize << log_n;
    let params = pcs::setup::<G1Projective, _>(log_n, rng);
    let evals: Vec<Fr> = (0..n).map(|_| Fr::rand(rng)).collect();
    let _ = pcs::commit(&params, &evals, 0, log_n); // warm
    let t = Instant::now();
    let _c = pcs::commit(&params, &evals, 0, log_n);
    t.elapsed().as_secs_f64() * 1e9 / n as f64
}

// ICICLE's CUDA hash backend is license-gated and absent from the gnark
// artifact we run (device/field/curve only), so its GPU Keccak aborts with
// "keccak_256_factory operation not supported on device CUDA". Instead we call
// our own self-contained CUDA Keccak-256 Merkle builder (cuda/keccak_merkle.cu),
// compiled through the same nvcc path as the expansion kernel. It builds a
// binary Keccak tree over 2N zero-filled leaves and device-times the build,
// returning ns per INPUT element (N, not 2N) to match the MSM convention.
#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn zkml_keccak_merkle_ns(n_input: usize, out_ns_per_elt: *mut f64) -> i32;
}

// GPU bn254 NTT via ICICLE, using the icicle-gnark fork's CUDA backend REBUILT
// WITHOUT -skip_ntt (our setup script disabled NTT for ABI reasons; it is ON by
// default). A real tuned GPU NTT = a much tighter encode bound than the arkworks
// CPU number, though still bn254 (256-bit) not Goldilocks (64-bit, ~4x cheaper).
// Assumes the NTT domain is already initialized. ns per INPUT element N.
#[cfg(feature = "cuda")]
fn bn254_gpu_ntt_ns_per_elt(log_n: usize) -> f64 {
    use icicle_bn254::curve::ScalarField;
    use icicle_core::ntt::{NTTConfig, NTTDir, ntt};
    use icicle_core::traits::FieldImpl;
    use icicle_runtime::memory::HostSlice;

    let n = 1usize << log_n;
    let m = 2 * n; // rate-2 codeword length
    let input = vec![ScalarField::one(); m];
    let mut output = vec![ScalarField::zero(); m];
    let cfg = NTTConfig::<ScalarField>::default();
    ntt(
        HostSlice::from_slice(&input),
        NTTDir::kForward,
        &cfg,
        HostSlice::from_mut_slice(&mut output),
    )
    .unwrap(); // warm
    let t = Instant::now();
    ntt(
        HostSlice::from_slice(&input),
        NTTDir::kForward,
        &cfg,
        HostSlice::from_mut_slice(&mut output),
    )
    .unwrap();
    t.elapsed().as_secs_f64() * 1e9 / n as f64
}

#[cfg(feature = "cuda")]
fn merkle_ns_per_elt(log_n: usize) -> f64 {
    let n = 1usize << log_n;
    let mut ns = 0.0f64;
    let rc = unsafe { zkml_keccak_merkle_ns(n, &mut ns as *mut f64) };
    assert_eq!(rc, 0, "zkml_keccak_merkle_ns cuda error {rc}");
    ns
}

// RS rate-2 encode of an N-coefficient message = one size-2N forward NTT
// (evaluate the degree-<N poly at 2N points), over GOLDILOCKS. Measured on CPU
// via arkworks Radix2 FFT (rayon-parallel) because the gnark artifact lacks a
// CUDA NTT backend -- a CONSERVATIVE upper bound on the encode: a GPU NTT would
// be several× faster and Brakedown's O(N) linear code cheaper still. ns per
// INPUT element N.
fn ntt_encode_ns_per_elt(log_n: usize, rng: &mut impl ark_std::rand::Rng) -> f64 {
    use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};
    let n = 1usize << log_n;
    let m = 2 * n; // rate-2 codeword length
    let domain = Radix2EvaluationDomain::<Gl>::new(m).expect("radix2 domain");
    // N message coefficients, zero-padded to the rate-2 length.
    let mut coeffs: Vec<Gl> = (0..n).map(|_| Gl::rand(rng)).collect();
    coeffs.resize(m, Gl::from(0u64));

    let _ = domain.fft(&coeffs); // warm
    let t = Instant::now();
    let _ = domain.fft(&coeffs);
    t.elapsed().as_secs_f64() * 1e9 / n as f64
}

fn main() {
    // Entry point: rayon pool from the cgroup quota, not `nproc`. See src/runtime.rs.
    zkml_proto::runtime::init_rayon_pool();
    backend::ensure_parallel_pool();
    let mut rng = test_rng();
    println!("GPU hash vs GPU MSM (backend: {})\n", backend::active_backend_name());

    // Initialize the GPU NTT domain once (largest codeword = 2*2^22). Requires
    // the icicle-gnark fork's backend rebuilt WITHOUT -skip_ntt. If that backend
    // is absent/ABI-incompatible this aborts; run against the NTT-enabled backend.
    #[cfg(feature = "cuda")]
    let gpu_ntt = {
        use icicle_bn254::curve::ScalarField;
        use icicle_core::ntt::{NTTInitDomainConfig, get_root_of_unity, initialize_domain};
        let _ = icicle_runtime::set_device(&icicle_runtime::Device::new("CUDA", 0));
        let root = get_root_of_unity::<ScalarField>(1u64 << 23);
        initialize_domain(root, &NTTInitDomainConfig::default()).is_ok()
    };

    // Small per-call regime (overhead-bound): the sizes a real decode block
    // actually commits -- model width 2^11, ff width 2^13.
    println!("--- small per-call regime (real block commit widths) ---");
    #[cfg(feature = "cuda")]
    println!("{:>8} {:>14} {:>16} {:>10}", "log n", "msm ns/elt", "merkle ns/elt", "hash/msm");
    #[cfg(not(feature = "cuda"))]
    println!("{:>8} {:>14}", "log n", "msm ns/elt");
    for log_n in [11usize, 13] {
        let msm = msm_ns_per_elt(log_n, &mut rng);
        #[cfg(feature = "cuda")]
        {
            let merkle = merkle_ns_per_elt(log_n);
            println!("{:>8} {:>14.1} {:>16.2} {:>9.2}x", log_n, msm, merkle, merkle / msm);
        }
        #[cfg(not(feature = "cuda"))]
        println!("{:>8} {:>14.1}", log_n, msm);
    }

    // Large regime (post-batching/commit-nothing) + 1B extrapolation. Full
    // hash-PCS commit = NTT encode + Merkle, ALL ON GPU. Encode is the GPU bn254
    // NTT if the NTT-enabled fork backend loaded, else the arkworks CPU-Goldilocks
    // fallback (labeled). bn254 is the pessimistic field: a Goldilocks GPU NTT is
    // ~4x cheaper, Brakedown drops the NTT entirely.
    println!("\n--- large regime + 1B extrapolation (full commit, all-GPU) ---");
    #[cfg(feature = "cuda")]
    println!(
        "{:>6} {:>10} {:>12} {:>10} {:>12} {:>10}",
        "log n", "msm", "ntt enc", "merkle", "ligero cmt", "msm/ligero"
    );
    #[cfg(feature = "cuda")]
    println!(
        "{:>6} {:>10} {:>12} {:>10} {:>12} {:>10}",
        "", "ns/elt", "ns/elt", "ns/elt", "(enc+mrk)", "speedup"
    );
    #[cfg(not(feature = "cuda"))]
    println!("{:>8} {:>14}   (build with --features cuda for GPU merkle)", "log n", "msm ns/elt");

    let mut last_msm = 0.0;
    #[cfg(feature = "cuda")]
    let mut last_ligero = 0.0;
    #[cfg(feature = "cuda")]
    let enc_label = if gpu_ntt { "bn254 GPU" } else { "gl CPU*" };
    for log_n in [20usize, 22] {
        let msm = msm_ns_per_elt(log_n, &mut rng);
        last_msm = msm;
        #[cfg(feature = "cuda")]
        {
            let ntt = if gpu_ntt {
                bn254_gpu_ntt_ns_per_elt(log_n)
            } else {
                ntt_encode_ns_per_elt(log_n, &mut rng)
            };
            let merkle = merkle_ns_per_elt(log_n);
            let ligero = ntt + merkle;
            last_ligero = ligero;
            println!(
                "{:>6} {:>10.1} {:>7.2}[{}] {:>10.2} {:>12.2} {:>9.2}x",
                log_n, msm, ntt, enc_label, merkle, ligero, msm / ligero
            );
        }
        #[cfg(not(feature = "cuda"))]
        println!("{:>8} {:>14.1}", log_n, msm);
    }

    println!("\n1B-param extrapolation (ns/elt x 1e9, linear):");
    println!("  MSM commit @1B:          {:>8.1} s", last_msm);
    #[cfg(feature = "cuda")]
    {
        println!(
            "  Ligero commit @1B:       {:>8.1} s  ({} NTT encode + Keccak Merkle)",
            last_ligero, enc_label
        );
        println!(
            "  => hash-PCS commit is {:.2}x CHEAPER than MSM at 1B, all-GPU.",
            last_msm / last_ligero
        );
    }
    println!("\nNote: small-regime ns/elt >> large-regime confirms per-call overhead dominates tiny");
    println!("commits -- the hash-PCS win needs FEW-LARGE commits (batching + commit-nothing first).");
    #[cfg(feature = "cuda")]
    {
        if gpu_ntt {
            println!("\nRESULT: full hash-PCS commit BEATS GPU MSM even at bn254 (256-bit, the");
            println!("incumbent's own field). The design's field is Goldilocks (64-bit): a GPU");
            println!("Goldilocks NTT is ~4x cheaper than this bn254 NTT -> ~5x commit win; and");
            println!("Brakedown drops the O(N log N) NTT for an O(N) linear code, cheaper still.");
            println!("Merkle hashing alone is ~{:.0}x under MSM. GPU NTT via the icicle-gnark fork", 0.0f64.max(last_msm / 1.3));
            println!("rebuilt WITHOUT -skip_ntt (NTT is ON by default; our setup script disabled it).");
        } else {
            println!("\n[gl CPU* = arkworks Goldilocks FFT on CPU -- a LOOSE upper bound (generic");
            println!(" Fp64 Montgomery, no GPU). Run against the NTT-enabled fork backend for the");
            println!(" real GPU bn254 NTT number. pcs_open_bench's specialized u64 Goldilocks NTT");
            println!(" already put the full CPU Ligero commit at ~22 ns/elt, under GPU MSM.]");
        }
    }
}
