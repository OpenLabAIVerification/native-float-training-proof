//! Hash-based multilinear PCS (Ligero-style) + a `MultilinearPcs` trait -- the
//! STARK bet's replacement for Hyrax (STARK_BET.md, experiment 4).
//!
//! The trait abstracts the ONLY curve/commitment-bound seam in the stack:
//! commit / open / verify a multilinear at a point. Everything else (sumcheck,
//! the chained matmul/cast/lookup/hadamard ops, EvalClaim, commit-nothing GKR)
//! is field/PCS-agnostic and reused verbatim. This module implements the trait
//! for BOTH a hash-based Ligero PCS (RS rate-2 via arkworks FFT + Merkle columns
//! + T-query proximity -- no elliptic curve) and our existing Hyrax/Pedersen
//! PCS, and the tests run the SAME sumcheck-based chained-matmul argument under
//! each and check it verifies + rejects tampering. That is the composition
//! milestone: swapping the PCS is a drop-in.

use crate::goldilocks::{Goldilocks, Ext};
use crate::pcs::{self, EvalProof, MatrixCommitment, PcsParams};
use crate::transcript::Transcript;
use ark_ec::CurveGroup;
use ark_ff::{BigInteger, FftField, PrimeField, Zero};
use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};
use rayon::prelude::*;

// **The VERIFIER half of this module lives in `zkml_reduction::hash_pcs`**
// (TCB_SPLIT_MAP.md §5.2, the first item of the remainder and the highest-value
// one: this is the TERMINAL binding every proof anchors on). What moved:
// `LigeroPcs`, `LigeroCommitment`, `LigeroProof`, `LigeroProofExt`,
// `verify_base`/`verify_ext`, and the `S` leaves both sides must produce
// bit-identically — `eq_weights`, `eq_weights_gl2`, `dot`, `rs_encode`,
// `hash_col`, `hash_pair`, `verify_path`, `horner_ext`, `lift2`, and the three
// Fiat-Shamir items `absorb_opening`, `absorb_opening_ext`, `challenge_index`.
// Re-exported, so every call site still spells `crate::hash_pcs::LigeroPcs` and
// no transcript byte moves.
//
// What stayed below is prover-only: `LigeroProverState` (it holds a
// `gpu_ntt::GpuMatrix`), the `RsEncoder`, the Merkle BUILD (`build_tree`,
// `hash_leaves`, `merkle_path`), `colmajor_par`, and every `commit`/`open`/
// `*_gpu` path. Because `LigeroPcs` is now a foreign type, its prover-side
// methods cannot be inherent here; they are the [`MultilinearPcsProve`] extension trait,
// which is the honest shape anyway — the prover is an EXTENSION of the object
// the auditor holds.
pub use zkml_reduction::hash_pcs::*;
// Keccak-256 (Ethereum-style padding) matches the GPU Merkle kernel
// (cuda/keccak_merkle.cu), so CPU-built and GPU-built roots are identical.
use sha3::{Digest, Keccak256};

/// Commit / open / verify a multilinear polynomial (given by its 2^n_vars
/// evaluations) at a point, in the standard LSB-first order (point[i] binds
/// index bit i). The prover holds `Prover` state between commit and open.
pub trait MultilinearPcs<F: PrimeField> {
    type Prover;
    type Commitment: Clone;
    type Proof;

    fn commit(&self, evals: &[F], n_vars: usize) -> (Self::Prover, Self::Commitment);
    /// [`Self::commit`] with the hiding pad width DECIDED BY THE CALLER.
    ///
    /// **The reason changed on 2026-09-14 and the old one is worth keeping, since
    /// it is why this method exists at all.** It used to be a defence:
    /// `zkml_reduction::hash_pcs::pad_len` read a THREAD-LOCAL, rayon does not
    /// propagate thread-locals, and [`MultilinearPcsProve::commit_many`] commits
    /// inside a `par_iter` — so the batch had to read the width once on the thread
    /// that owned the override and hand it down, or every batched weight
    /// commitment came out unpadded while the caller believed it had hiding.
    /// Invisibly, because an unpadded commitment verifies fine against an
    /// unpadded opening.
    ///
    /// That hazard is now STRUCTURALLY gone rather than defended against: `pad_len`
    /// takes `hide: bool` as an argument, there is no ambient read left to lose
    /// across a thread boundary, and the bit rides on the commitment itself. This
    /// method survives as the ordinary way for a caller to state the width it
    /// wants. Schemes with no pad ignore it; the default body does.
    fn commit_with_pad(
        &self,
        evals: &[F],
        n_vars: usize,
        _pad_cols: usize,
    ) -> (Self::Prover, Self::Commitment) {
        self.commit(evals, n_vars)
    }
    /// [`Self::commit`], but the caller HANDS OVER the message instead of
    /// lending it.
    ///
    /// WHY THIS EXISTS. A Ligero prover state has to keep the message alive
    /// until `open`, and with a `&[F]` argument the only way to do that is to
    /// COPY it. When the caller also keeps its own copy alive — which the
    /// training path does, one `Master.wide` per weight tensor — the message is
    /// then resident TWICE for the whole step. At real Llama-3.2-1B that is
    /// 8 B/param of pure duplication (2.45 GiB at L=1, 9.25 GiB at L=16) plus
    /// the memcpy that creates it (MEASURED 0.84 s/step at L=1, keyed
    /// `sub.commit.msgcopy`).
    ///
    /// This is a MEMORY-LAYOUT change with NO mathematical content: the
    /// commitment, the prover state's contents and every subsequent opening are
    /// bit-identical to `commit`'s, because the bytes are the same bytes. The
    /// default body says so by delegating; the gate
    /// `commit_owned_is_bit_identical_to_commit` says so by measuring.
    fn commit_owned(&self, evals: Vec<F>, n_vars: usize) -> (Self::Prover, Self::Commitment) {
        self.commit(&evals, n_vars)
    }
    /// [`Self::commit_owned`] with the pad width supplied rather than read — the
    /// by-value half of [`Self::commit_with_pad`], and the one place the Ligero
    /// implementation actually lives. `None` means "read it here", which is
    /// correct for every caller that is on its own thread.
    fn commit_owned_with_pad(
        &self,
        evals: Vec<F>,
        n_vars: usize,
        _pad_override: Option<usize>,
    ) -> (Self::Prover, Self::Commitment) {
        self.commit_owned(evals, n_vars)
    }
    /// Absorb the commitment into the transcript. MUST be called (by both prover
    /// and verifier) BEFORE any Fiat-Shamir challenge that should bind it -- e.g.
    /// before the sumcheck whose final point the commitment is later opened at.
    fn absorb_commitment(&self, commitment: &Self::Commitment, transcript: &mut Transcript);
    fn open(&self, prover: &Self::Prover, point: &[F], transcript: &mut Transcript) -> (F, Self::Proof);
    fn verify(
        &self,
        commitment: &Self::Commitment,
        point: &[F],
        value: F,
        proof: &Self::Proof,
        n_vars: usize,
        transcript: &mut Transcript,
    ) -> bool;
}

// ---------------------------------------------------------------------------
// Ligero-style hash PCS (no elliptic curve). PROVER HALF.
//
// `eq_weights`, `dot` and `rs_encode` are the `S` leaves and now live in
// `zkml_reduction::hash_pcs`; they are glob-re-exported above, so the spellings
// below are unchanged.
// ---------------------------------------------------------------------------

/// **THE COMMIT'S RS ENCODER** — [`rs_encode`]'s answer, with the per-row setup
/// hoisted out of the per-row loop.
///
/// # What was wrong with calling `rs_encode` per row
///
/// A commit RS-encodes `m_rows` messages of `m_cols` elements each, all on the
/// SAME size-`2·m_cols` domain. Calling `rs_encode` per row therefore repeated,
/// `m_rows` times, everything that depends only on that domain:
///
/// * `Radix2EvaluationDomain::new(2m)` — including a field INVERSION for
///   `size_inv`, which the forward encode never uses;
/// * `roots_of_unity(root)` — ark recomputes the whole twiddle table inside
///   `io_helper` on **every** call, ~`m` field multiplications plus an allocation,
///   and it builds it with `rayon::join` recursion;
/// * a fresh `Vec` for the output, then a copy into the codeword buffer.
///
/// The last two are worse than their element counts suggest, because the row loop
/// is ITSELF a rayon `par_chunks_mut`: ark's `apply_butterfly` and
/// `roots_of_unity_recursive` then fork inside an already-saturated pool, which is
/// the "rayon spin counted as field ops" hazard this repo has measured before.
///
/// # And the zero half
///
/// The message is `m` long and the transform is `2m`, so half the input is zeros.
/// A generic `fft` still pays for them. Splitting the DFT by output parity removes
/// them exactly, with no approximation:
///
/// ```text
///   out[2k]    = Σ_{i<m} msg[i]·ω^{2ik}       = DFT_m(msg)[k]
///   out[2k+1]  = Σ_{i<m} msg[i]·ω^i·ω^{2ik}   = DFT_m(msg[i]·ω^i)[k]
/// ```
///
/// — two independent size-`m` transforms (`m·log2 m` butterflies together, against
/// `m·(log2 m + 1)` for one size-`2m`) plus `m` twist multiplications, and both
/// halves fit half the working set.
///
/// # What this is worth, MEASURED — and the negative result inside it
///
/// Laptop, 22 vCPU, min of 5, interleaved in ONE process (the machine was under
/// competing load, so only the within-process ratio is trustworthy). The encode
/// loop alone, `m_rows` rows of `m_cols`:
///
/// | n_vars | shape | per-row `rs_encode` | `RsEncoder` | ratio |
/// |---|---|---|---|---|
/// | 18 | 512×512 | 11.58 ns/elem | 9.47 | **1.22×** |
/// | 20 | 1024×1024 | 17.72 | 11.21 | **1.58×** |
/// | 22 | 2048×2048 | 21.87 | 15.13 | **1.45×** |
/// | 24 | 4096×4096 | 24.54 | 22.44 | **1.09×** |
///
/// **At `RAYON_NUM_THREADS=1` the same A/B reads 1.04–1.09×.** That is the
/// negative result and it is worth stating plainly: the per-row domain, the
/// recomputed twiddle table and the zero half were NOT the encode gap. Almost all
/// of the multi-thread win above is ark's nested rayon (`apply_butterfly` and
/// `roots_of_unity_recursive` forking inside an already-parallel row loop) going
/// away. What remains, ~1.07× serial, is the setup and the allocations.
///
/// So the RS-encode gap is the BUTTERFLY ARITHMETIC, not the scaffolding around
/// it — at `n_vars = 22` the loop runs ~17 ns per butterfly (one Montgomery
/// multiply, one add, one subtract) single-threaded. The levers that would move it
/// are the field type (Goldilocks' special-form modulus admits reduction without
/// Montgomery round-trips — `STATUS.md` Table 2 puts that at 3–4× on field mults)
/// and a higher-radix transform. Neither is this change.
///
/// # This is the CPU MODEL
///
/// The CUDA twin (`gpu_ntt::ntt_batch_u64`, one launch for all rows) already
/// hoists the per-row setup by construction, so the serial ~1.07× is the most it
/// could gain from this; its own gap is the same butterfly arithmetic. It is
/// deliberately not touched here, because a cuda-gated change is a change with no
/// test (`a cuda-gated test is not a test`).
pub(crate) struct RsEncoder<F: FftField> {
    m: usize,
    /// `ω^i` for `i < m`, `ω` the size-`2m` domain generator — the coset twist
    /// that turns the ODD outputs into a plain size-`m` transform.
    twist: Vec<F>,
    /// `(ω²)^k` for `k < m/2` — the size-`m` transform's twiddles, computed once.
    tw: Vec<F>,
}

impl<F: FftField> RsEncoder<F> {
    /// Build the tables for messages of length `m` (a power of two).
    pub(crate) fn new(m: usize) -> Self {
        assert!(m.is_power_of_two(), "RS encoder needs a power-of-two message length, got {m}");
        // The SAME domain `rs_encode` uses, so `ω` — and therefore every output —
        // is the same element.
        let domain = Radix2EvaluationDomain::<F>::new(m * 2)
            .expect("the size-2m evaluation domain rs_encode also requires");
        let w = domain.group_gen;
        let wm = w.square();
        let pow = |g: F, n: usize| -> Vec<F> {
            let mut v = Vec::with_capacity(n);
            let mut c = F::one();
            for _ in 0..n {
                v.push(c);
                c *= g;
            }
            v
        };
        Self { m, twist: pow(w, m), tw: pow(wm, m / 2) }
    }

    #[cfg(test)]
    pub(crate) fn m(&self) -> usize {
        self.m
    }

    /// Scratch length [`Self::encode_into`] wants: `2m`, one buffer reusable for
    /// every row a thread handles.
    pub(crate) fn scratch_len(&self) -> usize {
        2 * self.m
    }

    /// In-place iterative Cooley–Tukey, bit-reversed input, NATURAL-order output —
    /// the order `rs_encode` returns. Deliberately serial: the caller's row loop is
    /// already parallel, and nesting a second pool inside it is what this replaces.
    fn ntt(&self, a: &mut [F]) {
        let n = a.len();
        debug_assert_eq!(n, self.m);
        if n <= 1 {
            return;
        }
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while j & bit != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j |= bit;
            if i < j {
                a.swap(i, j);
            }
        }
        // Iterator-driven so the inner loop carries no bounds checks: `chunks_exact_mut`
        // + `split_at_mut` prove the two halves disjoint, and `step_by` walks the
        // twiddles without an index multiply per butterfly.
        let mut len = 2usize;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            for chunk in a.chunks_exact_mut(len) {
                let (lo, hi) = chunk.split_at_mut(half);
                for ((x, y), &w) in
                    lo.iter_mut().zip(hi.iter_mut()).zip(self.tw.iter().step_by(step))
                {
                    let v = *y * w;
                    let u = *x;
                    *x = u + v;
                    *y = u - v;
                }
            }
            len <<= 1;
        }
    }

    /// Encode `msg` (length `m`) into `out` (length `2m`), using `scratch`
    /// ([`Self::scratch_len`]). Bit-identical to `rs_encode(msg)`.
    pub(crate) fn encode_into(&self, msg: &[F], out: &mut [F], scratch: &mut [F]) {
        self.encode_into_padded(msg, &[], out, scratch)
    }

    /// [`Self::encode_into`] for a message that continues past `m` — the HIDING
    /// PAD (`zkml_reduction::hash_pcs::pad_len`). `msg` is the first `m`
    /// coefficients, `pad` the next `pad.len() <= m`; the codeword is still `2m`
    /// long over the same domain.
    ///
    /// **The transform does not grow, and that is the whole reason the channel-C
    /// mitigation is cheap.** Splitting the size-`2m` DFT of `c = [a ‖ b]` by
    /// parity, with `ω^m = −1` and `ω² = ω_m`:
    ///
    /// ```text
    ///   P(ω^{2t})   = Σ_i (a_i + b_i)·ω_m^{ti}          = DFT_m(a + b)[t]
    ///   P(ω^{2t+1}) = Σ_i (a_i − b_i)·ω^i·ω_m^{ti}      = DFT_m((a − b)·twist)[t]
    /// ```
    ///
    /// so the pad costs one add and one subtract per coefficient and NOT a second
    /// pair of NTTs. At `b = 0` both lines collapse to `even = a`,
    /// `odd = a·twist`, which is [`Self::encode_into`] verbatim — the reason that
    /// method is now a delegation rather than a copy, and the reason a zero pad is
    /// bit-identical to no pad. Gated against the reference
    /// `zkml_reduction::hash_pcs::rs_encode_to` by
    /// `the_padded_encoder_is_the_reference_dft_of_the_padded_message`.
    pub(crate) fn encode_into_padded(
        &self,
        msg: &[F],
        pad: &[F],
        out: &mut [F],
        scratch: &mut [F],
    ) {
        assert_eq!(msg.len(), self.m);
        assert!(pad.len() <= self.m, "pad longer than the message block");
        assert_eq!(out.len(), 2 * self.m);
        let (even, odd) = scratch[..2 * self.m].split_at_mut(self.m);
        even.copy_from_slice(msg);
        for (e, &b) in even.iter_mut().zip(pad) {
            *e += b;
        }
        for (i, ((o, &a), &w)) in odd.iter_mut().zip(msg).zip(&self.twist).enumerate() {
            let d = if i < pad.len() { a - pad[i] } else { a };
            *o = d * w;
        }
        self.ntt(even);
        self.ntt(odd);
        for (pair, (&e, &o)) in out.chunks_exact_mut(2).zip(even.iter().zip(odd.iter())) {
            pair[0] = e;
            pair[1] = o;
        }
    }
}
/// [`hash_col`] over column `j` of a ROW-MAJOR `m_rows × n_enc` codeword, without
/// materializing the column. Byte-for-byte the same preimage as `hash_col`, so
/// roots are unchanged.
///
/// **No longer on the commit path** — `commit` transposes first and hashes
/// contiguous columns, which is the same preimage with far better locality (see
/// the comment there). Kept as the REFERENCE that reordering is gated against
/// (`the_transposed_leaf_hash_is_the_strided_one`), and because it is the shape
/// the CUDA `column_hash_kernel` implements.
#[cfg_attr(not(any(test, feature = "cuda", feature = "cuda_kernels")), allow(dead_code))]
fn hash_col_strided<F: PrimeField>(enc: &[F], j: usize, m_rows: usize, n_enc: usize) -> [u8; 32] {
    let mut h = Keccak256::new();
    for i in 0..m_rows {
        h.update(enc[i * n_enc + j].into_bigint().to_bytes_le());
    }
    h.finalize().into()
}
/// [`hash_col_strided`] on the raw canonical-u64 codeword the GPU commit returns.
/// A Goldilocks `into_bigint().to_bytes_le()` IS the canonical u64 in LE, so this
/// feeds Keccak the identical preimage — the roots stay bit-exact with both the
/// CPU `hash_col` and the CUDA `column_hash_kernel`.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub(crate) fn hash_col_strided_u64(enc: &[u64], j: usize, m_rows: usize, n_enc: usize) -> [u8; 32] {
    let mut h = Keccak256::new();
    for i in 0..m_rows {
        h.update(enc[i * n_enc + j].to_le_bytes());
    }
    h.finalize().into()
}
/// Build the Merkle levels bottom-up. Each level is data-parallel in its
/// children, so the sibling pairs are hashed with rayon above a size where the
/// fork cost is amortized (small levels stay serial). Identical output to the
/// serial build.
pub(crate) fn build_tree(leaves: Vec<[u8; 32]>) -> Vec<Vec<[u8; 32]>> {
    const PAR_MIN: usize = 1024;
    let mut levels = vec![leaves];
    while levels.last().unwrap().len() > 1 {
        let cur = levels.last().unwrap();
        let next: Vec<[u8; 32]> = if cur.len() >= PAR_MIN {
            cur.par_chunks(2).map(|p| hash_pair(&p[0], &p[1])).collect()
        } else {
            cur.chunks(2).map(|p| hash_pair(&p[0], &p[1])).collect()
        };
        levels.push(next);
    }
    levels
}
/// Leaf layer of a Ligero commitment: one Keccak per codeword COLUMN, in
/// parallel. `col(j)` must be pure (it is called once per index).
pub(crate) fn hash_leaves<C: Fn(usize) -> [u8; 32] + Sync + Send>(n_enc: usize, col: C) -> Vec<[u8; 32]> {
    (0..n_enc).into_par_iter().map(col).collect()
}
pub(crate) fn merkle_path(levels: &[Vec<[u8; 32]>], mut idx: usize) -> Vec<[u8; 32]> {
    let mut p = Vec::new();
    for lvl in &levels[..levels.len() - 1] {
        p.push(lvl[idx ^ 1]);
        idx >>= 1;
    }
    p
}
// 1:1 port, spec R-12 (b0): the secret vectors of a prover state live in the
// host Secret store (pinned, scrubbed on drop) under `ZKML_1TO1_SLAB`.
#[cfg(feature = "cuda_kernels")]
use crate::gpu1to1::k2::host_store::{Held, Kind as HeldKind};
#[cfg(not(feature = "cuda_kernels"))]
type Held<F> = Vec<F>;
#[cfg(not(feature = "cuda_kernels"))]
#[derive(Clone, Copy)]
enum HeldKind {
    Message,
    Encoding,
    Pad,
}
#[cfg(feature = "cuda_kernels")]
fn hold<F: Copy + 'static>(v: Vec<F>, k: HeldKind) -> Held<F> {
    Held::store(v, k)
}
#[cfg(not(feature = "cuda_kernels"))]
fn hold<F>(v: Vec<F>, _k: HeldKind) -> Held<F> {
    v
}

/// R-12 (b0): no registered device message while the host store is on.
#[cfg(feature = "cuda_kernels")]
fn keep_device_msg() -> bool {
    crate::gpu1to1::k2::host_store::device_msg()
}
#[cfg(not(feature = "cuda_kernels"))]
#[allow(dead_code)]
fn keep_device_msg() -> bool {
    true
}

pub struct LigeroProverState<F: FftField> {
    levels: Vec<Vec<[u8; 32]>>,
    /// The codeword stored COLUMN-major (`encoded_col[j*m_rows + i]`), built
    /// once at commit so every per-token column gather in `open`/`open_ext` is a
    /// contiguous slice instead of a strided (cache-thrashing) pass — the
    /// per-token weight-open cost amortized to commit time.
    encoded_col: Held<F>,
    msg: Held<F>, // original evals, row-major m_rows x m_cols
    /// **THE HIDING PAD**, row-major `m_rows × pad_cols`, FRESH per commitment.
    /// Empty (`pad_cols == 0`) unless `zkml_reduction::hash_pcs::pcs_hiding`.
    /// These coefficients are committed and served exactly like the message ones;
    /// what they are not is part of the multilinear the opening evaluates.
    pad: Held<F>,
    pad_cols: usize,
    /// **IS THIS A REGISTERED COMMITMENT?** True iff the pad was DERIVED from
    /// `ZKML_HIDE_SEEDS` inside a `crate::hide_seed::registered_scope` — i.e.
    /// iff this root is reproducible and therefore REUSED across processes.
    ///
    /// It is recorded here, by the commit, rather than re-read from the ambient
    /// seed path at opening time, because the two are different questions: a
    /// per-run `x0` committed in a process that HAS a seed file is not
    /// registered, and charging its openings to the lifetime ledger would key a
    /// disk file by `x0_root` — a prompt inventory — and panic the prover on the
    /// 7th proof of one prompt. The commitment knows; the environment does not.
    registered: bool,
    /// **THE `k = 1` RULE, AS A COUNTER.** How many times this commitment has been
    /// opened. See [`LigeroProverState::charge_open`].
    opens: std::sync::atomic::AtomicUsize,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
    /// The message resident on the GPU (Goldilocks only, `commit_gpu`), so the
    /// per-token open row-combine runs as a `gl2_restrict` against it. `None` for
    /// the CPU commit / non-Goldilocks fields.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    pub(crate) gpu_msg: Option<crate::gpu_ntt::GpuMatrix>,
}

// 1:1 port (K2): the owner end of the message's mirror entry.
#[cfg(feature = "cuda_kernels")]
impl<F: FftField> Drop for LigeroProverState<F> {
    fn drop(&mut self) {
        crate::gpu1to1::mirror::forget_any(&self.msg[..]);
    }
}

impl<F: FftField> LigeroProverState<F> {
    /// The state of a commitment that was never made (statement version 4: the
    /// port opens no Ligero commitment). Opening it panics.
    pub fn unmade() -> Self {
        LigeroProverState {
            levels: Vec::new(),
            encoded_col: hold(Vec::new(), HeldKind::Encoding),
            msg: hold(Vec::new(), HeldKind::Message),
            pad: hold(Vec::new(), HeldKind::Pad),
            pad_cols: 0,
            registered: false,
            opens: std::sync::atomic::AtomicUsize::new(0),
            m_rows: 0,
            m_cols: 0,
            n_enc: 0,
            #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
            gpu_msg: None,
        }
    }

    /// The committed message, row-major — the SAME buffer the caller handed to
    /// `commit_owned`, not a copy of it.
    ///
    /// This exists so a caller that owns a large message can stop keeping its
    /// own copy: give the vector to `commit_owned` and read it back through
    /// here. `Master` (`resident::model::train_sound`) does exactly that, which is
    /// what turns four simultaneous residencies of every master weight into
    /// three.
    pub fn msg(&self) -> &[F] {
        &self.msg
    }

    /// **OPT THIS COMMITMENT OUT OF THE `k <= K` RULE.** For harnesses — the
    /// extraction attack deliberately models a REUSED commitment, and several
    /// gates open one state twice to compare two code paths against each other.
    ///
    /// Public rather than `#[cfg(test)]` because the integration tests in
    /// `tests/` are a separate crate and cannot see a test-only item.
    ///
    /// **TWO PROVING PATHS CALL IT, and both are named:**
    /// `committed_cast_lean::exempt_the_unpaddable_cast_family` and
    /// `stark::train::ext::exempt_the_parked_training_family`. The cast family's
    /// `T` is 40, so `pad_len` returns 0 at every width and there is no pad to
    /// spend — and its per-element opening count is `|exceptions| + 2 +
    /// |out_claims|`, data-dependent and therefore not boundable by a constant.
    /// The exemption asserts `pad_len(.., true) == 0` before it applies, so it
    /// cannot survive the day that `T` moves. The training one is the parked
    /// backward composition, whose fused weight commitment is opened ONCE PER
    /// HEAD (32 at the reference shape) because — unlike the inference path's
    /// `resident::attn::sound::fused_head_open` — it never batches those claims;
    /// it applies only while the commitment is OPEN, so a hiding training
    /// commitment still gets the refusal. See `stark::train::ext::EXEMPT_FROM_K_RULE`.
    /// **Nothing else on a proving path
    /// may call it**: a second opening of a PADDED commitment spends the pad
    /// twice and re-opens the channel, which is the whole subject of
    /// [`zkml_reduction::hash_pcs::pad_len`].
    pub fn exempt_from_k_rule(&self) {
        self.opens.store(usize::MAX, std::sync::atomic::Ordering::Relaxed);
    }

    /// Is this commitment OPEN — i.e. did it buy no hiding pad?
    ///
    /// The one caller is `stark::train::ext::exempt_the_parked_training_family`,
    /// whose exemption is valid only on a commitment that has no pad to spend.
    pub fn is_open(&self) -> bool {
        self.pad_cols == 0
    }

    /// **ENFORCE `k <= K_MAX_OPENINGS`. Called at the top of every `open*`.**
    ///
    /// `zkml_reduction::hash_pcs::pad_len` closes the queried-column channel iff
    /// `k*T <= pad`, and the pad is `K_MAX_OPENINGS * T` wide. `k` openings
    /// against one commitment serve `k*T` positions of ONE codeword; past `K`
    /// the attacker's system stops being underdetermined and the accumulation
    /// resumes, from `m_cols + pad` positions instead of `m_cols`
    /// (`channel_c_a_fresh_pad_breaks_the_accumulation` step 3 measures exactly
    /// that).
    ///
    /// This was prose in three doc comments and enforced nowhere, which is how
    /// `k = 1` survived being false of this tree for as long as it did. It is a
    /// PROVER-side invariant — no attacker input reaches it — so the failure is a
    /// panic, not a `Result`: a prover that trips it is leaking the weights it
    /// was asked to hide, and returning an error would let a caller swallow that.
    /// **A proof that over-opens is therefore not constructible**, which is the
    /// difference between a property and a comment.
    ///
    /// A single relaxed increment, against an opening that costs `O(2^n_vars)`
    /// field muls.
    ///
    /// # It meters OPEN commitments too, and the reason it did not was circular
    ///
    /// Until `docs/findings/activation-commitment-hiding.md` §3 this function
    /// returned early on `pad_cols == 0`, on the ground that with no pad there is
    /// nothing to spend. **That reads the budget backwards.** `K` is not a
    /// property of the pad, it is the number of openings the pad was SIZED for,
    /// and an unpadded commitment does not thereby acquire a larger one — it has
    /// none at all, which is a worse position and not an exempt one. The effect
    /// was that the meter existed only where the leak was already closed: an
    /// OPEN commitment served 12 openings with no refusal
    /// (`zkml_proto::redteam_acthide::the_budget_is_enforced_on_an_open_commitment_too`,
    /// which was that measurement and is now its refusal),
    /// and every committed ACTIVATION column in this tree is open.
    ///
    /// What the meter buys on an open commitment is not privacy — the channel is
    /// wide open there — but a REFUSAL instead of a surprise the day that family
    /// is asked to hide. The count that had no constant at all is the committed
    /// cast's `L_A`, `|exceptions| + 2 + |out_claims|`, and `|exceptions|` is
    /// DATA-DEPENDENT; see `committed_cast_lean::EXEMPT_FROM_K_RULE` for the one
    /// family that is exempted by name rather than bounded.
    ///
    /// The DISK ledger stays registered-only. `registered` is
    /// `pad_cols > 0 && derived.is_some()`, so an open commitment is never
    /// registered and this change cannot key a ledger file by `x0_root` — the
    /// `route2-fixes` property, preserved by construction.
    ///
    /// # What it found when it was first armed
    ///
    /// `k = 1` was FALSE: 148 of 1279 tests tripped it, census maximum **5**.
    /// `logup::prove_committed_lookup_core` opens `h0`/`h1`/`o`/`v` at two points
    /// each; `committed_requant::prove_from_witness` reaches
    /// `committed_cast::prove_logup_virtual_ext` twice and is ON the inference
    /// path through `resident::attn::sound::requant_arm`. That measurement is what
    /// set `K_MAX_OPENINGS`.
    /// # …and the in-process counter is not the whole budget under `ZKML_HIDE_SEEDS`
    ///
    /// A REGISTERED commitment (`crate::hide_seed`) is re-derived from the same
    /// (weights, seed) in every process, so this counter starts at zero for a
    /// commitment that has already been opened `K` times elsewhere. The LIFETIME
    /// budget lives on disk, keyed by the root:
    /// [`crate::hide_seed::charge_persisted_open`], in the directory
    /// `ZKML_HIDE_LEDGER` names — and it is asked ONLY for a commitment whose pad
    /// was derived ([`LigeroProverState::registered`]). A fresh pad is this
    /// process's alone, so this counter IS its whole budget; charging it on disk
    /// as well would key a file by `x0_root` and make the ledger a prompt
    /// inventory.
    fn charge_open(&self) {
        #[cfg(test)]
        census::record(false, self.m_rows, self.m_cols, self.pad_cols);
        if self.opens.load(std::sync::atomic::Ordering::Relaxed) == usize::MAX {
            return;
        }
        // THE LIFETIME BUDGET, and only for a commitment that HAS one: a
        // registered root is reused by every proof, a fresh one is this
        // process's alone.
        if self.registered {
            crate::hide_seed::charge_persisted_open(&self.levels.last().unwrap()[0]);
        }
        let n = self.opens.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        assert!(
            n < zkml_reduction::hash_pcs::K_MAX_OPENINGS,
            "A LIGERO COMMITMENT ({} x {}, pad {}, {}) WAS OPENED {} TIMES, past the {} \
             `K_MAX_OPENINGS` allows. The pad is `K_MAX_OPENINGS * T` coefficients wide, so \
             it masks exactly that many openings' queried positions; one more re-opens the \
             model-extraction channel the pad exists to close, and the whole committed \
             tensor falls to an observer who collects honest proofs. An OPEN commitment is \
             metered by the same constant and for the same reason: it has no budget at all, \
             which is not an exemption. Either commit again — `fresh_pad` draws new OS \
             entropy per commitment, which is what makes the attacker's system \
             underdetermined for ever — batch the claims into one opening \
             (`resident::reduce::verify_batch_claims`, the row-scale precedent), or raise \
             `K_MAX_OPENINGS`, which costs a larger `T` and is priced there.",
            self.m_rows,
            self.m_cols,
            self.pad_cols,
            if self.pad_cols > 0 { "HIDING" } else { "OPEN" },
            n + 1,
            zkml_reduction::hash_pcs::K_MAX_OPENINGS
        );
    }

    /// HOST bytes this prover state holds, split `(merkle, codeword, msg)`.
    ///
    /// A commit is not one copy of the weight — it is the message PLUS the
    /// rate-expanded column-major codeword PLUS the Merkle levels, all retained
    /// until the opening. At real 1B widths that is what the whole-model
    /// prover's RSS intercept is mostly made of, and nothing counted it.
    /// Device-resident `gpu_msg` is deliberately excluded: it is VRAM, not RSS.
    pub fn host_bytes(&self) -> (usize, usize, usize) {
        let merkle: usize = self.levels.iter().map(|l| l.len() * 32).sum();
        (
            merkle,
            self.encoded_col.len() * std::mem::size_of::<F>(),
            self.msg.len() * std::mem::size_of::<F>(),
        )
    }
}

/// Transpose a row-major codeword (`m_rows × n_enc`) to column-major, in
/// parallel over cache-blocked column tiles.
///
/// This is one of the two big host-side passes of a commit (the other is the
/// message->padded fill), and the original was a SERIAL fully-strided scatter:
/// at a 1B MLP weight (`n_vars = 24`, `n_enc = 8192`) it walked 33.5 M elements
/// writing with a 64 KB stride. Tiling by `TB` columns turns it into contiguous
/// reads of `TB` elements per row against `TB` write streams, and rayon spreads
/// the tiles over cores. Output is element-for-element identical.
///
/// `src(i, j)` yields the row-major codeword entry — a closure so the GPU path
/// can convert straight off the canonical-u64 buffer the device returns, without
/// materializing an intermediate `Vec<Vec<F>>` (a full extra allocation + pass
/// over the largest buffer in the commit).
/// **THE FRESH RANDOMNESS THE CHANNEL-C MITIGATION RESTS ON** — `m_rows × pad`
/// uniform field elements, drawn from the OS on EVERY call.
///
/// `zkml_reduction::hash_pcs::pad_len` explains why `k = 1` (one proof per
/// commitment) is the route: it is the freshness of these elements, not their
/// count, that makes the attacker's system underdetermined for ever. A
/// deterministic pad — a hash of the weights, say — would be a constant across
/// proofs and would buy exactly nothing, which is the same trap as "re-commit per
/// proof".
///
/// OS entropy and not a seeded RNG, deliberately, and it is why every root under
/// `ZKML_PCS_HIDE` is different from run to run. That is the property, not a
/// reproducibility bug — but it does mean no golden may be pinned with the flag
/// on.
///
/// **Route 2 takes the other branch, and it is a DIFFERENT promise, not a
/// relaxation of this one.** `crate::hide_seed::seeded_pad` derives the pad from
/// a secret seed file (`ZKML_HIDE_SEEDS`) so that one REGISTERED commitment can
/// be reused by many proofs; the trap this doc names — "a deterministic pad, a
/// hash of the weights, would be a constant across proofs and would buy exactly
/// nothing" — is a pad an OBSERVER can recompute, and a keyed PRF of the message
/// is not one. What reuse costs instead is the `k <= K` LIFETIME cap, enforced
/// across processes by `crate::hide_seed::charge_persisted_open`.
fn fresh_pad<F: PrimeField>(m_rows: usize, pad: usize) -> Vec<F> {
    if pad == 0 {
        return Vec::new();
    }
    let mut rng = os_rng();
    (0..m_rows * pad).map(|_| F::rand(&mut rng)).collect()
}

/// `getrandom` straight from the OS. `ark_std`'s `rand` is compiled without the
/// `getrandom` feature, so `StdRng::from_entropy` does not exist here; seeding
/// ChaCha from 32 OS bytes is the same construction by hand.
fn os_rng() -> ark_std::rand::rngs::StdRng {
    zkml_reduction::skel::refuse_legacy_seed("hash_pcs os_rng");
    crate::gpu1to1::trace::count_draw(crate::gpu1to1::trace::Draw::OsRng);
    use ark_std::rand::SeedableRng;
    #[cfg(feature = "leak_gate_seed")]
    let seed = crate::leak_gate_seed::next_seed("hash_pcs_os_rng");
    #[cfg(not(feature = "leak_gate_seed"))]
    let seed = {
        let mut seed = [0u8; 32];
        getrandom::getrandom(&mut seed).expect("OS entropy for the Ligero hiding pad / mask row");
        seed
    };
    ark_std::rand::rngs::StdRng::from_seed(seed)
}

/// **THE MASK ROW** (channel B): `r ∈ GF(p²)^len` uniform on the hyperplane
/// `⟨eq_col, r[..m_cols]⟩ = 0`, its RS encoding over the commitment's `n_enc`
/// domain, and the Merkle levels over the `n_enc` symbols. Fresh OS entropy per
/// OPENING — the construction, privacy and soundness arguments are on
/// `zkml_reduction::hash_pcs::absorb_mask_root_and_claim`.
struct MaskRow {
    r: Vec<Ext>,
    enc: Vec<Ext>,
    levels: Vec<Vec<[u8; 32]>>,
}

impl MaskRow {
    fn root(&self) -> [u8; 32] {
        self.levels.last().unwrap()[0]
    }
}

/// **THE HIDING PAD's ROW-COMBINE**: `out[j] = Sigma_i eq_row[i]*pad[i][j]`, the
/// block `open_ext` appends to `v` so the verifier's codeword-consistency check
/// sees the whole PADDED message (RS encoding is linear).
///
/// Parallel in the same rayon fold-reduce spelling as `open_ext`'s `cpu_v`, and
/// for the same two reasons: the rows are independent (row `i` contributes
/// `eq_row[i]*pad[i][.]` to every output and nothing else), and iterating
/// row-major keeps the inner access contiguous. What this replaces was a SERIAL
/// `(0..m_rows).fold` per pad column — `m_rows x pad_cols` strided scalar work
/// with `pad_cols = K_MAX_OPENINGS * queries` (≈2052 at K=6/T=342), a width that
/// is a function of the COMMITMENT shape and not of the sequence length, so a
/// short private turn pays nearly the same bill as the reference shape. It is
/// the `serial-loop-in-parallel-code` shape in a file whose neighbours are all
/// `par_iter` (`docs/findings/gpu-residency-audit-2026-09-22.md`, §"What would
/// change the picture", item 3).
///
/// `GF(p^2)` addition is exactly associative and commutative, so the reduction
/// tree changes no bit of the result — gated by
/// `the_parallel_pad_row_combine_is_bit_identical_to_the_serial_fold`, and end
/// to end by every hiding verify (a wrong pad block fails the column checks).
///
/// `pad_cols == 0` (an OPEN commitment, the common case) returns empty without
/// entering rayon at all.
fn pad_row_combine(p: &LigeroProverState<Goldilocks>, eq_row: &[Ext]) -> Vec<Ext> {
    if let Some(v) = crate::gpu1to1_hook!(
        A7,
        "H13:a7.padcomb",
        crate::gpu1to1::a7::hook_pad_combine(&p.pad, p.m_rows, p.pad_cols, eq_row)
    ) {
        return v;
    }
    if p.pad_cols == 0 {
        return Vec::new();
    }
    crate::profile::timed("open.pad", || {
        (0..p.m_rows)
            .into_par_iter()
            .fold(
                || vec![Ext::zero(); p.pad_cols],
                |mut acc, i| {
                    let e = eq_row[i];
                    let row = &p.pad[i * p.pad_cols..(i + 1) * p.pad_cols];
                    for (a, &m) in acc.iter_mut().zip(row) {
                        *a += e * lift2(m);
                    }
                    acc
                },
            )
            .reduce(
                || vec![Ext::zero(); p.pad_cols],
                |mut a, b| {
                    for (x, y) in a.iter_mut().zip(b) {
                        *x += y;
                    }
                    a
                },
            )
    })
}

fn fresh_mask_row(eq_col: &[Ext], len: usize, n_enc: usize) -> MaskRow {
    use ark_ff::{Field, UniformRand};
    let mut rng = os_rng();
    let mut r: Vec<Ext> = (0..len).map(|_| Ext::rand(&mut rng)).collect();
    // Uniform on the hyperplane: every coordinate but one is free (the pad block
    // entirely so — `eq_col` is `m_cols` long) and the last is what the
    // constraint says. That is a bijection from the free coordinates, so uniform
    // in is uniform out. `eq_col` sums to one, so a nonzero coordinate exists.
    let i0 = eq_col.iter().position(|e| !e.is_zero()).expect("eq_col sums to one");
    let s = eq_col
        .iter()
        .zip(&r)
        .enumerate()
        .filter(|(i, _)| *i != i0)
        .fold(Ext::zero(), |acc, (_, (e, x))| acc + *e * *x);
    r[i0] = -s * eq_col[i0].inverse().expect("nonzero");
    debug_assert!(eq_col.iter().zip(&r).fold(Ext::zero(), |a, (e, x)| a + *e * *x).is_zero());
    // THE MASK IS A PROVER-SIDE PROMISE. A zero row is a legal point of the
    // hyperplane, verifies, and hands `ρ⁻¹·v' = eq_rowᵀM` back — channel B at
    // ⌈m_rows/2⌉ proofs again (`a_zero_mask_verifies_and_gives_the_bare_row_back`).
    // The verifier cannot attest the distribution without proving it; what can be
    // done is to make a regression here (seeded RNG, zeroed buffer) LOUD rather
    // than invisible: the pad block must carry entropy, on every path.
    assert!(
        r[eq_col.len()..].iter().any(|x| !x.is_zero()) || r.len() == eq_col.len(),
        "fresh_mask_row drew an all-zero pad block: the mask would not mask"
    );
    assert!(r.iter().any(|x| !x.is_zero()), "fresh_mask_row drew the zero row: the mask would not mask");
    if let Some((enc, levels)) =
        crate::gpu1to1_hook!(A7, "H14:a7.mask", crate::gpu1to1::a7::hook_mask_encode(&r, eq_col.len(), n_enc))
    {
        return MaskRow { r, enc, levels };
    }
    // RS encoding is base-linear with base twiddles, so `Enc(c0 + X·c1) =
    // Enc(c0) + X·Enc(c1)`: two base encodes, no extension NTT — the same fact
    // `horner_ext` rests on.
    // The row has the padded message's shape (`m_cols` real, `≤ m_cols/2` pad),
    // so the commit's encoder serves it as is — bit-identical to `rs_encode_to`
    // (`the_padded_encoder_is_the_reference_dft_of_the_padded_message`).
    use crate::goldilocks::{ext_coords, ext_from_coords, EXT_DEGREE};
    let m = eq_col.len();
    let enc_ref = RsEncoder::<Goldilocks>::new(m);
    let mut scratch = vec![Goldilocks::zero(); enc_ref.scratch_len()];
    let mut e = vec![vec![Goldilocks::zero(); n_enc]; EXT_DEGREE];
    for (i, ei) in e.iter_mut().enumerate() {
        let c: Vec<Goldilocks> = r.iter().map(|x| ext_coords(x)[i]).collect();
        enc_ref.encode_into_padded(&c[..m], &c[m..], ei, &mut scratch);
    }
    let enc: Vec<Ext> = (0..n_enc).map(|j| ext_from_coords(core::array::from_fn(|i| e[i][j]))).collect();
    let levels = build_tree(hash_leaves(n_enc, |j| hash_mask_leaf(&enc[j])));
    MaskRow { r, enc, levels }
}

pub(crate) fn colmajor_par<F, S>(m_rows: usize, n_enc: usize, src: S) -> Vec<F>
where
    F: FftField,
    S: Fn(usize, usize) -> F + Sync,
{
    const TB: usize = 64;
    let tb = TB.min(n_enc);
    let total = n_enc * m_rows;
    let mut col: Vec<F> = Vec::with_capacity(total);
    col.spare_capacity_mut()[..total].par_chunks_mut(tb * m_rows).enumerate().for_each(|(blk, out)| {
        let j0 = blk * tb;
        for i in 0..m_rows {
            for t in 0..tb {
                out[t * m_rows + i].write(src(i, j0 + t));
            }
        }
    });
    // SAFETY: `tb` divides `n_enc` (both powers of two, `tb <= n_enc`), so the
    // chunks partition `[0, total)` exactly and the loop above writes every slot
    // of every chunk exactly once before `set_len` makes them readable.
    unsafe { col.set_len(total) };
    col
}
/// The pad half of [`MultilinearPcs::commit_owned_with_pad`] for `LigeroPcs`:
/// `seeded_pad`, else `fresh_pad`. The `bool` is `registered`.
pub(crate) fn draw_pad<F: PrimeField>(m_rows: usize, pad_cols: usize, evals: &[F]) -> (Vec<F>, bool) {
    // THE HIDING PAD (issue #28, channel C). **The caller decides, and there
    // is no ambient answer to fall back to**: `None` means an OPEN commitment.
    // It used to mean "read `ZKML_PCS_HIDE` here", which is how one process-wide
    // bit decided a per-commitment question — see
    // `zkml_reduction::hash_pcs::pad_len`. With a pad, every root below is a
    // fresh random object even for the same weights (`fresh_pad`).
    let derived: Option<Vec<F>> = crate::profile::timed("commit.pad.rand", || {
        // …UNLESS the pad is DERIVED from `ZKML_HIDE_SEEDS`, in which case the
        // same tensor gets the same root in every process — Route 2's
        // registered commitment (`crate::hide_seed`). Unset (the default) and
        // this is `fresh_pad` exactly as before.
        crate::hide_seed::seeded_pad(m_rows, pad_cols, evals)
    });
    // A DERIVED pad is what makes a root registered — see
    // `LigeroProverState::registered`. `pad_cols == 0` is an OPEN commitment,
    // which is nobody's registration however the seed is set.
    let registered = pad_cols > 0 && derived.is_some();
    let pad: Vec<F> = derived.unwrap_or_else(|| fresh_pad(m_rows, pad_cols));
    (pad, registered)
}

/// The commit half of [`MultilinearPcs::commit_owned_with_pad`] for
/// `LigeroPcs`, on a pad the caller drew with [`draw_pad`].
pub(crate) fn commit_owned_given_pad<F: FftField + PrimeField>(
    pcs: &LigeroPcs,
    evals: Vec<F>,
    n_vars: usize,
    pad: Vec<F>,
    pad_cols: usize,
    registered: bool,
) -> (LigeroProverState<F>, LigeroCommitment) {
    assert_eq!(evals.len(), 1usize << n_vars);
    let lc = zkml_reduction::hash_pcs::lc_split(n_vars, pcs.queries);
    let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
    let n_enc = 2 * m_cols;
    // Row-wise RS encode (rows are independent), flattened row-major so the
    // leaf hash and the transpose both read one contiguous buffer instead of
    // `m_rows` separate allocations.
    //
    // The domain-dependent setup is hoisted OUT of the row loop
    // ([`RsEncoder`]): every row shares one size-`n_enc` domain, so building
    // the domain and the twiddle table per row — which is what calling
    // `rs_encode` per row did, `m_rows` times, inside a rayon loop — was pure
    // repetition. `for_each_init` gives each worker one reusable scratch, so
    // the per-row output allocation goes too.
    //
    // KEYED, and it had to be: the CPU commit was the single largest UNKEYED
    // region on the sound TRAINING path (measured 0.0% keyed for the whole
    // `setup.commit` phase), and for training the master commits are RE-PAID
    // EVERY STEP — this is `TRAIN_PORT_PLAN.md` R3. `commit.*` is a leaf
    // family: none of these three wraps another keyed scope. The three keys
    // are the same three stages as before the transpose reorder below; only
    // the ORDER of `commit.cpu.colmajor` and `commit.cpu.tree` swapped, so a
    // profile from either revision is still comparable stage by stage.
    //
    // THE RESIDENCY CENSUS, and this file's ABSENCE from it was the
    // definition bug (`gpu_dispatch::SITES`): `apportion_delta` classed a
    // leaf GPU-eligible **iff its key was a VISITED census site**, and
    // `hash_pcs.rs` contained no `gpu_dispatch::` reference at all — so
    // `commit.*` could not be eligible no matter what kernels existed, and
    // `setup.commit` duly reported "0.0% GPU-eligible" while
    // `MultilinearPcsProve::commit_gpu` / `commit_many_gpu` — three hundred lines
    // below, in this file — route exactly this work to `ligero_commit` (the
    // RS encode, `cuda/goldilocks_ntt.cu`) and its column hash
    // (`cuda/keccak_merkle.cu`).
    //
    // These two probes are the CPU arm, so they record a host fall-through
    // by construction. That is the point: the A-SET no longer depends on a
    // probe firing (it is the static `SITES` table), and what the probes
    // supply is the NUMERATOR — how often the commit went to the device.
    let mut _dp_enc = crate::gpu_dispatch::Probe::new("commit.cpu.encode");
    let mut _dp_leaf = crate::gpu_dispatch::Probe::new("sub.commit.cpu.leafhash");
    #[cfg(test)]
    census::record(true, m_rows, m_cols, pad_cols);
    let encoded: Vec<F> = crate::profile::timed("commit.cpu.encode", || {
        let enc = RsEncoder::<F>::new(m_cols);
        let mut encoded: Vec<F> = vec![F::zero(); m_rows * n_enc];
        encoded.par_chunks_mut(n_enc).enumerate().for_each_init(
            || vec![F::zero(); enc.scratch_len()],
            |scratch, (i, out)| {
                enc.encode_into_padded(
                    &evals[i * m_cols..(i + 1) * m_cols],
                    &pad[i * pad_cols..(i + 1) * pad_cols],
                    out,
                    scratch,
                );
            },
        );
        encoded
    });
    // TRANSPOSE FIRST, THEN HASH — and the transpose is not an extra pass, it
    // is the one the prover state needs anyway (`encoded_col`).
    //
    // The order used to be the other way round: hash each column out of the
    // ROW-MAJOR codeword at stride `n_enc`, then transpose. That strided read
    // touches a fresh cache line (and, at real dims, a fresh page) for every
    // one of the `m_rows` elements of every column — at `n_vars = 24` the
    // stride is 32 KiB. `colmajor_par` is a BLOCKED transpose and pays that
    // traffic once, in a layout the hardware prefetcher can follow, after
    // which each column hash is a contiguous `m_rows`-element read.
    //
    // MEASURED (22 vCPU laptop, min of 3, the two stages together — strided
    // hash + transpose vs transpose + contiguous hash):
    //   n_vars 20  18.5 ms + T  ->  17.5 ms
    //   n_vars 22 112.9 ms + T  -> 105.7 ms
    //   n_vars 24 601.8 ms + T  -> 472.8 ms   (>= 1.27x, and T is now free)
    //
    // The ROOT is unchanged, bit-for-bit: `hash_col` over the contiguous
    // column feeds Keccak the identical preimage `hash_col_strided` did — the
    // same `m_rows` canonical LE encodings in the same order. Gated by
    // `the_transposed_leaf_hash_is_the_strided_one`.
    let encoded_col = crate::profile::timed("commit.cpu.colmajor", || {
        colmajor_par(m_rows, n_enc, |i, j| encoded[i * n_enc + j])
    });
    drop(encoded);
    // SPLIT, because the two halves have DIFFERENT device stories and
    // crediting the whole leaf to either bucket would be wrong:
    //
    //   * the COLUMN HASH has a kernel — `zkml_ligero_commit` returns
    //     device-computed `leaves` (`cuda/keccak_merkle.cu`), which is what
    //     `commit_gpu` passes straight into `finish_commit_gpu`;
    //   * the MERKLE FOLD above them does not — `finish_commit_gpu` calls
    //     this same host `build_tree`.
    //
    // `sub.commit.cpu.leafhash` is a `sub.` key, deliberately NOT in
    // `TRAIN_LEAF_PREFIXES`, so the keyed/residue accounting is unchanged;
    // `gpu_dispatch::SITES` names it as PART coverage of `commit.cpu.tree`
    // and the apportionment credits exactly that part to A.
    let levels = crate::profile::timed("commit.cpu.tree", || {
        let leaves = crate::profile::timed("sub.commit.cpu.leafhash", || {
            hash_leaves(n_enc, |j| hash_col(&encoded_col[j * m_rows..(j + 1) * m_rows]))
        });
        build_tree(leaves)
    });
    let root = *levels.last().unwrap().first().unwrap();
    // NO COPY HERE. `evals` IS the prover state's message — it was handed
    // over, so the state adopts the caller's allocation. The former
    // `sub.commit.msgcopy` (`evals.to_vec()`, MEASURED 0.84 s and 8 B/param
    // at L=1) now happens ONLY on the lending `commit` path, where the
    // caller kept the original and a copy is the price of that choice.
    (
        LigeroProverState {
            levels,
            encoded_col: hold(encoded_col, HeldKind::Encoding),
            msg: hold(evals, HeldKind::Message),
            pad: hold(pad, HeldKind::Pad),
            pad_cols,
            registered,
            opens: std::sync::atomic::AtomicUsize::new(0),
            m_rows,
            m_cols,
            n_enc,
            #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
            gpu_msg: None,
        },
        // **THE COMMITMENT REPORTS THE PAD IT ACTUALLY GOT**, not the pad its
        // caller intended. That is what lets `verifier_boundary::statement_of`
        // read the published `HidingPolicy` off these objects instead of off a
        // parameter that could drift from them.
        LigeroCommitment { root, hide: pad_cols > 0 },
    )
}

impl<F: FftField + PrimeField> MultilinearPcs<F> for LigeroPcs {
    type Prover = LigeroProverState<F>;
    type Commitment = LigeroCommitment;
    type Proof = LigeroProof<F>;

    /// LENDING commit. The body is [`Self::commit_owned`]'s; the ONLY difference
    /// is the copy here, which is `sub.commit.msgcopy`. Callers that own the
    /// message and do not need it back should call `commit_owned` and read it
    /// out of [`LigeroProverState::msg`] instead.
    ///
    /// The copy is [`crate::backend::par_to_vec`] rather than `to_vec`. It was a
    /// plain serial `to_vec` and measured **7.7% of `setup.commit` at a 0.9×
    /// parallel factor** — flat against thread count — because `commit_many`'s
    /// `par_iter` gives it no parallelism at all where it costs most: the
    /// unembedding is ONE poly of 2^28 elements, so the batch it sits in has
    /// width one and the 2 GiB copy runs on a single worker. See `FLAT_LEAVES.md`.
    fn commit(&self, evals: &[F], n_vars: usize) -> (Self::Prover, Self::Commitment) {
        let msg = crate::profile::timed("sub.commit.msgcopy", || {
            crate::backend::par_to_vec(evals)
        });
        <Self as MultilinearPcs<F>>::commit_owned(self, msg, n_vars)
    }

    fn commit_with_pad(
        &self,
        evals: &[F],
        n_vars: usize,
        pad_cols: usize,
    ) -> (Self::Prover, Self::Commitment) {
        let msg = crate::profile::timed("sub.commit.msgcopy", || {
            crate::backend::par_to_vec(evals)
        });
        <Self as MultilinearPcs<F>>::commit_owned_with_pad(self, msg, n_vars, Some(pad_cols))
    }

    fn commit_owned(&self, evals: Vec<F>, n_vars: usize) -> (Self::Prover, Self::Commitment) {
        <Self as MultilinearPcs<F>>::commit_owned_with_pad(self, evals, n_vars, None)
    }

    fn commit_owned_with_pad(
        &self,
        evals: Vec<F>,
        n_vars: usize,
        pad_override: Option<usize>,
    ) -> (Self::Prover, Self::Commitment) {
        assert_eq!(evals.len(), 1usize << n_vars);
        let lc = zkml_reduction::hash_pcs::lc_split(n_vars, self.queries);
        let m_rows = 1usize << (n_vars - lc);
        // 1:1 port: draw and commit are two functions, so a twin that drew a
        // pad and then fails commits with that pad and never draws twice.
        let pad_cols = pad_override.unwrap_or(0);
        let (pad, registered) = draw_pad(m_rows, pad_cols, &evals);
        commit_owned_given_pad(self, evals, n_vars, pad, pad_cols, registered)
    }

    fn absorb_commitment(&self, commitment: &Self::Commitment, transcript: &mut Transcript) {
        self.absorb_commitment_root(commitment, transcript);
    }

    fn open(&self, p: &Self::Prover, point: &[F], transcript: &mut Transcript) -> (F, Self::Proof) {
        // NO BASE-FIELD OPENING OF A HIDING COMMITMENT. The channel-B mask row is
        // built on `open_ext` — the only path a production hiding commitment
        // takes — and `verify_base` refuses the twin. A prover-side invariant
        // like `charge_open`, so a panic and not a `Result`.
        assert_eq!(
            p.pad_cols, 0,
            "a HIDING Ligero commitment has no base-field opening: the channel-B mask row \
             lives on `open_ext` only, and `verify_base` refuses a hiding commitment. Open \
             it at a GF(p²) point."
        );
        p.charge_open();
        let lc = zkml_reduction::hash_pcs::lc_split(point.len(), self.queries);
        let eq_col = eq_weights(&point[..lc]);
        let eq_row = eq_weights(&point[lc..]);
        // Row-combine the original MESSAGE (RS encode is linear, so the verifier
        // checks encode(v) against the eq-combined committed CODEWORD columns).
        let mut v: Vec<F> = (0..p.m_cols)
            .map(|j| (0..p.m_rows).fold(F::zero(), |s, i| s + eq_row[i] * p.msg[i * p.m_cols + j]))
            .collect();
        // The claimed evaluation is the combination of the REAL block only — the
        // pad is not part of the multilinear. Taken before `v` grows.
        let value = dot(&v, &eq_col);
        // The pad block gets the SAME eq_row combination, appended: the verifier's
        // codeword-consistency check is against `encode(v)` over the whole padded
        // message, and RS encoding is linear, so it must see the pad's combination
        // too or nothing matches.
        v.extend((0..p.pad_cols).map(|j| {
            (0..p.m_rows).fold(F::zero(), |s, i| s + eq_row[i] * p.pad[i * p.pad_cols + j])
        }));
        transcript.absorb_bytes(&p.levels.last().unwrap()[0]);
        absorb_opening(transcript, &v);
        let cols = (0..self.queries)
            .map(|_| {
                let jq = challenge_index::<F>(transcript, p.n_enc);
                let col: Vec<F> = p.encoded_col[jq * p.m_rows..(jq + 1) * p.m_rows].to_vec();
                (jq, col, merkle_path(&p.levels, jq))
            })
            .collect();
        (value, LigeroProof::from_parts(v, cols))
    }

    /// **Delegates verbatim** to [`LigeroPcs::verify_base`] in
    /// `zkml_reduction::hash_pcs`, which is the whole body. The in-process caller
    /// and the out-of-process auditor therefore run the same code, and the
    /// prover crate contributes nothing to the decision.
    fn verify(
        &self,
        c: &Self::Commitment,
        point: &[F],
        value: F,
        proof: &Self::Proof,
        n_vars: usize,
        transcript: &mut Transcript,
    ) -> bool {
        self.verify_base(c, point, value, proof, n_vars, transcript)
    }
}

// ---------------------------------------------------------------------------
// Batched commit.
//
// WHY. At real Llama-3.2-1B dims the sound resident prover issues 83 commits per
// layer (32 Wq + 32 Wo + 8 Wk + 8 Wv, all `n_vars = 17`, plus gate/up/down at
// `n_vars = 24`) plus the embedding and the unembedding — 1330 for L=16, and
// measured at 56.7 s of an 86.9 s wall on an RTX PRO 6000. Weight commits are
// amortized for INFERENCE but RE-PAID every optimizer step for TRAINING, so this
// is a first-order training term.
//
// WHAT IS BATCHED, AND WHAT IS NOT. `commit_many` produces N SEPARATE
// commitments with BIT-IDENTICAL roots to N separate `commit` calls, and N
// separate prover states. Nothing about the protocol changes: each weight is
// still its own Merkle root, absorbed in the same canonical order, and each
// opening is still bound exactly as it is today (root, then the claimed row
// combination, then the query set — see `absorb_opening`). The batching is
// purely a SCHEDULING change: the per-poly work is spread over cores, and on the
// GPU path the N Reed-Solomon encodes become ONE device launch instead of N
// (each of which today pays 3 `cudaMalloc` + 2 synchronous `cudaMemcpy` +
// 3 `cudaFree`, and under-occupies the device — a `n_vars = 17` commit hashes
// with only `n_enc = 512` threads).
//
// WHAT WE DELIBERATELY DID NOT DO: aggregate the N polynomials into one
// commitment (one root over the concatenation, opened at the point extended with
// the public index bits). That is sound in principle, but it makes every
// individual open restrict the whole 2^24 concatenation instead of its own 2^17
// slice (~128x more open work per token, and ~16x the proof), which is the wrong
// trade for a weight that is opened every step. It would also enlarge the FS
// blast radius for no gain. Separate roots keep the binding exactly where it is.
// ---------------------------------------------------------------------------

/// **THE PROVER HALF OF THE PCS SEAM — the production path.**
///
/// Together with [`MultilinearPcs`] (base-field commit) and
/// [`MultilinearPcsExt`] (the GF(p²) verify, declared in `zkml-reduction`
/// because the auditor's crates cannot name anything here), this is the whole
/// commitment-bound surface the production prover touches. Every signature below
/// is written in ASSOCIATED TYPES, so the concrete `LigeroProverState` /
/// `LigeroCommitment` / `LigeroProofExt` appear only in the impl.
///
/// **Why it is a trait and not inherent methods.** `LigeroPcs` is defined in
/// `zkml_reduction::hash_pcs` — it is a public parameter (`T = queries`) and the
/// receiver of the two `verify_*` entry points, so it belongs on the auditor's
/// side. Rust only allows inherent impls in the crate that defines the type, so
/// everything that BUILDS a proof arrives here as a trait instead. That is the
/// honest shape: the prover is an extension of the object the auditor holds, and
/// the arrow that makes `zkml-reduction` unable to name `LigeroProverState`
/// (`tcb_scan::banned_prover_names`) is what enforces it.
///
/// Call sites need `use crate::hash_pcs::MultilinearPcsProve;` in scope, exactly
/// as they already need [`MultilinearPcs`] for `commit`.
pub trait MultilinearPcsProve: MultilinearPcsExt + MultilinearPcs<Goldilocks> {
    /// Commit `polys` (all of the same `n_vars`) as N independent commitments.
    ///
    /// Bit-exactly equal, root for root and state for state, to calling
    /// [`MultilinearPcs::commit`] once per polynomial; only the scheduling
    /// differs. Small polynomials have little internal parallelism, so the
    /// batch is parallelized ACROSS polynomials.
    fn commit_many<F: FftField + PrimeField>(
        &self,
        polys: &[&[F]],
        n_vars: usize,
        hide: bool,
    ) -> Vec<(<Self as MultilinearPcs<F>>::Prover, <Self as MultilinearPcs<F>>::Commitment)>
    where
        Self: MultilinearPcs<F>,
        // "parallelized ACROSS polynomials" is the whole point of the method, so
        // the bound is part of the contract, not an implementation leak: an impl
        // whose prover state could not cross a thread could not batch at all.
        <Self as MultilinearPcs<F>>::Prover: Send,
        <Self as MultilinearPcs<F>>::Commitment: Send;

    /// Open a base-committed multilinear (via [`MultilinearPcs::commit`] over
    /// Goldilocks) at an extension point. Returns the GF(p²) value + proof.
    ///
    /// The `ProofExt` is [`MultilinearPcsExt`]'s, so this and
    /// [`MultilinearPcsExt::verify_ext`] cannot drift apart.
    fn open_ext(
        &self,
        p: &<Self as MultilinearPcs<Goldilocks>>::Prover,
        point: &[Ext],
        transcript: &mut Transcript,
    ) -> (Ext, <Self as MultilinearPcsExt>::ProofExt);

    /// GPU commit over Goldilocks; same open-ready state and bit-exact root.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    fn commit_gpu(
        &self,
        evals: &[Goldilocks],
        n_vars: usize,
        hide: bool,
    ) -> (
        <Self as MultilinearPcs<Goldilocks>>::Prover,
        <Self as MultilinearPcs<Goldilocks>>::Commitment,
    );

    /// GPU [`MultilinearPcsProve::commit_many`]: N same-shape polynomials, ONE launch.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    fn commit_many_gpu(
        &self,
        polys: &[&[Goldilocks]],
        n_vars: usize,
        hide: bool,
    ) -> Vec<(
        <Self as MultilinearPcs<Goldilocks>>::Prover,
        <Self as MultilinearPcs<Goldilocks>>::Commitment,
    )>;
}

impl MultilinearPcsProve for LigeroPcs {
    fn commit_many<F: FftField + PrimeField>(
        &self,
        polys: &[&[F]],
        n_vars: usize,
        hide: bool,
    ) -> Vec<(<Self as MultilinearPcs<F>>::Prover, <Self as MultilinearPcs<F>>::Commitment)>
    where
        Self: MultilinearPcs<F>,
        <Self as MultilinearPcs<F>>::Prover: Send,
        <Self as MultilinearPcs<F>>::Commitment: Send,
    {
        // **THE PAD WIDTH IS DECIDED ON THIS THREAD, NOT INSIDE THE `par_iter`.**
        // It is a plain argument now, so the old hazard — `pad_len` reading a
        // THREAD-LOCAL that rayon does not propagate, leaving every batched weight
        // commit silently UNPADDED while the caller believed it had asked for
        // hiding — cannot recur. The hoist stays anyway: one `pad_len` call for the
        // batch is one answer for the batch, and two halves of one commit must not
        // be able to disagree about the matrix shape for any reason. Gated by
        // `the_batched_commit_pads_exactly_like_the_single_one`.
        let pad_cols = zkml_reduction::hash_pcs::pad_len(n_vars, self.queries, hide);
        polys
            .par_iter()
            .map(|p| MultilinearPcs::<F>::commit_with_pad(self, p, n_vars, pad_cols))
            .collect()
    }

    // -----------------------------------------------------------------------
    // STARK bet, WS4: open a BASE-committed Ligero poly at a GF(p²) point.
    //
    // The anchor opens for the extension-challenge spine (`stark::attn::ext`): Q/Kᵀ/V
    // are committed in base Goldilocks, but the reduced claim points are in GF(p²).
    // The commitment (Merkle over base codeword columns) is untouched; only the
    // row-combination vector `v` and the opened value become extension-valued. RS
    // encoding is linear over the SAME base domain, so `encode(v)[j] = P_v(gʲ)` with
    // the twiddle `gʲ ∈ Goldilocks` base — no extension FFT: each queried column is
    // a Horner eval of the extension-coefficient poly `v` at a base point. This is
    // the one genuinely new crypto piece the base+ext split needs; soundness is the
    // base Ligero proximity/consistency argument with the linear combination lifted
    // to GF(p²) (see SOUNDNESS.md — Ligero query soundness is field-independent).
    //
    // `lift2`, `eq_weights_gl2`, `horner_ext` and `LigeroProofExt` are the `S`
    // half of that piece and moved to `zkml_reduction::hash_pcs` with
    // `verify_ext`; only the open stayed.
    // -----------------------------------------------------------------------
    fn open_ext(
        &self,
        p: &LigeroProverState<Goldilocks>,
        point: &[Ext],
        transcript: &mut Transcript,
    ) -> (Ext, LigeroProofExt) {
        p.charge_open();
        #[cfg(test)]
        census::record_point(&p.levels.last().unwrap()[0], point);
        let lc = zkml_reduction::hash_pcs::lc_split(point.len(), self.queries);
        // KEYED, because `open_ext` was only half named: `open.v`/`open.pad`/
        // `open.mask`/`open.query` covered four of its nine spans, and the other
        // five were part of the PROVE phase's unkeyed residue. `open.` is
        // already a leaf family, so these rows partition the wall with their
        // siblings and nest inside nothing.
        let (eq_col, eq_row) = crate::profile::timed("open.eq", || {
            (eq_weights_gl2(&point[..lc]), eq_weights_gl2(&point[lc..]))
        });
        // Row-combine the base MESSAGE by the (extension) eq_row weights:
        // v[j] = Σ_i eq_row[i]·msg[i][j]. This is the O(2^n_vars) hot path of a
        // weight open. Iterate ROW-MAJOR (contiguous inner) via a parallel
        // fold-reduce over rows — the earlier column-strided version thrashed the
        // cache (~3× slower than the contiguous restriction pass).
        let cpu_v_body = || {
            (0..p.m_rows)
                .into_par_iter()
                .fold(
                    || vec![Ext::zero(); p.m_cols],
                    |mut acc, i| {
                        let e = eq_row[i];
                        let row = &p.msg[i * p.m_cols..(i + 1) * p.m_cols];
                        for (a, &m) in acc.iter_mut().zip(row) {
                            *a += e * lift2(m);
                        }
                        acc
                    },
                )
                .reduce(
                    || vec![Ext::zero(); p.m_cols],
                    |mut a, b| {
                        for (x, y) in a.iter_mut().zip(b) {
                            *x += y;
                        }
                        a
                    },
                )
        };
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        let cpu_v = || crate::profile::timed("open.v", cpu_v_body);
        // GPU: restrict the RESIDENT message by eq_row (the row-combine = open.v),
        // transferring only the small eq-vector. CPU fold-reduce otherwise.
        // CENSUS: the open's row-combine is a dispatch site like any other and
        // was not registered — `open.v` sat in bucket C beside the commit family.
        let mut _dp_open = crate::gpu_dispatch::Probe::new("open.v");
        // H11b (1:1 port, K5) may also return the opened value `eq_col . v`.
        #[allow(unused_mut)]
        let mut v_value: Option<Ext> = None;
        #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
        let v: Vec<Ext> = match &p.gpu_msg {
            Some(h) => {
                let mut _dp_gpu = crate::gpu_dispatch::Probe::new("open.v.gpu");
                _dp_gpu.hit();
                _dp_open.hit();
                crate::profile::timed("open.v.gpu", || {
                    match crate::gpu1to1_hook!(
                        K5,
                        "H11:k5.open_v",
                        crate::gpu1to1::k5::hook_open_v(h, &p.msg, &eq_row, p.m_rows, p.m_cols)
                    ) {
                        Some(v) => v,
                        None => h.restrict(&eq_row, p.m_rows, p.m_cols, true).expect("gpu open.v"),
                    }
                })
            }
            None => crate::profile::timed("open.v", || {
                let dev: Option<(Vec<Ext>, Option<Ext>)> = crate::gpu1to1_hook!(
                    K5,
                    "H11b:k5.open_v_host",
                    crate::gpu1to1::k5::hook_open_v_host(&p.msg, &eq_row, &eq_col, p.m_rows, p.m_cols)
                );
                match dev {
                    Some((v, val)) => {
                        _dp_open.hit();
                        v_value = val;
                        v
                    }
                    None => {
                        _dp_open.not_resident();
                        cpu_v_body()
                    }
                }
            }),
        };
        #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
        let v: Vec<Ext> = cpu_v();
        let mut v = v;
        let value = match v_value {
            Some(x) => x,
            None => crate::profile::timed("open.value", || {
                eq_col.iter().zip(&v).fold(Ext::zero(), |s, (a, b)| s + *a * *b)
            }),
        };
        // THE HIDING PAD's row-combination, appended. See the twin in `open`: the
        // value above is the REAL block alone, the codeword consistency below is
        // over the whole padded message. `pad_cols == 0` unless `ZKML_PCS_HIDE`,
        // and then this is a no-op.
        v.extend(pad_row_combine(p, &eq_row));
        transcript.absorb_bytes(&p.levels.last().unwrap()[0]);
        // THE MASK ROW (channel B) — hiding commitments only. Drawn AFTER the
        // point (it must be ⊥ `eq_col`), bound BEFORE `ρ`, `v'` and the queries;
        // then `v' = ρ·v + r`. The argument is on `absorb_mask_root_and_claim`.
        // `pad_cols == 0` (an open commitment) skips every line of it.
        let mask = (p.pad_cols > 0)
            .then(|| crate::profile::timed("open.mask", || fresh_mask_row(&eq_col, v.len(), p.n_enc)));
        if let Some(m) = &mask {
            let rho = absorb_mask_root_and_claim(transcript, &m.root(), value);
            // SERIAL over `m_cols + pad` GF(p²) elements — 2^17 of them at the
            // unembedding. Named before it is judged; `serial-loop-in-parallel-
            // code` is a repeat offender in this file and this is one of the two
            // remaining serial passes over `v`.
            crate::profile::timed("open.blend", || {
                for (x, r) in v.iter_mut().zip(&m.r) {
                    *x = rho * *x + *r;
                }
            });
        }
        crate::profile::timed("open.absorb", || absorb_opening_ext(transcript, &v));
        let (cols, mask_cols) = crate::profile::timed("open.query", || {
            // Draw all query indices sequentially (transcript order), then gather
            // the T columns + Merkle paths in parallel (independent per query).
            let jqs: Vec<usize> =
                (0..self.queries).map(|_| challenge_index::<Goldilocks>(transcript, p.n_enc)).collect();
            let cols: Vec<_> = jqs
                .par_iter()
                .map(|&jq| {
                    // contiguous column slice (column-major storage)
                    let col: Vec<Goldilocks> = p.encoded_col[jq * p.m_rows..(jq + 1) * p.m_rows].to_vec();
                    (jq, col, merkle_path(&p.levels, jq))
                })
                .collect();
            // The mask symbol at the SAME index, with its path in the mask tree.
            let mask_cols: Vec<_> = match &mask {
                None => Vec::new(),
                Some(m) => jqs.par_iter().map(|&jq| (m.enc[jq], merkle_path(&m.levels, jq))).collect(),
            };
            (cols, mask_cols)
        });
        let proof = crate::profile::timed("open.wire", || {
            LigeroProofExt::from_wire_parts_masked(v, cols, mask.map(|m| m.root()), mask_cols)
        });
        (value, proof)
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    fn commit_gpu(
        &self,
        evals: &[Goldilocks],
        n_vars: usize,
        hide: bool,
    ) -> (LigeroProverState<Goldilocks>, LigeroCommitment) {
        use crate::gpu_ntt::ligero_commit_or_host;
        assert_eq!(evals.len(), 1usize << n_vars);
        let lc = zkml_reduction::hash_pcs::lc_split(n_vars, self.queries);
        let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
        let n_enc = 2 * m_cols;
        let pad_cols = zkml_reduction::hash_pcs::pad_len(n_vars, self.queries, hide);
        // Same two-step as the CPU commit: a DERIVED pad is what makes the root
        // registered, and the state records it (`LigeroProverState::registered`)
        // so the lifetime ledger is charged for registered roots ONLY.
        let derived = crate::profile::timed("commit.pad.rand", || {
            crate::hide_seed::seeded_pad(m_rows, pad_cols, evals)
        });
        let registered = pad_cols > 0 && derived.is_some();
        let pad: Vec<Goldilocks> = derived.unwrap_or_else(|| fresh_pad(m_rows, pad_cols));
        #[cfg(feature = "cuda_kernels")]
        if let Some(parts) = crate::gpu1to1_hook!(
            K5,
            "H8:k5.commit",
            crate::gpu1to1::k5::hook_commit(evals, &pad, pad_cols, m_rows, m_cols, n_enc, true, registered)
        ) {
            return crate::profile::timed("commit.finish", || {
                state_from_parts(evals.to_vec(), pad, pad_cols, registered, parts, m_rows, m_cols, n_enc)
            });
        }
        let mut padded = vec![0u64; m_rows * n_enc];
        crate::profile::timed("commit.pad", || {
            fill_padded(
                &mut padded,
                n_enc,
                m_cols,
                |i| &evals[i * m_cols..(i + 1) * m_cols],
                |i| &pad[i * pad_cols..(i + 1) * pad_cols],
            )
        });
        let mut _dp = crate::gpu_dispatch::Probe::new("commit.gpu.encode");
        let (encoded_u64, leaves) = crate::profile::timed("commit.gpu.encode", || {
            ligero_commit_or_host(&padded, m_rows, n_enc).expect("gpu ligero commit")
        });
        _dp.hit();
        crate::profile::timed("commit.finish", || {
            finish_commit_gpu(
                evals.to_vec(), pad, pad_cols, registered, &encoded_u64, leaves, m_rows,
                m_cols, n_enc, true,
            )
        })
    }

    /// GPU [`MultilinearPcsProve::commit_many`]: N same-shape polynomials, ONE
    /// device launch for all N Reed-Solomon encodes.
    ///
    /// Every root is bit-identical to [`MultilinearPcsProve::commit_gpu`] (and to the CPU `commit`) —
    /// see the module-level note: this batches WORK, not COMMITMENTS. The device
    /// side collapses `N × (3 cudaMalloc + H2D + NTT + column-hash + 2 D2H +
    /// 3 cudaFree + a full-device sync)` into one `ntt_batch_u64` over
    /// `N · m_rows` rows, which is also the only way the encode saturates the GPU
    /// at weight shapes this small (`n_vars = 17` is 512 rows of 512). The column
    /// hash moves to the host, where it is parallel over `N · n_enc` columns and
    /// reads a buffer that had to come back to the host anyway (the prover state
    /// needs the column-major codeword for every later open).
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    fn commit_many_gpu(
        &self,
        polys: &[&[Goldilocks]],
        n_vars: usize,
        hide: bool,
    ) -> Vec<(LigeroProverState<Goldilocks>, LigeroCommitment)> {
        if polys.is_empty() {
            return Vec::new();
        }
        if polys.len() == 1 {
            return vec![self.commit_gpu(polys[0], n_vars, hide)];
        }
        let n = 1usize << n_vars;
        assert!(polys.iter().all(|p| p.len() == n), "commit_many_gpu: all polys must share n_vars");
        let lc = zkml_reduction::hash_pcs::lc_split(n_vars, self.queries);
        let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
        let n_enc = 2 * m_cols;
        // Cap the transient padded/codeword buffer (host AND device) so a caller
        // that hands over a whole model's worth of weights cannot blow up memory.
        // `ZKML_COMMIT_BATCH_MB` overrides; 0 disables batching entirely, which is
        // the no-rebuild A/B against the one-launch-per-commit path.
        let budget_mb: usize = std::env::var("ZKML_COMMIT_BATCH_MB")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024);
        let per_poly_bytes = m_rows * n_enc * 8;
        let max_b = (budget_mb * 1024 * 1024) / per_poly_bytes.max(1);
        if max_b < polys.len() {
            return polys
                .chunks(max_b.max(1))
                .flat_map(|c| self.commit_many_gpu(c, n_vars, hide))
                .collect();
        }
        let b = polys.len();

        // ONE fresh pad per POLYNOMIAL, not one per batch: each commitment must be
        // an independent random object or the batch shares a mask.
        let pad_cols = zkml_reduction::hash_pcs::pad_len(n_vars, self.queries, hide);
        let derived: Vec<Option<Vec<Goldilocks>>> = crate::profile::timed("commit.pad.rand", || {
            (0..b).map(|p| crate::hide_seed::seeded_pad(m_rows, pad_cols, polys[p])).collect()
        });
        // ONE answer for the batch: every poly in it saw the same scope and the
        // same seed, so a split would mean a commit disagreeing with itself.
        let registered = pad_cols > 0 && derived.iter().all(|d| d.is_some());
        let pads: Vec<Vec<Goldilocks>> =
            derived.into_iter().map(|d| d.unwrap_or_else(|| fresh_pad(m_rows, pad_cols))).collect();
        #[cfg(feature = "cuda_kernels")]
        if let Some(parts) = crate::gpu1to1_hook!(
            K5,
            "H9:k5.commit_many",
            crate::gpu1to1::k5::hook_commit_many(polys, &pads, pad_cols, m_rows, m_cols, n_enc, registered)
        ) {
            return crate::profile::timed("commit.finish", || {
                parts
                    .into_iter()
                    .zip(polys)
                    .zip(pads)
                    .map(|((pt, p), pd)| {
                        state_from_parts(p.to_vec(), pd, pad_cols, registered, pt, m_rows, m_cols, n_enc)
                    })
                    .collect()
            });
        }
        let mut padded = crate::backend::d2h_dest::<u64>(b * m_rows * n_enc);
        crate::profile::timed("commit.pad", || {
            fill_padded(
                &mut padded,
                n_enc,
                m_cols,
                |r| {
                    let (p, i) = (r / m_rows, r % m_rows);
                    &polys[p][i * m_cols..(i + 1) * m_cols]
                },
                |r| {
                    let (p, i) = (r / m_rows, r % m_rows);
                    &pads[p][i * pad_cols..(i + 1) * pad_cols]
                },
            )
        });
        let mut _dp = crate::gpu_dispatch::Probe::new("commit.gpu.encode");
        crate::profile::timed("commit.gpu.encode", || {
            crate::gpu_ntt::ntt_batch_u64(&mut padded, b * m_rows, n_enc).expect("gpu batched RS encode")
        });
        _dp.hit();
        // Per-poly tails in parallel; the GPU registration is a device call, so it
        // is left to a serial pass afterwards (one CUDA context, no cross-thread
        // allocation).
        let stride = m_rows * n_enc;
        let mut out: Vec<(LigeroProverState<Goldilocks>, LigeroCommitment)> =
            crate::profile::timed("commit.finish", || {
                padded
                    .par_chunks(stride)
                    .zip(polys.par_iter())
                    .zip(pads.into_par_iter())
                    .map(|((enc, p), pd)| {
                        finish_commit_gpu(
                            p.to_vec(), pd, pad_cols, registered, enc, None, m_rows, m_cols, n_enc,
                            false,
                        )
                    })
                    .collect()
            });
        crate::profile::timed("commit.register", || {
            for (st, p) in out.iter_mut().zip(polys) {
                if !keep_device_msg() {
                    continue;
                }
                let msg_u64: Vec<u64> = p.par_iter().map(|&f| crate::gpu_ntt::to_u64(f)).collect();
                st.0.gpu_msg = crate::gpu_ntt::GpuMatrix::register(&msg_u64);
            }
        });
        out
    }
}

// ---------------------------------------------------------------------------
// STARK bet, WS5: GPU commit for LigeroPcs over Goldilocks. Produces the SAME
// open-ready state as the CPU `commit` (encoded codeword + Merkle levels + msg)
// so `open`/`open_ext` are unchanged, but the heavy RS-encode + column-hash run
// on the GPU (cuda kernels). Concrete on Goldilocks (the STARK field). Root is
// bit-exact vs the CPU commit (NTT validated bit-exact; Keccak matched).
//
// `LigeroPcs` is a `zkml-reduction` type now, so these are free functions plus
// two more [`MultilinearPcsProve`] methods; the bodies are unchanged.
// ---------------------------------------------------------------------------

/// Rows laid out for the size-`n_enc` batched NTT, filled in parallel over rows.
/// `dst` is `n_rows_total × n_enc`, `row(r)` yields the `m_cols` message
/// coefficients of global row `r`, and `pad(r)` its HIDING PAD coefficients
/// (empty unless `zkml_reduction::hash_pcs::pcs_hiding`). Everything past
/// `m_cols + pad` is zero.
///
/// The GPU path needs no analogue of `RsEncoder::encode_into_padded`: it runs a
/// full size-`n_enc` transform over the laid-out row, so the pad is just more
/// coefficients.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
pub(crate) fn fill_padded<'a, R, P>(dst: &mut [u64], n_enc: usize, m_cols: usize, row: R, pad: P)
where
    R: Fn(usize) -> &'a [Goldilocks] + Sync,
    P: Fn(usize) -> &'a [Goldilocks] + Sync,
{
        use crate::gpu_ntt::to_u64;
        dst.par_chunks_mut(n_enc).enumerate().for_each(|(r, out)| {
            out[m_cols..].fill(0);
            for (slot, &m) in out[..m_cols].iter_mut().zip(row(r)) {
                *slot = to_u64(m);
            }
            for (slot, &m) in out[m_cols..].iter_mut().zip(pad(r)) {
                *slot = to_u64(m);
            }
        });
    }

    /// Finish one commit from its row-major canonical-u64 codeword: leaves ->
    /// Merkle levels -> column-major codeword -> resident message.
    ///
    /// `leaves` is `Some` when the device already produced them (`ligero_commit`
    /// hashes the columns on the GPU); the batched path hashes them here instead,
    /// from the codeword it already has on the host, which is byte-identical.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
fn finish_commit_gpu(
        evals: Vec<Goldilocks>,
        pad: Vec<Goldilocks>,
        pad_cols: usize,
        registered: bool,
        enc: &[u64],
        leaves: Option<Vec<[u8; 32]>>,
        m_rows: usize,
        m_cols: usize,
        n_enc: usize,
        register: bool,
    ) -> (LigeroProverState<Goldilocks>, LigeroCommitment) {
        let leaves =
            leaves.unwrap_or_else(|| hash_leaves(n_enc, |j| hash_col_strided_u64(enc, j, m_rows, n_enc)));
        let levels = build_tree(leaves);
        let root = *levels.last().unwrap().first().unwrap();
        // Convert + transpose in ONE parallel tiled pass: the old code built an
        // intermediate `Vec<Vec<Goldilocks>>` of the whole codeword (a second
        // 16-bytes-per-element allocation and a second full serial pass) purely to
        // feed a serial strided transpose.
        let encoded_col = colmajor_par(m_rows, n_enc, |i, j| Goldilocks::from(enc[i * n_enc + j]));
        // Register the message resident on the GPU (once), so per-token opens
        // restrict it via gl2_restrict without re-uploading the weight.
        let gpu_msg = if register && keep_device_msg() {
            let msg_u64: Vec<u64> = evals.par_iter().map(|&f| crate::gpu_ntt::to_u64(f)).collect();
            crate::gpu_ntt::GpuMatrix::register(&msg_u64)
        } else {
            None
        };
        (
            LigeroProverState {
                levels,
                encoded_col: hold(encoded_col, HeldKind::Encoding),
                msg: hold(evals, HeldKind::Message),
                pad: hold(pad, HeldKind::Pad),
                pad_cols,
                registered,
                opens: std::sync::atomic::AtomicUsize::new(0),
                m_rows,
                m_cols,
                n_enc,
                gpu_msg,
            },
            // THE COMMITMENT REPORTS THE PAD IT ACTUALLY GOT — the CPU
            // sibling's rule at `:992`, and `pad_cols` is this function's own
            // argument, so the two cannot drift.
            LigeroCommitment { root, hide: pad_cols > 0 },
        )
    }

/// Build the prover state from the parts a 1:1 K5 twin returns: the
/// struct literal of [`finish_commit_gpu`], root = last level.
#[cfg(feature = "cuda_kernels")]
#[allow(clippy::too_many_arguments)]
pub(crate) fn state_from_parts(
    evals: Vec<Goldilocks>,
    pad: Vec<Goldilocks>,
    pad_cols: usize,
    registered: bool,
    parts: crate::gpu1to1::k5::CommitParts,
    m_rows: usize,
    m_cols: usize,
    n_enc: usize,
) -> (LigeroProverState<Goldilocks>, LigeroCommitment) {
    let crate::gpu1to1::k5::CommitParts { levels, encoded_col, gpu_msg } = parts;
    let root = *levels.last().unwrap().first().unwrap();
    (
        LigeroProverState {
            levels,
            encoded_col,
            msg: hold(evals, HeldKind::Message),
            pad: hold(pad, HeldKind::Pad),
            pad_cols,
            registered,
            opens: std::sync::atomic::AtomicUsize::new(0),
            m_rows,
            m_cols,
            n_enc,
            gpu_msg,
        },
        LigeroCommitment { root, hide: pad_cols > 0 },
    )
}

/// Commit an owned message on the device if `gpu`, else or on error on the CPU.
pub fn commit_owned_maybe_gpu(
    pcs: &LigeroPcs,
    msg: Vec<Goldilocks>,
    n_vars: usize,
    hide: bool,
    gpu: bool,
) -> (LigeroProverState<Goldilocks>, LigeroCommitment) {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    if gpu {
        return match try_commit_gpu_owned(pcs, msg, n_vars, hide) {
            Ok(out) => out,
            // The fallback commits on the pad already drawn: one draw per commit.
            Err((msg, pad, pad_cols, registered)) => {
                commit_owned_given_pad(pcs, msg, n_vars, pad, pad_cols, registered)
            }
        };
    }
    #[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
    let _ = gpu;
    MultilinearPcs::<Goldilocks>::commit_owned_with_pad(
        pcs,
        msg,
        n_vars,
        Some(zkml_reduction::hash_pcs::pad_len(n_vars, pcs.queries, hide)),
    )
}

/// The device arm of [`commit_owned_maybe_gpu`]: on a device error, `Err` with
/// the message and the drawn pad `(msg, pad, pad_cols, registered)`.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
#[allow(clippy::type_complexity)]
fn try_commit_gpu_owned(
    pcs: &LigeroPcs,
    msg: Vec<Goldilocks>,
    n_vars: usize,
    hide: bool,
) -> Result<(LigeroProverState<Goldilocks>, LigeroCommitment), (Vec<Goldilocks>, Vec<Goldilocks>, usize, bool)> {
    assert_eq!(msg.len(), 1usize << n_vars);
    let lc = zkml_reduction::hash_pcs::lc_split(n_vars, pcs.queries);
    let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
    let n_enc = 2 * m_cols;
    let pad_cols = zkml_reduction::hash_pcs::pad_len(n_vars, pcs.queries, hide);
    let (pad, registered) = draw_pad(m_rows, pad_cols, &msg);
    #[cfg(feature = "cuda_kernels")]
    if let Some(parts) = crate::gpu1to1_hook!(
        K5,
        "H10:k5.commit",
        crate::gpu1to1::k5::hook_commit(&msg, &pad, pad_cols, m_rows, m_cols, n_enc, false, registered)
    ) {
        return Ok(crate::profile::timed("commit.finish", || {
            state_from_parts(msg, pad, pad_cols, registered, parts, m_rows, m_cols, n_enc)
        }));
    }
    let mut buf = vec![0u64; m_rows * n_enc];
    crate::profile::timed("commit.pad", || {
        fill_padded(
            &mut buf,
            n_enc,
            m_cols,
            |i| &msg[i * m_cols..(i + 1) * m_cols],
            |i| &pad[i * pad_cols..(i + 1) * pad_cols],
        )
    });
    let mut _dp = crate::gpu_dispatch::Probe::new("commit.gpu.encode");
    let leaves = match crate::profile::timed("commit.gpu.encode", || {
        #[cfg(test)]
        if census::device_err_forced() {
            return Err(-1);
        }
        crate::gpu_ntt::ligero_commit_in_place(&mut buf, m_rows, n_enc)
    }) {
        Ok(leaves) => leaves,
        Err(rc) => {
            _dp.launch_failed_rc(rc);
            return Err((msg, pad, pad_cols, registered));
        }
    };
    _dp.hit();
    #[cfg(test)]
    census::record(true, m_rows, m_cols, pad_cols);
    Ok(crate::profile::timed("commit.finish", || {
        finish_commit_gpu(msg, pad, pad_cols, registered, &buf, Some(leaves), m_rows, m_cols, n_enc, false)
    }))
}

// ---------------------------------------------------------------------------
// Hyrax/Pedersen adapter over the existing pcs module.
// ---------------------------------------------------------------------------

pub struct HyraxPcs<G: CurveGroup> {
    pub params: PcsParams<G>,
}
pub struct HyraxProverState<F: PrimeField> {
    evals: Vec<F>,
    n_row: usize,
    n_col: usize,
}

impl<G: CurveGroup> MultilinearPcs<G::ScalarField> for HyraxPcs<G> {
    type Prover = HyraxProverState<G::ScalarField>;
    type Commitment = MatrixCommitment<G>;
    type Proof = EvalProof<G::ScalarField>;

    fn commit(&self, evals: &[G::ScalarField], n_vars: usize) -> (Self::Prover, Self::Commitment) {
        // n_col is fixed by the params' generator count (2^n_col); rows take the
        // rest. The opened MLE value is split-independent, so any n_col works.
        let n_col = self.params.col_generators.len().trailing_zeros() as usize;
        assert!(n_col <= n_vars, "params too wide for this poly");
        let n_row = n_vars - n_col;
        let commitment = pcs::commit(&self.params, evals, n_row, n_col);
        (HyraxProverState { evals: evals.to_vec(), n_row, n_col }, commitment)
    }
    fn absorb_commitment(&self, commitment: &Self::Commitment, transcript: &mut Transcript) {
        pcs::absorb_commitment(transcript, commitment);
    }
    fn open(&self, p: &Self::Prover, point: &[G::ScalarField], _t: &mut Transcript) -> (G::ScalarField, Self::Proof) {
        pcs::open(&p.evals, p.n_row, p.n_col, point)
    }
    fn verify(
        &self,
        c: &Self::Commitment,
        point: &[G::ScalarField],
        value: G::ScalarField,
        proof: &Self::Proof,
        _n_vars: usize,
        _t: &mut Transcript,
    ) -> bool {
        pcs::verify(&self.params, c, point, value, proof).is_ok()
    }
}

/// **TEST-ONLY COMMIT/OPEN CENSUS** — which code path commits and opens which
/// Ligero shape, with or without a pad. Off unless a test arms it
/// ([`census::arm`]); the site is the first `zkml` frame of a backtrace that is
/// not this file, so it names the FAMILY without threading a label through
/// every call site. Process-global, so the one test that reads it
/// (`redteam_acthide::activation_opening_census`) is `#[ignore]` and run alone.
#[cfg(test)]
pub(crate) mod census {
    use std::sync::{atomic::AtomicBool, atomic::Ordering, Mutex};
    static ON: AtomicBool = AtomicBool::new(false);
    /// `(is_commit, site, m_rows, m_cols, pad_cols)`.
    pub(crate) static LOG: Mutex<Vec<(bool, String, usize, usize, usize)>> = Mutex::new(Vec::new());
    pub(crate) fn arm(on: bool) {
        ON.store(on, Ordering::SeqCst);
    }
    // **ARMED PER THREAD, not per process.** Armed process-wide, every
    // concurrent test's openings landed in the list too, and a test that
    // commits a column identical to one of the reader's (a constant tie-gadget
    // column at the same width) made the reader's per-root counts disagree —
    // `redteam_acthide::the_requant_columns_fall_to_one_proof_as_built_and_
    // hold_once_fused` under the full parallel suite, 2026-10-03. The proving
    // paths open on the calling thread; a path that did not would show up as a
    // MISSING point, which the readers assert on, never as a silent extra.
    thread_local! {
        static POINTS_ON: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    /// `root -> opening point` of every `open_ext` on an armed thread. The point
    /// is PUBLIC — the verifier re-derives it from the transcript — so a red-team
    /// test may read it here instead of re-implementing a family's FS schedule.
    pub(crate) static POINTS: Mutex<Vec<([u8; 32], Vec<crate::goldilocks::Ext>)>> =
        Mutex::new(Vec::new());
    pub(crate) fn arm_points(on: bool) {
        POINTS_ON.with(|c| c.set(on));
    }
    thread_local! {
        static DEVICE_ERR: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    /// Force device data-column commits on this thread to fail.
    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(dead_code))]
    pub(crate) fn force_device_err(on: bool) {
        DEVICE_ERR.with(|c| c.set(on));
    }
    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(dead_code))]
    pub(crate) fn device_err_forced() -> bool {
        DEVICE_ERR.with(|c| c.get())
    }
    pub(crate) fn record_point(root: &[u8; 32], point: &[crate::goldilocks::Ext]) {
        if POINTS_ON.with(|c| c.get()) {
            POINTS.lock().unwrap().push((*root, point.to_vec()));
        }
    }
    pub(crate) fn record(commit: bool, m_rows: usize, m_cols: usize, pad: usize) {
        if !ON.load(Ordering::Relaxed) {
            return;
        }
        let bt = std::backtrace::Backtrace::force_capture().to_string();
        let site = bt
            .lines()
            .map(str::trim)
            .filter(|l| l.contains("zkml_proto::") || l.contains("zkml_reduction::"))
            .filter(|l| !l.contains("hash_pcs") && !l.contains("census") && !l.contains("::profile::"))
            .take(2)
            .map(|l| {
                let s = l.split_once(": ").map_or(l, |x| x.1);
                // keep `module::fn`, drop the hash suffix and the crate prefix
                let s = s.rsplit_once("::h").map_or(s, |x| x.0);
                s.trim_start_matches("zkml_proto::").trim_start_matches("zkml_reduction::").to_string()
            })
            .collect::<Vec<_>>()
            .join(" < ");
        LOG.lock().unwrap().push((commit, site, m_rows, m_cols, pad));
    }
}

#[cfg(test)]
mod tests {
    /// **COMMIT WITH THE HIDING BIT STATED.** The replacement for wrapping a
    /// commit in the old `HidingOverride::set(on)`, which is gone along with
    /// `ZKML_PCS_HIDE`: the pad is an argument now, so a test says which arm it
    /// is in at the call rather than by installing a thread-local and hoping
    /// every commit underneath reads it.
    ///
    /// One helper and not a per-test expression because the width has to come
    /// from `pad_len` — a test that computed its own would be gating the commit
    /// against a second implementation of the thing under test.
    fn commit_hiding<F: ark_ff::FftField + ark_ff::PrimeField>(
        pcs: &LigeroPcs,
        evals: &[F],
        n_vars: usize,
        hide: bool,
    ) -> (LigeroProverState<F>, LigeroCommitment)
    where
        LigeroPcs: MultilinearPcs<F, Prover = LigeroProverState<F>, Commitment = LigeroCommitment>,
    {
        MultilinearPcs::<F>::commit_with_pad(
            pcs,
            evals,
            n_vars,
            zkml_reduction::hash_pcs::pad_len(n_vars, pcs.queries, hide),
        )
    }

    /// MEASUREMENT (ignored; `cargo test --release --lib ligero_commit_throughput_bench
    /// -- --ignored --nocapture`).
    ///
    /// **WHAT IT COSTS US TO COMMIT ONE FIELD ELEMENT OF ARBITRARY WITNESS**, in
    /// both hiding arms, across the widths the model actually uses.
    ///
    /// # Why this number and not another
    ///
    /// Any new argument bolted onto this prover — a hash circuit tying a rotated
    /// commitment to a public model signature, a range argument, anything — is
    /// paid for in committed witness. There is no circuit in this tree to time, so
    /// the only honest way to price one is to measure the CURRENCY (seconds per
    /// committed element) here, and quote the exchange rate (rows or gates per
    /// byte hashed, from the literature) separately and labelled as the estimate
    /// it is. One blended "the hash circuit costs X seconds" would hide which half
    /// was measured.
    ///
    /// # What it deliberately excludes
    ///
    /// The sum-check over the constraint polynomial, and the openings. Commit is
    /// the term that scales with the trace and the one a bulk hash circuit is
    /// dominated by; the others are named here so nobody reads this as a
    /// whole-argument cost.
    #[test]
    #[ignore = "measurement, not a gate"]
    fn ligero_commit_throughput_bench() {
        use super::*;
        use ark_std::rand::{Rng, SeedableRng};
        use std::time::{Duration, Instant};

        let pcs = LigeroPcs::shipped();
        let mut rng = ark_std::rand::rngs::StdRng::seed_from_u64(0xC0117);
        println!(
            "\n[M] LIGERO COMMIT THROUGHPUT — T={}, {} rayon threads, loadavg {}\n",
            pcs.queries,
            rayon::current_num_threads(),
            std::fs::read_to_string("/proc/loadavg")
                .unwrap_or_default()
                .split_whitespace()
                .take(3)
                .collect::<Vec<_>>()
                .join(" ")
        );
        println!(
            " n_vars |      elems |   pad OFF |    pad ON |  OFF Melem/s |   ON Melem/s | ON/OFF"
        );
        println!(
            "--------|------------|-----------|-----------|--------------|--------------|-------"
        );
        for n_vars in [17usize, 20, 22, 24] {
            let n = 1usize << n_vars;
            let evals: Vec<Goldilocks> =
                (0..n).map(|_| Goldilocks::from(rng.r#gen::<u64>())).collect();
            let best = |on: bool| -> Duration {
                (0..3)
                    .map(|_| {
                        let t = Instant::now();
                        let (_p, c) = commit_hiding(&pcs, &evals, n_vars, on);
                        std::hint::black_box(c.root);
                        t.elapsed()
                    })
                    .min()
                    .unwrap()
            };
            let before = crate::profile::report();
            let (off, on) = (best(false), best(true));
            let after = crate::profile::report();
            let rate = |d: Duration| n as f64 / d.as_secs_f64() / 1e6;
            println!(
                "{n_vars:7} | {n:10} | {:8.3}s | {:8.3}s | {:12.2} | {:12.2} | {:5.3}×",
                off.as_secs_f64(),
                on.as_secs_f64(),
                rate(off),
                rate(on),
                on.as_secs_f64() / off.as_secs_f64()
            );
            // **THE STAGE SPLIT, AND IT IS THE POSEIDON2 QUESTION.** `commit` is
            // already keyed as encode / colmajor / tree, and `commit.cpu.tree` is
            // the Keccak column-hash-and-Merkle stage — the ONLY part a hash swap
            // touches. Its share bounds the native penalty of moving the Ligero
            // Merkle off Keccak without needing Poseidon2 implemented to measure:
            // a hash `x` times slower natively costs `1 + tree_share·(x−1)` on
            // commit. Needs `ZKML_PROFILE=1`; silent otherwise.
            if crate::profile::enabled() {
                // PER-RUNG, by differencing snapshots — `report()` is cumulative
                // over the process, and a cumulative share at the last rung is
                // just the biggest rung wearing the others' costs.
                let get = |s: &[(&'static str, std::time::Duration, u64)], k: &str| {
                    s.iter().find(|r| r.0 == k).map(|r| r.1.as_secs_f64()).unwrap_or(0.0)
                };
                let d = |k: &str| get(&after, k) - get(&before, k);
                let (e, c, t) =
                    (d("commit.cpu.encode"), d("commit.cpu.colmajor"), d("commit.cpu.tree"));
                let sum = e + c + t;
                if sum > 0.0 {
                    println!(
                        "        |            | stages, THIS rung: \
                         encode {:.1}% | colmajor {:.1}% | tree(KECCAK) {:.1}%",
                        100.0 * e / sum,
                        100.0 * c / sum,
                        100.0 * t / sum
                    );
                }
            }
        }
        println!();
    }

    /// **THE ENCODE GATE.** [`RsEncoder`] must produce, element for element, what
    /// [`rs_encode`] produces — and both must be the DFT.
    ///
    /// Two comparisons, because one of them would be an echo on its own:
    ///
    /// 1. against `rs_encode` (ark's `Radix2EvaluationDomain::fft`) — the function
    ///    being replaced, so this is what makes the swap safe;
    /// 2. against a NAIVE O(n²) DFT `out[j] = Σ_i msg[i]·ω^{ij}` at the small
    ///    sizes — an independent second opinion that shares no code with either.
    ///    Without it, an error in the shared notion of "which ω" would move both
    ///    the encoder and the reference together, which is exactly how the
    ///    operand-edge reference was found to be an echo.
    ///
    /// Sizes cover `m = 1` (the degenerate transform, empty twiddle table) through
    /// `m = 1024`, and the inputs include all-zero, a single spike (which isolates
    /// the twist table — a wrong `ω^i` shows up nowhere else), and random.
    ///
    /// MUTATIONS EXECUTED, all caught: `tw` built from `ω` instead of `ω²`;
    /// the twist dropped (`odd[i] = msg[i]`); the interleave swapped
    /// (`out[2k]=odd[k]`); the bit-reversal removed.
    #[test]
    fn the_precomputed_encoder_is_bit_exact_with_the_reference() {
        use super::{rs_encode, RsEncoder};
        use crate::goldilocks::Goldilocks as G;
        use ark_ff::{Field, UniformRand};
        use ark_poly::{EvaluationDomain, Radix2EvaluationDomain};
        use ark_std::test_rng;

        let mut rng = test_rng();
        let mut checked = 0usize;
        for lg in 0..=10u32 {
            let m = 1usize << lg;
            let enc = RsEncoder::<G>::new(m);
            assert_eq!(enc.m(), m);
            assert_eq!(enc.scratch_len(), 2 * m);

            let cases: Vec<Vec<G>> = vec![
                vec![G::from(0u64); m],
                // A single spike at the LAST index: `out = msg[m-1]·ω^{(m-1)j}`,
                // so every twist and twiddle entry is load-bearing.
                (0..m).map(|i| if i + 1 == m { G::from(7u64) } else { G::from(0u64) }).collect(),
                (0..m).map(|i| G::from(1u64 + i as u64)).collect(),
                (0..m).map(|_| G::rand(&mut rng)).collect(),
            ];
            for msg in &cases {
                let mut out = vec![G::from(0u64); 2 * m];
                let mut scratch = vec![G::from(0u64); enc.scratch_len()];
                enc.encode_into(msg, &mut out, &mut scratch);
                assert_eq!(out, rs_encode(msg), "m={m}: not bit-exact with `rs_encode`");

                // The independent naive DFT, at sizes where O(n²) is free.
                if m <= 64 {
                    let w = Radix2EvaluationDomain::<G>::new(2 * m).unwrap().group_gen;
                    let naive: Vec<G> = (0..2 * m)
                        .map(|j| {
                            (0..m).fold(G::from(0u64), |s, i| s + msg[i] * w.pow([(i * j) as u64]))
                        })
                        .collect();
                    assert_eq!(out, naive, "m={m}: not the DFT (independent reference)");
                }
                checked += 1;
            }
        }
        assert_eq!(checked, 44, "11 sizes x 4 inputs");
    }

    /// **THE LEAF-HASH REORDERING GATE.** `commit` now transposes the codeword
    /// before hashing its columns, instead of hashing them strided out of the
    /// row-major buffer. That is a pure locality change and the ROOT must not
    /// move — so this asserts the two leaf layers are equal LEAF FOR LEAF (not
    /// just root-for-root, which a compensating pair of errors could survive), on
    /// random codewords across the aspect ratios `commit` actually builds.
    ///
    /// Both orders share `hash_col`'s notion of a preimage, so the gate is about
    /// the INDEXING: `hash_col_strided(enc, j, ...)` walks `enc[i*n_enc + j]` and
    /// `colmajor_par` writes `col[j*m_rows + i]`, and the claim is that those name
    /// the same `m_rows` elements in the same order.
    ///
    /// MUTATIONS EXECUTED, both caught: transpose with `src(j, i)` (swap the
    /// transpose's indices) and hash `col[i*n_enc..]` (slice the column-major
    /// buffer by the wrong stride).
    #[test]
    fn the_transposed_leaf_hash_is_the_strided_one() {
        use super::{colmajor_par, hash_col, hash_col_strided, hash_leaves};
        use crate::goldilocks::Goldilocks as G;
        use ark_ff::UniformRand;
        use ark_std::test_rng;
        let mut rng = test_rng();
        let mut checked = 0usize;
        // (m_rows, n_enc) — the shapes `commit` builds for n_vars 2..=12, plus a
        // very tall and a very wide one.
        for &(m_rows, n_enc) in
            &[(1usize, 2usize), (2, 2), (2, 4), (4, 4), (4, 8), (8, 8), (16, 8), (2, 64), (64, 2)]
        {
            let enc: Vec<G> = (0..m_rows * n_enc).map(|_| G::rand(&mut rng)).collect();
            let strided = hash_leaves(n_enc, |j| hash_col_strided(&enc, j, m_rows, n_enc));
            let col = colmajor_par(m_rows, n_enc, |i, j| enc[i * n_enc + j]);
            let contig = hash_leaves(n_enc, |j| hash_col(&col[j * m_rows..(j + 1) * m_rows]));
            assert_eq!(
                strided, contig,
                "{m_rows}x{n_enc}: the transposed leaf hash must be the strided one, \
                 LEAF FOR LEAF — the Merkle root is the commitment"
            );
            // …and the transpose itself really is a transpose.
            for i in 0..m_rows {
                for j in 0..n_enc {
                    assert_eq!(col[j * m_rows + i], enc[i * n_enc + j], "{m_rows}x{n_enc} at {i},{j}");
                }
            }
            checked += 1;
        }
        assert_eq!(checked, 9);
    }

    /// GATE (the executed attack): a Ligero opening must be BOUND to the value it
    /// claims. Before this was fixed, the query indices were squeezed from a
    /// transcript containing only the Merkle ROOT — so the query set was a
    /// function of the commitment alone, fixed at commit time and known to the
    /// prover before it chose `v`.
    ///
    /// The forgery: let `Q` be the query set and `d(X) = prod_{j in Q}(X - g^j)`.
    /// `rs_encode(d)` vanishes at exactly the queried positions, so `v' = v + c·d`
    /// passes every column, Merkle-path and consistency check while
    /// `<v', eq_col>` is an ARBITRARY attacker-chosen value. At real weight dims
    /// the space of such `d` is thousands of dimensions wide — linear algebra,
    /// not luck. This is the terminal binding the whole commit-nothing chain
    /// rests on, so it is the single most important gate in the file.
    ///
    /// This gate asserts the property that KILLS the attack — the query set must
    /// depend on the opening, not just on the commitment. If the absorb is removed,
    /// the two query sets below coincide and the assertion fires.
    ///
    /// It used to excuse itself with "the proof fields are private, so it cannot
    /// construct `v + c·d` from outside". THAT WAS FALSE, and the false excuse cost
    /// us a second total break of this same opening: `mod tests` is a CHILD module,
    /// so it reads and rewrites `LigeroProof`/`LigeroProofExt` fields freely — as it
    /// does at `pr1.cols()` below, and as the direct-forgery gates
    /// `empty_cols_ligero_opening_is_refused_{base,ext}` now do. Nothing prevented
    /// writing the real forgery. Do not weaken a gate on a privacy claim again;
    /// check whether the module boundary actually stops you.
    #[test]
    fn ligero_query_set_depends_on_the_claimed_opening() {
        use ark_std::test_rng;
        let n_vars = 6usize;
        let n = 1usize << n_vars;
        let mut rng = test_rng();
        let evals: Vec<Goldilocks> = (0..n).map(|_| Goldilocks::rand(&mut rng)).collect();
        let pcs = LigeroPcs { queries: 8 };
        let (prover, c) = MultilinearPcs::<Goldilocks>::commit(&pcs, &evals, n_vars);

        // Two DIFFERENT opening points => different `v`. With the opening absorbed,
        // the query sets must differ; with only the root absorbed they are equal,
        // because the transcript state at the first `challenge_index` is identical.
        let p1: Vec<Goldilocks> = (0..n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let p2: Vec<Goldilocks> = (0..n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let mut t1 = Transcript::new(b"ligero-bind");
        let (_v1, pr1) = MultilinearPcs::<Goldilocks>::open(&pcs, &prover, &p1, &mut t1);
        let mut t2 = Transcript::new(b"ligero-bind");
        let (_v2, pr2) = MultilinearPcs::<Goldilocks>::open(&pcs, &prover, &p2, &mut t2);
        let q1: Vec<usize> = pr1.cols().iter().map(|(j, _, _)| *j).collect();
        let q2: Vec<usize> = pr2.cols().iter().map(|(j, _, _)| *j).collect();
        assert_ne!(
            q1, q2,
            "the Ligero query set must depend on the CLAIMED OPENING, not only on the \
             commitment — otherwise the prover knows Q before choosing v and can add \
             any multiple of the vanishing polynomial of Q to it"
        );

        // Control: honest openings still verify at both points.
        let mut vt1 = Transcript::new(b"ligero-bind");
        assert!(MultilinearPcs::<Goldilocks>::verify(&pcs, &c, &p1, _v1, &pr1, n_vars, &mut vt1));
        let mut vt2 = Transcript::new(b"ligero-bind");
        assert!(MultilinearPcs::<Goldilocks>::verify(&pcs, &c, &p2, _v2, &pr2, n_vars, &mut vt2));
    }

    /// Same gate for the EXTENSION opening (`open_ext`/`verify_ext`) — the one the
    /// resident sound prover actually calls for every weight.
    #[test]
    fn ligero_ext_query_set_depends_on_the_claimed_opening() {
        use ark_std::test_rng;
        let n_vars = 6usize;
        let n = 1usize << n_vars;
        let mut rng = test_rng();
        let evals: Vec<Goldilocks> = (0..n).map(|_| Goldilocks::rand(&mut rng)).collect();
        let pcs = LigeroPcs { queries: 8 };
        let (prover, c) = MultilinearPcs::<Goldilocks>::commit(&pcs, &evals, n_vars);
        let p1: Vec<Ext> = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
        let p2: Vec<Ext> = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
        let mut t1 = Transcript::new(b"ligero-bind-ext");
        let (v1, pr1) = pcs.open_ext(&prover, &p1, &mut t1);
        let mut t2 = Transcript::new(b"ligero-bind-ext");
        let (v2, pr2) = pcs.open_ext(&prover, &p2, &mut t2);
        let q1: Vec<usize> = pr1.cols().iter().map(|(j, _, _)| *j).collect();
        let q2: Vec<usize> = pr2.cols().iter().map(|(j, _, _)| *j).collect();
        assert_ne!(q1, q2, "the ext query set must depend on the claimed opening");

        let mut vt1 = Transcript::new(b"ligero-bind-ext");
        assert!(pcs.verify_ext(&c, &p1, v1, &pr1, n_vars, &mut vt1));
        let mut vt2 = Transcript::new(b"ligero-bind-ext");
        assert!(pcs.verify_ext(&c, &p2, v2, &pr2, n_vars, &mut vt2));
    }

    /// THE DIRECT FORGERY, base path. The soundness parameter `T` must be the
    /// PUBLIC `LigeroPcs::queries`, never the prover's `proof.cols.len()`.
    ///
    /// Executed break (pre-fix): with `cols = []` the query loop never runs, so
    /// every Merkle-path and codeword-consistency check is skipped and the ONLY
    /// surviving constraint is `dot(v, eq_col) == value` — where `v` is
    /// prover-supplied. Bump one coordinate of `v` and claim the correspondingly
    /// shifted value, and the verifier accepted an opening of a polynomial that was
    /// never committed. `T = 0` was legal.
    ///
    /// Four arms, each an independent way to shrink or fake the query set:
    ///   1. `cols = []`              — T = 0.
    ///   2. `cols` truncated to T-1  — T chosen below the parameter.
    ///   3. `cols` = T copies of the first honest column — the count is met, but the
    ///      indices no longer follow the transcript-derived query sequence.
    ///   4. an honest proof with one Merkle path truncated.
    /// Arm 3 is what makes the count check alone insufficient, and arm 1 with an
    /// HONEST value (`v` unchanged) is included to show the count is refused even
    /// when nothing else is wrong: the parameter itself is the binding.
    ///
    /// Arm 4 is a regression guard, NOT an isolating gate: mutation-checked, and it
    /// stays green with the `path.len() != depth` clause deleted, because
    /// `verify_path`'s root comparison already refuses a short path. Recorded here
    /// so nobody later reads it as evidence that the depth clause is load-bearing.
    /// Arms 1, 1b and 2 go red when `proof.cols.len() != self.queries` is deleted;
    /// arm 3 goes red when the per-position `*jq != q` is deleted. Both mutations
    /// executed, on both verifiers.
    #[test]
    fn empty_cols_ligero_opening_is_refused_base() {
        use ark_std::test_rng;
        let n_vars = 6usize;
        let mut rng = test_rng();
        let evals: Vec<Goldilocks> = (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let pcs = LigeroPcs { queries: 8 };
        let (prover, c) = MultilinearPcs::<Goldilocks>::commit(&pcs, &evals, n_vars);
        let point: Vec<Goldilocks> = (0..n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let mut t = Transcript::new(b"ligero-t0");
        let (value, pr) = MultilinearPcs::<Goldilocks>::open(&pcs, &prover, &point, &mut t);

        // Control: the honest proof verifies, and it really does carry T columns.
        let mut vt = Transcript::new(b"ligero-t0");
        assert!(
            MultilinearPcs::<Goldilocks>::verify(&pcs, &c, &point, value, &pr, n_vars, &mut vt),
            "honest opening must verify — otherwise the forgery arms below are vacuous"
        );
        assert_eq!(pr.cols().len(), pcs.queries, "fixture went vacuous: T columns expected");

        let lc = zkml_reduction::hash_pcs::lc_split(n_vars, pcs.queries);
        let eq_col = super::eq_weights(&point[..lc]);
        assert!(!eq_col[0].is_zero(), "probe carries no signal: eq_col[0] == 0");

        // The forged opening: v'[0] = v[0] + 1 => <v', eq_col> = value + eq_col[0].
        let mut v2 = pr.v().clone();
        v2[0] += Goldilocks::one();
        let forged_value = value + eq_col[0];
        assert_ne!(forged_value, value, "the forgery must claim a DIFFERENT value");

        // Arm 1: T = 0 with the forged value.
        let forged = LigeroProof::from_parts(v2.clone(), Vec::new());
        let mut vt1 = Transcript::new(b"ligero-t0");
        assert!(
            !MultilinearPcs::<Goldilocks>::verify(&pcs, &c, &point, forged_value, &forged, n_vars, &mut vt1),
            "BREAK: an empty-cols Ligero proof was accepted for a forged opening value"
        );
        // Arm 1b: T = 0 with the HONEST value and honest v — still refused, because
        // the query count is itself the binding, not a consequence of the value.
        let empty_honest = LigeroProof::from_parts(pr.v().clone(), Vec::new());
        let mut vt1b = Transcript::new(b"ligero-t0");
        assert!(
            !MultilinearPcs::<Goldilocks>::verify(&pcs, &c, &point, value, &empty_honest, n_vars, &mut vt1b),
            "T is a public parameter: an under-queried proof must be refused even when honest"
        );

        // Arm 2: T-1 columns (the honest prefix, so every surviving check passes).
        let mut short = pr.cols().clone();
        short.pop();
        let mut vt2 = Transcript::new(b"ligero-t0");
        assert!(
            !MultilinearPcs::<Goldilocks>::verify(
                &pcs,
                &c,
                &point,
                value,
                &LigeroProof::from_parts(pr.v().clone(), short),
                n_vars,
                &mut vt2
            ),
            "BREAK: a proof with T-1 query columns was accepted"
        );

        // Arm 3: the count is met with T duplicates of one honest column.
        let dup = vec![pr.cols()[0].clone(); pcs.queries];
        let mut vt3 = Transcript::new(b"ligero-t0");
        assert!(
            !MultilinearPcs::<Goldilocks>::verify(
                &pcs,
                &c,
                &point,
                value,
                &LigeroProof::from_parts(pr.v().clone(), dup),
                n_vars,
                &mut vt3
            ),
            "BREAK: T duplicate columns satisfied the count — indices must track the \
             transcript-derived query sequence, position by position"
        );

        // Arm 4: honest everything, one Merkle path truncated.
        let mut short_path = pr.cols().clone();
        short_path[0].2.pop();
        let mut vt4 = Transcript::new(b"ligero-t0");
        assert!(
            !MultilinearPcs::<Goldilocks>::verify(
                &pcs,
                &c,
                &point,
                value,
                &LigeroProof::from_parts(pr.v().clone(), short_path),
                n_vars,
                &mut vt4
            ),
            "BREAK: a truncated Merkle path was accepted"
        );
    }

    /// **THE PROVER SEAM IS A BOUND, NOT JUST A METHOD TABLE** — the twin of
    /// `zkml_reduction::hash_pcs::tests::through_the_seam`.
    ///
    /// Commit and open a whole weight knowing nothing but
    /// `P: MultilinearPcsProve`: the prover STATE comes back as
    /// `<P as MultilinearPcs<Goldilocks>>::Prover` and the opening as
    /// `<P as MultilinearPcsExt>::ProofExt`, so nothing here can name Ligero.
    /// Re-concretise any of those three positions and this stops compiling —
    /// which is the earliest warning that the containment has been undone.
    #[allow(clippy::type_complexity)]
    fn commit_and_open_through_the_seam<P: MultilinearPcsProve>(
        pcs: &P,
        evals: &[Goldilocks],
        n_vars: usize,
        point: &[Ext],
        transcript: &mut Transcript,
    ) -> (
        <P as MultilinearPcs<Goldilocks>>::Commitment,
        Ext,
        <P as MultilinearPcsExt>::ProofExt,
    ) {
        let (prover, c) = MultilinearPcs::<Goldilocks>::commit(pcs, evals, n_vars);
        let (value, proof) = pcs.open_ext(&prover, point, transcript);
        (c, value, proof)
    }

    /// [`empty_cols_ligero_opening_is_refused_base`] for the EXTENSION opening —
    /// the path the resident sound prover calls for every weight, and the one the
    /// executed break landed on first.
    #[test]
    fn empty_cols_ligero_opening_is_refused_ext() {
        use ark_std::test_rng;
        let n_vars = 6usize;
        let mut rng = test_rng();
        let evals: Vec<Goldilocks> = (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let pcs = LigeroPcs { queries: 8 };
        let point: Vec<Ext> = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
        let mut t = Transcript::new(b"ligero-t0-ext");
        // Commit + open knowing only the TRAIT — see
        // `commit_and_open_through_the_seam`.
        let (c, value, pr) =
            commit_and_open_through_the_seam(&pcs, &evals, n_vars, &point, &mut t);

        let mut vt = Transcript::new(b"ligero-t0-ext");
        assert!(pcs.verify_ext(&c, &point, value, &pr, n_vars, &mut vt), "honest ext opening must verify");
        assert_eq!(pr.cols().len(), pcs.queries, "fixture went vacuous: T columns expected");

        let lc = zkml_reduction::hash_pcs::lc_split(n_vars, pcs.queries);
        let eq_col = super::eq_weights_gl2(&point[..lc]);
        assert!(!eq_col[0].is_zero(), "probe carries no signal: eq_col[0] == 0");

        let mut v2 = pr.v().clone();
        v2[0] += Ext::one();
        let forged_value = value + eq_col[0];
        assert_ne!(forged_value, value);

        let forged = LigeroProofExt::from_wire_parts(v2, Vec::new());
        let mut vt1 = Transcript::new(b"ligero-t0-ext");
        assert!(
            !pcs.verify_ext(&c, &point, forged_value, &forged, n_vars, &mut vt1),
            "BREAK(ext): an empty-cols Ligero proof was accepted for a forged opening value"
        );

        let mut short = pr.cols().clone();
        short.pop();
        let mut vt2 = Transcript::new(b"ligero-t0-ext");
        assert!(
            !pcs.verify_ext(&c, &point, value, &LigeroProofExt::from_wire_parts(pr.v().clone(), short), n_vars, &mut vt2),
            "BREAK(ext): a proof with T-1 query columns was accepted"
        );

        let dup = vec![pr.cols()[0].clone(); pcs.queries];
        let mut vt3 = Transcript::new(b"ligero-t0-ext");
        assert!(
            !pcs.verify_ext(&c, &point, value, &LigeroProofExt::from_wire_parts(pr.v().clone(), dup), n_vars, &mut vt3),
            "BREAK(ext): T duplicate columns satisfied the count"
        );

        let mut short_path = pr.cols().clone();
        short_path[0].2.pop();
        let mut vt4 = Transcript::new(b"ligero-t0-ext");
        assert!(
            !pcs.verify_ext(&c, &point, value, &LigeroProofExt::from_wire_parts(pr.v().clone(), short_path), n_vars, &mut vt4),
            "BREAK(ext): a truncated Merkle path was accepted"
        );
    }

    /// F2 — THE COMMITMENT BINDING. `verify_path` had ZERO coverage: it could be
    /// deleted from BOTH verifiers and all 934 tests stayed green. With it gone the
    /// queried columns are unconstrained by the Merkle root, so a prover supplies
    /// whatever columns suit its own forged `v`.
    ///
    /// The isolating construction: perturb a queried column by a delta that the
    /// eq_row combination CANNOT SEE. Then the codeword-consistency check
    /// (`v_enc[jq] == Σ eq_row[i]·col[i]`) still passes on the tampered column, the
    /// count and index checks still pass, and the ONLY thing left to refuse the
    /// proof is the Merkle path. Base: `δ = (eq_row[1], −eq_row[0], 0, …)`, whose
    /// eq_row-combination is `eq_row[0]·eq_row[1] − eq_row[1]·eq_row[0] = 0`.
    /// Ext: `eq_row` is GF(p²) but `col` is base, so the delta must kill BOTH
    /// coordinates — two linear constraints, satisfied by the cross product of the
    /// `c0` and `c1` coefficient triples over the first three rows.
    ///
    /// The test asserts the invisibility explicitly (`combined` unchanged) before
    /// asserting the rejection, so it cannot silently degrade into "some other
    /// check caught it".
    #[test]
    fn ligero_merkle_path_binds_the_queried_column() {
        use ark_std::test_rng;
        let n_vars = 6usize;
        let pcs = LigeroPcs { queries: 8 };
        let lc = zkml_reduction::hash_pcs::lc_split(n_vars, pcs.queries);
        let m_rows = 1usize << (n_vars - lc);
        let mut rng = test_rng();
        let evals: Vec<Goldilocks> = (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let (prover, c) = MultilinearPcs::<Goldilocks>::commit(&pcs, &evals, n_vars);

        // ---- base path ----
        let point: Vec<Goldilocks> = (0..n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let mut t = Transcript::new(b"ligero-merkle");
        let (value, pr) = MultilinearPcs::<Goldilocks>::open(&pcs, &prover, &point, &mut t);
        let mut vt = Transcript::new(b"ligero-merkle");
        assert!(
            MultilinearPcs::<Goldilocks>::verify(&pcs, &c, &point, value, &pr, n_vars, &mut vt),
            "honest opening must verify — otherwise the tamper below is vacuous"
        );
        let eq_row = super::eq_weights(&point[lc..]);
        assert!(
            !eq_row[0].is_zero() && !eq_row[1].is_zero(),
            "the probe carries no signal: eq_row[0..2] must be nonzero for the invisible delta"
        );
        let mut cols = pr.cols().clone();
        let honest_col = cols[0].1.clone();
        cols[0].1[0] += eq_row[1];
        cols[0].1[1] -= eq_row[0];
        assert_ne!(cols[0].1, honest_col, "fixture went vacuous: the column was not tampered");
        let comb = |col: &[Goldilocks]| (0..m_rows).fold(Goldilocks::zero(), |s, i| s + eq_row[i] * col[i]);
        assert_eq!(
            comb(&cols[0].1),
            comb(&honest_col),
            "the delta must be INVISIBLE to the codeword-consistency check, or this gate \
             is not isolating verify_path"
        );
        let mut vt2 = Transcript::new(b"ligero-merkle");
        assert!(
            !MultilinearPcs::<Goldilocks>::verify(
                &pcs,
                &c,
                &point,
                value,
                &LigeroProof::from_parts(pr.v().clone(), cols),
                n_vars,
                &mut vt2
            ),
            "BREAK: a queried column that is NOT the committed one was accepted — the \
             Merkle path is the commitment binding of the entire stack"
        );

        // ---- ext path (the one the resident sound prover calls per weight) ----
        let epoint: Vec<Ext> = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
        let mut et = Transcript::new(b"ligero-merkle-ext");
        let (evalue, epr) = pcs.open_ext(&prover, &epoint, &mut et);
        let mut evt = Transcript::new(b"ligero-merkle-ext");
        assert!(pcs.verify_ext(&c, &epoint, evalue, &epr, n_vars, &mut evt), "honest ext opening must verify");
        let eq_row_e = super::eq_weights_gl2(&epoint[lc..]);
        // Cofactors of the coordinate rows over rows 0..=k: kill every coordinate
        // (at k = 2 this is the cross product of the c0 and c1 triples).
        let k = crate::goldilocks::EXT_DEGREE;
        assert!(m_rows > k, "the probe needs EXT_DEGREE + 1 rows");
        fn det(m: &[Vec<Goldilocks>]) -> Goldilocks {
            if m.len() == 1 {
                return m[0][0];
            }
            (0..m.len()).fold(Goldilocks::zero(), |s, j| {
                let minor: Vec<Vec<Goldilocks>> =
                    m[1..].iter().map(|r| (0..r.len()).filter(|&c| c != j).map(|c| r[c]).collect()).collect();
                let t = m[0][j] * det(&minor);
                if j % 2 == 0 { s + t } else { s - t }
            })
        }
        let coords: Vec<_> = (0..=k).map(|i| crate::goldilocks::ext_coords(&eq_row_e[i])).collect();
        let d: Vec<Goldilocks> = (0..=k)
            .map(|j| {
                let m: Vec<Vec<Goldilocks>> =
                    (0..k).map(|c| (0..=k).filter(|&i| i != j).map(|i| coords[i][c]).collect()).collect();
                if j % 2 == 0 { det(&m) } else { -det(&m) }
            })
            .collect();
        assert!(d.iter().any(|x| !x.is_zero()), "the probe carries no signal: the ext delta is zero");
        let mut ecols = epr.cols().clone();
        let honest_ecol = ecols[0].1.clone();
        for i in 0..=k {
            ecols[0].1[i] += d[i];
        }
        assert_ne!(ecols[0].1, honest_ecol, "fixture went vacuous: the ext column was not tampered");
        let comb_e =
            |col: &[Goldilocks]| (0..m_rows).fold(Ext::zero(), |s, i| s + eq_row_e[i] * super::lift2(col[i]));
        assert_eq!(
            comb_e(&ecols[0].1),
            comb_e(&honest_ecol),
            "the ext delta must be INVISIBLE to the codeword-consistency check"
        );
        let mut evt2 = Transcript::new(b"ligero-merkle-ext");
        assert!(
            !pcs.verify_ext(&c, &epoint, evalue, &LigeroProofExt::from_wire_parts(epr.v().clone(), ecols), n_vars, &mut evt2),
            "BREAK(ext): a queried column that is NOT the committed one was accepted"
        );

        // ---- ARM 3: A WRONG-LENGTH COLUMN WITH A RIGHT-LENGTH PATH ----
        //
        // WHY THIS SHAPE. The arity clause in the query loop is
        // `*jq != q || col.len() != m_rows || path.len() != depth`, and the tier-2
        // mutation run reported the SECOND `||` surviving:
        //
        //     hash_pcs.rs:603:48: replace || with && in <impl MultilinearPcs<F> for LigeroPcs>::verify
        //
        // `&&` binds tighter, so the mutant reads
        // `*jq != q || (col.len() != m_rows && path.len() != depth)` — a column of
        // the WRONG length is no longer refused here as long as the path length is
        // RIGHT. Nothing in the suite shipped that combination, so nothing noticed.
        //
        // These arms ship it, both short and long, on both verifiers. They are
        // regression guards, not a fix: the mutant is expected to SURVIVE them,
        // because `verify_path(hash_col(col), ..)` hashes the whole column into the
        // leaf, so a column of any other length lands on a different digest and the
        // Merkle comparison refuses it — unless one can find a Keccak collision
        // across two different-length preimages. That redundancy is the reason the
        // clause is registered GREEN in MUTATION_LEDGER.md rather than called a
        // hole, and this is the evidence for it (§9: unreachable is not deletable —
        // the clause stays as the fail-fast that stops a malformed column reaching
        // the `col[i]` indexing in the fold below).
        for (tag, mutate) in [
            ("short", (|c: &mut Vec<Goldilocks>| { c.pop(); }) as fn(&mut Vec<Goldilocks>)),
            ("long", |c: &mut Vec<Goldilocks>| c.push(Goldilocks::from(7u64))),
        ] {
            let mut bad = pr.cols().clone();
            mutate(&mut bad[0].1);
            assert_ne!(bad[0].1.len(), m_rows, "fixture went vacuous ({tag}): the column length was not changed");
            assert_eq!(bad[0].2.len(), pr.cols()[0].2.len(), "the PATH length must stay correct, or this arm tests the other clause");
            let mut vt3 = Transcript::new(b"ligero-merkle");
            assert!(
                !MultilinearPcs::<Goldilocks>::verify(
                    &pcs,
                    &c,
                    &point,
                    value,
                    &LigeroProof::from_parts(pr.v().clone(), bad),
                    n_vars,
                    &mut vt3
                ),
                "BREAK: a {tag} column with a correct-length Merkle path was accepted"
            );

            let mut ebad = epr.cols().clone();
            mutate(&mut ebad[0].1);
            let mut evt3 = Transcript::new(b"ligero-merkle-ext");
            assert!(
                !pcs.verify_ext(
                    &c,
                    &epoint,
                    evalue,
                    &LigeroProofExt::from_wire_parts(epr.v().clone(), ebad),
                    n_vars,
                    &mut evt3
                ),
                "BREAK(ext): a {tag} column with a correct-length Merkle path was accepted"
            );
        }
    }

    /// F2, second half — the codeword-consistency check `encode(v)[jq] == Σ eq_row·col`
    /// is what ties the claimed row-combination `v` to the COMMITTED rows. Deleting
    /// it together with the Merkle path was caught by only two incidental consumers,
    /// neither in this file.
    ///
    /// The isolating construction is a genuinely well-formed forgery: pick a wrong
    /// `v'` and the correspondingly shifted value, then REPLAY the verifier's own
    /// transcript to learn the query set `Q'` that `v'` induces, and gather the
    /// HONEST committed columns and Merkle paths at `Q'`. The result passes the
    /// count check, every index check, and every Merkle path — it is a real
    /// commitment opening at real query positions. The only thing false about it is
    /// that `v'` is not the eq_row-combination of the committed message. So the
    /// codeword-consistency check is the sole possible rejector, and the test
    /// asserts that (each path verifies independently) before asserting rejection.
    #[test]
    fn ligero_codeword_consistency_binds_v_to_the_committed_rows() {
        use ark_std::test_rng;
        let n_vars = 6usize;
        let pcs = LigeroPcs { queries: 8 };
        let lc = zkml_reduction::hash_pcs::lc_split(n_vars, pcs.queries);
        let (m_rows, n_enc) = (1usize << (n_vars - lc), 2usize << lc);
        let mut rng = test_rng();
        let evals: Vec<Goldilocks> = (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let (prover, c) = MultilinearPcs::<Goldilocks>::commit(&pcs, &evals, n_vars);

        // ---- base path ----
        let point: Vec<Goldilocks> = (0..n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let mut t = Transcript::new(b"ligero-consistency");
        let (value, pr) = MultilinearPcs::<Goldilocks>::open(&pcs, &prover, &point, &mut t);
        let mut vt = Transcript::new(b"ligero-consistency");
        assert!(
            MultilinearPcs::<Goldilocks>::verify(&pcs, &c, &point, value, &pr, n_vars, &mut vt),
            "honest opening must verify"
        );
        let eq_col = super::eq_weights(&point[..lc]);
        assert!(!eq_col[0].is_zero(), "the probe carries no signal: eq_col[0] == 0");
        let mut v2 = pr.v().clone();
        v2[0] += Goldilocks::one();
        let forged_value = value + eq_col[0];
        assert_ne!(forged_value, value);
        // Replay the verifier transcript under v2 to learn Q', then serve HONEST
        // committed columns + paths at Q'.
        let mut ft = Transcript::new(b"ligero-consistency");
        ft.absorb_bytes(&c.root);
        super::absorb_opening(&mut ft, &v2);
        let cols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)> = (0..pcs.queries)
            .map(|_| {
                let jq = super::challenge_index::<Goldilocks>(&mut ft, n_enc);
                (jq, prover.encoded_col[jq * m_rows..(jq + 1) * m_rows].to_vec(), super::merkle_path(&prover.levels, jq))
            })
            .collect();
        assert_eq!(cols.len(), pcs.queries, "the forgery must satisfy the query-count check");
        for (jq, col, path) in &cols {
            assert!(
                super::verify_path(super::hash_col(col), *jq, path, &c.root),
                "the forgery must carry REAL committed columns — otherwise this gate is \
                 just re-testing the Merkle path"
            );
        }
        let mut vt2 = Transcript::new(b"ligero-consistency");
        assert!(
            !MultilinearPcs::<Goldilocks>::verify(
                &pcs,
                &c,
                &point,
                forged_value,
                &LigeroProof::from_parts(v2, cols),
                n_vars,
                &mut vt2
            ),
            "BREAK: a row-combination `v` that is not the committed message's, served with \
             genuine committed columns at its own query set, was accepted"
        );

        // ---- ext path ----
        let epoint: Vec<Ext> = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
        let mut et = Transcript::new(b"ligero-consistency-ext");
        let (evalue, epr) = pcs.open_ext(&prover, &epoint, &mut et);
        let mut evt = Transcript::new(b"ligero-consistency-ext");
        assert!(pcs.verify_ext(&c, &epoint, evalue, &epr, n_vars, &mut evt), "honest ext opening must verify");
        let eq_col_e = super::eq_weights_gl2(&epoint[..lc]);
        assert!(!eq_col_e[0].is_zero(), "the probe carries no signal: ext eq_col[0] == 0");
        let mut ev2 = epr.v().clone();
        ev2[0] += Ext::one();
        let eforged = evalue + eq_col_e[0];
        assert_ne!(eforged, evalue);
        let mut eft = Transcript::new(b"ligero-consistency-ext");
        eft.absorb_bytes(&c.root);
        super::absorb_opening_ext(&mut eft, &ev2);
        let ecols: Vec<(usize, Vec<Goldilocks>, Vec<[u8; 32]>)> = (0..pcs.queries)
            .map(|_| {
                let jq = super::challenge_index::<Goldilocks>(&mut eft, n_enc);
                (jq, prover.encoded_col[jq * m_rows..(jq + 1) * m_rows].to_vec(), super::merkle_path(&prover.levels, jq))
            })
            .collect();
        for (jq, col, path) in &ecols {
            assert!(super::verify_path(super::hash_col(col), *jq, path, &c.root), "ext forgery must carry real columns");
        }
        let mut evt2 = Transcript::new(b"ligero-consistency-ext");
        assert!(
            !pcs.verify_ext(&c, &epoint, eforged, &LigeroProofExt::from_wire_parts(ev2, ecols), n_vars, &mut evt2),
            "BREAK(ext): a forged row-combination served with genuine committed columns was accepted"
        );
    }

    /// GATE for the batched commit: `commit_many` must be a pure SCHEDULING
    /// change. Every root must be BIT-IDENTICAL to the per-polynomial `commit`,
    /// and every batched prover state must open to the same value with a proof the
    /// verifier accepts against the per-polynomial commitment (and vice versa).
    ///
    /// This is the property that makes the batch protocol-neutral: same roots in
    /// the same order => same Fiat–Shamir seed => same challenges => the prover
    /// gains no late choice of any polynomial. If the batch ever grew its own
    /// aggregate root, this test would fail loudly rather than silently changing
    /// what the transcript binds.
    #[test]
    fn commit_many_is_bit_identical_to_separate_commits() {
        use ark_std::test_rng;
        let mut rng = test_rng();
        let pcs = LigeroPcs { queries: 12 };
        // Mirrors the real shape mix: many small (attention-projection-like) polys
        // plus a couple of big (MLP-like) ones, and an ODD n_vars so the
        // m_rows != m_cols split is exercised.
        for (n_vars, count) in [(6usize, 5usize), (7, 3), (10, 2)] {
            let polys: Vec<Vec<Goldilocks>> = (0..count)
                .map(|_| (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect())
                .collect();
            let refs: Vec<&[Goldilocks]> = polys.iter().map(|p| p.as_slice()).collect();
            let batched = pcs.commit_many(&refs, n_vars, false);
            assert_eq!(batched.len(), count);
            for (i, (bp, bc)) in batched.iter().enumerate() {
                let (sp, sc) = MultilinearPcs::<Goldilocks>::commit(&pcs, &polys[i], n_vars);
                assert_eq!(bc.root, sc.root, "n_vars={n_vars} poly {i}: root must be bit-identical");
                assert_eq!(bp.encoded_col, sp.encoded_col, "codeword must be bit-identical");
                assert_eq!(bp.msg, sp.msg);
                assert_eq!(bp.levels, sp.levels, "whole Merkle tree must be bit-identical");

                // Cross-check the opening both ways: batched state vs separate
                // commitment, and separate state vs batched commitment.
                let point: Vec<Ext> = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
                let mut t = Transcript::new(b"batch-open");
                let (v, pr) = pcs.open_ext(bp, &point, &mut t);
                assert_eq!(v, crate::sumcheck_ext::eval_base_at_ext(&polys[i], &point));
                let mut vt = Transcript::new(b"batch-open");
                assert!(pcs.verify_ext(&sc, &point, v, &pr, n_vars, &mut vt), "batched open vs separate root");
                let mut t2 = Transcript::new(b"batch-open");
                let (v2, pr2) = pcs.open_ext(&sp, &point, &mut t2);
                assert_eq!(v2, v);
                let mut vt2 = Transcript::new(b"batch-open");
                assert!(pcs.verify_ext(bc, &point, v2, &pr2, n_vars, &mut vt2), "separate open vs batched root");
            }
        }
    }

    /// GATE for `commit_owned`: handing the message over instead of lending it
    /// must be a pure OWNERSHIP change and nothing else.
    ///
    /// The saving is real (8 B/param resident + the memcpy) precisely because
    /// the two states are the SAME state — so this compares all four
    /// prover-visible components (root, codeword, message, whole Merkle tree)
    /// and then cross-verifies an opening produced by one against the OTHER's
    /// commitment, in both directions. If `commit_owned` ever grew a body of its
    /// own that drifted from `commit`'s, the roots would diverge and the
    /// transcript with them.
    ///
    /// The odd `n_vars` cases matter: `m_rows != m_cols` there, so a message
    /// mishandled as its own transpose would survive the square cases.
    #[test]
    fn commit_owned_is_bit_identical_to_commit() {
        use ark_std::test_rng;
        let mut rng = test_rng();
        let pcs = LigeroPcs { queries: 12 };
        for n_vars in [1usize, 2, 5, 7, 10] {
            let poly: Vec<Goldilocks> =
                (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
            let (lent, lc) = MultilinearPcs::<Goldilocks>::commit(&pcs, &poly, n_vars);
            let (owned, oc) =
                MultilinearPcs::<Goldilocks>::commit_owned(&pcs, poly.clone(), n_vars);
            assert_eq!(lc.root, oc.root, "n_vars={n_vars}: root must be bit-identical");
            assert_eq!(lent.encoded_col, owned.encoded_col, "codeword must be bit-identical");
            assert_eq!(lent.levels, owned.levels, "Merkle tree must be bit-identical");
            // The handed-over vector IS the message, unmodified — this is what
            // lets `Master::wide()` read the master back out of the state.
            assert_eq!(owned.msg(), &poly[..], "commit_owned must adopt the caller's buffer verbatim");
            assert_eq!(lent.msg, owned.msg, "the two messages must agree");

            let point: Vec<Ext> =
                (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
            let mut t1 = Transcript::new(b"owned-open");
            let (v1, p1) = pcs.open_ext(&lent, &point, &mut t1);
            let mut t2 = Transcript::new(b"owned-open");
            let (v2, p2) = pcs.open_ext(&owned, &point, &mut t2);
            assert_eq!(v1, v2, "the two openings must claim the same value");
            assert_eq!(v1, crate::sumcheck_ext::eval_base_at_ext(&poly, &point));
            let mut vt1 = Transcript::new(b"owned-open");
            assert!(pcs.verify_ext(&oc, &point, v1, &p1, n_vars, &mut vt1), "lent open vs owned root");
            let mut vt2 = Transcript::new(b"owned-open");
            assert!(pcs.verify_ext(&lc, &point, v2, &p2, n_vars, &mut vt2), "owned open vs lent root");
        }
    }

    /// The strided leaf hash must feed Keccak the SAME preimage as the original
    /// materialize-the-column `hash_col` — the batched GPU path relies on this
    /// (and on the canonical-u64 form matching) to keep roots bit-exact with both
    /// the CPU commit and the CUDA `column_hash_kernel`.
    #[test]
    fn strided_column_hash_matches_materialized_column() {
        use ark_std::test_rng;
        let mut rng = test_rng();
        let (m_rows, n_enc) = (7usize, 5usize);
        let enc: Vec<Goldilocks> = (0..m_rows * n_enc).map(|_| Goldilocks::rand(&mut rng)).collect();
        for j in 0..n_enc {
            let col: Vec<Goldilocks> = (0..m_rows).map(|i| enc[i * n_enc + j]).collect();
            assert_eq!(hash_col(&col), hash_col_strided(&enc, j, m_rows, n_enc));
            // A Goldilocks canonical u64 in LE == its `into_bigint().to_bytes_le()`.
            let u: Vec<u64> = enc.iter().map(|&e| crate::gpu_ref_models::to_u64(e)).collect();
            let mut h = Keccak256::new();
            for i in 0..m_rows {
                h.update(u[i * n_enc + j].to_le_bytes());
            }
            let d: [u8; 32] = h.finalize().into();
            assert_eq!(d, hash_col(&col), "canonical-u64 LE preimage must match");
        }
    }

    /// The tiled parallel transpose must equal the naive one, at shapes where the
    /// tile does and does not divide the column count evenly-by-luck.
    #[test]
    fn colmajor_par_matches_naive() {
        use ark_std::test_rng;
        let mut rng = test_rng();
        for (m_rows, n_enc) in [(1usize, 2usize), (8, 4), (4, 256), (32, 1024)] {
            let enc: Vec<Goldilocks> = (0..m_rows * n_enc).map(|_| Goldilocks::rand(&mut rng)).collect();
            let got = colmajor_par(m_rows, n_enc, |i, j| enc[i * n_enc + j]);
            let mut want = vec![Goldilocks::zero(); m_rows * n_enc];
            for i in 0..m_rows {
                for j in 0..n_enc {
                    want[j * m_rows + i] = enc[i * n_enc + j];
                }
            }
            assert_eq!(got, want, "{m_rows}x{n_enc}");
        }
    }

    /// GPU twin of [`commit_many_is_bit_identical_to_separate_commits`]: the
    /// one-launch batched encode + host column hash must reproduce the CPU root
    /// exactly, and its state must open. Also covers the byte-budget chunking
    /// (`ZKML_COMMIT_BATCH_MB`) falling back to single commits.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    #[test]
    fn gpu_commit_many_matches_cpu_roots_and_opens() {
        use ark_std::test_rng;
        let mut rng = test_rng();
        let pcs = LigeroPcs { queries: 12 };
        for n_vars in [9usize, 12] {
            let polys: Vec<Vec<Goldilocks>> = (0..5)
                .map(|_| (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect())
                .collect();
            let refs: Vec<&[Goldilocks]> = polys.iter().map(|p| p.as_slice()).collect();
            let batched = pcs.commit_many_gpu(&refs, n_vars, false);
            for (i, (bp, bc)) in batched.iter().enumerate() {
                let (sp, sc) = MultilinearPcs::<Goldilocks>::commit(&pcs, &polys[i], n_vars);
                assert_eq!(bc.root, sc.root, "n_vars={n_vars} poly {i}: GPU batch root == CPU root");
                assert_eq!(bp.encoded_col, sp.encoded_col, "codeword bit-identical");
                let point: Vec<Ext> = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
                let mut t = Transcript::new(b"gpu-batch-open");
                let (v, pr) = pcs.open_ext(bp, &point, &mut t);
                assert_eq!(v, crate::sumcheck_ext::eval_base_at_ext(&polys[i], &point));
                let mut vt = Transcript::new(b"gpu-batch-open");
                assert!(pcs.verify_ext(&sc, &point, v, &pr, n_vars, &mut vt));
            }
        }
    }

    use super::*;
    use crate::sumcheck;
    use ark_bn254::{Fr, G1Projective};
    use ark_ff::{One as _, UniformRand};
    use ark_poly::{DenseMultilinearExtension, Polynomial};
    use ark_std::test_rng;

    /// Chained matmul C = A·B proven with our sumcheck, the weight B bound by
    /// an arbitrary `MultilinearPcs`. Mirrors `matmul::prove_chained` but is
    /// PCS-generic. Returns whether it verifies (`tamper` corrupts the C-claim).
    fn matmul_composes<F, P>(pcs: &P, la: usize, lk: usize, lb: usize, tamper: bool) -> bool
    where
        F: PrimeField,
        P: MultilinearPcs<F>,
    {
        let mut rng = test_rng();
        let (a_rows, k, b_cols) = (1usize << la, 1usize << lk, 1usize << lb);
        let a: Vec<F> = (0..a_rows * k).map(|_| F::rand(&mut rng)).collect();
        let b: Vec<F> = (0..k * b_cols).map(|_| F::rand(&mut rng)).collect();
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
        let r_i: Vec<F> = (0..la).map(|_| F::rand(&mut rng)).collect();
        let r_j: Vec<F> = (0..lb).map(|_| F::rand(&mut rng)).collect();
        let c_point: Vec<F> = r_j.iter().chain(&r_i).copied().collect();
        let mut c_value = DenseMultilinearExtension::from_evaluations_slice(la + lb, &c).evaluate(&c_point);
        if tamper {
            c_value += F::one();
        }

        let eq_row = eq_weights(&r_i);
        let eq_bcol = eq_weights(&r_j);
        let f: Vec<F> =
            (0..k).map(|kk| (0..a_rows).fold(F::zero(), |s, i| s + eq_row[i] * a[i * k + kk])).collect();
        let g: Vec<F> = (0..k)
            .map(|kk| (0..b_cols).fold(F::zero(), |s, j| s + eq_bcol[j] * b[kk * b_cols + j]))
            .collect();
        let f_mle = DenseMultilinearExtension::from_evaluations_vec(lk, f);
        let g_mle = DenseMultilinearExtension::from_evaluations_vec(lk, g);

        // commit weight B once (n_vars = lk + lb).
        let (prover, commitment) = pcs.commit(&b, lk + lb);

        let mut pt = Transcript::new(b"pcs-trait-matmul");
        pcs.absorb_commitment(&commitment, &mut pt); // bind B before challenges
        let (sum, sc_proof, k_point, a_final, b_final) = sumcheck::prove(&f_mle, &g_mle, &mut pt);
        if !tamper {
            assert_eq!(sum, c_value);
        }
        let b_point: Vec<F> = r_j.iter().chain(&k_point).copied().collect();
        let (b_val, b_proof) = pcs.open(&prover, &b_point, &mut pt);
        assert_eq!(b_val, b_final, "PCS eval must equal sumcheck b_final");
        let _a_claim = (k_point, a_final);

        let mut vt = Transcript::new(b"pcs-trait-matmul");
        pcs.absorb_commitment(&commitment, &mut vt);
        let (k_point_v, expected) = match sumcheck::verify(c_value, lk, &sc_proof, &mut vt) {
            Ok(x) => x,
            Err(_) => return false,
        };
        if expected != a_final * b_final {
            return false;
        }
        let b_point_v: Vec<F> = r_j.iter().chain(&k_point_v).copied().collect();
        pcs.verify(&commitment, &b_point_v, b_final, &b_proof, lk + lb, &mut vt)
    }

    #[test]
    fn ligero_multilinear_roundtrip_and_tamper() {
        let pcs = LigeroPcs { queries: 40 };
        let mut rng = test_rng();
        let n_vars = 8;
        let evals: Vec<Fr> = (0..1 << n_vars).map(|_| Fr::rand(&mut rng)).collect();
        let point: Vec<Fr> = (0..n_vars).map(|_| Fr::rand(&mut rng)).collect();
        let direct = DenseMultilinearExtension::from_evaluations_slice(n_vars, &evals).evaluate(&point);

        let (prover, commitment) = pcs.commit(&evals, n_vars);
        let mut pt = Transcript::new(b"ligero-rt");
        let (value, proof) = pcs.open(&prover, &point, &mut pt);
        assert_eq!(value, direct, "Ligero open value == direct MLE eval");
        let mut vt = Transcript::new(b"ligero-rt");
        assert!(pcs.verify(&commitment, &point, value, &proof, n_vars, &mut vt));
        // tampered value rejected.
        let mut vt2 = Transcript::new(b"ligero-rt");
        assert!(!pcs.verify(&commitment, &point, value + Fr::from(1u64), &proof, n_vars, &mut vt2));
    }

    /// THE HYRAX TWIN OF `ligero_multilinear_roundtrip_and_tamper`, and it did not
    /// exist. Tier 2 of the mutation sweep, 2026-08-05:
    ///
    /// ```text
    /// src/hash_pcs.rs:1110:9: replace <impl MultilinearPcs<..> for HyraxPcs<G>>::verify -> bool with true
    /// src/hash_pcs.rs:1096:9: replace <impl MultilinearPcs<..> for HyraxPcs<G>>::absorb_commitment with ()
    /// ```
    ///
    /// Both survived the whole suite, and the reason is worth writing down because
    /// it is not "nobody tested Hyrax" — `chained_matmul_verifies_under_ligero_and_hyrax`
    /// DOES assert `!matmul_composes(&hyrax, .., tamper = true)`. But that harness
    /// tampers with `c_value`, and a tampered `c_value` is refused by
    /// `sumcheck::verify` (or by `expected != a_final * b_final`) and RETURNS EARLY
    /// — control never reaches the `pcs.verify` on the last line. So the tamper arm
    /// exercised the sumcheck, not the commitment scheme, and
    /// `HyraxPcs::verify -> true` was invisible: on the honest path it returns true
    /// anyway. The Ligero side is covered only because
    /// `ligero_multilinear_roundtrip_and_tamper` calls `pcs.verify` DIRECTLY with a
    /// bad value. Hyrax had no such arm. A negative assertion that is reached
    /// through a different check is not a gate on this one (`GATE_DISCIPLINE.md`).
    ///
    /// ARM 1 hands `verify` a value that is off by one, directly.
    /// ARM 2 pins the transcript binding: two DIFFERENT commitments must yield
    /// different challenges, which `absorb_commitment -> ()` cannot do. Deleting
    /// the absorb is otherwise self-cancelling — prover and verifier both stop
    /// absorbing, the transcripts stay in lockstep, and everything still verifies.
    /// That is `cancellation is not safety` in its exact form.
    #[test]
    fn hyrax_verify_and_its_transcript_binding_are_gated() {
        use ark_bn254::G1Projective;
        use ark_std::test_rng;
        let mut rng = test_rng();
        let n_vars = 6usize;
        let pcs = HyraxPcs::<G1Projective> { params: pcs::setup(n_vars / 2, &mut rng) };
        let evals: Vec<Fr> = (0..1usize << n_vars).map(|_| Fr::rand(&mut rng)).collect();
        let point: Vec<Fr> = (0..n_vars).map(|_| Fr::rand(&mut rng)).collect();
        let (prover, commitment) = MultilinearPcs::<Fr>::commit(&pcs, &evals, n_vars);

        let mut pt = Transcript::new(b"hyrax-rt");
        let (value, proof) = MultilinearPcs::<Fr>::open(&pcs, &prover, &point, &mut pt);
        assert_eq!(
            value,
            DenseMultilinearExtension::from_evaluations_slice(n_vars, &evals).evaluate(&point),
            "Hyrax open value == direct MLE eval"
        );

        // ---- ARM 1: the honest opening verifies, a tampered value does NOT ----
        let mut vt = Transcript::new(b"hyrax-rt");
        assert!(
            MultilinearPcs::<Fr>::verify(&pcs, &commitment, &point, value, &proof, n_vars, &mut vt),
            "honest Hyrax opening must verify — otherwise the tamper below is vacuous"
        );
        let mut vt2 = Transcript::new(b"hyrax-rt");
        assert!(
            !MultilinearPcs::<Fr>::verify(
                &pcs,
                &commitment,
                &point,
                value + Fr::from(1u64),
                &proof,
                n_vars,
                &mut vt2
            ),
            "BREAK: Hyrax accepted an opening for a value it did not commit to"
        );

        // ---- ARM 2: absorbing the commitment must MOVE the transcript ----
        let other: Vec<Fr> = (0..1usize << n_vars).map(|_| Fr::rand(&mut rng)).collect();
        let (_, commitment2) = MultilinearPcs::<Fr>::commit(&pcs, &other, n_vars);
        let chal = |c: &<HyraxPcs<G1Projective> as MultilinearPcs<Fr>>::Commitment| {
            let mut t = Transcript::new(b"hyrax-bind");
            MultilinearPcs::<Fr>::absorb_commitment(&pcs, c, &mut t);
            t.challenge_field_element::<Fr>()
        };
        assert_ne!(
            chal(&commitment),
            chal(&commitment2),
            "BREAK: two different Hyrax commitments produced the same challenge — the \
             commitment is not bound into the transcript, so Fiat-Shamir is not binding it"
        );
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    #[test]
    fn gpu_commit_matches_cpu_and_opens() {
        // The GPU commit must yield the same root as the CPU commit, and its
        // open-ready state must open correctly (base + extension points).
        use crate::sumcheck_ext::eval_base_at_ext;
        let pcs = LigeroPcs { queries: 40 };
        let mut rng = test_rng();
        let n_vars = 12;
        let evals: Vec<Goldilocks> = (0..1 << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();

        let (_cp, cpu_c) = MultilinearPcs::<Goldilocks>::commit(&pcs, &evals, n_vars);
        let (gp, gpu_c) = pcs.commit_gpu(&evals, n_vars, false);
        assert_eq!(cpu_c.root, gpu_c.root, "GPU commit root must match CPU commit root");

        // base open from GPU-built state
        let point: Vec<Goldilocks> = (0..n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let mut pt = Transcript::new(b"gpu-open");
        let (val, proof) = pcs.open(&gp, &point, &mut pt);
        let mut vt = Transcript::new(b"gpu-open");
        assert!(pcs.verify(&gpu_c, &point, val, &proof, n_vars, &mut vt));

        // extension open from GPU-built state
        let epoint: Vec<Ext> =
            (0..n_vars).map(|_| crate::test_ext::ext_draw(|| Goldilocks::rand(&mut rng))).collect();
        let mut et = Transcript::new(b"gpu-open-ext");
        let (eval, eproof) = pcs.open_ext(&gp, &epoint, &mut et);
        assert_eq!(eval, eval_base_at_ext(&evals, &epoint), "ext open value == true MLE");
        let mut evt = Transcript::new(b"gpu-open-ext");
        assert!(pcs.verify_ext(&gpu_c, &epoint, eval, &eproof, n_vars, &mut evt));
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    #[test]
    fn gpu_hiding_commit_matches_cpu_with_a_seeded_pad() {
        // A seeded pad is the only way two hiding commits can share a root.
        let pcs = LigeroPcs { queries: zkml_reduction::committed_wide_exp::QUERIES };
        let dir = std::env::temp_dir().join(format!("zkml-gpu-pad-gate-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let seed = dir.join("gate.seed");
        std::fs::write(&seed, b"gpu hiding commit gate").unwrap();
        crate::hide_seed::tests::set_seeds(Some(&seed));
        let count = |k: &str| {
            crate::gpu_dispatch::snapshot().into_iter().find(|(s, _)| *s == k).map(|(_, c)| c).unwrap_or_default()
        };
        let mut rng = test_rng();
        for n_vars in [13usize, 21] {
            let evals: Vec<Goldilocks> = (0..1 << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
            let pad_cols = zkml_reduction::hash_pcs::pad_len(n_vars, pcs.queries, true);
            assert!(pad_cols > 0, "n_vars {n_vars}: the gate needs a real pad");
            let (cp, cc) =
                MultilinearPcs::<Goldilocks>::commit_owned_with_pad(&pcs, evals.clone(), n_vars, Some(pad_cols));
            let before = count("commit.gpu.encode");
            let (gp, gc) = commit_owned_maybe_gpu(&pcs, evals.clone(), n_vars, true, true);
            let mid = count("commit.gpu.encode");
            assert!(mid.device > before.device, "n_vars {n_vars}: the device never fired: {mid:?}");
            census::force_device_err(true);
            let (fp, fc) = commit_owned_maybe_gpu(&pcs, evals.clone(), n_vars, true, true);
            census::force_device_err(false);
            let after = count("commit.gpu.encode");
            assert!(after.launch_failed > mid.launch_failed, "n_vars {n_vars}: no forced failure: {after:?}");
            for (tag, p, c) in [("device", &gp, &gc), ("fallback", &fp, &fc)] {
                assert_eq!(c.root, cc.root, "{tag} root, n_vars {n_vars}");
                assert!(c.hide && cc.hide, "{tag} hide, n_vars {n_vars}");
                assert_eq!((p.pad_cols, p.registered), (cp.pad_cols, cp.registered), "{tag}, n_vars {n_vars}");
                assert!(p.registered, "{tag}: a seeded pad must read as registered");
                assert_eq!(p.pad, cp.pad, "{tag} pad, n_vars {n_vars}");
                assert_eq!(p.msg, cp.msg, "{tag} msg, n_vars {n_vars}");
                assert_eq!(p.levels, cp.levels, "{tag} levels, n_vars {n_vars}");
                assert_eq!(p.encoded_col.len(), cp.encoded_col.len(), "{tag}, n_vars {n_vars}");
                let first = p.encoded_col.iter().zip(&cp.encoded_col).position(|(a, b)| a != b);
                assert_eq!(first, None, "{tag} codeword differs at this column-major index, n_vars {n_vars}");
                assert!(p.gpu_msg.is_none(), "{tag}: a data column must not register");
            }
        }
        crate::hide_seed::tests::set_seeds(None);
        let _ = std::fs::remove_dir_all(&dir);
        // The open T=40 shape of the cast columns, through the same entry.
        let pcs = LigeroPcs { queries: zkml_reduction::committed_cast_lean::QUERIES };
        for n_vars in [12usize, 18] {
            let evals: Vec<Goldilocks> = (0..1 << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
            let (cp, cc) = MultilinearPcs::<Goldilocks>::commit(&pcs, &evals, n_vars);
            let (gp, gc) = commit_owned_maybe_gpu(&pcs, evals.clone(), n_vars, false, true);
            assert_eq!((gc.root, gc.hide), (cc.root, cc.hide), "open root, n_vars {n_vars}");
            assert_eq!((gp.pad_cols, &gp.levels), (cp.pad_cols, &cp.levels), "open, n_vars {n_vars}");
            let first = gp.encoded_col.iter().zip(&cp.encoded_col).position(|(a, b)| a != b);
            assert_eq!(first, None, "open codeword differs at this index, n_vars {n_vars}");
        }
    }

    #[test]
    fn ligero_extension_open_roundtrip_and_tamper() {
        // Commit a BASE (Goldilocks) poly, open at a GF(p²) point, check the
        // opened value equals the true extension MLE evaluation.
        use crate::sumcheck_ext::eval_base_at_ext;
        let pcs = LigeroPcs { queries: 40 };
        let mut rng = test_rng();
        let n_vars = 8;
        let evals: Vec<Goldilocks> = (0..1 << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let point: Vec<Ext> =
            (0..n_vars).map(|_| crate::test_ext::ext_draw(|| Goldilocks::rand(&mut rng))).collect();
        let direct = eval_base_at_ext(&evals, &point);

        let (prover, commitment) = MultilinearPcs::<Goldilocks>::commit(&pcs, &evals, n_vars);
        let mut pt = Transcript::new(b"ligero-ext-rt");
        let (value, proof) = pcs.open_ext(&prover, &point, &mut pt);
        assert_eq!(value, direct, "open_ext value == true GF(p²) MLE eval");
        assert!(point.iter().any(|c| !crate::goldilocks::ext_is_base(c)), "point genuinely in the extension");

        let mut vt = Transcript::new(b"ligero-ext-rt");
        assert!(pcs.verify_ext(&commitment, &point, value, &proof, n_vars, &mut vt));
        // tampered value rejected.
        let mut vt2 = Transcript::new(b"ligero-ext-rt");
        assert!(!pcs.verify_ext(&commitment, &point, value + Ext::one(), &proof, n_vars, &mut vt2));
    }

    #[test]
    fn chained_matmul_verifies_under_ligero_and_hyrax() {
        // SAME generic sumcheck-based matmul argument, two PCS backends.
        let ligero = LigeroPcs { queries: 40 };
        assert!(matmul_composes::<Fr, _>(&ligero, 3, 6, 4, false), "ligero honest");
        assert!(!matmul_composes::<Fr, _>(&ligero, 3, 6, 4, true), "ligero tampered");

        let mut rng = test_rng();
        // Hyrax params must cover n_col = ceil((lk+lb)/2) generators.
        let hyrax = HyraxPcs::<G1Projective> { params: pcs::setup(6, &mut rng) };
        assert!(matmul_composes::<Fr, _>(&hyrax, 3, 6, 4, false), "hyrax honest");
        assert!(!matmul_composes::<Fr, _>(&hyrax, 3, 6, 4, true), "hyrax tampered");
    }

    // =======================================================================
    // CHANNEL C — THE QUERIED-COLUMN ACCUMULATION ATTACK, EXECUTED.
    //
    // `HIDING_PCS_SPIKE.md` §2.3 claims that an observer who collects enough
    // HONEST proofs against ONE deterministic weight commitment recovers the
    // committed tensor BIT-EXACTLY, by linear algebra alone. Issue #28 is that
    // claim; this block executes it against the production commit/open/verify
    // path and asserts bit-equality.
    //
    // Ported from the unmerged branch `column-extraction-attack` (17adcb0),
    // which was written at `T = 40` and the BALANCED split `lc = n_vars / 2`.
    // Neither holds any more: `T` is 241 and `lc` comes from `lc_split`, so
    // every proof count on that branch — including the quoted `568` — is
    // stale. `channel_c_proof_counts_at_the_deployed_shapes` re-derives them.
    //
    // Everything load-bearing is the PRODUCTION path:
    //
    //   * commitment: `<LigeroPcs as MultilinearPcs<Goldilocks>>::commit`;
    //   * opening:    `MultilinearPcsProve::open_ext`, the shape every weight
    //                 open in the resident sound prover produces;
    //   * queries:    drawn INSIDE `open_ext` by the real `challenge_index`,
    //                 never re-rolled here — the attacker only READS
    //                 `proof.cols()`;
    //   * `T`:        `LigeroPcs::shipped()`, i.e. `MIN_PCS_QUERIES`;
    //   * every opening is checked by the real `verify_ext` before the attacker
    //     is allowed to look at it, so the attack consumes only HONEST,
    //     ACCEPTED proofs.
    //
    // The only thing modelled rather than run is the UPSTREAM of the
    // transcript: a distinct inference is emulated by a distinct transcript
    // prefix and a distinct (random) opening point, which is exactly what a
    // distinct prompt produces at the weight-open site.
    // `channel_c_fresh_queries_against_one_deterministic_commitment` pins the
    // two properties that emulation depends on.
    // =======================================================================

    /// One "inference" against an already-committed weight: a fresh transcript
    /// prefix and a fresh opening point, opened through the real prover path
    /// and ACCEPTED by the real verifier. Returns what an observer of the wire
    /// sees: the `T` (position, column) pairs.
    fn one_honest_proof(
        pcs: &LigeroPcs,
        st: &LigeroProverState<Goldilocks>,
        c: &LigeroCommitment,
        n_vars: usize,
        seed: u64,
    ) -> Vec<(usize, Vec<Goldilocks>)> {
        one_honest_proof_strict(pcs, st, c, n_vars, seed, true)
    }

    /// [`one_honest_proof`], optionally WITHOUT demanding that the auditor accept.
    ///
    /// `strict = true` is the attack's own discipline: an observer is only ever
    /// handed proofs a real verifier accepted, so a leak measured that way is a
    /// leak from honest traffic. The MITIGATION arm relaxes it, and only it: to
    /// measure the pad's effect on the solve at a width whose `O(m_cols³)` Gauss
    /// finishes, the pad has to be forced below the floor where `pad_len` would
    /// supply one, so the verifier derives `pad = 0` and refuses on `v.len()`.
    /// Relaxing makes the attacker STRICTLY STRONGER — it gets proofs an auditor
    /// might reject — so a stronger attacker still failing to recover is a
    /// stronger result, not a weaker one.
    fn one_honest_proof_strict(
        pcs: &LigeroPcs,
        st: &LigeroProverState<Goldilocks>,
        c: &LigeroCommitment,
        n_vars: usize,
        seed: u64,
        strict: bool,
    ) -> Vec<(usize, Vec<Goldilocks>)> {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        let mut rng = StdRng::seed_from_u64(seed);
        // A different prompt drives the sumcheck spine to a different reduced
        // point; that is the only thing the weight open sees of the input.
        let point: Vec<Ext> = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();

        let mut pt = Transcript::new(b"inference");
        pt.absorb_bytes(&seed.to_le_bytes());
        let (value, proof) = pcs.open_ext(st, &point, &mut pt);

        // The attacker is only ever handed proofs the auditor ACCEPTS.
        let mut vt = Transcript::new(b"inference");
        vt.absorb_bytes(&seed.to_le_bytes());
        assert!(
            !strict || pcs.verify_ext(c, &point, value, &proof, n_vars, &mut vt),
            "fixture is not an honest proof: verify_ext refused it"
        );
        assert_eq!(proof.cols().len(), pcs.queries, "T columns expected");

        proof.cols().iter().map(|(jq, col, _path)| (*jq, col.clone())).collect()
    }

    /// Solve `V · c = y` for every right-hand column at once, `V` Vandermonde
    /// in `xs`. Plain Gaussian elimination on the augmented matrix.
    ///
    // ponytail: O(m³) Gauss; a Vandermonde-specific solver is O(m²) and is what
    // a real adversary would use at production width. Swap it in only if this
    // ever has to run at `n_vars = 28`.
    fn solve_vandermonde(xs: &[Goldilocks], rhs: &[Vec<Goldilocks>]) -> Vec<Vec<Goldilocks>> {
        use ark_ff::Field;
        let m = xs.len();
        let w = rhs.len(); // number of right-hand sides (= m_rows)
                           // aug[k] = [ x_k^0 .. x_k^(m-1) | y_0[k] .. y_{w-1}[k] ]
        let mut aug: Vec<Vec<Goldilocks>> = (0..m)
            .map(|k| {
                let mut row = Vec::with_capacity(m + w);
                let mut p = Goldilocks::from(1u64);
                for _ in 0..m {
                    row.push(p);
                    p *= xs[k];
                }
                for r in rhs.iter() {
                    row.push(r[k]);
                }
                row
            })
            .collect();

        for col in 0..m {
            let piv = (col..m).find(|&r| !aug[r][col].is_zero()).expect("Vandermonde is singular");
            aug.swap(col, piv);
            let inv = aug[col][col].inverse().unwrap();
            for x in aug[col][col..].iter_mut() {
                *x *= inv;
            }
            let pivrow = aug[col].clone();
            for (r, row) in aug.iter_mut().enumerate() {
                if r == col {
                    continue;
                }
                let f = row[col];
                if f.is_zero() {
                    continue;
                }
                for j in col..(m + w) {
                    let t = pivrow[j] * f;
                    row[j] -= t;
                }
            }
        }
        // Row k of the reduced system gives coefficient k of every RHS.
        (0..w).map(|s| (0..m).map(|k| aug[k][m + s]).collect()).collect()
    }

    /// **THE ATTACK.** Watch honest proofs go by, collect `unknowns` distinct
    /// codeword positions, solve for the message rows, and report whether the
    /// committed tensor came back BIT-EXACTLY.
    ///
    /// `lc` comes from the PRODUCTION [`lc_split`], not from `n_vars / 2` —
    /// that is the single largest difference from the branch this is ported
    /// from, and it is what moves every proof count.
    ///
    /// Two knobs, both there to run the attack against the MITIGATION as well
    /// as against the pre-fix design:
    ///
    /// * `unknowns` — how many positions to gather. `m_cols` is what determines
    ///   an unpadded row; a hiding row needs `m_cols + pad`.
    /// * `fresh_commit` — re-commit before every proof. Irrelevant without a
    ///   pad (the commitment is a deterministic function of the message, so the
    ///   codeword is identical), and it is the WHOLE mitigation with one.
    /// [`extract_generic`] with the hiding pad FORCED to `pad`, bypassing
    /// `pad_len`'s "no pad below the protocol floor" policy. The attack's Gauss
    /// is `O(m_cols³)` and the shipped `T` forces `m_cols >= 8192`, so the pad's
    /// effect on the solve has to be measured at a unit-test width; the pad's
    /// width at the SHIPPED shape is asserted separately, in part (1) of
    /// `channel_c_a_fresh_pad_breaks_the_accumulation`.
    fn extract_generic_padded(
        n_vars: usize,
        queries: usize,
        seed0: u64,
        unknowns: usize,
        pad: usize,
    ) -> (usize, bool) {
        extract_generic_inner(n_vars, queries, seed0, unknowns, false, Some(pad))
    }

    fn extract_generic(
        n_vars: usize,
        queries: usize,
        seed0: u64,
        unknowns: usize,
        fresh_commit: bool,
    ) -> (usize, bool) {
        extract_generic_inner(n_vars, queries, seed0, unknowns, fresh_commit, None)
    }

    fn extract_generic_inner(
        n_vars: usize,
        queries: usize,
        seed0: u64,
        unknowns: usize,
        fresh_commit: bool,
        pad_override: Option<usize>,
    ) -> (usize, bool) {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        use std::collections::BTreeMap;
        let lc = lc_split(n_vars, queries);
        let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
        let n_enc = 2 * m_cols;
        assert!(unknowns <= n_enc);

        // The "weights": a known tensor, committed ONCE and reused — the
        // deployment shape the repo's own amortization convention prescribes
        // ("weights are committed once and reused for every inference").
        let mut rng = StdRng::seed_from_u64(0xC0FFEEu64 ^ seed0);
        let weights: Vec<Goldilocks> =
            (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();

        let pcs = LigeroPcs { queries };
        let commit = || match pad_override {
            Some(pad) => <LigeroPcs as MultilinearPcs<Goldilocks>>::commit_with_pad(
                &pcs, &weights, n_vars, pad,
            ),
            None => <LigeroPcs as MultilinearPcs<Goldilocks>>::commit(&pcs, &weights, n_vars),
        };
        let mut held = commit();
        // THE ATTACK HARNESS MODELS A REUSED COMMITMENT — that is the attack. The
        // `k = 1` rule (`LigeroProverState::charge_open`) exists to forbid exactly
        // this on a proving path, so it has to be opted out of here or the attack
        // cannot be executed at all.
        held.0.exempt_from_k_rule();

        // What the observer accumulates: codeword position -> that whole column.
        let mut seen: BTreeMap<usize, Vec<Goldilocks>> = BTreeMap::new();
        let mut proofs = 0usize;
        while seen.len() < unknowns {
            if fresh_commit && proofs > 0 {
                held = commit();
                held.0.exempt_from_k_rule();
            }
            let s = seed0.wrapping_mul(1_000_003).wrapping_add(proofs as u64);
            for (jq, col) in
                one_honest_proof_strict(&pcs, &held.0, &held.1, n_vars, s, pad_override.is_none())
            {
                // PREMISE OF THE PRE-FIX ATTACK: the commitment is deterministic
                // and reused, so the SAME position always yields the SAME column
                // across proofs. `channel_c_a_fresh_pad_breaks_the_accumulation`
                // is where this is asserted to FAIL after the mitigation; here it
                // is just overwritten, so a broken premise shows up as a failed
                // recovery rather than a panic.
                seen.insert(jq, col);
            }
            proofs += 1;
            assert!(proofs < 10_000, "runaway");
        }

        // Solve. Codeword position `j` is the evaluation at the domain element
        // `g^j` (`rs_encode` = FFT of the zero-padded message in natural order,
        // pinned by `channel_c_the_code_is_rate_half_coefficient_form`).
        let domain = Radix2EvaluationDomain::<Goldilocks>::new(n_enc).unwrap();
        let idx: Vec<usize> = seen.keys().copied().take(unknowns).collect();
        let xs: Vec<Goldilocks> = idx.iter().map(|&j| domain.element(j)).collect();
        // rhs[i][k] = row i's codeword value at position idx[k].
        let rhs: Vec<Vec<Goldilocks>> =
            (0..m_rows).map(|i| idx.iter().map(|&j| seen[&j][i]).collect()).collect();
        let recovered = solve_vandermonde(&xs, &rhs);

        // BIT-EQUALITY against the original tensor. Only the first `m_cols`
        // coefficients of a row are weights; anything past them is pad.
        let exact = (0..m_rows)
            .all(|i| recovered[i][..m_cols] == weights[i * m_cols..(i + 1) * m_cols]);
        (proofs, exact)
    }

    /// [`extract_generic`] in its pre-fix form: one reused commitment, `m_cols`
    /// positions, and the recovery MUST be bit-exact.
    fn extract(n_vars: usize, queries: usize, seed0: u64) -> (usize, usize) {
        let m_cols = 1usize << lc_split(n_vars, queries);
        let (proofs, exact) = extract_generic(n_vars, queries, seed0, m_cols, false);
        assert!(exact, "recovery is not bit-exact");
        (proofs, m_cols)
    }

    /// Coupon collector: expected proofs to see `m_cols` distinct positions out
    /// of `n_enc`, at `T` uniform draws WITH REPLACEMENT per proof.
    fn predicted_proofs(n_enc: usize, m_cols: usize, queries: usize) -> f64 {
        let n = n_enc as f64;
        (n * (n / (n - m_cols as f64)).ln()) / queries as f64
    }

    /// **The two premises the attack rests on**, pinned separately so that a
    /// mitigation which breaks either one is visible here first.
    ///
    /// 1. two inferences against the SAME commitment draw DIFFERENT query sets,
    ///    so revealed positions accumulate;
    /// 2. the query set is a deterministic function of the transcript, i.e. it
    ///    carries no per-proof entropy that could accidentally be a defence.
    #[test]
    fn channel_c_fresh_queries_against_one_deterministic_commitment() {
        // THE ATTACK IS AGAINST THE UNPADDED PROTOCOL — that is the point of it,
        // and an unpadded commitment is what `commit` gives when no pad is asked
        // for.
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        let n_vars = 10usize;
        let pcs = LigeroPcs::shipped();
        let mut rng = StdRng::seed_from_u64(7);
        let weights: Vec<Goldilocks> =
            (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let (st, c) = <LigeroPcs as MultilinearPcs<Goldilocks>>::commit(&pcs, &weights, n_vars);
        let qs = |seed| -> Vec<usize> {
            one_honest_proof(&pcs, &st, &c, n_vars, seed).iter().map(|(j, _)| *j).collect()
        };
        let a = qs(1);
        assert_ne!(a, qs(2), "two inferences drew the same query set — positions would not accumulate");
        assert_eq!(a, qs(1), "the query set is not a deterministic function of the transcript");

        // The commitment carries no salt: committing the same tensor twice
        // gives the same root, so RE-COMMITTING PER PROOF does not reset the
        // attacker's set. This is the sentence in #28 that rules out the cheap
        // non-fix.
        let (_, c2) = <LigeroPcs as MultilinearPcs<Goldilocks>>::commit(&pcs, &weights, n_vars);
        assert_eq!(c.root, c2.root, "commitment is randomized — the attack would need re-costing");
    }

    /// The RS code is non-systematic COEFFICIENT form at rate 1/2 — which is
    /// what makes `m_cols` positions sufficient to determine a row, and what
    /// makes the zero-pad half of the coefficient space the place a mitigation
    /// can put randomness.
    #[test]
    fn channel_c_the_code_is_rate_half_coefficient_form() {
        // THE ATTACK IS AGAINST THE UNPADDED PROTOCOL — that is the point of it,
        // and an unpadded commitment is what `commit` gives when no pad is asked
        // for.
        use ark_ff::Zero;
        let msg: Vec<Goldilocks> = (0..8u64).map(Goldilocks::from).collect();
        let enc = rs_encode(&msg);
        assert_eq!(enc.len(), 2 * msg.len(), "rate is not 1/2");
        let domain = Radix2EvaluationDomain::<Goldilocks>::new(enc.len()).unwrap();
        for (j, e) in enc.iter().enumerate() {
            let x = domain.element(j);
            let mut acc = Goldilocks::zero();
            for &cf in msg.iter().rev() {
                acc = acc * x + cf;
            }
            assert_eq!(acc, *e, "position {j} is not the coefficient-poly evaluation");
        }
        // Non-systematic: the message does not appear verbatim in the codeword.
        assert_ne!(&enc[..msg.len()], &msg[..]);
    }

    /// **CHANNEL C, EXECUTED, AT THE SHIPPED `T`.** Bit-exact recovery of the
    /// whole committed tensor from honest, verifier-accepted proofs.
    ///
    /// CI-sized on purpose: the attacker's linear algebra is `O(m_cols³)` and
    /// `lc_split` at `T = 241` makes `m_cols` LARGER than the old balanced
    /// split did, so the production widths are minutes-to-hours of Gauss. The
    /// PROOF COUNT — the thing the defender cares about — is shape arithmetic
    /// and is re-derived at production width in
    /// `channel_c_proof_counts_at_the_deployed_shapes`.
    #[test]
    fn channel_c_recovers_the_committed_tensor_bit_exactly() {
        // THE ATTACK IS AGAINST THE UNPADDED PROTOCOL — that is the point of it,
        // and an unpadded commitment is what `commit` gives when no pad is asked
        // for.
        let t = LigeroPcs::shipped().queries;
        for n_vars in [10usize, 12] {
            let (proofs, m_cols) = extract(n_vars, t, 1);
            let pred = predicted_proofs(2 * m_cols, m_cols, t);
            println!(
                "[M] channel C: n_vars={n_vars} T={t} m_cols={m_cols}: BIT-EXACT recovery \
                 in {proofs} honest proofs (coupon-collector predicts {pred:.1})"
            );
            assert!(
                (proofs as f64) < 3.0 * pred.max(1.0),
                "measured {proofs} is nowhere near the predicted {pred:.1}"
            );
        }
    }

    /// The measured proof count against the coupon-collector model, over
    /// several seeds — this is what licenses using the model (rather than a
    /// run) for the production widths.
    #[test]
    fn channel_c_proof_counts_track_the_coupon_collector_model() {
        // THE ATTACK IS AGAINST THE UNPADDED PROTOCOL — that is the point of it,
        // and an unpadded commitment is what `commit` gives when no pad is asked
        // for.
        // A SMALL `T` here, deliberately: at the shipped `T = 241` the CI-sized
        // shapes fall in one or two proofs, which cannot distinguish a coupon
        // collector from anything else. `T` is a test parameter here, not a
        // shipped promise; the shipped-`T` run is the test above.
        for (n_vars, t) in [(12usize, 8usize), (14, 16)] {
            let m_cols = 1usize << lc_split(n_vars, t);
            let pred = predicted_proofs(2 * m_cols, m_cols, t);
            let runs: Vec<usize> = (1..=5u64).map(|s| extract(n_vars, t, s).0).collect();
            let mean = runs.iter().sum::<usize>() as f64 / runs.len() as f64;
            println!("[M] n_vars={n_vars} T={t}: proofs {runs:?} mean {mean:.1}, predicted {pred:.1}");
            assert!(mean >= pred * 0.5 && mean <= pred * 2.5 + 1.0, "mean {mean} vs predicted {pred}");
        }
    }

    /// **THE DEPLOYED-PARAMETER PROOF COUNTS — and `568` IS NOT ONE OF THEM.**
    ///
    /// `HIDING_PCS_SPIKE.md` §2.3's table, and every restatement of it
    /// (`FORWARD_ONLY.md:557,700`, `STATUS.md:1240`, `DISCHARGE_FLOOR.md:490`,
    /// issue #28), was computed at `T = 40` and the BALANCED split
    /// `lc = n_vars / 2`. Both are gone: `T` is
    /// [`MIN_PCS_QUERIES`](zkml_verifier::sound_inference::MIN_PCS_QUERIES)
    /// `= 241` since 2026-08-31, and [`lc_split`] chooses a COLUMN-HEAVY split
    /// that moves with `T`.
    ///
    /// Both effects push the same way and the second one dominates: raising `T`
    /// raises `m_cols` and `n_enc` FASTER, so the attacker needs MORE proofs than
    /// the retired table says at every shipped width. **This is not a
    /// mitigation** — it is a constant factor on an attack that still succeeds,
    /// and the only reason the counts have moved twice is that `T` has.
    ///
    /// `T = 342` and the pad-reserving [`lc_split`] make it 34 / 133 / 266 /
    /// 1063, against the 24 / 95 / 189 / 754 of `T = 241` and the 9 / 71 / 142 /
    /// 568 of the retired `T = 40` table. **34 honest proofs still take the
    /// attention projections.** What closes it is [`pad_len`], not `T`.
    ///
    /// Counted against the UNPADDED protocol on purpose: this is the attack the
    /// pad exists to stop,
    /// so it has to be measured in the world where the pad is absent.
    #[test]
    fn channel_c_proof_counts_at_the_deployed_shapes() {
        let t = LigeroPcs::shipped().queries;
        assert_eq!(t, 342, "the table below is derived at T = 342");
        // (name, n_vars, the RETIRED T=40 / lc=n/2 count, the count NOW)
        let shapes = [
            ("attn per-head slice", 17usize, 9usize, 34usize),
            ("fused Wq/Wo", 22, 71, 133),
            ("MLP gate/up/down", 24, 142, 266),
            ("unembedding", 28, 568, 1063),
        ];
        for (name, n_vars, retired, now) in shapes {
            let lc = lc_split(n_vars, t);
            let (m_cols, n_enc) = (1usize << lc, 2usize << lc);
            let pred = predicted_proofs(n_enc, m_cols, t);
            println!(
                "[M] {name:20} n_vars={n_vars:2} lc={lc:2} m_cols={m_cols:6} m_rows={:5} \
                 n_enc={n_enc:6} -> {:.1} proofs (retired table said {retired})",
                1usize << (n_vars - lc),
                pred
            );
            assert_eq!(pred.ceil() as usize, now, "{name}: deployed proof count moved");
            // The retired figure is not merely imprecise, it is the wrong shape.
            assert_ne!(now, retired, "{name}");
        }
    }

    /// The same attack at a width where the recovered tensor is 2^16 elements —
    /// large enough that nobody can call the CI shapes a toy, small enough that
    /// the `O(m_cols³)` Gauss finishes. `#[ignore]` on runtime alone.
    ///
    /// Run with
    /// `cargo test --release -p zkml-proto --lib hash_pcs -- --ignored --nocapture`.
    // -----------------------------------------------------------------------
    // THE MITIGATION (issue #28 phase 2). The per-commitment hiding pad.
    // -----------------------------------------------------------------------

    /// The padded encoder is the reference DFT of the padded message.
    ///
    /// `RsEncoder::encode_into_padded` folds the pad into the existing pair of
    /// size-`m` NTTs with one add and one subtract per coefficient rather than
    /// growing the transform, and that identity is the whole reason the
    /// mitigation does not move `setup.commit`. It is exactly the kind of
    /// hand-derived butterfly `MUTATION_LEDGER` says this file has no gate for,
    /// so it gets one: against `rs_encode_to`, which is ark's `fft` and shares
    /// no code with it.
    ///
    /// Also pins the compatibility direction: an EMPTY pad must reproduce
    /// `encode_into` byte for byte, which is what makes hiding-off bit-identical
    /// to the protocol before this change.
    #[test]
    fn the_padded_encoder_is_the_reference_dft_of_the_padded_message() {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        use zkml_reduction::hash_pcs::rs_encode_to;
        let mut rng = StdRng::seed_from_u64(11);
        for lm in [1usize, 3, 6, 9] {
            let m = 1usize << lm;
            let enc = RsEncoder::<Goldilocks>::new(m);
            let msg: Vec<Goldilocks> = (0..m).map(|_| Goldilocks::rand(&mut rng)).collect();
            for pad_len in [0usize, 1, m / 2, m] {
                let pad: Vec<Goldilocks> =
                    (0..pad_len).map(|_| Goldilocks::rand(&mut rng)).collect();
                let mut out = vec![Goldilocks::zero(); 2 * m];
                let mut scratch = vec![Goldilocks::zero(); enc.scratch_len()];
                enc.encode_into_padded(&msg, &pad, &mut out, &mut scratch);

                let mut full = msg.clone();
                full.extend_from_slice(&pad);
                assert_eq!(out, rs_encode_to(&full, 2 * m), "m={m} pad={pad_len}");

                if pad_len == 0 {
                    let mut plain = vec![Goldilocks::zero(); 2 * m];
                    enc.encode_into(&msg, &mut plain, &mut scratch);
                    assert_eq!(out, plain, "an empty pad is not the unpadded encode");
                }
            }
        }
    }

    /// **THE BATCHED COMMIT MUST PAD LIKE THE SINGLE ONE — rayon does not carry
    /// the thread-local.**
    ///
    /// `commit_many` maps `commit` over a `par_iter`, and the hiding pad width
    /// comes from `zkml_reduction::hash_pcs::pad_len`, which reads a THREAD-LOCAL
    /// override. A `par_iter` invoked from a non-pool thread runs every closure
    /// on POOL threads, and those have no override — so reading the width inside
    /// the map gives each batched weight commit the bare environment instead of
    /// what the caller asked for. Silently, because an unpadded commitment
    /// verifies perfectly against an unpadded verifier, and `commit_batch` is how
    /// every attention and MLP weight is committed. That is the whole checkpoint.
    ///
    /// **THE ARM HAS TO DISAGREE WITH THE ENVIRONMENT OR THIS GATE IS VACUOUS.**
    /// Written first with `set(true)`, it passed under the mutant — hiding is ON
    /// by default, so the workers' environment answer happened to equal the
    /// caller's override and the two code paths could not be told apart. The
    /// override must therefore be `false`, the one value the default is not.
    /// Verified by mutation: restoring the read into the `par_iter` body turns
    /// this red.
    ///
    /// Asserts on the pad WIDTH rather than on roots: `fresh_pad` draws OS
    /// entropy, so two padded commitments of one tensor never agree, which is the
    /// property and not a flake.
    #[test]
    fn the_batched_commit_pads_exactly_like_the_single_one() {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        let n_vars = 16usize;
        let pcs = LigeroPcs::shipped();
        let mut rng = StdRng::seed_from_u64(77);
        let a: Vec<Goldilocks> = (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let b: Vec<Goldilocks> = (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let polys = [&a[..], &b[..], &a[..], &b[..]];

        // ON. There is no default any more, so this arm is not "the default
        // works": `hide` is an argument and both values of it are asserted here.
        // That is the fix to the original of this gate, which set the value that
        // EQUALLED the default and so could not tell fixed from broken code.
        {
            let single = commit_hiding(&pcs, &a, n_vars, true).0;
            assert_eq!(
                single.pad_cols,
                zkml_reduction::hash_pcs::K_MAX_OPENINGS * pcs.queries,
                "the single commit is not K*T wide"
            );
            for (i, (st, _)) in
                MultilinearPcsProve::commit_many::<Goldilocks>(&pcs, &polys, n_vars, true)
                    .iter()
                    .enumerate()
            {
                assert_eq!(st.pad_cols, single.pad_cols, "batched commit {i} pad width differs");
            }
        }

        // OFF: the arm that BINDS. Every commitment in the batch must obey the
        // caller's argument, on whichever rayon worker runs it.
        {
            assert!(
                zkml_reduction::hash_pcs::pad_len(n_vars, pcs.queries, false) == 0,
                "pad_len disagrees with its own argument"
            );
            for (i, (st, _)) in
                MultilinearPcsProve::commit_many::<Goldilocks>(&pcs, &polys, n_vars, false)
                    .iter()
                    .enumerate()
            {
                assert_eq!(
                    st.pad_cols, 0,
                    "batched commit {i} was PADDED though the caller asked for no pad — the \
                     pad width is being read on a rayon worker, which cannot see the \
                     caller's override. The mirror of this on a proving path is every \
                     weight commitment coming out UNPADDED while the caller believes it \
                     has hiding."
                );
            }
        }
    }

    fn k_rule_gate_shape() -> (usize, LigeroPcs, Vec<Goldilocks>, Vec<Ext>) {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        // The SHIPPED `T`: `pad_len` declines to pad below the protocol floor, so
        // a unit-test `T` would make the rule under test inert.
        let n_vars = 16usize;
        let mut rng = StdRng::seed_from_u64(41);
        let evals = (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let point = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
        (n_vars, LigeroPcs::shipped(), evals, point)
    }

    /// **THE `k = 1` RULE IS ENFORCED, NOT ASSERTED IN PROSE.** A second opening
    /// of a HIDING commitment is a panic, because it spends the pad twice and
    /// re-opens the extraction channel. See
    /// [`LigeroProverState::charge_open`] for what happened the first time this
    /// was armed against the whole suite: 148 tests trip it, and the census max
    /// is `k = 5`.
    #[test]
    #[should_panic(expected = "past the 6 `K_MAX_OPENINGS` allows")]
    fn opening_a_hiding_commitment_past_k_is_refused() {
        use zkml_reduction::hash_pcs::K_MAX_OPENINGS;
        let (n_vars, pcs, evals, point) = k_rule_gate_shape();
        let (st, _c) = commit_hiding(&pcs, &evals, n_vars, true);
        assert!(st.pad_cols > 0, "no pad, so the rule under test is not even live");
        assert_eq!(
            st.pad_cols,
            K_MAX_OPENINGS * pcs.queries,
            "the pad is not K openings wide, so K openings would not be safe"
        );
        let mut t = Transcript::new(b"k-rule");
        // K openings are what the pad is sized for and must all be allowed...
        for _ in 0..K_MAX_OPENINGS {
            let _ = pcs.open_ext(&st, &point, &mut t);
        }
        let _ = pcs.open_ext(&st, &point, &mut t); // <- the one that leaks
    }

    /// The counterparts, so the gate above cannot pass for the wrong reason: an
    /// UNPADDED commitment gets the SAME budget and no more, and the harness
    /// exemption really does disarm it.
    ///
    /// **2026-09-21, `smax-pad-0917`:** this gate used to open an unpadded
    /// commitment `K + 2` times and call the silence a property — `charge_open`
    /// returned early on `pad_cols == 0`. It no longer does (see `charge_open`:
    /// an open commitment has NO budget, which is not an exemption), so the
    /// unpadded arm now spends exactly `K` and the REFUSAL past it is
    /// [`crate::redteam_acthide::the_budget_is_enforced_on_an_open_commitment_too`].
    /// Only the exemption is silent.
    #[test]
    fn the_k_rule_is_metered_without_a_pad_and_silent_under_the_exemption() {
        use zkml_reduction::hash_pcs::K_MAX_OPENINGS;
        let (n_vars, pcs, evals, point) = k_rule_gate_shape();
        {
            let (st, _c) = commit_hiding(&pcs, &evals, n_vars, false);
            assert_eq!(st.pad_cols, 0);
            let mut t = Transcript::new(b"k-off");
            for _ in 0..K_MAX_OPENINGS {
                let _ = pcs.open_ext(&st, &point, &mut t);
            }
            assert_eq!(
                st.opens.load(std::sync::atomic::Ordering::Relaxed),
                K_MAX_OPENINGS,
                "an OPEN commitment is metered by the same constant — the meter must have \
                 counted every one of these openings, or the budget is silent again"
            );
        }
        let (st, _c) = commit_hiding(&pcs, &evals, n_vars, true);
        st.exempt_from_k_rule();
        let mut t = Transcript::new(b"k-exempt");
        for _ in 0..K_MAX_OPENINGS + 2 {
            let _ = pcs.open_ext(&st, &point, &mut t);
        }
    }

    /// **HIDING OFF IS BIT-IDENTICAL TO THE PROTOCOL BEFORE THIS CHANGE.** Same
    /// root, same `v` length, same query set, same verdict. This is what lets
    /// the six Fiat–Shamir goldens stay pinned.
    #[test]
    fn hiding_off_changes_no_byte_of_a_commitment_or_an_opening() {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        let n_vars = 10usize;
        let pcs = LigeroPcs { queries: 12 };
        let mut rng = StdRng::seed_from_u64(3);
        let evals: Vec<Goldilocks> =
            (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let (st, c) = commit_hiding(&pcs, &evals, n_vars, false);
        assert_eq!(st.pad_cols, 0, "a pad appeared with hiding off");
        assert!(st.pad.is_empty());
        let point: Vec<Ext> = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
        let mut t = Transcript::new(b"hide-off");
        let (value, proof) = pcs.open_ext(&st, &point, &mut t);
        assert_eq!(proof.v().len(), 1usize << lc_split(n_vars, pcs.queries), "v grew");
        let mut vt = Transcript::new(b"hide-off");
        assert!(pcs.verify_ext(&c, &point, value, &proof, n_vars, &mut vt));
    }

    /// **THE MITIGATION, END TO END.** With the pad on, an honest opening still
    /// verifies, `v` carries the pad's row-combination, and the claimed value is
    /// unchanged by the pad — i.e. the pad is invisible to the multilinear.
    #[test]
    fn a_hiding_opening_still_verifies_and_the_value_is_unchanged() {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        use zkml_reduction::hash_pcs::hiding_pad_len;
        // The SHIPPED `T`: `pad_len` declines to pad a sub-floor parameter set,
        // so a unit-test `T` would make this test assert nothing.
        let n_vars = 16usize;
        let queries = LigeroPcs::shipped().queries;
        let mut rng = StdRng::seed_from_u64(5);
        let evals: Vec<Goldilocks> =
            (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let point: Vec<Ext> = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
        let pcs = LigeroPcs { queries };
        let m_cols = 1usize << lc_split(n_vars, queries);

        // The reference: the same opening with no pad, stated at the call.
        let (st0, c0) = commit_hiding(&pcs, &evals, n_vars, false);
        let mut t0 = Transcript::new(b"hide");
        let (value0, _) = pcs.open_ext(&st0, &point, &mut t0);

        let pad = hiding_pad_len(n_vars, queries);
        assert!(pad > 0);
        let (st, c) = commit_hiding(&pcs, &evals, n_vars, true);
        // Harness: this gate opens one state repeatedly, on purpose.
        st.exempt_from_k_rule();
        assert_ne!(c.root, c0.root, "the pad did not change the commitment");
        let mut t = Transcript::new(b"hide");
        let (value, proof) = pcs.open_ext(&st, &point, &mut t);
        assert_eq!(proof.v().len(), m_cols + pad, "v does not carry the pad combination");
        assert_eq!(value, value0, "the pad changed the multilinear evaluation");
        let mut vt = Transcript::new(b"hide");
        assert!(pcs.verify_ext(&c, &point, value, &proof, n_vars, &mut vt), "hiding open refused");

        // The mask row rides along: a root and one symbol per query.
        let (mroot, mcols) = proof.mask_parts();
        assert!(mroot.is_some(), "a hiding opening carries no mask root");
        assert_eq!(mcols.len(), queries, "one mask symbol per query");

        // The BASE path has NO hiding opening (wire v17): `open` panics
        // (`a_hiding_commitment_has_no_base_field_opening`) and `verify_base`
        // refuses the commitment — here an honest OPEN base opening is refused
        // the moment its root is presented as hiding, before any shape check.
        let bpoint: Vec<Goldilocks> = (0..n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let mut bt = Transcript::new(b"hide-base");
        let (bv, bp) = MultilinearPcs::<Goldilocks>::open(&pcs, &st0, &bpoint, &mut bt);
        let mut bvt = Transcript::new(b"hide-base");
        assert!(pcs.verify_base(&c0, &bpoint, bv, &bp, n_vars, &mut bvt), "control: open base opening");
        let mut bvt = Transcript::new(b"hide-base");
        let c0_as_hiding = LigeroCommitment::with_hiding(c0.root, true);
        assert!(
            !pcs.verify_base(&c0_as_hiding, &bpoint, bv, &bp, n_vars, &mut bvt),
            "verify_base accepted a hiding commitment: an unmasked door to channel B"
        );
    }

    /// The prover half of the base-path refusal. See the twin in
    /// `a_hiding_opening_still_verifies_and_the_value_is_unchanged`.
    #[test]
    #[should_panic(expected = "no base-field opening")]
    fn a_hiding_commitment_has_no_base_field_opening() {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        let n_vars = 16usize;
        let pcs = LigeroPcs::shipped();
        let mut rng = StdRng::seed_from_u64(6);
        let evals: Vec<Goldilocks> = (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let (st, _c) = commit_hiding(&pcs, &evals, n_vars, true);
        let point: Vec<Goldilocks> = (0..n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let _ = MultilinearPcs::<Goldilocks>::open(&pcs, &st, &point, &mut Transcript::new(b"hide-base"));
    }

    /// **A ROW-COMBINATION OF THE WRONG LENGTH IS REFUSED — MUTANT M4, WHICH
    /// SURVIVED.**
    ///
    /// Found while mutation-checking the hiding pad, and it is not a hole the
    /// pad introduced: relaxing `verify_ext`'s `proof.v.len() != m_cols + pad`
    /// to `proof.v.len() < m_cols` left `-p zkml-proto --lib hash_pcs` and
    /// `-p zkml-reduction --lib hash_pcs` **entirely green**, in both modes.
    /// `MUTATION_LEDGER` names this file as the weakest-gated in the tree; this
    /// is one of the ways.
    ///
    /// Two reasons the exact equality is load-bearing:
    ///
    /// 1. **Soundness.** Consistency (term B of
    ///    [`MIN_PCS_QUERIES`](zkml_verifier::sound_inference::MIN_PCS_QUERIES))
    ///    rests on `encode(v') − encode(v)` being a nonzero codeword of a code
    ///    whose message length is `m_cols + pad`, so it vanishes on at most
    ///    `m_cols + pad − 1` of the `n_enc` positions. A `v` free to run to
    ///    `n_enc` coefficients can vanish on `n_enc − 1` of them and the `2^-T`
    ///    goes with it — the same shape as the `absorb_opening` break.
    /// 2. **Injectivity.** Appending a ZERO coefficient changes no evaluation
    ///    and no claimed value, so without the equality it is a second, longer
    ///    byte string that decodes to a different object and still verifies —
    ///    the malleability `proof_wire`'s canonical-table rules exist to prevent
    ///    one layer down.
    ///
    /// The zero append is what this asserts, because it is the case where every
    /// OTHER check still passes: only the length clause can refuse it.
    #[test]
    fn a_row_combination_of_the_wrong_length_is_refused() {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        for hiding in [false, true] {
            let (n_vars, queries) = (8usize, 12usize);
            let mut rng = StdRng::seed_from_u64(31);
            let evals: Vec<Goldilocks> =
                (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
            let pcs = LigeroPcs { queries };
            let (st, c) = commit_hiding(&pcs, &evals, n_vars, hiding);
            // Harness: this gate opens one state repeatedly, on purpose.
            st.exempt_from_k_rule();

            // EXT. The honest opening verifies; the same opening with extra ZERO
            // coefficients must not.
            let point: Vec<Ext> =
                (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
            let mut t = Transcript::new(b"wrong-len");
            let (value, proof) = pcs.open_ext(&st, &point, &mut t);
            let mut vt = Transcript::new(b"wrong-len");
            assert!(
                pcs.verify_ext(&c, &point, value, &proof, n_vars, &mut vt),
                "hiding={hiding}: the honest opening must verify, or this proves nothing"
            );
            let (v, cols) = proof.wire_parts();
            for extra in [1usize, 2, 5] {
                let mut v2 = v.clone();
                v2.resize(v.len() + extra, Ext::zero());
                let long = LigeroProofExt::from_wire_parts(v2, cols.clone());
                let mut lt = Transcript::new(b"wrong-len");
                assert!(
                    !pcs.verify_ext(&c, &point, value, &long, n_vars, &mut lt),
                    "hiding={hiding}: a `v` {extra} coefficients too long VERIFIED"
                );
                // And too SHORT, the direction that also drops real coefficients.
                let mut v3 = v.clone();
                v3.truncate(v.len() - extra);
                let short = LigeroProofExt::from_wire_parts(v3, cols.clone());
                let mut s2 = Transcript::new(b"wrong-len");
                assert!(
                    !pcs.verify_ext(&c, &point, value, &short, n_vars, &mut s2),
                    "hiding={hiding}: a `v` {extra} coefficients too short VERIFIED"
                );
            }

            // BASE, the twin clause.
            let bpoint: Vec<Goldilocks> =
                (0..n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
            let mut bt = Transcript::new(b"wrong-len-base");
            let (bv, bp) = MultilinearPcs::<Goldilocks>::open(&pcs, &st, &bpoint, &mut bt);
            let mut bvt = Transcript::new(b"wrong-len-base");
            assert!(pcs.verify_base(&c, &bpoint, bv, &bp, n_vars, &mut bvt));
            let mut lv = bp.v().clone();
            lv.push(Goldilocks::zero());
            let long = LigeroProof::from_parts(lv, bp.cols().clone());
            let mut blt = Transcript::new(b"wrong-len-base");
            assert!(
                !pcs.verify_base(&c, &bpoint, bv, &long, n_vars, &mut blt),
                "hiding={hiding}: base `v` one coefficient too long VERIFIED"
            );
        }
    }

    /// **THE ATTACK, RE-RUN AGAINST THE FIX. RECOVERY DROPS TO ZERO.**
    ///
    /// Three things are asserted, because the mitigation has three parts and no
    /// two of them are sufficient:
    ///
    /// 1. **The pad exists and is `K·T` wide**, so a proof's `T` revealed
    ///    positions — and `K` proofs' worth of them — are masked.
    /// 2. **`m_cols` positions no longer determine a row.** Executed as a real
    ///    bit-exact solve, but at a UNIT-TEST width: at the shipped `T` the
    ///    pad-reserving [`lc_split`] forces `m_cols >= 8192`, and the attacker's
    ///    Gauss is `O(m_cols³)`. The pad's effect on the solve does not depend on
    ///    the width, so this arm drives `hiding_pad_len` directly at a shape the
    ///    solve can finish; part 1 is what ties it to the shipped shape.
    /// 3. **The freshness.** Each commitment is an independent random object, so
    ///    the same codeword position yields a DIFFERENT column in a different
    ///    proof and positions do not accumulate AT ALL. This is the part that
    ///    makes the attacker's system underdetermined for ever rather than
    ///    merely larger, and it is asserted at the SHIPPED parameters.
    #[test]
    fn channel_c_a_fresh_pad_breaks_the_accumulation() {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        use std::collections::BTreeMap;
        use zkml_reduction::hash_pcs::{hiding_pad_len, K_MAX_OPENINGS};
        let shipped = LigeroPcs::shipped().queries;

        // (1) THE PAD, AT THE SHIPPED SHAPE. `K` openings' worth of positions.
        for n_vars in [17usize, 22, 24, 28] {
            assert_eq!(
                hiding_pad_len(n_vars, shipped),
                K_MAX_OPENINGS * shipped,
                "n_vars={n_vars}: the pad does not cover K openings"
            );
        }

        // (2) THE SOLVE, at a width whose `O(m_cols³)` Gauss finishes. The
        // control arm must leak or the arm under it proves nothing.
        let (n_vars, queries) = (10usize, 16usize);
        let m_cols = 1usize << lc_split(n_vars, queries);
        let (_, exact_before) = extract_generic(n_vars, queries, 1, m_cols, false);
        assert!(exact_before, "the control arm must leak, or the test below proves nothing");

        // `pad_len` declines to pad a sub-floor `T`, so this arm asks
        // `extract_generic` for the pad explicitly rather than going through the
        // flag. The quantity under test is the pad, not the policy that sizes it.
        let pad = queries.min(m_cols / 2);
        assert!(pad > 0);
        let (_, exact_after) = extract_generic_padded(n_vars, queries, 1, m_cols, pad);
        assert!(!exact_after, "m_cols positions still determine the row under a pad");

        // ...and what still leaks, bounded: a commitment reused past the `K` rule
        // falls again, at `m_cols + pad` positions instead of `m_cols`. Stated as
        // a passing assertion rather than a footnote, because it is the reason
        // `charge_open` is an assertion and not an optimisation.
        let (_, exact_reused) = extract_generic_padded(n_vars, queries, 1, m_cols + pad, pad);
        assert!(
            exact_reused,
            "a reused padded commitment should still fall at m_cols + pad positions"
        );

        // (3) THE FRESHNESS, AT THE SHIPPED PARAMETERS. A fresh commitment per
        // proof, and the columns at a repeated position DISAGREE — the
        // accumulation premise is gone.
        let n_vars = 16usize;
        let pcs = LigeroPcs::shipped();
        let mut rng = StdRng::seed_from_u64(21);
        let evals: Vec<Goldilocks> =
            (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let mut seen: BTreeMap<usize, Vec<Goldilocks>> = BTreeMap::new();
        let mut roots = std::collections::HashSet::new();
        let (mut collisions, mut disagreements) = (0usize, 0usize);
        for s in 0..8u64 {
            let (st, c) = commit_hiding(&pcs, &evals, n_vars, true);
            assert!(st.pad_cols > 0, "the shipped arm is unpadded");
            assert!(roots.insert(c.root), "two commitments of one tensor shared a root");
            st.exempt_from_k_rule(); // the harness IS the reuse it measures
            // Deduplicate WITHIN the proof first: `challenge_index` samples with
            // replacement, so one opening can serve the same position twice, and
            // that repeat is trivially equal and says nothing about freshness.
            let this: BTreeMap<usize, Vec<Goldilocks>> =
                one_honest_proof(&pcs, &st, &c, n_vars, s).into_iter().collect();
            for (jq, col) in this {
                if let Some(prev) = seen.insert(jq, col.clone()) {
                    collisions += 1;
                    if prev != col {
                        disagreements += 1;
                    }
                }
            }
        }
        assert!(collisions > 0, "no position repeated — the test observed nothing");
        assert_eq!(
            collisions, disagreements,
            "a repeated position served the SAME column twice: the codeword is not fresh"
        );
    }

    #[test]
    #[ignore = "minutes: 2048-wide Vandermonde solve"]
    fn channel_c_recovers_a_2_pow_16_tensor_at_the_shipped_t() {
        // THE ATTACK IS AGAINST THE UNPADDED PROTOCOL — that is the point of it,
        // and an unpadded commitment is what `commit` gives when no pad is asked
        // for.
        let t = LigeroPcs::shipped().queries;
        let (proofs, m_cols) = extract(16, t, 1);
        let pred = predicted_proofs(2 * m_cols, m_cols, t);
        println!("[M] n_vars=16 T={t}: exact recovery in {proofs} proofs (predicted {pred:.1})");
        assert!((proofs as f64) < 2.0 * pred);
    }

    // =======================================================================
    // CHANNEL B — the combined row `v`, EXECUTED.
    //
    // `HIDING_PCS_SPIKE.md` §2.2 named it: `open_ext` ships
    // `v[c] = Σ_i eq_row[i]·M[i][c]` for every column `c` of the REAL message,
    // in the clear, per opening. The hiding pad (§3.1(i), built) only APPENDS
    // `pad_len` columns to each row; it does not touch `v[..m_cols]`, and
    // neither does `fresh_pad`'s per-commitment entropy, because `eq_rowᵀ·M` is
    // a function of the MESSAGE and the PUBLIC POINT alone. §3.1(ii) specified
    // the fix (a mask row); it was never built. `docs/findings/
    // model-pin-under-hiding.md` §A.4 derived the consequence by reading
    // (`[D]`): ⌈m_rows/2⌉ honest openings determine the tensor. This block
    // runs it against the production commit/open/verify path at the SHIPPED
    // `T` and asserts bit-equality — `[D]` → `[M]`.
    //
    // THE ARITHMETIC. `eq_row[i] = a_i + b_i·X` with `a_i, b_i ∈ F_p`
    // (GF(p²) = F_p[X]/(X²−7)), and `M[i][c] ∈ F_p`, so
    //
    //     v[c].c0 = Σ_i a_i · M[i][c]        v[c].c1 = Σ_i b_i · M[i][c]
    //
    // — TWO base-field equations per column per opening, with no non-residue
    // term because the message is base-valued. `N` openings at independent
    // points stack into a `2N × m_rows` coefficient matrix `A` over F_p, shared
    // by every column, and `A · M[·][c] = (v_1[c].c0, v_1[c].c1, …)`. When `A`
    // has rank `m_rows` every column solves uniquely; `2N ≥ m_rows` is the
    // counting bound and `N = ⌈m_rows/2⌉` is the claim.
    //
    // Everything load-bearing is the PRODUCTION path, as in channel C:
    // `commit_hiding` (a FRESH hiding commitment per opening — the attacker is
    // NOT given a reused commitment, so `charge_open` is never exempted and
    // the deployed `k = 1` discipline is honoured exactly), `open_ext`,
    // `LigeroPcs::shipped()`, and every opening is checked by the real
    // `verify_ext` before the attacker may read `proof.wire_parts().0`.
    // =======================================================================

    /// One "inference" against a FRESH commitment of `weights` (hiding iff
    /// `hide`): what the observer of the wire learns for channel B — the public
    /// row-part weights and the real block of the shipped row. The auditor has
    /// ACCEPTED it.
    fn one_honest_v(
        pcs: &LigeroPcs,
        weights: &[Goldilocks],
        n_vars: usize,
        seed: u64,
        hide: bool,
    ) -> (Vec<Ext>, Vec<Ext>) {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        let lc = lc_split(n_vars, pcs.queries);
        let m_cols = 1usize << lc;
        let (st, c) = commit_hiding(pcs, weights, n_vars, hide);
        if hide {
            assert_eq!(st.pad_cols, K_MAX_OPENINGS * pcs.queries, "the fixture is not a hiding commitment");
        }
        let mut rng = StdRng::seed_from_u64(seed);
        let point: Vec<Ext> = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
        let mut pt = Transcript::new(b"inference");
        pt.absorb_bytes(&seed.to_le_bytes());
        let (value, proof) = pcs.open_ext(&st, &point, &mut pt);
        let mut vt = Transcript::new(b"inference");
        vt.absorb_bytes(&seed.to_le_bytes());
        assert!(
            pcs.verify_ext(&c, &point, value, &proof, n_vars, &mut vt),
            "fixture is not an honest proof: verify_ext refused it"
        );
        let (v, _cols) = proof.wire_parts();
        assert_eq!(v.len(), m_cols + st.pad_cols);
        // PUBLIC: the point is a Fiat–Shamir output the observer re-derives.
        (eq_weights_gl2(&point[lc..]), v[..m_cols].to_vec())
    }

    /// Gauss–Jordan over F_p on `[A | RHS]`. Returns the rank of `A` and, iff
    /// `A` has full column rank, the unique solution as `unknowns × rhs_width`.
    // ponytail: dense O(rows·unknowns·width); `unknowns = m_rows ≤ 64` here.
    fn gauss_rank_solve(
        mut aug: Vec<Vec<Goldilocks>>,
        unknowns: usize,
    ) -> (usize, Option<Vec<Vec<Goldilocks>>>) {
        use ark_ff::Field;
        let rows = aug.len();
        let width = aug[0].len();
        let mut rank = 0usize;
        for col in 0..unknowns {
            let Some(piv) = (rank..rows).find(|&r| !aug[r][col].is_zero()) else { continue };
            aug.swap(rank, piv);
            let inv = aug[rank][col].inverse().unwrap();
            for x in aug[rank][col..].iter_mut() {
                *x *= inv;
            }
            let pivrow = aug[rank].clone();
            for (r, row) in aug.iter_mut().enumerate() {
                if r == rank || row[col].is_zero() {
                    continue;
                }
                let f = row[col];
                for j in col..width {
                    let t = pivrow[j] * f;
                    row[j] -= t;
                }
            }
            rank += 1;
        }
        if rank < unknowns {
            return (rank, None);
        }
        // Full column rank ⇒ after Jordan the first `unknowns` rows are the
        // identity and row `i` carries unknown `i`'s value for every RHS.
        (rank, Some((0..unknowns).map(|i| aug[i][unknowns..].to_vec()).collect()))
    }

    /// **THE ATTACK.** `n_openings` honest openings of FRESH commitments
    /// (hiding iff `hide`) of one random tensor at the shipped `T`; solve every
    /// column at once; report `(m_rows, m_cols, rank, bit-exact?, solution)`.
    #[allow(clippy::type_complexity)]
    fn channel_b_extract(
        n_vars: usize,
        n_openings: usize,
        seed0: u64,
        hide: bool,
    ) -> (usize, usize, usize, Option<bool>, Option<Vec<Vec<Goldilocks>>>) {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        let pcs = LigeroPcs::shipped();
        let lc = lc_split(n_vars, pcs.queries);
        let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
        let mut rng = StdRng::seed_from_u64(0xB000_0000u64 ^ seed0);
        let weights: Vec<Goldilocks> = (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();

        // aug row = one base-field equation: [ a_0..a_{m_rows-1} | v[0].part .. v[m_cols-1].part ]
        let mut aug: Vec<Vec<Goldilocks>> = Vec::with_capacity(2 * n_openings);
        for k in 0..n_openings {
            let s = seed0.wrapping_mul(1_000_003).wrapping_add(k as u64);
            let (eq_row, v) = one_honest_v(&pcs, &weights, n_vars, s, hide);
            assert_eq!(eq_row.len(), m_rows);
            let mut re = Vec::with_capacity(m_rows + m_cols);
            let mut im = Vec::with_capacity(m_rows + m_cols);
            re.extend(eq_row.iter().map(|e| e.c0));
            im.extend(eq_row.iter().map(|e| e.c1));
            re.extend(v.iter().map(|x| x.c0));
            im.extend(v.iter().map(|x| x.c1));
            aug.push(re);
            aug.push(im);
        }
        let (rank, sol) = gauss_rank_solve(aug, m_rows);
        let exact = sol.as_ref().map(|m| (0..m_rows).all(|i| m[i] == weights[i * m_cols..(i + 1) * m_cols]));
        (m_rows, m_cols, rank, exact, sol)
    }

    /// **CHANNEL B, THE ATTACK KEPT LIVE: against an OPEN commitment,
    /// `⌈m_rows/2⌉` honest openings recover the committed tensor BIT-EXACTLY
    /// at the shipped `T = 342`.** This is the control for
    /// `channel_b_the_mask_row_defeats_the_solve_on_a_hiding_commitment` — the
    /// same solver, the same shapes, the row shipped bare — and it is NOT a
    /// leak: an open commitment's weights are public by definition
    /// (open-weights, public-prompt is what ships), and the row it sends is a
    /// public functional of public data.
    ///
    /// Until wire v17 this test ran against HIDING commitments and PASSED —
    /// `[D]` → `[M]` for `model-pin-under-hiding.md` §A.4: the pad only
    /// appends columns to `v`, so `v[..m_cols] = eq_rowᵀ·M` was the bare
    /// functional whether or not the commitment hid, every opening of a
    /// DIFFERENT fresh commitment with a DIFFERENT pad and root, `charge_open`
    /// never exempted, and the tensor still fell. Re-committing was not a
    /// mitigation for channel B any more than for channel C.
    ///
    /// # What is measured
    ///
    /// At every width run, the `2N × m_rows` coefficient matrix has rank
    /// exactly `m_rows` with `N = m_rows/2` — the real and imaginary parts of
    /// `eq_row(z)` at independent points are linearly independent, so the
    /// count IS `⌈m_rows/2⌉`, not `m_rows`. `n_vars = 17` is a shipped width
    /// (the pre-batching per-head slice). The twin
    /// `channel_b_one_opening_short_leaves_the_tensor_underdetermined` shows
    /// `N − 1` leaves rank `m_rows − 2`: a `p²`-sized solution set PER COLUMN.
    ///
    /// # Deployed shapes (`channel_b_proofs_to_extraction_at_the_deployed_shapes`)
    ///
    /// Plain inference opens each weight commitment ONCE per proof, so before
    /// the mask row proofs-to-extraction was `m_rows/2`: **32** for fused Wk/Wv
    /// (`n_vars = 20`), **64** for fused Wq/Wo (22), **128** for each MLP
    /// matrix (24), **512** for the embedding/unembedding (28).
    #[test]
    fn channel_b_recovers_an_open_committed_tensor_from_v_in_ceil_rows_over_2_openings() {
        let t = LigeroPcs::shipped().queries;
        assert_eq!(t, 342, "the counts below are derived at T = 342");
        // m_rows = 8 / 16 / 32. The 32-row width is 47 s of T = 342 commits and
        // opens in debug, so it runs in release only; the count is pinned on
        // both sides at 8 and 16 rows in every profile.
        let widths: &[usize] = if cfg!(debug_assertions) { &[16, 17] } else { &[16, 17, 18] };
        for &n_vars in widths {
            let m_rows = 1usize << (n_vars - lc_split(n_vars, t));
            let n = m_rows.div_ceil(2);
            let t0 = std::time::Instant::now();
            let (rows, m_cols, rank, exact, _) = channel_b_extract(n_vars, n, 1, false);
            let dt = t0.elapsed();
            println!(
                "[M] channel B (open): n_vars={n_vars} T={t} m_rows={rows} m_cols={m_cols}: rank {rank}/{rows} \
                 from N={n} honest openings -> bit-exact={exact:?} ({dt:.2?} incl. {n} commits+opens+verifies)"
            );
            assert_eq!(rank, rows, "n_vars={n_vars}: re/im parts of eq_row are not independent");
            assert_eq!(exact, Some(true), "n_vars={n_vars}: the attack code went dead — it no longer recovers an OPEN tensor");
        }
    }

    /// **THE MITIGATION FLIPS THE GATE.** The same solver, the same
    /// `⌈m_rows/2⌉` honest openings of FRESH HIDING commitments — and now the
    /// system still has full rank (the coefficients are the public `eq_row`
    /// parts, unchanged) but solves to a matrix that is NOT the tensor, and a
    /// different subset of openings solves to a DIFFERENT wrong matrix: the
    /// equations are inconsistent, because each shipped row is `ρ·v + r` for a
    /// fresh `r` uniform on `eq_col^⊥` and a per-opening `ρ`, and the observer
    /// knows neither (`zkml_reduction::hash_pcs::absorb_mask_root_and_claim`
    /// carries the argument that it can know nothing but the value).
    ///
    /// Channel-C convention (`channel_c_a_fresh_pad_breaks_the_accumulation`):
    /// the attack stays in the tree and the gate asserts it FAILS against the
    /// mitigated protocol, with the unmitigated arm kept live as the control
    /// above.
    #[test]
    fn channel_b_the_mask_row_defeats_the_solve_on_a_hiding_commitment() {
        let t = LigeroPcs::shipped().queries;
        for n_vars in [16usize, 17] {
            let m_rows = 1usize << (n_vars - lc_split(n_vars, t));
            let n = m_rows.div_ceil(2);
            let (rows, m_cols, rank, exact, sol_a) = channel_b_extract(n_vars, n, 1, true);
            let (_, _, _, exact_b, sol_b) = channel_b_extract(n_vars, n, 3, true);
            println!(
                "[M] channel B (hiding, mask row): n_vars={n_vars} m_rows={rows} m_cols={m_cols}: rank {rank}/{rows} \
                 from N={n} honest openings -> bit-exact={exact:?}"
            );
            assert_eq!(rank, rows, "n_vars={n_vars}: the coefficient side is public and must still be full rank");
            assert_eq!(exact, Some(false), "n_vars={n_vars}: the mask row did NOT hide the tensor");
            assert_eq!(exact_b, Some(false), "n_vars={n_vars}: the mask row did NOT hide the tensor (second subset)");
            assert_ne!(sol_a, sol_b, "n_vars={n_vars}: two subsets agreed on a wrong matrix — the mask is not fresh");
        }
    }

    /// The negative control of the OPEN arm: `N − 1 = m_rows/2 − 1` openings
    /// leave the system short by exactly two equations — rank `m_rows − 2`, no
    /// unique solution for ANY column. Together with the open gate above this
    /// pins the count at `⌈m_rows/2⌉` on both sides.
    #[test]
    fn channel_b_one_opening_short_leaves_the_tensor_underdetermined() {
        let t = LigeroPcs::shipped().queries;
        for n_vars in [16usize, 17] {
            let m_rows = 1usize << (n_vars - lc_split(n_vars, t));
            let n = m_rows.div_ceil(2) - 1;
            let (rows, m_cols, rank, exact, _) = channel_b_extract(n_vars, n, 2, false);
            println!(
                "[M] channel B control: n_vars={n_vars} m_rows={rows} m_cols={m_cols}: N={n} -> rank {rank}/{rows}, \
                 solution {}",
                if exact.is_none() { "NOT unique (p^2 candidates per column)" } else { "unique" }
            );
            assert_eq!(rank, rows - 2, "n_vars={n_vars}: expected exactly two missing equations");
            assert_eq!(exact, None, "n_vars={n_vars}: N-1 openings must not determine the tensor");
        }
    }

    /// **PROOFS-TO-EXTRACTION AT THE DEPLOYED SHAPES**, from `lc_split` at the
    /// shipped `T`, with `k = 1` opening per weight commitment per proof — the
    /// counts channel B had BEFORE the mask row (`model-pin-under-hiding.md`
    /// §A.4: 32 / 64 / 128 / 512, plus `x0` at `n_vars = 23`). Also prints
    /// §3.1(ii)'s per-opening price as the STRUCTURAL prediction
    /// `32 + T·(16 + 32·log2 n_enc)`; the wire deduplicates the path nodes, so
    /// the measured delta is below it
    /// (`a_hiding_opening_round_trips_the_wire_and_no_strided_byte_flip_verifies`).
    #[test]
    fn channel_b_proofs_to_extraction_at_the_deployed_shapes() {
        let t = LigeroPcs::shipped().queries;
        assert_eq!(t, 342);
        let pad = K_MAX_OPENINGS * t;
        // (name, n_vars, proofs-to-extraction claimed in §A.4)
        let shapes = [
            ("per-head slice (pre-batch)", 17usize, 8usize),
            ("fused Wk/Wv (8 kv heads)", 20, 32),
            ("fused Wq/Wo (32 q heads)", 22, 64),
            ("x0 activation, seq 4096", 23, 128),
            ("MLP gate/up/down (each)", 24, 128),
            ("embedding / unembedding", 28, 512),
        ];
        for (name, n_vars, claimed) in shapes {
            let lc = lc_split(n_vars, t);
            let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
            let n_enc = 2 * m_cols;
            let depth = n_enc.trailing_zeros() as usize;
            let proofs = m_rows.div_ceil(2);
            // The v16 opening, structural: v (GF(p²)) + T base columns + T paths.
            let today = 16 * (m_cols + pad) + t * (8 * m_rows + 32 * depth);
            // §3.1(ii) mask row: root + T GF(p²) entries + T paths of a second tree.
            let mask = 32 + t * (16 + 32 * depth);
            println!(
                "[D] {name:28} n_vars={n_vars:2} lc={lc:2} m_cols={m_cols:6} m_rows={m_rows:5} -> \
                 {proofs:4} proofs to extraction BEFORE v17 (k=1) | mask row +{mask:7} B on {today:8} B/opening (+{:.1}%, structural)",
                100.0 * mask as f64 / today as f64
            );
            assert_eq!(proofs, claimed, "{name}: §A.4's count moved");
        }
    }

    // =======================================================================
    // THE MASK ROW — forgeries, the codec, and the spike's unsound variant
    // =======================================================================

    /// `Enc(r)` coordinate by coordinate (RS encoding is base-linear).
    fn mask_encode(r: &[Ext], n_enc: usize) -> Vec<Ext> {
        use crate::goldilocks::{ext_coords, ext_from_coords, EXT_DEGREE};
        let e: Vec<Vec<Goldilocks>> = (0..EXT_DEGREE)
            .map(|i| rs_encode_to(&r.iter().map(|x| ext_coords(x)[i]).collect::<Vec<_>>(), n_enc))
            .collect();
        (0..n_enc).map(|j| ext_from_coords(core::array::from_fn(|i| e[i][j]))).collect()
    }

    /// A prover that follows `open_ext` except for the mask row `r` it is
    /// HANDED (orthogonal to `eq_col` or not) and the claim it absorbs. With
    /// `spike` set it runs `HIDING_PCS_SPIKE.md` §3.1(ii) literally: absorb the
    /// mask root only, no claim, no `ρ`, ship `v' = v + r`. Returns the true
    /// `M(z)`, the proof, and the `ρ` the transcript produced (`1` for the
    /// spike).
    fn open_ext_with_mask(
        pcs: &LigeroPcs,
        p: &LigeroProverState<Goldilocks>,
        point: &[Ext],
        transcript: &mut Transcript,
        r: &[Ext],
        claim: Ext,
        spike: bool,
    ) -> (Ext, LigeroProofExt, Ext) {
        let lc = lc_split(point.len(), pcs.queries);
        let eq_col = eq_weights_gl2(&point[..lc]);
        let eq_row = eq_weights_gl2(&point[lc..]);
        let mut v: Vec<Ext> = (0..p.m_cols)
            .map(|j| (0..p.m_rows).fold(Ext::zero(), |s, i| s + eq_row[i] * lift2(p.msg[i * p.m_cols + j])))
            .collect();
        let value = eq_col.iter().zip(&v).fold(Ext::zero(), |s, (a, b)| s + *a * *b);
        v.extend((0..p.pad_cols).map(|j| {
            (0..p.m_rows).fold(Ext::zero(), |s, i| s + eq_row[i] * lift2(p.pad[i * p.pad_cols + j]))
        }));
        assert_eq!(r.len(), v.len());
        let enc = mask_encode(r, p.n_enc);
        let levels = build_tree(hash_leaves(p.n_enc, |j| hash_mask_leaf(&enc[j])));
        let root = levels.last().unwrap()[0];
        transcript.absorb_bytes(&p.levels.last().unwrap()[0]);
        let rho = if spike {
            transcript.absorb_bytes(&root);
            Ext::one()
        } else {
            absorb_mask_root_and_claim(transcript, &root, claim)
        };
        for (x, r) in v.iter_mut().zip(r) {
            *x = rho * *x + *r;
        }
        absorb_opening_ext(transcript, &v);
        let jqs: Vec<usize> = (0..pcs.queries).map(|_| challenge_index::<Goldilocks>(transcript, p.n_enc)).collect();
        let cols = jqs
            .iter()
            .map(|&jq| (jq, p.encoded_col[jq * p.m_rows..(jq + 1) * p.m_rows].to_vec(), merkle_path(&p.levels, jq)))
            .collect();
        let mask_cols = jqs.iter().map(|&jq| (enc[jq], merkle_path(&levels, jq))).collect();
        (value, LigeroProofExt::from_wire_parts_masked(v, cols, Some(root), mask_cols), rho)
    }

    /// `HIDING_PCS_SPIKE.md` §3.1(ii)'s verifier, literally: `⟨eq_col, v'⟩ =
    /// value`, root then mask root absorbed, no claim, no `ρ`, and per query
    /// `Enc(v')[j] = eq_rowᵀ·col_j + Enc(r)[j]`. Test-local so the unsound
    /// construction can be EXECUTED, never shipped.
    fn verify_ext_spike(
        pcs: &LigeroPcs,
        c: &LigeroCommitment,
        point: &[Ext],
        value: Ext,
        proof: &LigeroProofExt,
        n_vars: usize,
        t: &mut Transcript,
    ) -> bool {
        let lc = lc_split(n_vars, pcs.queries);
        let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
        let n_enc = 2 * m_cols;
        let eq_col = eq_weights_gl2(&point[..lc]);
        let eq_row = eq_weights_gl2(&point[lc..]);
        let (v, cols) = proof.wire_parts();
        let (mroot, mcols) = proof.mask_parts();
        let mroot = mroot.unwrap();
        if v.len() != m_cols + pad_len(n_vars, pcs.queries, c.hide) || cols.len() != pcs.queries {
            return false;
        }
        if eq_col.iter().zip(&v[..m_cols]).fold(Ext::zero(), |s, (a, b)| s + *a * *b) != value {
            return false;
        }
        let domain = Radix2EvaluationDomain::<Goldilocks>::new(n_enc).unwrap();
        t.absorb_bytes(&c.root);
        t.absorb_bytes(mroot);
        absorb_opening_ext(t, v);
        (0..pcs.queries).all(|k| {
            let q = challenge_index::<Goldilocks>(t, n_enc);
            let (jq, col, path) = &cols[k];
            let (m, mpath) = &mcols[k];
            *jq == q
                && verify_path(hash_col(col), *jq, path, &c.root)
                && verify_path(hash_mask_leaf(m), *jq, mpath, mroot)
                && horner_ext(v, domain.element(*jq))
                    == (0..m_rows).fold(Ext::zero(), |s, i| s + eq_row[i] * lift2(col[i])) + *m
        })
    }

    /// A shared fixture: a hiding commitment at the shipped `T`, a point, and
    /// the two masks the forgeries need — one honest (`⊥ eq_col`) and one that
    /// shifts by `δ` (`⟨eq_col, r⟩ = δ`).
    struct MaskFixture {
        pcs: LigeroPcs,
        n_vars: usize,
        st: LigeroProverState<Goldilocks>,
        c: LigeroCommitment,
        point: Vec<Ext>,
        r_honest: Vec<Ext>,
        r_shift: Vec<Ext>,
        delta: Ext,
    }

    fn mask_fixture(seed: u64) -> MaskFixture {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        let n_vars = 16usize;
        let pcs = LigeroPcs::shipped();
        let mut rng = StdRng::seed_from_u64(seed);
        let evals: Vec<Goldilocks> = (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
        let (st, c) = commit_hiding(&pcs, &evals, n_vars, true);
        assert!(c.hide && st.pad_cols > 0);
        st.exempt_from_k_rule(); // harness: one state, many forged openings
        let point: Vec<Ext> = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
        let lc = lc_split(n_vars, pcs.queries);
        let eq_col = eq_weights_gl2(&point[..lc]);
        let len = st.m_cols + st.pad_cols;
        let r_honest = fresh_mask_row(&eq_col, len, st.n_enc).r;
        let delta = Ext::rand(&mut rng);
        let mut r_shift = r_honest.clone();
        r_shift[0] += delta; // eq_col[0] ≠ 0 w.h.p.; ⟨eq_col, r_shift⟩ = δ·eq_col[0]
        let delta = delta * eq_col[0];
        MaskFixture { pcs, n_vars, st, c, point, r_honest, r_shift, delta }
    }

    /// **§3.1(ii) AS WRITTEN ACCEPTS A SHIFTED VALUE — EXECUTED.** The spike's
    /// prover draws `r` with `⟨eq_col, r⟩ = δ` (it knows `eq_col`; that is why
    /// the mask cannot be pre-committed), commits its honest encoding, ships
    /// `v' = v + r`, and claims `M(z) + δ`. The spike's verifier, which never
    /// sees `r` and has no `ρ`, ACCEPTS: every column check and both path checks
    /// pass, and `⟨eq_col, v'⟩` is exactly the shifted claim. The same proof
    /// against the SHIPPED `verify_ext` is refused. This is why the built
    /// construction has `ρ` (`absorb_mask_root_and_claim`).
    #[test]
    fn the_spikes_mask_row_without_rho_accepts_a_shifted_value() {
        let f = mask_fixture(11);
        // Control: the spike's honest prover passes the spike's verifier.
        let mut t = Transcript::new(b"spike");
        let (value, proof, _) = open_ext_with_mask(&f.pcs, &f.st, &f.point, &mut t, &f.r_honest, Ext::zero(), true);
        let mut vt = Transcript::new(b"spike");
        assert!(verify_ext_spike(&f.pcs, &f.c, &f.point, value, &proof, f.n_vars, &mut vt), "spike control");
        // The attack: shift by δ, claim M(z) + δ.
        let mut t = Transcript::new(b"spike");
        let (value, forged, _) = open_ext_with_mask(&f.pcs, &f.st, &f.point, &mut t, &f.r_shift, Ext::zero(), true);
        let wrong = value + f.delta;
        assert_ne!(wrong, value);
        let mut vt = Transcript::new(b"spike");
        assert!(
            verify_ext_spike(&f.pcs, &f.c, &f.point, wrong, &forged, f.n_vars, &mut vt),
            "[M] the spike's construction REFUSED the shift — then this test's premise is wrong, re-derive"
        );
        println!("[M] §3.1(ii) without ρ: a wrong value VERIFIES (δ = {:?})", f.delta);
        let mut vt = Transcript::new(b"spike");
        assert!(
            !f.pcs.verify_ext(&f.c, &f.point, wrong, &forged, f.n_vars, &mut vt),
            "the shipped verifier accepted the spike's forgery"
        );
    }

    /// **THE MASK-ROW FORGERIES ARE REFUSED** by the shipped `verify_ext`, each
    /// against a control that the untampered proof verifies. In order:
    ///
    /// 1. a shifting mask (`⟨eq_col, r⟩ = δ ≠ 0`) with the TRUE value claimed —
    ///    the evaluation check reads `ρ·M(z) + δ ≠ ρ·M(z)`;
    /// 2. the same mask with the claim CHOSEN AFTER `ρ`, `M(z) + δ/ρ` — the
    ///    one claim that satisfies the check for the `ρ` the prover saw. It is
    ///    refused because the claim is absorbed BEFORE `ρ`: claiming something
    ///    else changes `ρ`. (Mutant: drop the claim from
    ///    `absorb_mask_root_and_claim` and this arm ACCEPTS — run once by hand
    ///    when the gate was written, which is the reason the claim is absorbed.)
    /// 3. one entry of `v'` bumped — evaluation check;
    /// 4. two entries of `v'` moved along `eq_col^⊥` (the evaluation check still
    ///    passes) — codeword consistency at the queries;
    /// 5. one mask symbol bumped — its Merkle path;
    /// 6. the mask root replaced — its paths, and the query set with it;
    /// 7. one mask symbol dropped — `mask_cols.len() != cols.len()`;
    /// 8. the mask stripped from a hiding opening — refused (`c.hide` demands
    ///    one), and the hiding opening presented as an OPEN commitment's —
    ///    refused (an open opening carries no mask; here `v.len()` too).
    #[test]
    fn the_mask_row_forgeries_are_refused() {
        use ark_ff::Field;
        let f = mask_fixture(12);
        let verify = |claim: Ext, proof: &LigeroProofExt, c: &LigeroCommitment| {
            let mut vt = Transcript::new(b"mask");
            f.pcs.verify_ext(c, &f.point, claim, proof, f.n_vars, &mut vt)
        };
        // Control — the production prover, then the test prover with an honest mask.
        let mut t = Transcript::new(b"mask");
        let (value, proof) = f.pcs.open_ext(&f.st, &f.point, &mut t);
        assert!(verify(value, &proof, &f.c), "control: production opening");
        let mut t = Transcript::new(b"mask");
        let (value2, honest, _) = open_ext_with_mask(&f.pcs, &f.st, &f.point, &mut t, &f.r_honest, value, false);
        assert_eq!(value2, value);
        assert!(verify(value, &honest, &f.c), "control: test prover with an honest mask");

        // 1. shifting mask, true value claimed.
        let mut t = Transcript::new(b"mask");
        let (_, forged, rho) = open_ext_with_mask(&f.pcs, &f.st, &f.point, &mut t, &f.r_shift, value, false);
        assert!(!verify(value, &forged, &f.c), "1: a shifting mask passed with the true value");
        // 2. shifting mask, the claim that fits the ρ the prover saw — chosen after ρ.
        let fitted = value + f.delta * rho.inverse().unwrap();
        assert!(!verify(fitted, &forged, &f.c), "2: the claim chosen after ρ passed — the claim is not bound before ρ");
        // ...and a prover that commits to `fitted` up front gets a different ρ.
        let mut t = Transcript::new(b"mask");
        let (_, forged2, rho2) = open_ext_with_mask(&f.pcs, &f.st, &f.point, &mut t, &f.r_shift, fitted, false);
        assert_ne!(rho2, rho, "the claim did not move ρ");
        assert!(!verify(fitted, &forged2, &f.c), "2b: the pre-committed fitted claim passed");

        let (v, cols) = honest.wire_parts();
        let (mroot, mcols) = honest.mask_parts();
        let mroot = *mroot.unwrap();
        let rebuild = |v: Vec<Ext>, mroot: Option<[u8; 32]>, mcols: Vec<(Ext, Vec<[u8; 32]>)>| {
            LigeroProofExt::from_wire_parts_masked(v, cols.clone(), mroot, mcols)
        };
        // 3. one entry of v' bumped.
        let mut v3 = v.clone();
        v3[0] += Ext::one();
        assert!(!verify(value, &rebuild(v3, Some(mroot), mcols.clone()), &f.c), "3: a bumped v' passed");
        // 4. v' moved along eq_col^⊥: v'[0] += eq_col[1], v'[1] -= eq_col[0].
        let lc = lc_split(f.n_vars, f.pcs.queries);
        let eq_col = eq_weights_gl2(&f.point[..lc]);
        let mut v4 = v.clone();
        v4[0] += eq_col[1];
        v4[1] -= eq_col[0];
        assert!(!verify(value, &rebuild(v4, Some(mroot), mcols.clone()), &f.c), "4: a v' moved along eq_col^⊥ passed");
        // 5. one mask symbol bumped.
        let mut m5 = mcols.clone();
        m5[0].0 += Ext::one();
        assert!(!verify(value, &rebuild(v.clone(), Some(mroot), m5), &f.c), "5: a bumped mask symbol passed");
        // 6. the mask root replaced.
        let mut root6 = mroot;
        root6[0] ^= 1;
        assert!(!verify(value, &rebuild(v.clone(), Some(root6), mcols.clone()), &f.c), "6: a foreign mask root passed");
        // 7. one mask symbol dropped.
        let mut m7 = mcols.clone();
        m7.pop();
        assert!(!verify(value, &rebuild(v.clone(), Some(mroot), m7), &f.c), "7: a short mask passed");
        // 8. the mask stripped; and a hiding opening against an open commitment.
        assert!(!verify(value, &rebuild(v.clone(), None, Vec::new()), &f.c), "8a: a hiding opening without a mask passed");
        let as_open = LigeroCommitment::open(f.c.root);
        assert!(!verify(value, &honest, &as_open), "8b: a masked opening passed against an open commitment");
    }

    /// **THE HIDING OPENING ON THE WIRE**: round-trips through
    /// `zkml_reduction::proof_wire` and still verifies; its mask costs what the
    /// structural prediction says minus the path-node deduplication; and no
    /// byte of it can be flipped (strided sweep) and still decode AND verify.
    /// There is no hiding `.zkp` fixture in `proof_wire::tests`, so this is the
    /// byte-flip gate for a hiding opening.
    #[test]
    fn a_hiding_opening_round_trips_the_wire_and_no_strided_byte_flip_verifies() {
        use zkml_reduction::proof_wire::ProofWire;
        let f = mask_fixture(13);
        let mut t = Transcript::new(b"wire");
        let (value, proof) = f.pcs.open_ext(&f.st, &f.point, &mut t);
        let mut bytes = Vec::new();
        proof.put(&mut bytes);
        let back = LigeroProofExt::get(&mut zkml_verifier::wire::Reader::new(&bytes)).expect("decodes");
        let mut vt = Transcript::new(b"wire");
        assert!(f.pcs.verify_ext(&f.c, &f.point, value, &back, f.n_vars, &mut vt), "the decoded hiding opening does not verify");
        assert_eq!(back.proof_bytes(), proof.proof_bytes());

        // Bytes: the mask's wire cost against the structural `32 + T·(16 + 32·depth)`.
        let (v, cols) = proof.wire_parts();
        let stripped = LigeroProofExt::from_wire_parts(v.clone(), cols.clone());
        let mut base = Vec::new();
        stripped.put(&mut base);
        let t_q = f.pcs.queries;
        let depth = f.st.n_enc.trailing_zeros() as usize;
        let predicted = 32 + t_q * (16 + 32 * depth);
        let wire_delta = bytes.len() - base.len();
        println!(
            "[M] hiding opening n_vars={} T={t_q} n_enc=2^{depth}: {} B on the wire, mask row +{wire_delta} B \
             (structural prediction {predicted} B, ratio {:.3}); proof_bytes() = {}",
            f.n_vars,
            bytes.len(),
            wire_delta as f64 / predicted as f64,
            proof.proof_bytes()
        );
        assert!(wire_delta > 32 + t_q * 16, "the mask costs less than its root and symbols");
        assert!(wire_delta <= predicted, "the mask costs MORE than the undeduplicated prediction");

        // Strided byte flips: decode error, or a decoded proof that is refused.
        let stride = 977usize;
        let mut flipped = 0usize;
        for off in (0..bytes.len()).step_by(stride) {
            let mut b = bytes.clone();
            b[off] ^= 0x01;
            if let Ok(p) = LigeroProofExt::get(&mut zkml_verifier::wire::Reader::new(&b)) {
                let mut vt = Transcript::new(b"wire");
                assert!(
                    !f.pcs.verify_ext(&f.c, &f.point, value, &p, f.n_vars, &mut vt),
                    "byte {off} of {} flipped and the hiding opening still VERIFIES",
                    bytes.len()
                );
            }
            flipped += 1;
        }
        println!("[M] {flipped} strided byte flips over {} B: none decodes to an accepted opening", bytes.len());
    }

    /// **THE MASK ROW'S PRICE, MEASURED** at the deployed shapes, hiding at the
    /// shipped `T`: bytes on the wire against the structural prediction, and the
    /// open / verify wall delta between an open and a hiding commitment of the
    /// same tensor (min of 3). Release only, ignored by default:
    /// `cargo test --release -p zkml-proto --lib hash_pcs::tests::measure_the_mask_row -- --ignored --nocapture`.
    #[test]
    #[ignore = "MEASUREMENT, not a gate: three T=342 hiding commits at n_vars 17/22/28, minutes in debug; run --release --ignored --nocapture"]
    fn measure_the_mask_row_bytes_and_time_at_the_deployed_shapes() {
        use ark_std::rand::{rngs::StdRng, SeedableRng};
        use zkml_reduction::proof_wire::ProofWire;
        let pcs = LigeroPcs::shipped();
        let t_q = pcs.queries;
        for n_vars in [17usize, 22, 28] {
            let mut rng = StdRng::seed_from_u64(n_vars as u64);
            let evals: Vec<Goldilocks> = (0..1usize << n_vars).map(|_| Goldilocks::rand(&mut rng)).collect();
            let point: Vec<Ext> = (0..n_vars).map(|_| Ext::rand(&mut rng)).collect();
            let mut row = String::new();
            let mut sizes = [0usize; 2];
            let mut times = [[f64::MAX; 2]; 2];
            for (arm, hide) in [(0usize, false), (1usize, true)] {
                let (st, c) = commit_hiding(&pcs, &evals, n_vars, hide);
                st.exempt_from_k_rule();
                let mut bytes = Vec::new();
                for _ in 0..3 {
                    let mut t = Transcript::new(b"m");
                    let t0 = std::time::Instant::now();
                    let (value, proof) = pcs.open_ext(&st, &point, &mut t);
                    times[arm][0] = times[arm][0].min(t0.elapsed().as_secs_f64());
                    let mut vt = Transcript::new(b"m");
                    let t0 = std::time::Instant::now();
                    assert!(pcs.verify_ext(&c, &point, value, &proof, n_vars, &mut vt));
                    times[arm][1] = times[arm][1].min(t0.elapsed().as_secs_f64());
                    bytes.clear();
                    proof.put(&mut bytes);
                }
                sizes[arm] = bytes.len();
            }
            let depth = (2usize << lc_split(n_vars, t_q)).trailing_zeros() as usize;
            let predicted = 32 + t_q * (16 + 32 * depth);
            // The hiding arm also carries the pad's `16·pad` bytes in `v`; take it out.
            let pad_bytes = 16 * pad_len(n_vars, t_q, true);
            let mask_wire = sizes[1] - sizes[0] - pad_bytes;
            row.push_str(&format!(
                "[M] n_vars={n_vars:2} T={t_q} n_enc=2^{depth}: open opening {:>9} B, hiding {:>9} B (pad {pad_bytes} B, \
                 MASK {mask_wire} B on the wire vs {predicted} B predicted, {:.3}×; +{:.2}% of the open opening) | \
                 open_ext {:.3}s -> {:.3}s (+{:.3}s) | verify_ext {:.4}s -> {:.4}s (+{:.4}s), min of 3",
                sizes[0],
                sizes[1],
                mask_wire as f64 / predicted as f64,
                100.0 * mask_wire as f64 / sizes[0] as f64,
                times[0][0],
                times[1][0],
                times[1][0] - times[0][0],
                times[0][1],
                times[1][1],
                times[1][1] - times[0][1],
            ));
            println!("{row}");
        }
    }

    // =======================================================================
    // RED TEAM 2026-09-16 (`maskrow-redteam-0916`) — the mask row's FIAT-SHAMIR
    // ORDER as executed mutants, the codec's presence rule, and what `v'` and a
    // SECOND opening still leak.
    // =======================================================================

    /// The Fiat-Shamir orders of [`absorb_mask_root_and_claim`]: the shipped one
    /// and the two one-step MUTANTS its argument rests on. The commit message
    /// says the `NoClaim` mutant was "run by hand"; these run it, and the
    /// `NoRoot` one it did not run at all, in CI.
    #[derive(Clone, Copy, PartialEq, Debug)]
    enum FsOrder {
        /// commit root, mask root, claimed value, then `ρ` — as shipped.
        Shipped,
        /// THE MASK IS NOT BOUND BEFORE THE BLEND: the claim is absorbed, the
        /// mask root is not.
        NoRoot,
        /// THE CLAIM IS NOT BOUND BEFORE THE BLEND: the mask root is absorbed,
        /// the claim is not.
        NoClaim,
    }

    /// **THE PARALLEL PAD FOLD CHANGES NO BIT.** `pad_row_combine` replaced a
    /// serial `(0..m_rows).fold` per pad column; that serial fold is written out
    /// again here and the two must agree element for element.
    ///
    /// This is where the byte identity is pinned, because the WIRE cannot be
    /// diffed across builds: `fresh_mask_row` draws OS entropy per opening, so
    /// two hiding proofs of the same state are never byte-equal. The end-to-end
    /// half is every hiding `verify_ext` — the codeword-consistency check runs
    /// over the whole PADDED message, so one wrong element in this block fails
    /// the `T` column checks.
    #[test]
    fn the_parallel_pad_row_combine_is_bit_identical_to_the_serial_fold() {
        let f = mask_fixture(31);
        let p = &f.st;
        assert!(p.pad_cols > 0, "the fixture is not padded — the rule under test is not live");
        let lc = lc_split(f.n_vars, f.pcs.queries);
        let eq_row = eq_weights_gl2(&f.point[lc..]);
        let serial: Vec<Ext> = (0..p.pad_cols)
            .map(|j| {
                (0..p.m_rows)
                    .fold(Ext::zero(), |s, i| s + eq_row[i] * lift2(p.pad[i * p.pad_cols + j]))
            })
            .collect();
        assert_eq!(super::pad_row_combine(p, &eq_row), serial, "the parallel pad fold moved a bit");
    }

    /// `(v` with its pad block, `M(z)`, `eq_col`, `eq_row)` — the honest
    /// prover's arithmetic up to the line where `open_ext` draws its mask.
    #[allow(clippy::type_complexity)]
    fn row_value_eq(
        f: &MaskFixture,
    ) -> (Vec<Ext>, Ext, Vec<Ext>, Vec<Ext>) {
        let p = &f.st;
        let lc = lc_split(f.n_vars, f.pcs.queries);
        let eq_col = eq_weights_gl2(&f.point[..lc]);
        let eq_row = eq_weights_gl2(&f.point[lc..]);
        let mut v: Vec<Ext> = (0..p.m_cols)
            .map(|j| {
                (0..p.m_rows).fold(Ext::zero(), |s, i| s + eq_row[i] * lift2(p.msg[i * p.m_cols + j]))
            })
            .collect();
        let value = eq_col.iter().zip(&v).fold(Ext::zero(), |s, (a, b)| s + *a * *b);
        v.extend((0..p.pad_cols).map(|j| {
            (0..p.m_rows).fold(Ext::zero(), |s, i| s + eq_row[i] * lift2(p.pad[i * p.pad_cols + j]))
        }));
        (v, value, eq_col, eq_row)
    }

    /// RS-encode a mask row over the commitment's `n_enc` domain and Merkle it,
    /// exactly as `fresh_mask_row` does.
    fn mask_tree(r: &[Ext], n_enc: usize) -> (Vec<Ext>, Vec<Vec<[u8; 32]>>) {
        let enc = mask_encode(r, n_enc);
        let levels = build_tree(hash_leaves(n_enc, |j| hash_mask_leaf(&enc[j])));
        (enc, levels)
    }

    /// Absorb `v'`, draw the `T` queries off the transcript AS IT STANDS, and
    /// gather both trees' openings at those indices.
    fn seal_masked(
        f: &MaskFixture,
        t: &mut Transcript,
        v: Vec<Ext>,
        enc: &[Ext],
        levels: &[Vec<[u8; 32]>],
    ) -> LigeroProofExt {
        let p = &f.st;
        absorb_opening_ext(t, &v);
        let jqs: Vec<usize> =
            (0..f.pcs.queries).map(|_| challenge_index::<Goldilocks>(t, p.n_enc)).collect();
        let cols = jqs
            .iter()
            .map(|&jq| (jq, p.encoded_col[jq * p.m_rows..(jq + 1) * p.m_rows].to_vec(), merkle_path(&p.levels, jq)))
            .collect();
        let mask_cols = jqs.iter().map(|&jq| (enc[jq], merkle_path(levels, jq))).collect();
        LigeroProofExt::from_wire_parts_masked(v, cols, Some(levels.last().unwrap()[0]), mask_cols)
    }

    /// `verify_ext` with the mask row's absorbs under mutation. `Shipped` is the
    /// production body transcribed, so an honest proof accepted here is the
    /// control that says the harness is faithful and the mutants' acceptance is
    /// the mutation's doing.
    fn verify_ext_fs(
        f: &MaskFixture,
        value: Ext,
        proof: &LigeroProofExt,
        t: &mut Transcript,
        order: FsOrder,
    ) -> bool {
        let lc = lc_split(f.n_vars, f.pcs.queries);
        let (m_cols, m_rows) = (1usize << lc, 1usize << (f.n_vars - lc));
        let n_enc = 2 * m_cols;
        let eq_col = eq_weights_gl2(&f.point[..lc]);
        let eq_row = eq_weights_gl2(&f.point[lc..]);
        let (v, cols) = proof.wire_parts();
        let (mroot, mcols) = proof.mask_parts();
        let mroot = *mroot.expect("the harness only runs masked openings");
        if v.len() != m_cols + pad_len(f.n_vars, f.pcs.queries, f.c.hide)
            || cols.len() != f.pcs.queries
            || mcols.len() != cols.len()
        {
            return false;
        }
        t.absorb_bytes(&f.c.root);
        if order != FsOrder::NoRoot {
            t.absorb_bytes(&mroot);
        }
        if order != FsOrder::NoClaim {
            t.absorb_field_elements(&crate::goldilocks::ext_coords(&value));
        }
        let rho = zkml_reduction::goldilocks::challenge_goldilocks2(t);
        if eq_col.iter().zip(&v[..m_cols]).fold(Ext::zero(), |s, (a, b)| s + *a * *b) != rho * value {
            return false;
        }
        let domain = Radix2EvaluationDomain::<Goldilocks>::new(n_enc).unwrap();
        absorb_opening_ext(t, v);
        (0..f.pcs.queries).all(|k| {
            let q = challenge_index::<Goldilocks>(t, n_enc);
            let (jq, col, path) = &cols[k];
            let (m, mpath) = &mcols[k];
            *jq == q
                && col.len() == m_rows
                && verify_path(hash_col(col), *jq, path, &f.c.root)
                && verify_path(hash_mask_leaf(m), *jq, mpath, &mroot)
                && horner_ext(v, domain.element(*jq))
                    == rho * (0..m_rows).fold(Ext::zero(), |s, i| s + eq_row[i] * lift2(col[i])) + *m
        })
    }

    /// **MUTANT 1 — DROP THE MASK ROOT'S ABSORB AND EVERY CLAIM VERIFIES.**
    /// Not "one `ρ` in `2^128`": the prover picks the value it wants FIRST,
    /// reads `ρ = FS(commit root, claim)` off the transcript, and only THEN
    /// draws its mask, shifted by exactly `δ = ρ·(W − M(z))`. Every other line
    /// of the opening is honest — honest encoding, honest tree, honest columns,
    /// `v' = ρ·v + r` — so all `T` column checks and both path checks pass and
    /// the evaluation check reads `ρ·M(z) + δ = ρ·W`.
    ///
    /// This is the FS-ordering defect class ([[fs-ordering-defect-class]]) at
    /// its sharpest: the mask is a value the verifier is HANDED, and binding it
    /// one step later than the challenge that blinds it costs the whole
    /// argument. The shipped order refuses the same forgery because absorbing
    /// the root MOVES `ρ`, and the root depends on `δ`, which depends on `ρ`.
    #[test]
    fn mutant_an_unbound_mask_root_lets_every_claim_verify() {
        use ark_ff::Field;
        let f = mask_fixture(21);
        let (v, value, eq_col, _) = row_value_eq(&f);

        // Control: the harness in the SHIPPED order accepts the production proof.
        let mut t = Transcript::new(b"fs");
        let (hv, hp) = f.pcs.open_ext(&f.st, &f.point, &mut t);
        assert_eq!(hv, value);
        let mut vt = Transcript::new(b"fs");
        assert!(verify_ext_fs(&f, hv, &hp, &mut vt, FsOrder::Shipped), "the mutant harness is not the shipped verifier");

        // The attack.
        let wrong = value + Ext::one();
        let mut t = Transcript::new(b"fs");
        t.absorb_bytes(&f.c.root);
        t.absorb_field_elements(&crate::goldilocks::ext_coords(&wrong));
        let rho = zkml_reduction::goldilocks::challenge_goldilocks2(&mut t);
        let delta = rho * (wrong - value);
        let mut r = fresh_mask_row(&eq_col, v.len(), f.st.n_enc).r;
        r[0] += delta * eq_col[0].inverse().unwrap();
        let (enc, levels) = mask_tree(&r, f.st.n_enc);
        let vp: Vec<Ext> = v.iter().zip(&r).map(|(x, m)| rho * *x + *m).collect();
        let forged = seal_masked(&f, &mut t, vp, &enc, &levels);

        let mut vt = Transcript::new(b"fs");
        assert!(
            verify_ext_fs(&f, wrong, &forged, &mut vt, FsOrder::NoRoot),
            "[M] the mutant REFUSED the fitted shift — re-derive, the premise moved"
        );
        println!("[M] mask root unbound: a wrong value VERIFIES (claim = M(z) + 1)");
        let mut vt = Transcript::new(b"fs");
        assert!(
            !f.pcs.verify_ext(&f.c, &f.point, wrong, &forged, f.n_vars, &mut vt),
            "the SHIPPED verifier accepted a mask fitted to a ρ drawn without the mask root"
        );
    }

    /// **MUTANT 2 — DROP THE CLAIM'S ABSORB AND A FITTED CLAIM VERIFIES.** The
    /// mask is bound first, so `s = ⟨eq_col, r⟩ = δ` is fixed before `ρ`; but
    /// with the claim out of the transcript the prover reads `ρ` and only then
    /// announces `W = M(z) + δ/ρ`, which is the single value the check passes
    /// at. `the_mask_row_forgeries_are_refused` arm 2 is this forgery against
    /// the shipped verifier; this is the other half — the mutant ACCEPTING it,
    /// which is what makes that arm a gate rather than a tautology.
    #[test]
    fn mutant_an_unbound_claim_lets_a_fitted_claim_verify() {
        use ark_ff::Field;
        let f = mask_fixture(22);
        let (v, value, eq_col, _) = row_value_eq(&f);

        let mut t = Transcript::new(b"fs");
        t.absorb_bytes(&f.c.root);
        let delta = Ext::one();
        let mut r = fresh_mask_row(&eq_col, v.len(), f.st.n_enc).r;
        r[0] += delta * eq_col[0].inverse().unwrap();
        let (enc, levels) = mask_tree(&r, f.st.n_enc);
        t.absorb_bytes(&levels.last().unwrap()[0]);
        let rho = zkml_reduction::goldilocks::challenge_goldilocks2(&mut t);
        let wrong = value + delta * rho.inverse().unwrap();
        assert_ne!(wrong, value);
        let vp: Vec<Ext> = v.iter().zip(&r).map(|(x, m)| rho * *x + *m).collect();
        let forged = seal_masked(&f, &mut t, vp, &enc, &levels);

        let mut vt = Transcript::new(b"fs");
        assert!(
            verify_ext_fs(&f, wrong, &forged, &mut vt, FsOrder::NoClaim),
            "[M] the mutant REFUSED the fitted claim — re-derive, the premise moved"
        );
        println!("[M] claim unbound: a value chosen AFTER ρ VERIFIES");
        let mut vt = Transcript::new(b"fs");
        assert!(
            !f.pcs.verify_ext(&f.c, &f.point, wrong, &forged, f.n_vars, &mut vt),
            "the SHIPPED verifier accepted a claim chosen after ρ"
        );
    }

    /// **THE CODEC'S MASK-PRESENCE RULE IS A THEOREM ABOUT THE PAD, NOT A
    /// COINCIDENCE AT `T = 342`.** `proof_wire` reads a mask iff `v.len()` is
    /// neither empty nor a power of two, and a hiding row is `m_cols + pad`.
    /// The rule is safe for every `(n_vars, T)` because `hiding_pad_len` caps
    /// the pad at `m_cols/2`: `0 < pad ≤ m_cols/2 < m_cols` puts the row
    /// STRICTLY between `m_cols` and `2·m_cols`, so it can be a power of two
    /// only if the pad is zero — and a zero pad is exactly what
    /// `hiding_is_a_promise_here` refuses. Enumerated over the shipped `T`, the
    /// two `T` the tree has shipped before, and `n_vars` 4..=40.
    ///
    /// The residual, stated rather than defended: a `hide = true` commitment at
    /// a `T` below the floor gets `pad = 0` and ships an OPEN-length row, so the
    /// codec reads no mask and `verify_ext` refuses it (`c.hide` demands one).
    /// That is a completeness refusal on a shape the promise gate already
    /// refuses, not a second spelling of a proof.
    #[test]
    fn the_codecs_mask_presence_rule_holds_at_every_shape() {
        use zkml_reduction::hash_pcs::{hiding_is_a_promise_here, hiding_pad_len};
        let mut legal = 0usize;
        for queries in [241usize, 342, 512, 1024] {
            for n_vars in 4..=40usize {
                let m_cols = 1usize << lc_split(n_vars, queries);
                assert!(m_cols.is_power_of_two(), "an OPEN row is always 2^lc");
                let pad = hiding_pad_len(n_vars, queries);
                assert!(pad <= m_cols / 2, "n_vars={n_vars} T={queries}: the pad cap is what the rule rests on");
                if hiding_is_a_promise_here(n_vars, queries, true) {
                    legal += 1;
                    let len = m_cols + pad;
                    assert!(pad > 0);
                    assert!(
                        !len.is_power_of_two(),
                        "n_vars={n_vars} T={queries}: a hiding row of {len} decodes as an OPEN row — the mask is dropped"
                    );
                    assert!(m_cols < len && len < 2 * m_cols, "n_vars={n_vars} T={queries}: row {len} is not a padded length");
                }
            }
        }
        assert!(legal > 40, "the enumeration went vacuous: {legal} legal hiding shapes");
        println!("[M] mask-presence rule: {legal} legal hiding shapes, every row strictly between two powers of two");
    }

    /// **THE MASK BYTES ARE NOT OPTIONAL ON THE WIRE.** A hiding opening with
    /// its mask blob truncated does not decode; one with bytes appended decodes
    /// with a non-empty reader, which `Reader::finish` (`WireError::TrailingBytes`,
    /// `trailing_bytes_are_refused`) is what refuses at the top level — this
    /// pins that the mask does not add a second, unchecked spelling.
    #[test]
    fn a_hiding_opening_cannot_be_stripped_or_padded_on_the_wire() {
        use zkml_reduction::proof_wire::ProofWire;
        let f = mask_fixture(23);
        let mut t = Transcript::new(b"strip");
        let (value, proof) = f.pcs.open_ext(&f.st, &f.point, &mut t);
        let mut bytes = Vec::new();
        proof.put(&mut bytes);
        for cut in [1usize, 17, 33, 97, 1000] {
            let b = &bytes[..bytes.len() - cut];
            match LigeroProofExt::get(&mut zkml_verifier::wire::Reader::new(b)) {
                Err(_) => {}
                Ok(p) => {
                    let mut vt = Transcript::new(b"strip");
                    assert!(
                        !f.pcs.verify_ext(&f.c, &f.point, value, &p, f.n_vars, &mut vt),
                        "a hiding opening truncated by {cut} B decoded AND verified"
                    );
                }
            }
        }
        let mut extra = bytes.clone();
        extra.extend_from_slice(&[0u8; 32]);
        let mut r = zkml_verifier::wire::Reader::new(&extra);
        let p = LigeroProofExt::get(&mut r).expect("the prefix still decodes");
        assert_eq!(r.remaining(), 32, "the mask blob swallowed appended bytes");
        assert!(r.finish().is_err(), "trailing bytes after a masked opening are not refused");
        assert_eq!(p.proof_bytes(), proof.proof_bytes());
    }

    /// **`v'` MASKS THE PAD BLOCK TOO.** The mask is drawn over the WHOLE row,
    /// `m_cols + pad` coordinates, and only one coordinate (the first with a
    /// nonzero `eq_col`) is spent on `⟨eq_col, r⟩ = 0` — the pad coordinates are
    /// free and are actually drawn. Had `fresh_mask_row` left them at zero
    /// (they are outside `eq_col`, so nothing in the checks would notice), the
    /// observer would divide the public `ρ` out of `v'[m_cols..]` and read the
    /// PAD's row-combination — the functional channel C is about — from every
    /// hiding opening. The extraction is written out here; it returns garbage,
    /// and this test is what keeps it that way.
    #[test]
    fn v_prime_masks_the_pad_block_or_channel_c_reads_it_off() {
        use ark_ff::Field;
        let f = mask_fixture(24);
        let (v, value, eq_col, _) = row_value_eq(&f);
        let mut t = Transcript::new(b"pad");
        let (val, proof) = f.pcs.open_ext(&f.st, &f.point, &mut t);
        assert_eq!(val, value);
        // ρ is PUBLIC: the observer replays the verifier's own two absorbs.
        let mut rt = Transcript::new(b"pad");
        rt.absorb_bytes(&f.c.root);
        let (mroot, _) = proof.mask_parts();
        let rho = absorb_mask_root_and_claim(&mut rt, mroot.unwrap(), val);
        let vp = proof.wire_parts().0;
        // THE EXTRACTION: r = v' − ρ·v, which the observer cannot form — but the
        // test can, and asserts it is a real mask everywhere it must be.
        let r: Vec<Ext> = vp.iter().zip(&v).map(|(a, b)| *a - rho * *b).collect();
        let m_cols = f.st.m_cols;
        assert_eq!(r.len(), m_cols + f.st.pad_cols);
        assert!(f.st.pad_cols > 0, "the fixture is not padded");
        assert!(
            r[m_cols..].iter().all(|x| !x.is_zero()),
            "the mask is ZERO on the pad coordinates: v'[m_cols..] / ρ is the pad's row-combination"
        );
        assert!(
            r[..m_cols].iter().filter(|x| x.is_zero()).count() <= 1,
            "the mask is degenerate on the real block"
        );
        assert!(
            eq_col.iter().zip(&r).fold(Ext::zero(), |s, (a, b)| s + *a * *b).is_zero(),
            "the mask is not orthogonal to eq_col — the value would move"
        );
        // And the pad's own row-combination is NOT what the observer reads.
        let inv = rho.inverse().unwrap();
        let read: Vec<Ext> = vp[m_cols..].iter().map(|x| *x * inv).collect();
        assert_ne!(read, v[m_cols..].to_vec(), "ρ⁻¹·v'_pad IS the pad row-combination");
    }

    /// **TWO OPENINGS AT ONE POINT DO NOT DIFFERENCE THE ROW OUT.** The mask's
    /// freshness is per OPENING, not per commitment, and that is exactly what
    /// the `K_MAX_OPENINGS` argument leans on. If `r` were drawn once per
    /// commitment (the obvious "optimisation" — one encode and one tree instead
    /// of `k`), then two openings of one commitment at one point give
    /// `(v'₁ − v'₂)/(ρ₁ − ρ₂) = v` and channel B is back at `⌈m_rows/2⌉`
    /// proofs with `k` of them coming from a single commitment. `ρ` is public,
    /// so the division is free. Executed; it yields garbage.
    ///
    /// This also settles the "can a prover force two openings at the SAME `z`"
    /// question the other way round: it does not matter. `z` equal is the
    /// attacker's BEST case and it still buys nothing.
    #[test]
    fn two_openings_at_one_point_do_not_difference_out_the_row() {
        use ark_ff::Field;
        let f = mask_fixture(25);
        let (v, _, _, _) = row_value_eq(&f);
        let open = |label: &'static [u8]| {
            let mut t = Transcript::new(label);
            let (val, p) = f.pcs.open_ext(&f.st, &f.point, &mut t);
            let mut rt = Transcript::new(label);
            rt.absorb_bytes(&f.c.root);
            let rho = absorb_mask_root_and_claim(&mut rt, p.mask_parts().0.unwrap(), val);
            let mut vt = Transcript::new(label);
            assert!(f.pcs.verify_ext(&f.c, &f.point, val, &p, f.n_vars, &mut vt), "control: the opening verifies");
            (rho, p.wire_parts().0.to_vec())
        };
        let (rho1, v1) = open(b"proof-1");
        let (rho2, v2) = open(b"proof-2");
        assert_ne!(rho1, rho2, "two transcripts gave one ρ — the blend is not transcript-bound");
        let inv = (rho1 - rho2).inverse().unwrap();
        let recovered: Vec<Ext> = v1.iter().zip(&v2).map(|(a, b)| (*a - *b) * inv).collect();
        assert_ne!(recovered, v, "the mask is NOT fresh per opening: two openings at one point recover the row");
        assert!(
            recovered.iter().zip(&v).filter(|(a, b)| a == b).count() < 2,
            "the differenced row agrees with the true row on more than one coordinate"
        );
        println!("[M] same commitment, same z, two proofs: (v'₁−v'₂)/(ρ₁−ρ₂) recovers nothing");
    }

    /// **LIVE (accounting, not soundness): `proof_bytes()` UNDERCOUNTS THE
    /// MASK, and the repo's one EXACT pin cannot see it.**
    ///
    /// MEASURED here, `n_vars = 16`, `T = 342`, `n_enc = 2^14`, the mask term
    /// isolated by encoding the same opening with and without it: the codec
    /// writes **89 662 B** and `proof_bytes()` charges **89 320 B** — short by
    /// **exactly 342 = T bytes**, one per mask path. `put` writes
    /// `varint(path.len())` before every path and the mask branch of
    /// `proof_bytes` charges nothing for it (the main-column branch has the same
    /// omission; there it is absorbed by the `9·n_cols` framing constant of the
    /// pin below, which the mask has no counterpart to).
    ///
    /// Why it is not caught: `the_structural_ligero_size_is_pinned_against_the_
    /// measured_one` (`zkml_proto::proof_wire::tests`) is an EXACT two-sided
    /// identity — `measured == structural + 24 + 9·n_cols` — written precisely
    /// because eight mutants of `proof_bytes` survived a one-sided bound. Its
    /// fixture is `x0_open`, an OPEN commitment, so the mask term has NO
    /// coverage at all: any future change to the mask's framing is silent in
    /// exactly the way that pin exists to prevent.
    ///
    /// THE FIX (stated, not applied — `proof_bytes` is production code another
    /// worktree is editing). Either, in `LigeroProofExt::proof_bytes`
    /// (`zkml-reduction/src/hash_pcs.rs`), charge the framing the codec writes:
    ///
    /// ```text
    /// // per main column AND per mask query, one varint for the path length:
    /// ... + varint(path.len()) + path.iter().map(|_| idx_width).sum()
    /// ```
    ///
    /// which moves a reported number everywhere `proof_bytes` is summed
    /// (`resident::model::train_sound`, `examples/ccast_site_rho`,
    /// `examples/cwexp_ab`); or — the smaller diff — leave the formula and
    /// EXTEND the exact pin with a masked arm — the measurement says the
    /// constant is exactly `+ 1·mask_cols.len()` — on a hiding fixture, so the
    /// term is pinned rather than correct. Either way the mask must stop being the one
    /// part of an opening no identity covers.
    /// FIXED the same day: the mask branch of `proof_bytes` now charges the
    /// path's varint length prefix, and this is the gate that keeps it exact.
    #[test]
    fn proof_bytes_counts_the_mask_as_the_codec_writes_it() {
        use zkml_reduction::proof_wire::ProofWire;
        let f = mask_fixture(26);
        let mut t = Transcript::new(b"pb");
        let (_value, proof) = f.pcs.open_ext(&f.st, &f.point, &mut t);
        let (v, cols) = proof.wire_parts();
        let stripped = LigeroProofExt::from_wire_parts(v.clone(), cols.clone());
        let (mut full, mut base) = (Vec::new(), Vec::new());
        proof.put(&mut full);
        stripped.put(&mut base);
        let mask_wire = full.len() - base.len();
        let mask_pb = proof.proof_bytes() - stripped.proof_bytes();
        println!(
            "[M] the mask row: {mask_wire} B written by the codec, {mask_pb} B counted by proof_bytes()              (drift {} B over T={} queries)",
            mask_pb as i64 - mask_wire as i64,
            f.pcs.queries
        );
        assert_eq!(mask_pb, mask_wire, "proof_bytes() does not count the mask as the codec writes it");
    }

    /// **MORE OPENINGS DO NOT HELP.** `channel_b_the_mask_row_defeats_the_solve_
    /// on_a_hiding_commitment` runs the solver at exactly `⌈m_rows/2⌉`, the
    /// count that used to be enough; the obvious next move for an observer is to
    /// collect more. It cannot work for a counting reason: each opening
    /// contributes `m_cols` equations and `m_cols + pad` FRESH unknowns (the
    /// mask, minus the one coordinate `⟨eq_col, r⟩ = 0` spends, plus the
    /// unknown-to-the-observer product `ρ·v`), so every extra proof makes the
    /// system MORE underdetermined, not less. Executed at 4× the count.
    #[test]
    fn channel_b_four_times_the_openings_still_do_not_recover_a_hiding_tensor() {
        let t = LigeroPcs::shipped().queries;
        let n_vars = 16usize;
        let m_rows = 1usize << (n_vars - lc_split(n_vars, t));
        let n = 4 * m_rows.div_ceil(2);
        let (rows, m_cols, rank, exact, _) = channel_b_extract(n_vars, n, 5, true);
        println!(
            "[M] channel B (hiding): n_vars={n_vars} m_rows={rows} m_cols={m_cols}: rank {rank}/{rows} \
             from N={n} honest openings (4× the pre-v17 count) -> bit-exact={exact:?}"
        );
        assert_eq!(rank, rows, "the public coefficient side must still be full rank");
        assert_eq!(exact, Some(false), "4× the openings recovered the tensor — the mask is not per-opening");
    }

    /// **LIVE (privacy, deviating prover): A ZERO MASK VERIFIES, AND ONE
    /// CONFORMING PROOF THEN HANDS BACK THE BARE ROW.** `r = 0` is a legal point
    /// of the hyperplane `⟨eq_col, r⟩ = 0`, so every check passes — the
    /// evaluation check, all `T` column checks, both Merkle paths, the codec —
    /// and `v' = ρ·v`, from which the observer divides out the PUBLIC `ρ` and
    /// reads `v = eq_row(z)ᵀ·M` exactly. Channel B is back at `⌈m_rows/2⌉`
    /// proofs against a prover that does this, and NOTHING in the proof
    /// distinguishes it from a masked one.
    ///
    /// This is not a soundness break (no false statement is proven) and it is
    /// not reachable through the shipped `open_ext`, which draws OS entropy per
    /// opening. It is the statement that **the mask is a PROVER-SIDE PROMISE,
    /// not a verified property** — the same standing shape as `fresh_pad` for
    /// channel C, and the same shape as [[hiding-defeats-expectation-channel]]:
    /// an auditor holding a `.zkp` cannot tell a hiding opening from an opening
    /// that merely declares itself one. Anything that quotes "channel B is
    /// closed" is quoting a property of the prover BINARY.
    ///
    /// THE FIX (stated): there is none available to the verifier without
    /// proving the mask's distribution, which is the recursion this project
    /// ruled out. What is available is prover-side and belongs in
    /// `fresh_mask_row`: it already draws `len` elements and spends one on the
    /// constraint, so a debug-assert that the drawn row is nonzero on the pad
    /// block costs nothing and turns a regression (a seeded RNG, a zeroed
    /// buffer, a `Vec::with_capacity` that ships zeros) from invisible into
    /// loud. `v_prime_masks_the_pad_block_or_channel_c_reads_it_off` is the
    /// same check from the outside, and is the gate that stays green.
    #[test]
    #[ignore = "BY DESIGN, documented: the verifier cannot attest the mask's distribution without proving it; the shipped prover now asserts a nonzero mask in fresh_mask_row. This test builds the zero mask through a test-only opener to show what the .zkp alone does not rule out"]
    fn a_zero_mask_verifies_and_gives_the_bare_row_back() {
        use ark_ff::Field;
        let f = mask_fixture(27);
        let (v, value, _, _) = row_value_eq(&f);
        let zero = vec![Ext::zero(); v.len()];
        let mut t = Transcript::new(b"zero");
        let (val, proof, rho) = open_ext_with_mask(&f.pcs, &f.st, &f.point, &mut t, &zero, value, false);
        assert_eq!(val, value);
        let mut vt = Transcript::new(b"zero");
        assert!(
            f.pcs.verify_ext(&f.c, &f.point, val, &proof, f.n_vars, &mut vt),
            "a zero mask was refused — then the verifier checks the mask's distribution after all"
        );
        let inv = rho.inverse().unwrap();
        let bare: Vec<Ext> = proof.wire_parts().0.iter().map(|x| *x * inv).collect();
        assert_eq!(bare, v, "ρ⁻¹·v' is not the bare row");
        println!("[M] zero mask: the opening VERIFIES and ρ⁻¹·v' is eq_row(z)ᵀ·M exactly");
    }
}

/// Tests: the hiding pad and the commit's `registered` answer.
#[cfg(test)]
impl<F: FftField> LigeroProverState<F> {
    pub(crate) fn pad_for_test(&self) -> (&[F], bool) {
        (&self.pad, self.registered)
    }

    /// Which of (message, pad, codeword) are pinned store entries (R-12 (b0)).
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn held_for_test(&self) -> [bool; 3] {
        [self.msg.is_pinned(), self.pad.is_pinned(), self.encoded_col.is_pinned()]
    }

    /// True if the state keeps a device copy of its message (`gpu_msg`).
    #[cfg(feature = "cuda_kernels")]
    pub(crate) fn has_gpu_msg_for_test(&self) -> bool {
        self.gpu_msg.is_some()
    }
}
