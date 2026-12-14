//! **The extension-challenge product sum-check — the VERIFIER half.**
//!
//! `TCB_SPLIT_MAP.md` stratum 1: the first module split ITEM BY ITEM rather than
//! moved whole. What is here is what an auditor runs —
//!
//! * the **`V`** items: [`verify`], [`verify_ext`], [`verify3_ext`],
//!   [`verify_batch_instances_ext`]. Each is a pure function of (claim, proof,
//!   transcript): no device, no env var, no witness.
//! * the **`S`** items both parties must agree on bit-exactly: the proof structs,
//!   the Lagrange interpolations [`interp3`]/[`interp4`], the folds and the MLE
//!   evaluations [`eval_base_at_ext`]/[`eval_ext_mle`], and — load-bearing — the
//!   round-poly absorbs [`absorb_ext`]/[`absorb_ext4`], which DEFINE the
//!   Fiat-Shamir image. A second copy of those two would let prover and verifier
//!   draw different challenges from the same proof bytes.
//!
//! What stayed in `zkml_proto::sumcheck_ext` is every `prove_*`, every round-poly
//! builder, and every `*_accel` / `restrict_*` routine — the last of which are the
//! ONLY reason that module still names `crate::gpu_ntt`. The auditor's half
//! reaches no device path at all, and this crate cannot even name one.
//!
//! `zkml_proto::sumcheck_ext` re-exports everything here, so every call site in
//! the prover is unchanged and so is every transcript image.

use crate::goldilocks::{challenge_goldilocks2, ext_mul, ext_mul_base, Goldilocks, Ext};
use crate::transcript::Transcript;
use ark_ff::{Field, One};
use rayon::prelude::*;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Parallelize the per-round map-reduce / fold only above this many pairs; below
/// it the rayon dispatch dominates the tiny loop (mirrors `sumcheck.rs`).
pub fn par_min_pairs() -> usize {
    1 << 12
}

/// Embed a base element into the extension (X-part zero).
pub use crate::goldilocks::lift;

/// Absorb an extension round-polynomial as its two base limbs (so the transcript
/// binding is unambiguous and the verifier mirrors it exactly).
pub fn absorb_ext(transcript: &mut Transcript, rp: &[E; 3]) {
    transcript.absorb_ext_slice(rp);
}

/// One round message of degree 2 under the statement's round form (spec
/// v1.4.4 11.9b (b)). Below version 4 (form a): check `s(0) + s(1) = claim`
/// and absorb the 3 values. Version 4 (form b): the message holds `s(0)` and
/// `s(2)` (the `s(1)` slot is never read), `s(1) = claim - s(0)`, and the 2
/// values are absorbed. Returns the 3 evaluations, or `None` on a refusal.
pub fn round_msg3(rp: &[E; 3], claim: E, transcript: &mut Transcript) -> Option<[E; 3]> {
    if crate::skel::v4port::round_form_b() {
        transcript.absorb_ext_slice(&[rp[0], rp[2]]);
        return Some([rp[0], claim - rp[0], rp[2]]);
    }
    if rp[0] + rp[1] != claim {
        return None;
    }
    absorb_ext(transcript, rp);
    Some(*rp)
}

/// [`round_msg3`] for degree 3: form (b) holds `s(0), s(2), s(3)`.
pub fn round_msg4(rp: &[E; 4], claim: E, transcript: &mut Transcript) -> Option<[E; 4]> {
    if crate::skel::v4port::round_form_b() {
        transcript.absorb_ext_slice(&[rp[0], rp[2], rp[3]]);
        return Some([rp[0], claim - rp[0], rp[2], rp[3]]);
    }
    if rp[0] + rp[1] != claim {
        return None;
    }
    absorb_ext4(transcript, rp);
    Some(*rp)
}

/// Lagrange-interpolate the degree-≤2 poly through (0,e0),(1,e1),(2,e2) at `r`.
pub fn interp3(evals: &[E; 3], r: E) -> E {
    let two = lift(B::from(2u64));
    let two_inv = two.inverse().unwrap();
    let l0 = (r - E::one()) * (r - two) * two_inv;
    let l1 = -(r * (r - two));
    let l2 = r * (r - E::one()) * two_inv;
    evals[0] * l0 + evals[1] * l1 + evals[2] * l2
}

/// Fold a BASE vector by an extension challenge → extension vector (round 0).
pub fn fold_base_by_ext(e: &[B], r: E) -> Vec<E> {
    fold_base_by_ext_from(e.len(), |i| e[i], r)
}

/// [`fold_base_by_ext`] over a base multilinear that is **decoded on the fly**
/// instead of materialized.
///
/// # Why this exists
///
/// Round 0 is the ONLY round that reads the base vector, and it reads each entry
/// exactly twice, in one pass. So a caller that would have to BUILD the base
/// vector first — decode `2^n` reveal records into field elements, say — is
/// paying an `8·2^n`-byte allocation and a separate serial pass for a buffer
/// that dies one round later.
///
/// MEASURED at the master↔fp8 tie's real width (`2^28`): the two decodes it
/// removes were `sub.vfy.tie.mat_out` 2.39 s / `sub.vfy.tie.mat_wide` 3.02 s of
/// a 19.75 s verify, and **2 GiB each** of transient. Fusing them here also
/// PARALLELISES them for free — the decode inherits this function's rayon split,
/// and both leaves were single-threaded `iter().map()`s.
///
/// Bit-identical to `fold_base_by_ext` on the same values, and not by argument:
/// `fold_base_by_ext` is now literally this function with `src = |i| e[i]`.
///
/// `src` is called `2 · (len/2)` times, once per element; it must be a pure
/// function of the index (it is called from several rayon workers).
pub fn fold_base_by_ext_from<S: Fn(usize) -> B + Sync>(len: usize, src: S, r: E) -> Vec<E> {
    let half = len / 2;
    let body = |k: usize| {
        let a = src(2 * k);
        lift(a) + ext_mul_base(&r, &(src(2 * k + 1) - a))
    };
    if half >= par_min_pairs() {
        (0..half).into_par_iter().map(body).collect()
    } else {
        (0..half).map(body).collect()
    }
}

/// Fold an EXTENSION vector by an extension challenge.
pub fn fold_ext(e: &[E], r: E) -> Vec<E> {
    let half = e.len() / 2;
    let body = |k: usize| e[2 * k] + ext_mul(&r, &(e[2 * k + 1] - e[2 * k]));
    if half >= par_min_pairs() {
        (0..half).into_par_iter().map(body).collect()
    } else {
        (0..half).map(body).collect()
    }
}

#[derive(Clone, Debug)]
pub struct SumcheckExtProof {
    /// Per-round degree-≤2 polynomials (evals at 0,1,2), in the extension. Round
    /// 0 carries a lifted base poly (X-part zero); rounds ≥1 are genuine ext.
    pub round_polys: Vec<[E; 3]>,
}

/// Verify a base-sum / extension-challenge product sum-check. Returns the
/// extension point and the expected final product `f(point)·g(point)`.
pub fn verify(
    claimed_sum: B,
    n_vars: usize,
    proof: &SumcheckExtProof,
    transcript: &mut Transcript,
) -> Option<(Vec<E>, E)> {
    if proof.round_polys.len() != n_vars {
        return None;
    }
    let mut expected = lift(claimed_sum);
    let mut point = Vec::with_capacity(n_vars);
    for rp in &proof.round_polys {
        let rp = round_msg3(rp, expected, transcript)?;
        let r = challenge_goldilocks2(transcript);
        expected = interp3(&rp, r);
        point.push(r);
    }
    Some((point, expected))
}

#[derive(Clone, Debug)]
pub struct BatchInstancesExtProof {
    pub round_polys: Vec<[E; 3]>, // the α-combined degree-2 round polys
    pub f_finals: Vec<E>,         // per-instance f_h(point)
    pub g_finals: Vec<E>,         // per-instance g_h(point)
}

/// Verifier for [`prove_batch_instances_ext`]. `claimed_sums[h]` = s_h (from the
/// caller's incoming claims). On success returns the shared `point` and echoes
/// the per-instance finals so the caller can form the reduced operand claims.
pub fn verify_batch_instances_ext(
    claimed_sums: &[E],
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &BatchInstancesExtProof,
) -> Option<(Vec<E>, Vec<E>, Vec<E>)> {
    let m = claimed_sums.len();
    if proof.round_polys.len() != n_vars || proof.f_finals.len() != m || proof.g_finals.len() != m {
        return None;
    }
    // Mirror of the prover: the claims are bound before the RLC challenge.
    transcript.absorb_ext_slice(claimed_sums);
    let alpha = challenge_goldilocks2(transcript);
    let mut powers = Vec::with_capacity(m);
    let mut p = E::one();
    for _ in 0..m {
        powers.push(p);
        p *= alpha;
    }
    let mut expected: E = powers.iter().zip(claimed_sums).map(|(&pw, &s)| pw * s).sum();
    let mut point = Vec::with_capacity(n_vars);
    for rp in &proof.round_polys {
        let rp = round_msg3(rp, expected, transcript)?;
        let r = challenge_goldilocks2(transcript);
        expected = interp3(&rp, r);
        point.push(r);
    }
    let got: E = (0..m).map(|h| powers[h] * proof.f_finals[h] * proof.g_finals[h]).sum();
    if got != expected {
        return None;
    }
    Some((point, proof.f_finals.clone(), proof.g_finals.clone()))
}

#[derive(Clone, Debug)]
pub struct Sumcheck3ExtProof {
    pub round_polys: Vec<[E; 4]>,
}

/// Absorb a degree-3 extension round polynomial as its base limbs.
pub fn absorb_ext4(transcript: &mut Transcript, rp: &[E; 4]) {
    transcript.absorb_ext_slice(rp);
}

/// Lagrange-interpolate the degree-≤3 poly through (0..3, evals) at `r`.
pub fn interp4(evals: &[E; 4], r: E) -> E {
    let one = E::one();
    let two = lift(B::from(2u64));
    let three = lift(B::from(3u64));
    let six_inv = lift(B::from(6u64)).inverse().unwrap();
    let two_inv = two.inverse().unwrap();
    let l0 = -(r - one) * (r - two) * (r - three) * six_inv;
    let l1 = r * (r - two) * (r - three) * two_inv;
    let l2 = -r * (r - one) * (r - three) * two_inv;
    let l3 = r * (r - one) * (r - two) * six_inv;
    evals[0] * l0 + evals[1] * l1 + evals[2] * l2 + evals[3] * l3
}

/// Verify a degree-3 fully-extension product sum-check. Returns the point and
/// the expected final product `f(point)·g(point)·h(point)`.
pub fn verify3_ext(
    claimed_sum: E,
    n_vars: usize,
    proof: &Sumcheck3ExtProof,
    transcript: &mut Transcript,
) -> Option<(Vec<E>, E)> {
    if proof.round_polys.len() != n_vars {
        return None;
    }
    let mut expected = claimed_sum;
    let mut point = Vec::with_capacity(n_vars);
    for rp in &proof.round_polys {
        let rp = round_msg4(rp, expected, transcript)?;
        let r = challenge_goldilocks2(transcript);
        expected = interp4(&rp, r);
        point.push(r);
    }
    Some((point, expected))
}

/// Evaluate a base-field multilinear at an extension point (fold fully).
pub fn eval_base_at_ext(evals: &[B], point: &[E]) -> E {
    eval_base_at_ext_from(evals.len(), |i| evals[i], point)
}

/// [`eval_base_at_ext`] over a base multilinear **decoded on the fly** — see
/// [`fold_base_by_ext_from`] for why. Only round 0 touches `src`; every later
/// round folds the extension vector that round 0 produced, so the base vector
/// never has to exist.
pub fn eval_base_at_ext_from<S: Fn(usize) -> B + Sync>(len: usize, src: S, point: &[E]) -> E {
    let mut cur = fold_base_by_ext_from(len, src, point[0]);
    for &r in &point[1..] {
        cur = fold_ext(&cur, r);
    }
    cur[0]
}

/// Evaluate an already-extension multilinear at an extension point.
pub fn eval_ext_mle(evals: &[E], point: &[E]) -> E {
    let mut cur = evals.to_vec();
    for &r in point {
        cur = fold_ext(&cur, r);
    }
    cur[0]
}

/// Verify a fully-extension product sum-check (`prove_ext`). Returns the
/// extension point and the expected final product `f(point)·g(point)`.
pub fn verify_ext(
    claimed_sum: E,
    n_vars: usize,
    proof: &SumcheckExtProof,
    transcript: &mut Transcript,
) -> Option<(Vec<E>, E)> {
    if proof.round_polys.len() != n_vars {
        return None;
    }
    let mut expected = claimed_sum;
    let mut point = Vec::with_capacity(n_vars);
    for rp in &proof.round_polys {
        let rp = round_msg3(rp, expected, transcript)?;
        let r = challenge_goldilocks2(transcript);
        expected = interp3(&rp, r);
        point.push(r);
    }
    Some((point, expected))
}

/// Evaluate a base multilinear at MANY extension points — the CPU REFERENCE,
/// and the one the auditor runs.
///
/// Same shape as [`crate::cast::absorb_revealed`] (TCB_SPLIT_MAP.md §7.4): the
/// prover-side twin in `zkml_proto::sumcheck_ext` is a DISPATCHER that offloads
/// to `gpu_ntt::eval_base_at_ext_multi_gpu` above ~2^20, and a device driver
/// cannot enter the auditor's TCB. The two are bit-exact (the GPU restriction is
/// exact field arithmetic, gated by `eval_base_at_ext_gpu_matches_cpu`), so the
/// claim values — and therefore the transcript — are identical whichever ran.
///
/// Points are independent, so several are evaluated in parallel; order is
/// preserved by the indexed collect and each [`eval_base_at_ext`] is
/// deterministic, so the result is bit-identical to the serial map. Single-point
/// callers take the serial branch (no rayon overhead; the inner fold is still
/// parallel).
pub fn eval_base_at_ext_multi(evals: &[Goldilocks], points: &[Vec<Ext>]) -> Vec<Ext> {
    eval_base_at_ext_multi_from(evals.len(), |i| evals[i], points)
}

/// [`eval_base_at_ext_multi`] over a base multilinear **decoded on the fly** —
/// see [`fold_base_by_ext_from`].
///
/// COSTS `src` ONCE PER POINT, not once in total, because each point's round 0
/// is its own pass. That is a deliberate trade and it is the right one here:
/// the decode this replaces was SERIAL, so `P` parallel decodes inside the folds
/// beat one serial decode outside them for any `P` below the thread count — and
/// it removes a full base-width allocation that used to live alongside the
/// folds. If a caller ever has more points than cores, materialize instead.
pub fn eval_base_at_ext_multi_from<S: Fn(usize) -> Goldilocks + Sync>(
    len: usize,
    src: S,
    points: &[Vec<Ext>],
) -> Vec<Ext> {
    if points.len() > 1 {
        points.par_iter().map(|p| eval_base_at_ext_from(len, &src, p)).collect()
    } else {
        points.iter().map(|p| eval_base_at_ext_from(len, &src, p)).collect()
    }
}
