//! STARK bet, WS4: base-witness / extension-challenge product sum-check.
//!
//! The soundness fix from `archive:soundness`: keep the WITNESS in base Goldilocks
//! (cheap, and where the FP8 integers live) but draw every Fiat–Shamir CHALLENGE
//! from the degree-2 extension GF(p²), so the Schwartz–Zippel error per check is
//! ~deg/p² ≈ 2^-127 instead of the base field's ~2^-63.
//!
//! This is the (Goldilocks, Goldilocks2)-specialized product sum-check — the
//! engine the five reduction primitives (`matmul_virtual`, `sum_virtual`,
//! `sumsq_virtual`, `batch_*`, `matmul_public_b`) will be migrated onto. Round 0
//! is computed in BASE (the full 2^n pass, the dominant cost stays cheap); after
//! the first extension challenge the folded state lives in the extension.
//!
//! Mirrors `sumcheck::{prove,verify}` (same degree-≤2 round-poly-at-{0,1,2}
//! convention, same fold `e[k] = e[2k] + r·(e[2k+1]-e[2k])`), so migrating a
//! primitive is a type/challenge swap, not a redesign.

use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::transcript::Transcript;

// **The VERIFIER half of this module lives in `zkml_reduction::sumcheck_ext`**
// (TCB_SPLIT_MAP.md stratum 1): the four `verify_*` entry points plus the `S`
// items both parties must produce bit-identically — the proof structs, the
// Lagrange interpolations, the folds, the MLE evaluations, and the round-poly
// absorbs that ARE the Fiat-Shamir image. Re-exported, so
// `crate::sumcheck_ext::verify_ext` and friends still resolve everywhere and no
// transcript byte moves.
//
// What remains below is prover-only: the round-poly builders, every `prove_*`,
// and the `*_accel` / `restrict_*` routines — the sole reason this module still
// names `crate::gpu_ntt`.
pub use zkml_reduction::sumcheck_ext::*;
use ark_ff::{One, Zero};
use rayon::prelude::*;

type B = Goldilocks;
type E = crate::goldilocks::Ext;









/// Round poly for Σ f·g with f,g in BASE (round 0). Evals at X=0,1,2.
fn round_poly_base(f: &[B], g: &[B]) -> (B, B, B) {
    let half = f.len() / 2;
    let body = |k: usize| {
        let (f0, f1, g0, g1) = (f[2 * k], f[2 * k + 1], g[2 * k], g[2 * k + 1]);
        (f0 * g0, f1 * g1, (f1 + f1 - f0) * (g1 + g1 - g0))
    };
    if half >= par_min_pairs() {
        (0..half)
            .into_par_iter()
            .map(body)
            .reduce(|| (B::zero(), B::zero(), B::zero()), |(a, b, c), (x, y, z)| (a + x, b + y, c + z))
    } else {
        let (mut s0, mut s1, mut s2) = (B::zero(), B::zero(), B::zero());
        for k in 0..half {
            let (p0, p1, p2) = body(k);
            s0 += p0;
            s1 += p1;
            s2 += p2;
        }
        (s0, s1, s2)
    }
}

/// Round poly for Σ f·g with f,g in the EXTENSION (rounds ≥ 1).
pub(crate) fn round_poly_ext(f: &[E], g: &[E]) -> [E; 3] {
    let half = f.len() / 2;
    let body = |k: usize| {
        let (f0, f1, g0, g1) = (f[2 * k], f[2 * k + 1], g[2 * k], g[2 * k + 1]);
        (f0 * g0, f1 * g1, (f1 + f1 - f0) * (g1 + g1 - g0))
    };
    let (s0, s1, s2) = if half >= par_min_pairs() {
        (0..half)
            .into_par_iter()
            .map(body)
            .reduce(|| (E::zero(), E::zero(), E::zero()), |(a, b, c), (x, y, z)| (a + x, b + y, c + z))
    } else {
        let (mut s0, mut s1, mut s2) = (E::zero(), E::zero(), E::zero());
        for k in 0..half {
            let (p0, p1, p2) = body(k);
            s0 += p0;
            s1 += p1;
            s2 += p2;
        }
        (s0, s1, s2)
    };
    [s0, s1, s2]
}







/// Prove `Σ_x f(x)·g(x)` for base-field `f,g`, with extension-field challenges.
/// Returns (base sum, proof, extension point, f(point), g(point)).
pub fn prove(f: &[B], g: &[B], transcript: &mut Transcript) -> (B, SumcheckExtProof, Vec<E>, E, E) {
    assert_eq!(f.len(), g.len());
    let n = f.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, f.len(), "power-of-two length");

    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);

    // Round 0: computed in base (the dominant full-length pass), lifted for FS.
    let (b0, b1, b2) = round_poly_base(f, g);
    let claimed_sum = b0 + b1;
    let rp0 = [lift(b0), lift(b1), lift(b2)];
    zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &rp0);
    let r0 = challenge_goldilocks2(transcript);
    round_polys.push(rp0);
    point.push(r0);
    let mut fe = fold_base_by_ext(f, r0);
    let mut ge = fold_base_by_ext(g, r0);

    // Rounds 1..n: everything in the extension.
    for _ in 1..n {
        let rp = round_poly_ext(&fe, &ge);
        zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &rp);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(rp);
        point.push(r);
        fe = fold_ext(&fe, r);
        ge = fold_ext(&ge, r);
    }
    (claimed_sum, SumcheckExtProof { round_polys }, point, fe[0], ge[0])
}



// ---------------------------------------------------------------------------
// BATCHED-INSTANCES product sum-check (#2): fold N independent product
// sum-checks `Σ_x f_h(x)·g_h(x)` (h = 0..N, all arity `n`, all in the extension)
// into ONE n-round sum-check via a random-linear-combination challenge α:
//     Σ_h α^h·s_h  =  Σ_x Σ_h α^h·f_h(x)·g_h(x).
// The combined round poly is Σ_h α^h·round_poly_ext(fe_h, ge_h) — still
// degree ≤2 — so the reduction is bit-compatible with running N separate
// `prove_ext`s, but the transcript is walked ONCE (n rounds, not N·n) and the
// per-round per-instance work parallelizes. This is what lets the attention
// interior's per-head sum-checks (dozens of tiny 2^5–2^11 instances, previously
// serialized by the transcript) collapse to one sum-check whose combined width
// is GPU-worthy. All N instances reduce to claims at the SAME point.
// ---------------------------------------------------------------------------



/// The full-GPU-resident prove path master switch (`ZKML_GPU_RESIDENT=1`, default
/// OFF). Gates the device-resident dataflow (restrict→sum-check seam kept on-
/// device, resident cast pile) added for the batch-64 rearchitecture. The CPU
/// prover stays the bit-exact oracle when this is off. Single source of truth so
/// every resident dispatch site reads the same flag (mirrors the
/// `ZKML_GPU_BATCH_SUMCHECK`/`ZKML_GPU_OPERAND_BUILD` idiom).
#[inline]
pub fn resident_enabled() -> bool {
    std::env::var("ZKML_GPU_RESIDENT").map(|v| v == "1").unwrap_or(false)
}

/// Prove N product sum-checks at once (see module note). The claimed sums are
/// the callers' incoming claim values (the verifier recomputes the RLC target
/// from them + α), so they are NOT stored in the proof. Returns the shared
/// `point` and the proof; `proof.{f,g}_finals[h]` are `f_h(point)`, `g_h(point)`.
pub fn prove_batch_instances_ext(
    fs: &[Vec<E>],
    gs: &[Vec<E>],
    transcript: &mut Transcript,
) -> (Vec<E>, BatchInstancesExtProof) {
    assert_eq!(fs.len(), gs.len(), "instance count mismatch");
    assert!(!fs.is_empty(), "at least one instance");
    let m = fs.len();
    let n = fs[0].len().trailing_zeros() as usize;
    for (f, g) in fs.iter().zip(gs) {
        assert_eq!(f.len(), 1usize << n, "all instances share arity");
        assert_eq!(g.len(), 1usize << n, "f_h/g_h length mismatch");
    }
    // GPU dispatch — OFF by default (opt-in via ZKML_GPU_BATCH_SUMCHECK=1). IT MUST
    // STAY HERE, BEFORE THE FIRST TRANSCRIPT WRITE. `prove_batch_instances_ext_gpu`
    // is a SELF-CONTAINED drop-in: it recomputes the per-instance claimed sums and
    // performs the claims-binding absorb ITSELF (its operands are host-side at this
    // seam), exactly as the block below does, and only then squeezes α. If the
    // dispatch is moved after the absorb, the sums are absorbed TWICE on the GPU
    // path while `verify_batch_instances_ext` absorbs them once → the prover draws
    // a different α than the verifier and every proof this path emits is REJECTED.
    // That was the state of this file until the ordering gates below were added
    // (`gpu_batch_dispatch_precedes_the_claims_absorb`,
    // `dispatching_after_the_claims_absorb_double_binds_and_is_rejected`).
    //
    // MEASURED on the RTX PRO 6000 the per-instance-context path is only break-even
    // at best and up to 10× SLOWER for many tiny instances (2m tiny kernel launches
    // per round, launch-latency bound), so it stays opt-in; the bit-exact gate
    // `prove_batch_instances_ext_gpu_matches_cpu_bitexact` keeps the building block
    // live. Dispatching first also skips the redundant O(m·2^n) sum pass below.
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        let opt_in = std::env::var("ZKML_GPU_BATCH_SUMCHECK").map(|v| v == "1").unwrap_or(false);
        if opt_in && n >= 1 && m * (1usize << n) >= (1 << 13) {
            // ZKML-DISPATCH-UNREGISTERED: host-prover accelerator, opt-in and OFF by
            // default (measured up to 10x slower for many tiny instances). No keyed
            // leaf of its own; the resident twin is `res.sumcheck_batch`.
            return crate::gpu_ntt::prove_batch_instances_ext_gpu(fs, gs, transcript);
        }
    }
    // BIND THE CLAIMS BEFORE THE RLC CHALLENGE. This reduction accepts iff
    // `sum_h alpha^h (s_h - <f_h,g_h>) = 0`; if `alpha` is squeezed first that is
    // ONE linear equation in the claimed sums and a prover solves it for one of
    // them — an arbitrary lie in one instance, paid for by another, usually
    // emitting a byte-identical downstream claim. Demonstrated by execution.
    // Fixing the sums first makes it a nonzero polynomial in `alpha`.
    //
    // The prover recomputes the sums rather than taking them as an argument, so
    // no caller changes: an honest prover's values are exactly the verifier's
    // `claimed_sums`. One extra O(m·2^n) pass, i.e. ~1/n of the fold work.
    let sums: Vec<E> = fs
        .par_iter()
        .zip(gs)
        .map(|(f, g)| f.iter().zip(g).fold(E::zero(), |acc, (&a, &b)| acc + a * b))
        .collect();
    transcript.absorb_ext_slice(&sums);
    let alpha = challenge_goldilocks2(transcript);
    let mut powers = Vec::with_capacity(m);
    let mut p = E::one();
    for _ in 0..m {
        powers.push(p);
        p *= alpha;
    }
    if let Some((round_polys, point, f_finals, g_finals)) = crate::gpu1to1_hook_t!(
        K3,
        "HK3b:k3.batch",
        transcript,
        crate::gpu1to1::k3::hook_batch(fs, gs, &powers, transcript)
    ) {
        return (point, BatchInstancesExtProof { round_polys, f_finals, g_finals });
    }

    let mut fes: Vec<Vec<E>> = fs.to_vec();
    let mut ges: Vec<Vec<E>> = gs.to_vec();
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    for _ in 0..n {
        let combined: [E; 3] = (0..m)
            .into_par_iter()
            .map(|h| {
                let rp = round_poly_ext(&fes[h], &ges[h]);
                [powers[h] * rp[0], powers[h] * rp[1], powers[h] * rp[2]]
            })
            .reduce(|| [E::zero(); 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
        zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &combined);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(combined);
        point.push(r);
        fes = fes.par_iter().map(|fe| fold_ext(fe, r)).collect();
        ges = ges.par_iter().map(|ge| fold_ext(ge, r)).collect();
    }
    let f_finals: Vec<E> = fes.iter().map(|fe| fe[0]).collect();
    let g_finals: Vec<E> = ges.iter().map(|ge| ge[0]).collect();
    (point, BatchInstancesExtProof { round_polys, f_finals, g_finals })
}


/// The round loop of [`prove_batch_instances_ext`] after the claims absorb and the
/// alpha squeeze, on host operands (the named fallback of the device batch seam
/// when its setup fails before round 1). `powers[h]` are the alpha powers.
pub(crate) fn prove_batch_instances_host_tail(
    fs: &[Vec<E>],
    gs: &[Vec<E>],
    powers: &[E],
    transcript: &mut Transcript,
) -> (Vec<E>, BatchInstancesExtProof) {
    let m = fs.len();
    let n = fs[0].len().trailing_zeros() as usize;
    let mut fes: Vec<Vec<E>> = fs.to_vec();
    let mut ges: Vec<Vec<E>> = gs.to_vec();
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    for _ in 0..n {
        let combined: [E; 3] = (0..m)
            .into_par_iter()
            .map(|h| {
                let rp = round_poly_ext(&fes[h], &ges[h]);
                [powers[h] * rp[0], powers[h] * rp[1], powers[h] * rp[2]]
            })
            .reduce(|| [E::zero(); 3], |a, b| [a[0] + b[0], a[1] + b[1], a[2] + b[2]]);
        zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &combined);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(combined);
        point.push(r);
        fes = fes.par_iter().map(|fe| fold_ext(fe, r)).collect();
        ges = ges.par_iter().map(|ge| fold_ext(ge, r)).collect();
    }
    let f_finals: Vec<E> = fes.iter().map(|fe| fe[0]).collect();
    let g_finals: Vec<E> = ges.iter().map(|ge| ge[0]).collect();
    (point, BatchInstancesExtProof { round_polys, f_finals, g_finals })
}


// ---------------------------------------------------------------------------
// Degree-3 fully-extension product sum-check (Σ f·g·h) — the engine behind the
// chained Hadamard reduction (eq·a·b) on extension challenges. Mirrors
// `sumcheck::{prove3,verify3}` (same evals-at-{0,1,2,3} + fold convention).
// ---------------------------------------------------------------------------







/// Round poly for Σ f·g·h with all three in the extension. Evals at X=0,1,2,3.
pub(crate) fn round_poly3_ext(f: &[E], g: &[E], h: &[E]) -> [E; 4] {
    let half = f.len() / 2;
    let body = |k: usize| {
        let (f0, f1) = (f[2 * k], f[2 * k + 1]);
        let (g0, g1) = (g[2 * k], g[2 * k + 1]);
        let (h0, h1) = (h[2 * k], h[2 * k + 1]);
        let (fd, gd, hd) = (f1 - f0, g1 - g0, h1 - h0);
        let (f2, g2, h2) = (f1 + fd, g1 + gd, h1 + hd);
        let (f3, g3, h3) = (f2 + fd, g2 + gd, h2 + hd);
        (f0 * g0 * h0, f1 * g1 * h1, f2 * g2 * h2, f3 * g3 * h3)
    };
    let (s0, s1, s2, s3) = if half >= par_min_pairs() {
        (0..half)
            .into_par_iter()
            .map(body)
            .reduce(|| (E::zero(), E::zero(), E::zero(), E::zero()), |(a, b, c, d), (w, x, y, z)| {
                (a + w, b + x, c + y, d + z)
            })
    } else {
        let (mut s0, mut s1, mut s2, mut s3) = (E::zero(), E::zero(), E::zero(), E::zero());
        for k in 0..half {
            let (p0, p1, p2, p3) = body(k);
            s0 += p0;
            s1 += p1;
            s2 += p2;
            s3 += p3;
        }
        (s0, s1, s2, s3)
    };
    [s0, s1, s2, s3]
}

/// Prove `Σ_x f(x)·g(x)·h(x)` with all operands in the extension. Returns
/// (sum, proof, point, f(point), g(point), h(point)).
pub fn prove3_ext(
    f: &[E],
    g: &[E],
    h: &[E],
    transcript: &mut Transcript,
) -> (E, Sumcheck3ExtProof, Vec<E>, E, E, E) {
    assert_eq!(f.len(), g.len());
    assert_eq!(f.len(), h.len());
    let n = f.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, f.len(), "power-of-two length");
    // `n == 0` never enters a round, so the sum stays 0 and the finals are the
    // inputs themselves (what `fc[0]` returned when `fc` started as `f.to_vec()`).
    if n == 0 {
        return (E::zero(), Sumcheck3ExtProof { round_polys: Vec::new() }, Vec::new(), f[0], g[0], h[0]);
    }
    // Round 0 reads the caller's slices; see the note in `prove_ext`. THREE 2ⁿ
    // copies per call saved, and `sumcheck3_resident` had made three more.
    let rp = round_poly3_ext(f, g, h);
    zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
    let r = challenge_goldilocks2(transcript);
    let folds = [fold_ext(f, r), fold_ext(g, r), fold_ext(h, r)];
    let (proof, point, ff, gf, hf) = prove3_ext_tail(rp, r, folds, n, transcript);
    (rp[0] + rp[1], proof, point, ff, gf, hf)
}

/// Rounds `1..n` of [`prove3_ext`], from the round-0 message, challenge and
/// folds. ONE body for the materialised and the stacked entry, so the two
/// cannot drift after round 0.
fn prove3_ext_tail(
    rp0: [E; 4],
    r0: E,
    [mut fc, mut gc, mut hc]: [Vec<E>; 3],
    n: usize,
    transcript: &mut Transcript,
) -> (Sumcheck3ExtProof, Vec<E>, E, E, E) {
    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    round_polys.push(rp0);
    point.push(r0);
    for _ in 1..n {
        let rp = round_poly3_ext(&fc, &gc, &hc);
        zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
        let r = challenge_goldilocks2(transcript);
        fc = fold_ext(&fc, r);
        gc = fold_ext(&gc, r);
        hc = fold_ext(&hc, r);
        round_polys.push(rp);
        point.push(r);
    }
    (Sumcheck3ExtProof { round_polys }, point, fc[0], gc[0], hc[0])
}

/// Pairs per parallel task in [`stacked_round0`]; also its fold block.
const STACKED_BLK: usize = 1 << 12;

/// One element of a stacked operand: the weight `w` every live slot shares, and
/// each slot's `(f, g)`.
pub type StackedRow<const S: usize> = (E, [[E; 2]; S]);

/// Round 0 of [`prove3_ext`] over a STACKED operand that is never stored —
/// #109 P3. With `(w0, fg) = at(i)`, the three length-`S·n` columns are, at
/// `j·n + i` (slot-major, the layout the `zc_columns_materialized` builders
/// write): `w = w0, f = fg[j][0], g = fg[j][1]` on a `live` slot, and all three
/// ZERO on a dead one (a pad, or a mutated-out slot) whatever `at` returns.
///
/// Returns the round-0 message, its challenge and the three folded columns
/// (length `S·n/2`, the same layout one variable down) — everything
/// `prove3_ext`'s round 0 produces. **Exact, not approximate:** `n` is even, so a
/// round-0 pair `(2k, 2k+1)` never straddles two slots; the message is the same
/// field products summed in another order, with the shared `w` factored out
/// (`Σ_j w·f_j·g_j = w·Σ_j f_j·g_j` — field arithmetic is exact, so
/// distributivity and reordering change no bit); each fold is the same
/// `a + r·(b − a)`. So message and folds equal the materialised path's element
/// for element, and the transcript does not move —
/// `the_stacked_round0_is_the_materialised_round0_element_for_element` is the
/// gate.
///
/// `at` is evaluated TWICE per element (message, then fold once `r` is known):
/// recompute traded for the `3·S·n` E the materialised path writes and then
/// streams twice more.
pub fn stacked_round0<const S: usize>(
    n: usize,
    live: [bool; S],
    at: &(impl Fn(usize) -> StackedRow<S> + Sync),
    transcript: &mut Transcript,
) -> ([E; 4], E, [Vec<E>; 3]) {
    use std::mem::MaybeUninit;
    assert!(n >= 2 && n.is_power_of_two() && S.is_power_of_two(), "n = {n}, S = {S}");
    let half = n / 2;
    let add4 = |a: [E; 4], b: [E; 4]| [a[0] + b[0], a[1] + b[1], a[2] + b[2], a[3] + b[3]];
    // Evaluations at X = 0, 1, 2, 3 of the line through `(a, b)`.
    let line = |a: E, b: E| {
        let d = b - a;
        let x2 = b + d;
        [a, b, x2, x2 + d]
    };
    let rp = (0..half)
        .into_par_iter()
        .with_min_len(STACKED_BLK)
        .map(|k| {
            let ((wa, fa), (wb, fb)) = (at(2 * k), at(2 * k + 1));
            let mut fg = [E::zero(); 4];
            for j in (0..S).filter(|&j| live[j]) {
                let (f, g) = (line(fa[j][0], fb[j][0]), line(fa[j][1], fb[j][1]));
                fg = add4(fg, [f[0] * g[0], f[1] * g[1], f[2] * g[2], f[3] * g[3]]);
            }
            let w = line(wa, wb);
            [w[0] * fg[0], w[1] * fg[1], w[2] * fg[2], w[3] * fg[3]]
        })
        .reduce(|| [E::zero(); 4], add4);
    zkml_reduction::sumcheck_form_b::absorb_round4(transcript, &rp);
    let r = challenge_goldilocks2(transcript);

    // The folds, written once, in parallel, without the single-threaded
    // `vec![zero; ..]` memset: every one of the `3·S` (column, slot) output
    // slices is cut into the same `STACKED_BLK` grid, and task `b` owns block
    // `b` of all of them, so one `at` pair per element feeds all `3·S` writes.
    let mut out: [Vec<E>; 3] = std::array::from_fn(|_| Vec::with_capacity(S * half));
    {
        let mut blocks: Vec<Vec<&mut [MaybeUninit<E>]>> =
            (0..half.div_ceil(STACKED_BLK)).map(|_| Vec::with_capacity(3 * S)).collect();
        for col in out.iter_mut() {
            for slot in col.spare_capacity_mut()[..S * half].chunks_mut(half) {
                for (b, ch) in slot.chunks_mut(STACKED_BLK).enumerate() {
                    blocks[b].push(ch);
                }
            }
        }
        let fold = |a: E, b: E| a + r * (b - a);
        blocks.into_par_iter().enumerate().for_each(|(b, mut cs)| {
            for kk in 0..cs[0].len() {
                let k = b * STACKED_BLK + kk;
                let ((wa, fa), (wb, fb)) = (at(2 * k), at(2 * k + 1));
                let w = fold(wa, wb);
                for j in 0..S {
                    let v = if live[j] {
                        [w, fold(fa[j][0], fb[j][0]), fold(fa[j][1], fb[j][1])]
                    } else {
                        [E::zero(); 3]
                    };
                    for x in 0..3 {
                        cs[x * S + j][kk].write(v[x]);
                    }
                }
            }
        });
    }
    for col in out.iter_mut() {
        // SAFETY: the grid above covers `[..S·half]` of every column exactly
        // once (each slot slice is `half` long and chunked identically), and
        // every task writes every element of every chunk it owns.
        unsafe { col.set_len(S * half) };
    }
    (rp, r, out)
}

/// [`prove3_ext`] over the stacked operand of [`stacked_round0`], never
/// materialised: same return, same transcript bytes. Rounds ≥ 1 are
/// `prove3_ext`'s own body on the (halved) folds.
pub fn prove3_ext_stacked<const S: usize>(
    n: usize,
    live: [bool; S],
    at: &(impl Fn(usize) -> StackedRow<S> + Sync),
    transcript: &mut Transcript,
) -> (E, Sumcheck3ExtProof, Vec<E>, E, E, E) {
    if n < 2 {
        // A one-element slot: round-0 pairs would straddle slots. Nothing to
        // save at this size — materialise and take the plain path.
        let el = |j: usize, i: usize, x: usize| {
            let (w, fg) = at(i);
            if !live[j] { E::zero() } else if x == 0 { w } else { fg[j][x - 1] }
        };
        let cols: [Vec<E>; 3] =
            std::array::from_fn(|x| (0..S * n).map(|t| el(t / n, t % n, x)).collect());
        return prove3_ext(&cols[0], &cols[1], &cols[2], transcript);
    }
    let (rp, r, folds) = stacked_round0(n, live, at, transcript);
    let n_vars = (S * n).trailing_zeros() as usize;
    // The device sum is over the folds, not the round-0 claim: drop it.
    let tail_dev = match crate::gpu1to1_hook_t!(
        K3,
        "H3:k3.zc_tail",
        transcript,
        crate::gpu1to1::k3::hook_zc_tail(&folds, transcript)
    ) {
        Some(r) => Some(r),
        None => zc_tail_device(&folds, transcript),
    };
    if let Some((_, tail, tail_point, ff, gf, hf)) = tail_dev {
        let mut round_polys = Vec::with_capacity(n_vars);
        round_polys.push(rp);
        round_polys.extend(tail.round_polys);
        let mut point = Vec::with_capacity(n_vars);
        point.push(r);
        point.extend(tail_point);
        return (rp[0] + rp[1], Sumcheck3ExtProof { round_polys }, point, ff, gf, hf);
    }
    let (proof, point, ff, gf, hf) = prove3_ext_tail(rp, r, folds, n_vars, transcript);
    (rp[0] + rp[1], proof, point, ff, gf, hf)
}

/// Default `ZKML_GPU_ZC_TAIL_MIN`, a folded length.
pub const ZC_TAIL_MIN: usize = 1 << 20;

/// The pure half of [`zc_tail_cut`]: `None` when off, else the cut.
pub fn zc_tail_cut_from(on: bool, min: Option<&str>) -> Option<usize> {
    on.then(|| min.and_then(|s| s.parse().ok()).unwrap_or(ZC_TAIL_MIN).max(2))
}

/// `ZKML_GPU_ZC_TAIL` and `ZKML_GPU_ZC_TAIL_MIN`.
fn zc_tail_cut() -> Option<usize> {
    #[cfg(test)]
    if let Some(c) = ZC_TAIL_TEST.with(|t| t.get().0) {
        return c;
    }
    zc_tail_cut_from(
        zkml_reduction::runtime::flag("ZKML_GPU_ZC_TAIL"),
        std::env::var("ZKML_GPU_ZC_TAIL_MIN").ok().as_deref(),
    )
}

#[cfg(test)]
thread_local! {
    /// Test override of [`zc_tail_cut`], and a forced device `None`.
    static ZC_TAIL_TEST: std::cell::Cell<(Option<Option<usize>>, bool)> =
        const { std::cell::Cell::new((None, false)) };
}

/// Rounds 1.. on the device, or `None` with the transcript untouched.
#[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
#[allow(clippy::type_complexity)]
fn zc_tail_device(
    folds: &[Vec<E>; 3],
    transcript: &mut Transcript,
) -> Option<(E, Sumcheck3ExtProof, Vec<E>, E, E, E)> {
    let cut = zc_tail_cut()?;
    if folds[0].len() < cut {
        return None;
    }
    let mut _dp = crate::gpu_dispatch::Probe::new("sub.zc.tail.gpu");
    crate::profile::timed("sub.zc.tail.gpu", || {
        #[cfg(test)]
        if ZC_TAIL_TEST.with(|t| t.get().1) {
            return _dp.attempt(None);
        }
        _dp.attempt(crate::gpu_ntt::prove3_ext_gpu(&folds[0], &folds[1], &folds[2], transcript))
    })
}

#[cfg(not(any(feature = "cuda", feature = "cuda_kernels")))]
#[allow(clippy::type_complexity)]
fn zc_tail_device(
    folds: &[Vec<E>; 3],
    _transcript: &mut Transcript,
) -> Option<(E, Sumcheck3ExtProof, Vec<E>, E, E, E)> {
    if folds[0].len() >= zc_tail_cut()? {
        crate::gpu_dispatch::record_outcome("sub.zc.tail.gpu", crate::gpu_dispatch::Outcome::KernelAbsent);
    }
    None
}





/// Evaluate a base multilinear at MANY extension points. GPU-accelerated (one
/// device-resident upload shared across the points, base×ext GEMV per point)
/// when a CUDA feature is on AND the input is large enough that the H2D upload
/// pays off; otherwise the plain CPU fold per point. Bit-exact with
/// `eval_base_at_ext` either way (the GPU restriction is exact field arithmetic,
/// gated by `eval_base_at_ext_gpu_matches_cpu`), so the claim values — and thus
/// the transcript — are identical whichever path runs.
/// The point arity at or above which [`eval_base_at_ext_multi`] ELECTS its
/// device arm (on a CUDA build). Public because a caller cannot otherwise name
/// which arm its seconds went to: the dispatch is census-EXEMPT here (the
/// helper is shared with un-keyed host-prover paths, so a probe would
/// misattribute), which leaves the caller's own `profile::timed` key as the only
/// way a box run can attribute the wall — see `sub.wexp.eval` in
/// `stark::wide_exp_ext` and `gpu_dispatch::SITES`.
///
/// ELECTION, not outcome: every `.cu` wrapper nulls on error, so a run that
/// elected the device and fell through silently still accrues under the device
/// key. That is the point — a device bucket as slow as the host one IS the
/// fall-through report.
pub const GPU_MIN_VARS: usize = 20;

/// `evals`' multilinear extension at EVERY point in `points`, in ONE pass over
/// `evals` (#109 P4). Same values as [`eval_base_at_ext`] per point — a field
/// element is unique, so re-bracketing the sum cannot move it.
///
/// [`eval_base_at_ext`] folds: each point reads the column and then writes and
/// re-reads half of it in GF(p²), `log n` fresh allocations, once PER POINT. On
/// the bandwidth-bound law (#86) the passes are the bill. Here
/// `f(z) = Σ_h eq(z_hi, h) · Σ_l eq(z_lo, l) · f[h·2^L + l]`: the `2^L`-wide
/// `eq(z_lo)` tables are cache-resident, each `2^L` chunk of `f` is read once
/// and weighed against every point while it is in L1 (through [`DotAcc`], one
/// reduction per chunk per point), and nothing of the column's width is written. Index bit `j` ↔ `z[j]`, the fold's (`2k, 2k+1`)
/// pairing and [`eq_weights_serial`]'s order.
///
/// Gate: `the_multi_point_column_evaluation_is_the_per_point_body_position_for_position`
/// (real wexp columns, `n` 10 and 16 across `par_min_pairs`, 1 and 7 points,
/// GF(p²) and base-subfield points). Mutations run against it, all RED:
/// points 0 and 1 swapped at return (fails `n=10 point 0/7`); `eq(z_lo)` index
/// off by one, `eq_lo[j][(l + 1) % 2^L]` (fails `n=10 point 0/1`); `eq(z_hi)`
/// read at `(h ^ 1) % 2^(n−L)` (fails `n=16 point 0/1` — at `n=10` there is one
/// hi chunk, so only the parallel width can see it).
///
/// [`eq_weights_serial`]: zkml_reduction::goldilocks::eq_weights_serial
pub fn eval_base_at_ext_points(evals: &[B], points: &[&[E]]) -> Vec<E> {
    use zkml_reduction::goldilocks::eq_weights_serial;
    let n = evals.len().trailing_zeros() as usize;
    assert!(
        evals.len().is_power_of_two() && points.iter().all(|z| z.len() == n),
        "every point must have log2(len) = {n} coordinates"
    );
    // `2^10` GF(p²) = 16 KiB per point: seven points' tables sit in L2.
    let lo = n.min(10);
    let eq_lo: Vec<Vec<E>> = points.iter().map(|z| eq_weights_serial(&z[..lo])).collect();
    let eq_hi: Vec<Vec<E>> = points.iter().map(|z| eq_weights_serial(&z[lo..])).collect();
    let k = points.len();
    let body = |mut acc: Vec<E>, h: usize| {
        let f = &evals[h << lo..(h + 1) << lo];
        for j in 0..k {
            // `DotAcc`: exact integer accumulation, ONE Montgomery reduction per
            // chunk per point — `restrict_base_by_ext`'s inner product.
            let mut d = DotAcc::default();
            for (w, &x) in eq_lo[j].iter().zip(f) {
                d.mac(w, x);
            }
            acc[j] += eq_hi[j][h] * d.close();
        }
        acc
    };
    let zero = || vec![E::zero(); k];
    let n_hi = 1usize << (n - lo);
    if evals.len() / 2 >= par_min_pairs() {
        (0..n_hi).into_par_iter().fold(zero, body).reduce(zero, |mut a, b| {
            a.iter_mut().zip(b).for_each(|(x, y)| *x += y);
            a
        })
    } else {
        (0..n_hi).fold(zero(), body)
    }
}

pub fn eval_base_at_ext_multi(evals: &[B], points: &[Vec<E>]) -> Vec<E> {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        // Below ~2^20 the whole-buffer H2D upload outweighs the CPU fold (which
        // is already parallel + cheap at those sizes). The 1B masters (2^24) and
        // the unembedding head (2^28) clear this comfortably.
        if points.first().is_some_and(|p| p.len() >= GPU_MIN_VARS) {
            let u: Vec<u64> = evals.iter().map(|e| crate::gpu_ntt::to_u64(*e)).collect();
            // ZKML-DISPATCH-UNREGISTERED: the shared eval helper, called from BOTH the
            // `cast.evals` leaf (which carries the probe) and un-keyed host-prover
            // paths. Probing here would attribute host-prover dispatches to `cast.evals`.
            if let Some(v) = crate::gpu_ntt::eval_base_at_ext_multi_gpu(&u, points) {
                debug_assert_eq!(v.len(), points.len());
                return v;
            }
        }
    }
    // CPU fallback — `zkml_reduction::sumcheck_ext::eval_base_at_ext_multi`, the
    // reference the AUDITOR runs (a device path cannot enter its TCB). Points are
    // independent, so several are evaluated in parallel (the #19-fused casts
    // return one claim per fused point — e.g. the 2^17 per-head attention
    // masters, which stay on the CPU path since 17 < GPU_MIN_VARS); order is
    // preserved by the indexed collect and each `eval_base_at_ext` is
    // deterministic, so the values are bit-identical to the serial map.
    zkml_reduction::sumcheck_ext::eval_base_at_ext_multi(evals, points)
}

/// Restrict a BASE matrix (`rows×cols`, row-major) by an extension eq-vector
/// along one axis — the base×ext GEMV that builds a matmul sum-check operand.
/// `collapse_rows`: `out[c] = Σ_r eq[r]·M[r][c]` (len `cols`, `eq` len `rows`);
/// else `out[r] = Σ_c eq[c]·M[r][c]` (len `rows`, `eq` len `cols`).
///
/// CPU-parallel over the output axis (each output's inner fold stays serial and
/// ascending, so the result is bit-identical to a serial reduction — the
/// sum-check operand and transcript are unchanged). The 1B unembedding-head
/// backward restriction is O(dm·V)=2^28 and was previously a SERIAL map (the
/// bulk of `train.head`); parallelizing it is a measured 14.6× on the box.
///
/// NOT offloaded to the GPU: M here is a FRESH operand (a gradient / fp8-view
/// recomputed each step, not a committed resident weight), so the base×ext GEMV
/// is upload-bound — measured 601 ms on the GPU (2 GB H2D + convert) vs 301 ms
/// CPU-parallel at 2^28 on a 64-core box. GPU restriction only pays when the
/// operand is device-RESIDENT (the decode path's committed weights, `GpuMatrix`,
/// 126× with no per-call upload), which fresh training grads are not.
///
/// # Where the time went, and the reduction that is not needed
///
/// This one function measured **37% of the inference PROVE phase** at real 1B
/// widths, and 73% of THAT is a single call — the `2048 × 131072` unembedding
/// fold in `resident::reduce::matmul_reduce_top`. See `OPERAND_PLUMBING.md`.
///
/// Two things were wrong with the term `eq[k] * lift(M[..])`, and only the
/// second one was worth anything:
///
/// 1. It was a FULL `GF(p²)` multiply against an operand whose `c1` is
///    identically zero. Writing it out as `(e.c0·x, e.c1·x)` — two base
///    multiplications instead of Karatsuba's three plus a non-residue multiply —
///    **measured 1.00×**. LLVM was already constant-folding the zero limb
///    through the inlined `QuadExtField::mul`. Do not re-do this.
/// 2. It paid a **Montgomery reduction per element**. That is what cost the
///    time, and it is unnecessary: the products can be accumulated as exact
///    integers and reduced ONCE per output. Measured **10.6× on the leaf,
///    single-threaded, at `2048 × 8192`.**
///
/// # Why the delayed reduction is exact, not approximate
///
/// Each `B` holds the Montgomery representative `A = a·R mod p` (`R = 2^64`), a
/// `u64`. The loop below forms the exact integer `S = Σ A_k·X_k` in 192 bits —
/// exact because each product is `< 2^128` and the term count is far below
/// `2^64`, so nothing wraps. `S ≡ R²·Σ a_k·x_k (mod p)`, hence the field element
/// is `S·R⁻²`, which [`close_dot`] forms from `S`'s three limbs. There is no
/// rounding anywhere: this is integer arithmetic followed by one reduction, and
/// the field element is the same one the per-element reduction produced.
/// Reassociation is likewise a non-issue — the sum is over `Z`, and `Z` and
/// `GF(p)` are both exactly associative, unlike floating point.
///
/// `restrict_base_by_ext_matches_operand_build_formula` pins the output against
/// the verbatim `s + eq[k] * lift(m[idx])` fold it replaces, on both collapse
/// directions and at odd arities.
pub fn restrict_base_by_ext(m: &[B], eq: &[E], rows: usize, cols: usize, collapse_rows: bool) -> Vec<E> {
    debug_assert_eq!(m.len(), rows * cols);
    debug_assert_eq!(eq.len(), if collapse_rows { rows } else { cols });
    if collapse_rows {
        (0..cols)
            .into_par_iter()
            .map(|c| {
                let mut acc = DotAcc::default();
                for (r, e) in eq.iter().enumerate() {
                    acc.mac(e, m[r * cols + c]);
                }
                acc.close()
            })
            .collect()
    } else {
        (0..rows)
            .into_par_iter()
            .map(|r| {
                let mut acc = DotAcc::default();
                for (e, &x) in eq.iter().zip(&m[r * cols..(r + 1) * cols]) {
                    acc.mac(e, x);
                }
                acc.close()
            })
            .collect()
    }
}

/// A 192-bit-per-component accumulator for `Σ eq_k · lift(x_k)` that defers the
/// Montgomery reduction to [`DotAcc::close`]. See [`restrict_base_by_ext`] for
/// why this is exact.
///
/// Each component is `(u128 low, u64 high)`. `mac` costs two `64×64→128`
/// multiplies and four add-with-carries; the per-element Montgomery reduction it
/// replaces cost two extra multiplies *each*.
#[derive(Default, Clone, Copy)]
struct DotAcc {
    c: [(u128, u64); crate::goldilocks::EXT_DEGREE],
}

impl DotAcc {
    /// Accumulate `e · lift(x)` — raw Montgomery limbs multiplied as integers.
    #[inline(always)]
    fn mac(&mut self, e: &E, x: B) {
        let xr = x.0 .0[0] as u128;
        for (a, c) in self.c.iter_mut().zip(crate::goldilocks::ext_coords(e)) {
            let (t, k) = a.0.overflowing_add(c.0 .0[0] as u128 * xr);
            *a = (t, a.1 + k as u64);
        }
    }

    /// Reduce both components once and assemble the `GF(p²)` element.
    #[inline]
    fn close(self) -> E {
        let (ri, ri2) = r_inverses();
        crate::goldilocks::ext_from_coords(self.c.map(|a| close_dot(a, ri, ri2)))
    }
}

/// `R⁻¹` and `R⁻²` as field elements, `R = 2^64`. Built once per process.
fn r_inverses() -> (B, B) {
    use ark_ff::Field;
    static RINV: std::sync::OnceLock<(B, B)> = std::sync::OnceLock::new();
    *RINV.get_or_init(|| {
        let ri = B::from(2u64).pow([64u64]).inverse().expect("2^64 is invertible mod p");
        (ri, ri * ri)
    })
}

/// Close a deferred 192-bit accumulator `S = s0 + s1·2^64 + s2·2^128` into the
/// field element `S·R⁻²`.
///
/// The two `>= MODULUS` guards are load-bearing, not defensive: `B::from(u64)`
/// goes through `from_bigint().unwrap()` and **panics** on a non-canonical
/// input, and a uniformly distributed limb exceeds `p` with probability `2⁻³²`
/// — i.e. a run every few thousand proofs. One conditional subtraction always
/// suffices because `2^64 − 1 − p = 2^32 − 2 < p`.
#[inline]
fn close_dot((lo, hi): (u128, u64), ri: B, ri2: B) -> B {
    let p = <B as ark_ff::PrimeField>::MODULUS.0[0];
    let s0 = lo as u64;
    let s1 = (lo >> 64) as u64;
    let s0 = if s0 >= p { s0 - p } else { s0 };
    let s1 = if s1 >= p { s1 - p } else { s1 };
    B::from(s0) * ri2 + B::from(s1) * ri + B::from(hi)
}

/// GPU-dispatched [`restrict_base_by_ext`] for the matmul-virtual OPERAND BUILD
/// (`mm_virtual.operand_build` — the top CPU-bound prove leaf after the #18/#20
/// cast/head offloads, measured single-thread on the real 1B step). Bit-exact with
/// `restrict_base_by_ext` on every path: the GPU kernel is the same base×ext
/// eq-combine validated by `gpu_ntt::gl2_restrict_matches_cpu`, and Goldilocks2 is
/// exact (no rounding), so summation order is irrelevant — the operand vector, and
/// thus the sum-check and transcript, are identical whichever path runs.
///
/// OPT-IN and OFF by default (`ZKML_GPU_OPERAND_BUILD=1`). Unlike the head restrict
/// (2^28, upload-bound → the CPU-parallel path wins, see `restrict_base_by_ext`),
/// the dominant operand-build restrict is ~2^24 AND immediately feeds an on-device
/// sum-check, a regime the 2^28 measurement did not cover — so this is left for the
/// box to MEASURE rather than assumed. Default-off means the CPU path (unchanged,
/// default-on, all 433 lib tests) never regresses; the box flips the flag to profile
/// the GPU operand build against the 64-core CPU baseline.
pub fn restrict_base_by_ext_accel(m: &[B], eq: &[E], rows: usize, cols: usize, collapse_rows: bool) -> Vec<E> {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        // Only the large fresh restricts are candidates; below ~2^20 the whole-buffer
        // H2D outweighs the (already parallel, cheap) CPU fold. The u64 conversion is
        // the same one the #18 cast-eval GPU path performs.
        const GPU_MIN_ELEMS: usize = 1 << 20;

        // ZKML_GPU_RESIDENT (Track B, Scope B — weight/operand residency): restrict
        // the source weight from a DEVICE-RESIDENT `GpuMatrix`, registered ONCE and
        // reused across prove steps/tokens — the fix for the ~5× regression the
        // opt-in `restrict_gl2` path below causes by RE-UPLOADING the whole 2^24
        // matrix on EVERY call. A buffer becomes resident on its SECOND identical
        // sighting (keyed by (ptr,len,fingerprint)): this cleanly separates STABLE
        // committed weights (reused every step → resident from step 2) from FRESH
        // per-step operands (content/fp changes each step → never 2nd-sighted →
        // correctly left on the CPU, never uploaded). Bit-exact with
        // `restrict_base_by_ext` (same base×ext GEMV, gated by
        // `gpu_ntt::gl2_restrict_matches_cpu`). OFF by default; the box flips
        // ZKML_GPU_RESIDENT=1 to A/B it against the 16-vCPU CPU path. Checked FIRST
        // so it takes priority over the re-uploading path when both are enabled.
        let resident = std::env::var("ZKML_GPU_RESIDENT").map(|v| v == "1").unwrap_or(false);
        if resident && rows * cols >= GPU_MIN_ELEMS {
            debug_assert_eq!(m.len(), rows * cols);
            debug_assert_eq!(eq.len(), if collapse_rows { rows } else { cols });
            let fp = resident_fingerprint(m);
            if let Some(v) =
            // ZKML-DISPATCH-UNREGISTERED: host-prover restrict accelerator; the
            // resident twin `res.restrict` is the probed site.
                crate::gpu_ntt::restrict_base_resident_cached(m, eq, rows, cols, collapse_rows, m.as_ptr() as usize, fp)
            {
                debug_assert_eq!(v.len(), if collapse_rows { cols } else { rows });
                return v;
            }
        }

        // ZKML_GPU_OPERAND_BUILD (pre-existing, re-uploading): the whole-buffer H→D
        // GPU restrict. Below ~2^20 the upload outweighs the (already parallel, cheap)
        // CPU fold. Left intact for A/B comparison; superseded by the resident path.
        let opt_in = std::env::var("ZKML_GPU_OPERAND_BUILD").map(|v| v == "1").unwrap_or(false);
        if opt_in && rows * cols >= GPU_MIN_ELEMS {
            debug_assert_eq!(m.len(), rows * cols);
            debug_assert_eq!(eq.len(), if collapse_rows { rows } else { cols });
            let u: Vec<u64> = m.iter().map(|e| crate::gpu_ntt::to_u64(*e)).collect();
            // ZKML-DISPATCH-UNREGISTERED: as above — the upload-and-restrict arm of the
            // host-prover accelerator, keyed under no leaf.
            if let Ok(v) = crate::gpu_ntt::restrict_gl2(&u, eq, rows, cols, collapse_rows) {
                debug_assert_eq!(v.len(), if collapse_rows { cols } else { rows });
                return v;
            }
        }
    }
    restrict_base_by_ext(m, eq, rows, cols, collapse_rows)
}

/// BATCHED operand build (Redesign B): reduce MANY restrict requests through ONE
/// GPU launch set instead of one GPU call per request. Each request is
/// `(m, eq, rows, cols, collapse_rows)` (same axis convention as
/// [`restrict_base_by_ext`]); returns the outputs in request order, bit-identical
/// to mapping [`restrict_base_by_ext`] over the requests (Goldilocks2 is exact, so
/// summation order is irrelevant — the operand vectors, hence the sum-check and
/// transcript, are the same whichever path runs).
///
/// Opt-in via `ZKML_GPU_RESTRICT_BATCH=1` (default OFF → per-request
/// [`restrict_base_by_ext_accel`], i.e. the unchanged single-call behavior). When
/// on and every request is a large (≥2²⁰) resident-weight candidate, the whole
/// batch promotes to device-resident handles and issues ONE
/// `restrict_batched_resident` call — the per-call launch/sync/transfer overhead
/// (the wall that capped Track-B residency at ~4.5%) is paid once for the batch.
/// If the batch is not yet resident (first sighting) or has small members, it
/// falls back to the CPU-parallel `restrict_base_by_ext` for the whole batch (NOT
/// the per-call resident path — so the batch flag never double-advances the
/// residency state machine).
pub fn restrict_base_by_ext_batched_accel(reqs: &[(&[B], &[E], usize, usize, bool)]) -> Vec<Vec<E>> {
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if std::env::var("ZKML_GPU_RESTRICT_BATCH").map(|v| v == "1").unwrap_or(false) {
            const GPU_MIN_ELEMS: usize = 1 << 20;
            let all_big = !reqs.is_empty()
                && reqs.iter().all(|&(m, eq, r, c, cr)| {
                    m.len() == r * c && r * c >= GPU_MIN_ELEMS && eq.len() == if cr { r } else { c }
                });
            if all_big {
                let items: Vec<(&[B], &[E], usize, usize, bool, usize, u64)> = reqs
                    .iter()
                    .map(|&(m, eq, r, c, cr)| (m, eq, r, c, cr, m.as_ptr() as usize, resident_fingerprint(m)))
                    .collect();
                // ZKML-DISPATCH-UNREGISTERED: as above — the batched form.
                if let Some(outs) = crate::gpu_ntt::restrict_batched_resident_cached(&items) {
                    debug_assert_eq!(outs.len(), reqs.len());
                    return outs;
                }
            }
            // Batch flag on but not (yet) resident / too small: CPU for the whole
            // batch — never the per-call resident path (would double-advance state).
            return reqs.iter().map(|&(m, eq, r, c, cr)| restrict_base_by_ext(m, eq, r, c, cr)).collect();
        }
    }
    reqs.iter().map(|&(m, eq, r, c, cr)| restrict_base_by_ext_accel(m, eq, r, c, cr)).collect()
}

/// O(1) content fingerprint for the operand-build RESIDENCY cache
/// (`ZKML_GPU_RESIDENT`). The cache keys a device-resident `GpuMatrix` by the
/// source buffer's `(ptr, len, fingerprint)`; the fingerprint guards the classic
/// `(ptr, len)`-reuse hazard — if a freed weight buffer's address is later reused
/// by a DIFFERENT operand, the sampled content differs so the lookup MISSES
/// (re-registers) instead of serving a stale resident matrix. Samples up to 64
/// elements at spread strides + folds in the first/last element and the length,
/// so it stays O(1) in the 2^24 buffer size yet is collision-astronomically-
/// unlikely for two distinct committed weights. (Committed weights never mutate
/// in place, so a cache HIT on a stable weight is always content-identical; the
/// guard only matters for the fresh-operand address-reuse corner.)
#[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(dead_code))]
pub(crate) fn resident_fingerprint(m: &[B]) -> u64 {
    use ark_ff::PrimeField;
    let len = m.len();
    let mut h: u64 = 0x9E37_79B9_7F4A_7C15 ^ (len as u64);
    let samples = 64usize;
    let stride = (len / samples).max(1);
    let mut i = 0usize;
    while i < len {
        let v = m[i].into_bigint().0[0];
        h ^= v.wrapping_add(0x9E37_79B9_7F4A_7C15).wrapping_add(h << 6).wrapping_add(h >> 2);
        h = h.rotate_left(27).wrapping_mul(0x0000_0001_0000_01B3);
        i += stride;
    }
    if len > 0 {
        // Fold the FIRST and LAST element explicitly for edge sensitivity.
        h ^= m[0].into_bigint().0[0].rotate_left(13);
        h ^= m[len - 1].into_bigint().0[0].rotate_left(41);
    }
    h
}

/// Generic device-residency state machine for the operand-build cache — the
/// decision logic (promote a buffer to resident on its SECOND identical sighting)
/// factored out of the GPU wiring so it is exercised bit-exactly on CPU. Keyed by
/// `(ptr, len, fingerprint)`. `H` is the resident-handle type
/// (`gpu_ntt::GpuMatrix` on the box; a CPU mirror in the gate test).
pub(crate) struct ResidencyCache<H> {
    seen: std::collections::HashSet<(usize, usize, u64)>,
    handles: std::collections::HashMap<(usize, usize, u64), std::sync::Arc<H>>,
}

impl<H> Default for ResidencyCache<H> {
    fn default() -> Self {
        ResidencyCache { seen: std::collections::HashSet::new(), handles: std::collections::HashMap::new() }
    }
}

impl<H> ResidencyCache<H> {
    /// Resident handle count and the sum of `size` over them.
    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(dead_code))]
    pub(crate) fn resident_stats(&self, size: impl Fn(&H) -> usize) -> (usize, usize) {
        (self.handles.len(), self.handles.values().map(|h| size(h)).sum())
    }

    /// Forget every sighting and drop every resident handle.
    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(dead_code))]
    pub(crate) fn clear(&mut self) {
        self.seen.clear();
        self.handles.clear();
    }

    /// Look up (or promote) the resident handle for `key`. Returns:
    /// - `Some(handle)` when the buffer is already resident, OR is on its second
    ///   sighting and `register` succeeds (it is promoted + cached now);
    /// - `None` on the FIRST sighting (caller runs the CPU path this once) or if
    ///   `register` fails (caller falls back to CPU).
    /// `register` is only invoked at the second-sighting promotion, so a fresh
    /// per-step operand (whose fingerprint changes every step) is never uploaded.
    #[cfg_attr(not(any(feature = "cuda", feature = "cuda_kernels")), allow(dead_code))]
    pub(crate) fn get_or_promote(
        &mut self,
        key: (usize, usize, u64),
        register: impl FnOnce() -> Option<std::sync::Arc<H>>,
    ) -> Option<std::sync::Arc<H>> {
        if let Some(h) = self.handles.get(&key) {
            return Some(h.clone());
        }
        if self.seen.contains(&key) {
            let h = register()?;
            self.handles.insert(key, h.clone());
            return Some(h);
        }
        self.seen.insert(key);
        None
    }
}

/// `prove_ext` with a GPU dispatch above the measured crossover (2^13). Bit-exact
/// with the CPU sum-check (`prove_ext_gpu_matches_cpu_bitexact`), so the proof —
/// which the CPU `verify_ext` checks — is identical whichever path ran. The large
/// training contraction is the unembedding-head backward (`grad_nf`, 2^17).
pub fn prove_ext_accel(f: &[E], g: &[E], transcript: &mut Transcript) -> (E, SumcheckExtProof, Vec<E>, E, E) {
    if let Some(r) = crate::gpu1to1_hook_t!(
        K3,
        "H2:k3.sc2",
        transcript,
        crate::gpu1to1::k3::hook_prove_ext(f, g, transcript)
    ) {
        return r;
    }
    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    {
        if f.len() >= (1 << 13) {
            // ZKML-DISPATCH-UNREGISTERED: host-prover sum-check accelerator
            // (`prove_ext_accel`); the resident twin `res.sumcheck` is probed.
            return crate::gpu_ntt::prove_ext_gpu(f, g, transcript);
        }
    }
    prove_ext(f, g, transcript)
}



/// Prove `Σ_x f(x)·g(x)` with BOTH operands already in the extension (the
/// restricted polynomials that appear after a reduction whose incoming claim
/// point is itself in GF(p²) — e.g. the second bilinear matmul in the attention
/// spine, or a batch whose eq-weights are extension). Every round is in the
/// extension; there is no cheap base round-0 because the operands are extension
/// from the start. Returns (sum, proof, point, f(point), g(point)).
pub fn prove_ext(f: &[E], g: &[E], transcript: &mut Transcript) -> (E, SumcheckExtProof, Vec<E>, E, E) {
    assert_eq!(f.len(), g.len());
    let n = f.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, f.len(), "power-of-two length");

    // 0-variable sum-check (single element): the sum is just f[0]·g[0]; there are
    // no rounds. (Triggered e.g. by a weight-gradient matmul contracting over a
    // single row, S=1.)
    if n == 0 {
        return (f[0] * g[0], SumcheckExtProof { round_polys: Vec::new() }, Vec::new(), f[0], g[0]);
    }

    let mut round_polys = Vec::with_capacity(n);
    let mut point = Vec::with_capacity(n);
    // ROUND 0 READS THE CALLER'S SLICES. `fold_ext` allocates its output, so the
    // only thing the old `f.to_vec()` / `g.to_vec()` bought was a buffer for
    // round 0 to read — which `f` and `g` already are. At `n ≥ 1` (guaranteed
    // above) the first fold produces the owned buffers every later round uses.
    // Two 2ⁿ extension copies per call, ~800 calls per training step.
    let (mut fe, mut ge): (Vec<E>, Vec<E>) = (Vec::new(), Vec::new());

    let rp0 = round_poly_ext(f, g);
    let claimed_sum = rp0[0] + rp0[1];

    for round in 0..n {
        let (fr, gr): (&[E], &[E]) = if round == 0 { (f, g) } else { (&fe, &ge) };
        let rp = if round == 0 { rp0 } else { round_poly_ext(fr, gr) };
        zkml_reduction::sumcheck_form_b::absorb_round3(transcript, &rp);
        let r = challenge_goldilocks2(transcript);
        round_polys.push(rp);
        point.push(r);
        let (nf, ng) = (fold_ext(fr, r), fold_ext(gr, r));
        fe = nf;
        ge = ng;
    }
    (claimed_sum, SumcheckExtProof { round_polys }, point, fe[0], ge[0])
}



#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    /// GATE for the decode-fused fold: the `*_from` forms must equal the
    /// materialize-then-fold forms ELEMENT FOR ELEMENT, at every arity and on
    /// BOTH the serial and the rayon branch.
    ///
    /// This is the entire safety argument for deleting `sub.vfy.tie.mat_out` and
    /// `sub.vfy.tie.mat_wide` from the verifier. Each of those built a
    /// `2^n_vars`-element `Vec<B>` that only round 0 ever read (2 GiB apiece at
    /// the head tie's real width); the fused form reads the source through a
    /// closure instead, so the buffer never exists. That is legitimate ONLY if
    /// the arithmetic is unchanged — a changed claim value is a changed
    /// transcript and possibly a changed accept/reject decision.
    ///
    /// `n = 20` is above `par_min_pairs()`, so the parallel branch runs here and
    /// not only the serial one. And `src` is deliberately a NON-SYMMETRIC decode
    /// of the index rather than `|i| v[i]`, so an off-by-one in the `2k`/`2k+1`
    /// pairing cannot hide behind a source that looks the same either way round.
    #[test]
    fn the_decode_fused_fold_is_the_materialized_fold() {
        let mut rng = test_rng();
        let decode = |i: usize| B::from((i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xdead);
        for n in [1usize, 2, 3, 8, 20] {
            let len = 1usize << n;
            let materialized: Vec<B> = (0..len).map(decode).collect();

            let r = E::rand(&mut rng);
            assert_eq!(
                fold_base_by_ext(&materialized, r),
                fold_base_by_ext_from(len, decode, r),
                "n={n}: round-0 fold must be bit-identical"
            );

            let point: Vec<E> = (0..n).map(|_| E::rand(&mut rng)).collect();
            assert_eq!(
                eval_base_at_ext(&materialized, &point),
                eval_base_at_ext_from(len, decode, &point),
                "n={n}: full evaluation must be bit-identical"
            );

            // Multi-point, including the `> 1` branch that evaluates points in
            // parallel and therefore calls `src` once PER POINT.
            for k in [1usize, 3] {
                let points: Vec<Vec<E>> =
                    (0..k).map(|_| (0..n).map(|_| E::rand(&mut rng)).collect()).collect();
                assert_eq!(
                    zkml_reduction::sumcheck_ext::eval_base_at_ext_multi(&materialized, &points),
                    zkml_reduction::sumcheck_ext::eval_base_at_ext_multi_from(len, decode, &points),
                    "n={n} k={k}: multi-point evaluation must be bit-identical"
                );
            }
        }
    }

    #[test]
    fn ext_sumcheck_verifies_with_extension_challenges() {
        let mut rng = test_rng();
        let n = 6;
        let f: Vec<B> = (0..1 << n).map(|_| B::rand(&mut rng)).collect();
        let g: Vec<B> = (0..1 << n).map(|_| B::rand(&mut rng)).collect();
        let true_sum: B = f.iter().zip(&g).map(|(&a, &b)| a * b).sum();

        let mut pt = Transcript::new(b"ws4-sc-ext");
        let (sum, proof, point, f_final, g_final) = prove(&f, &g, &mut pt);
        assert_eq!(sum, true_sum, "sum-check sum matches Σf·g");

        let mut vt = Transcript::new(b"ws4-sc-ext");
        let (point_v, expected) = verify(sum, n, &proof, &mut vt).expect("verify");
        assert_eq!(point, point_v, "prover/verifier draw the same extension point");
        assert_eq!(expected, f_final * g_final, "final product check");
        // The final evals are the base MLEs at the extension point.
        assert_eq!(f_final, eval_base_at_ext(&f, &point));
        assert_eq!(g_final, eval_base_at_ext(&g, &point));
        // The whole point of WS4: challenges genuinely live in the extension.
        assert!(point.iter().any(|r| !crate::goldilocks::ext_is_base(r)), "challenges leave the base field");
    }

    #[test]
    fn ext_ext_sumcheck_verifies() {
        // Fully-extension product sum-check: both operands are genuine GF(p²)
        // vectors (as they are after a reduction whose claim point is extension).
        let mut rng = test_rng();
        let n = 6;
        let f: Vec<E> = (0..1 << n)
            .map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng)))
            .collect();
        let g: Vec<E> = (0..1 << n)
            .map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng)))
            .collect();
        let true_sum: E = f.iter().zip(&g).map(|(&a, &b)| a * b).sum();

        let mut pt = Transcript::new(b"ws4-sc-ext-ext");
        let (sum, proof, point, f_final, g_final) = prove_ext(&f, &g, &mut pt);
        assert_eq!(sum, true_sum, "sum matches Σf·g in the extension");

        let mut vt = Transcript::new(b"ws4-sc-ext-ext");
        let (point_v, expected) = verify_ext(sum, n, &proof, &mut vt).expect("verify");
        assert_eq!(point, point_v);
        assert_eq!(expected, f_final * g_final, "final product check");
        assert_eq!(f_final, eval_ext_mle(&f, &point));
        assert_eq!(g_final, eval_ext_mle(&g, &point));
        assert!(point.iter().any(|r| !crate::goldilocks::ext_is_base(r)), "challenges leave the base field");

        let mut vt2 = Transcript::new(b"ws4-sc-ext-ext");
        assert!(verify_ext(sum + E::one(), n, &proof, &mut vt2).is_none());
    }

    /// GATE for dropping the initial operand copies in `prove_ext` / `prove3_ext`.
    ///
    /// Both used to open with `f.to_vec()` purely so that round 0 had a buffer to
    /// read; round 0 now reads the caller's slice and the first `fold_ext`
    /// allocates. That is a copy elimination and cannot change a value — except
    /// at **arity 0**, where the loop never runs and the finals used to come out
    /// of that copy. `prove_ext` early-returns there; `prove3_ext` does NOT, so
    /// its finals are now an explicit branch and this is the test that would have
    /// caught indexing an empty vector. The multi-arity rows are the ordinary
    /// completeness check that the round polynomials still land where the
    /// verifier expects them.
    #[test]
    fn the_sumcheck_provers_do_not_copy_their_operands_and_arity_zero_still_returns_the_inputs() {
        let mut rng = test_rng();
        let (f0, g0, h0) = (E::rand(&mut rng), E::rand(&mut rng), E::rand(&mut rng));
        let mut t = Transcript::new(b"sc3-arity0");
        let (sum, proof, point, ff, gf, hf) = prove3_ext(&[f0], &[g0], &[h0], &mut t);
        assert_eq!(sum, E::zero(), "arity 0 never enters the round loop, so the sum stays 0");
        assert!(proof.round_polys.is_empty() && point.is_empty());
        assert_eq!((ff, gf, hf), (f0, g0, h0), "arity-0 finals ARE the inputs");

        for n in [1usize, 3, 13] {
            let len = 1usize << n;
            let f: Vec<E> = (0..len).map(|_| E::rand(&mut rng)).collect();
            let g: Vec<E> = (0..len).map(|_| E::rand(&mut rng)).collect();
            let h: Vec<E> = (0..len).map(|_| E::rand(&mut rng)).collect();

            let mut tp = Transcript::new(b"sc-nocopy");
            let (sum2, pr2, pt2, ff2, gf2) = prove_ext(&f, &g, &mut tp);
            let mut tv = Transcript::new(b"sc-nocopy");
            let (vpt, vfinal) = verify_ext(sum2, n, &pr2, &mut tv).expect("degree-2 accepts");
            assert_eq!(vpt, pt2);
            assert_eq!(vfinal, ff2 * gf2);
            assert_eq!(ff2, eval_ext_mle(&f, &pt2), "f(point) after the last fold");
            assert_eq!(gf2, eval_ext_mle(&g, &pt2));

            let mut tp3 = Transcript::new(b"sc3-nocopy");
            let (sum3, pr3, pt3, a, b, c) = prove3_ext(&f, &g, &h, &mut tp3);
            let mut tv3 = Transcript::new(b"sc3-nocopy");
            let (vpt3, vf3) = verify3_ext(sum3, n, &pr3, &mut tv3).expect("degree-3 accepts");
            assert_eq!(vpt3, pt3);
            assert_eq!(vf3, a * b * c);
            assert_eq!(a, eval_ext_mle(&f, &pt3));
        }
    }

    /// **#109 P3 GATE — POSITIONAL, not a sum or a hash.** The stacked round 0
    /// reads `at(i)` and never stores the `3·S·n` columns; this pins its message
    /// and every element of its three folds against `prove3_ext`'s round 0 on
    /// the materialised columns, then the WHOLE proof, the finals and the
    /// transcript state after it. Widths cross `STACKED_BLK` and
    /// `par_min_pairs` (half = 1 … 2^14 pairs, 1 … 4 fold blocks), slot counts
    /// 1/2/4/8 (cast-lean, wide-exp and requant are 2/4/8), dead slots (a dead
    /// slot is materialised as zeros; `at` returns GARBAGE there on purpose),
    /// operands both full-extension and lifted-base, and `n = 1` (the
    /// materialising fallback).
    #[test]
    fn the_stacked_round0_is_the_materialised_round0_element_for_element() {
        fn check<const S: usize>(n: usize, live: [bool; S], base: bool, rng: &mut impl ark_std::rand::Rng) {
            let mut draw = || if base { lift(Goldilocks::rand(rng)) } else { E::rand(rng) };
            let w: Vec<E> = (0..n).map(|_| draw()).collect();
            let fg: Vec<[[E; 2]; S]> =
                (0..n).map(|_| std::array::from_fn(|_| [draw(), draw()])).collect();
            let at = |i: usize| -> StackedRow<S> { (w[i], fg[i]) };
            let el = |t: usize, x: usize| {
                let (j, i) = (t / n, t % n);
                if !live[j] { E::zero() } else if x == 0 { w[i] } else { fg[i][j][x - 1] }
            };
            let cols: [Vec<E>; 3] = std::array::from_fn(|x| (0..S * n).map(|t| el(t, x)).collect());
            let tag = format!("S={S} n={n} live={live:?} base={base}");

            if n >= 2 {
                let mut tm = Transcript::new(b"p3-stacked");
                let rp_m = round_poly3_ext(&cols[0], &cols[1], &cols[2]);
                absorb_ext4(&mut tm, &rp_m);
                let r_m = challenge_goldilocks2(&mut tm);
                let mut ts = Transcript::new(b"p3-stacked");
                let (rp_s, r_s, folds) = stacked_round0(n, live, &at, &mut ts);
                assert_eq!(rp_s, rp_m, "round-0 message, {tag}");
                assert_eq!(r_s, r_m, "round-0 challenge, {tag}");
                for x in 0..3 {
                    let fm = fold_ext(&cols[x], r_m);
                    assert_eq!(folds[x].len(), fm.len(), "fold {x} length, {tag}");
                    for (t, (a, b)) in folds[x].iter().zip(&fm).enumerate() {
                        assert_eq!(a, b, "fold {x} differs at slot {} pair {}, {tag}", t / (n / 2), t % (n / 2));
                    }
                }
            }

            let mut tm = Transcript::new(b"p3-whole");
            let m = prove3_ext(&cols[0], &cols[1], &cols[2], &mut tm);
            let mut ts = Transcript::new(b"p3-whole");
            let s = prove3_ext_stacked(n, live, &at, &mut ts);
            assert_eq!((m.0, &m.2, m.3, m.4, m.5), (s.0, &s.2, s.3, s.4, s.5), "sum/point/finals, {tag}");
            assert_eq!(m.1.round_polys, s.1.round_polys, "round polys, {tag}");
            assert_eq!(challenge_goldilocks2(&mut tm), challenge_goldilocks2(&mut ts), "transcript after, {tag}");
        }
        let mut rng = test_rng();
        for n in [2usize, 32, 1 << 13, 1 << 14] {
            check::<4>(n, [true; 4], false, &mut rng);
        }
        check::<4>(1 << 13, [true; 4], true, &mut rng);
        check::<2>(1 << 14, [true; 2], false, &mut rng);
        check::<8>(1 << 13, [true, true, true, true, true, false, false, false], false, &mut rng);
        check::<8>(1 << 5, [false, true, false, true, true, true, true, true], true, &mut rng);
        check::<1>(1 << 9, [true], false, &mut rng);
        check::<2>(1, [true, true], false, &mut rng);
        check::<4>(1, [true, false, true, true], false, &mut rng);
    }

    /// The device tail's CPU model on stacked folds equals the host tail.
    #[test]
    fn the_device_tail_model_matches_the_host_tail_on_stacked_folds() {
        fn check<const S: usize>(n: usize, live: [bool; S], rng: &mut impl ark_std::rand::Rng) {
            let w: Vec<E> = (0..n).map(|_| E::rand(rng)).collect();
            let fg: Vec<[[E; 2]; S]> =
                (0..n).map(|_| std::array::from_fn(|_| [E::rand(rng), E::rand(rng)])).collect();
            let at = |i: usize| -> StackedRow<S> { (w[i], fg[i]) };
            let tag = format!("S={S} n={n} live={live:?}");
            let mut th = Transcript::new(b"zc-tail-model");
            let (rp, r, folds) = stacked_round0(n, live, &at, &mut th);
            let mut tm = Transcript::new(b"zc-tail-model");
            let (_, _, mfolds) = stacked_round0(n, live, &at, &mut tm);
            let (_, rps, pt, ff, gf, hf) =
                crate::gpu_ref_models::sumcheck3_resident_model(&mfolds[0], &mfolds[1], &mfolds[2], &mut tm);
            let n_vars = (S * n).trailing_zeros() as usize;
            let (proof, point, hff, hgf, hhf) = prove3_ext_tail(rp, r, folds, n_vars, &mut th);
            assert_eq!(proof.round_polys.len(), rps.len() + 1, "round count, {tag}");
            assert_eq!(proof.round_polys[0], rp, "round 0, {tag}");
            for (k, (a, b)) in proof.round_polys[1..].iter().zip(&rps).enumerate() {
                assert_eq!(a, b, "round {}, {tag}", k + 1);
            }
            assert_eq!(point[0], r, "r0, {tag}");
            assert_eq!(&point[1..], &pt[..], "point, {tag}");
            assert_eq!((hff, hgf, hhf), (ff, gf, hf), "finals, {tag}");
            assert_eq!(challenge_goldilocks2(&mut th), challenge_goldilocks2(&mut tm), "transcript after, {tag}");
        }
        let mut rng = test_rng();
        check::<4>(1 << 10, [true, true, true, false], &mut rng);
        check::<4>(1 << 13, [true, true, true, false], &mut rng);
        check::<8>(1 << 9, [true, true, true, true, true, false, false, false], &mut rng);
        check::<1>(2, [true], &mut rng);
        assert_eq!(zc_tail_cut_from(false, Some("2")), None);
        assert_eq!(zc_tail_cut_from(true, None), Some(ZC_TAIL_MIN));
        assert_eq!(zc_tail_cut_from(true, Some("x")), Some(ZC_TAIL_MIN));
        assert_eq!(zc_tail_cut_from(true, Some("0")), Some(2));
        assert_eq!(zc_tail_cut_from(true, Some("4096")), Some(4096));
    }

    #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
    #[test]
    #[ignore = "needs a real device; the ungated twin is the_device_tail_model_matches_the_host_tail_on_stacked_folds"]
    fn zc_tail_matches_cpu() {
        type Out = ((E, Sumcheck3ExtProof, Vec<E>, E, E, E), E);
        fn run(n: usize, w: &[E], fg: &[[[E; 2]; 4]], test: (Option<Option<usize>>, bool)) -> Out {
            let at = |i: usize| -> StackedRow<4> { (w[i], fg[i]) };
            let mut t = Transcript::new(b"zc-tail-hw");
            ZC_TAIL_TEST.with(|c| c.set(test));
            let out = prove3_ext_stacked(n, [true, true, true, false], &at, &mut t);
            ZC_TAIL_TEST.with(|c| c.set((None, false)));
            (out, challenge_goldilocks2(&mut t))
        }
        fn same(a: &Out, b: &Out, tag: &str) {
            assert_eq!(a.0.0, b.0.0, "sum, {tag}");
            assert_eq!(a.0.1.round_polys.len(), b.0.1.round_polys.len(), "round count, {tag}");
            for (k, (x, y)) in a.0.1.round_polys.iter().zip(&b.0.1.round_polys).enumerate() {
                assert_eq!(x, y, "round {k}, {tag}");
            }
            assert_eq!(a.0.2, b.0.2, "point, {tag}");
            assert_eq!((a.0.3, a.0.4, a.0.5), (b.0.3, b.0.4, b.0.5), "finals, {tag}");
            assert_eq!(a.1, b.1, "transcript after, {tag}");
        }
        let census = || {
            crate::gpu_dispatch::snapshot()
                .into_iter()
                .find(|(k, _)| *k == "sub.zc.tail.gpu")
                .map(|(_, c)| c)
                .unwrap_or_default()
        };
        crate::gpu_dispatch::reset();
        let mut rng = test_rng();
        let mut first = None;
        // Folded 2^16 and 2^20; 2^20 has half 2^19, above the block clamp.
        for n in [1usize << 15, 1 << 19] {
            let w: Vec<E> = (0..n).map(|_| E::rand(&mut rng)).collect();
            let fg: Vec<[[E; 2]; 4]> =
                (0..n).map(|_| std::array::from_fn(|_| [E::rand(&mut rng), E::rand(&mut rng)])).collect();
            let host = run(n, &w, &fg, (Some(None), false));
            let dev = run(n, &w, &fg, (Some(Some(2)), false));
            same(&dev, &host, &format!("device, folded {}", 2 * n));
            first.get_or_insert((n, w, fg, host));
        }
        let c = census();
        assert_eq!(c.device, 2, "the device tail did not fire twice: {c:?}, a CPU-vs-CPU pass");
        assert_eq!(c.launch_failed, 0, "a launch failed: {c:?}");
        let (n, w, fg, host) = first.unwrap();
        same(&run(n, &w, &fg, (Some(Some(2)), true)), &host, "forced None");
        assert_eq!(census().launch_failed, 1, "the forced None was not recorded");
    }

    #[test]
    fn batch_instances_reduces_n_products_to_one_sumcheck() {
        // N independent product sum-checks, batched into one. The batched
        // reduction must (a) verify, (b) reduce every instance to its true
        // MLE-at-the-shared-point, and (c) reject a tampered claimed sum or
        // final. This is the #2 core: dozens of per-head instances → 1 walk.
        let mut rng = test_rng();
        let (m, n) = (7usize, 6usize);
        let fs: Vec<Vec<E>> = (0..m)
            .map(|_| (0..1 << n).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect())
            .collect();
        let gs: Vec<Vec<E>> = (0..m)
            .map(|_| (0..1 << n).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect())
            .collect();
        let sums: Vec<E> = fs.iter().zip(&gs).map(|(f, g)| f.iter().zip(g).map(|(&a, &b)| a * b).sum()).collect();

        let mut pt = Transcript::new(b"batch-instances");
        let (point, proof) = prove_batch_instances_ext(&fs, &gs, &mut pt);

        let mut vt = Transcript::new(b"batch-instances");
        let (point_v, f_finals, g_finals) =
            verify_batch_instances_ext(&sums, n, &mut vt, &proof).expect("batched verify");
        assert_eq!(point, point_v, "shared point matches");
        // Every instance reduced to its genuine MLE at the shared point.
        for h in 0..m {
            assert_eq!(f_finals[h], eval_ext_mle(&fs[h], &point), "f_{h} final");
            assert_eq!(g_finals[h], eval_ext_mle(&gs[h], &point), "g_{h} final");
        }
        assert!(point.iter().any(|r| !crate::goldilocks::ext_is_base(r)), "challenges leave the base field");

        // Tampered claimed sum for one instance → reject.
        let mut bad = sums.clone();
        bad[3] += E::one();
        let mut vt2 = Transcript::new(b"batch-instances");
        assert!(verify_batch_instances_ext(&bad, n, &mut vt2, &proof).is_none(), "wrong sum rejected");

        // Tampered final → reject.
        let mut bad_proof = proof.clone();
        bad_proof.f_finals[0] += E::one();
        let mut vt3 = Transcript::new(b"batch-instances");
        assert!(verify_batch_instances_ext(&sums, n, &mut vt3, &bad_proof).is_none(), "wrong final rejected");
    }

    /// The matmul-virtual OPERAND BUILD offload gate. The operand build computes
    /// `f[k]=Σ_i eq_row[i]·a[i][k]` (collapse rows) and `g[k]=Σ_j eq_bcol[j]·b[k][j]`
    /// (collapse cols) over a row-major base matrix — the exact base×ext eq-combine
    /// `restrict_base_by_ext`. This asserts both the CPU reference AND the accel
    /// dispatch (opt-in off in this build) reproduce the former inline fold formula
    /// bit-for-bit, both collapse directions and even/odd arities. It is the
    /// soundness gate for the `mm_virtual.operand_build` GPU offload: the operand
    /// vector — and thus the sum-check and transcript — must be identical whichever
    /// path runs. Under `cuda_kernels` it additionally pins the GPU `restrict_gl2` to
    /// the same values (runs on the box).
    #[test]
    fn restrict_base_by_ext_matches_operand_build_formula() {
        let mut rng = test_rng();
        for &(rl, cl, collapse) in &[(1usize, 3usize, true), (3, 1, false), (2, 4, true), (4, 2, false), (5, 5, true), (5, 5, false)] {
            let (rows, cols) = (1usize << rl, 1usize << cl);
            let m: Vec<B> = (0..rows * cols).map(|_| B::rand(&mut rng)).collect();
            let n_eq = if collapse { rows } else { cols };
            let eq: Vec<E> = (0..n_eq).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();

            // Reference = the inline operand-build fold the reduction primitives used
            // before the refactor (row-major get, ascending fold, base lifted).
            let n_out = if collapse { cols } else { rows };
            let reference: Vec<E> = (0..n_out)
                .map(|o| {
                    (0..if collapse { rows } else { cols }).fold(E::zero(), |s, k| {
                        let (idx, e) = if collapse { (k * cols + o, eq[k]) } else { (o * cols + k, eq[k]) };
                        s + e * lift(m[idx])
                    })
                })
                .collect();

            let cpu = restrict_base_by_ext(&m, &eq, rows, cols, collapse);
            assert_eq!(cpu, reference, "restrict_base_by_ext != operand-build formula (rows={rows} cols={cols} collapse={collapse})");
            let accel = restrict_base_by_ext_accel(&m, &eq, rows, cols, collapse);
            assert_eq!(accel, reference, "restrict_base_by_ext_accel (opt-in off) != operand-build formula");

            #[cfg(any(feature = "cuda", feature = "cuda_kernels"))]
            {
                let u: Vec<u64> = m.iter().map(|e| crate::gpu_ntt::to_u64(*e)).collect();
                let gpu = crate::gpu_ntt::restrict_gl2(&u, &eq, rows, cols, collapse).expect("gpu restrict");
                assert_eq!(gpu, reference, "GPU restrict_gl2 != operand-build formula");
            }
        }
    }

    /// The delayed-reduction accumulator, gated on its own two hazards.
    ///
    /// [`restrict_base_by_ext_matches_operand_build_formula`] already pins the
    /// whole GEMV, but it cannot reach either edge on random data: the
    /// `>= MODULUS` guards in [`close_dot`] fire with probability `2⁻³²` per
    /// limb, and the carry word only matters once enough terms accumulate. This
    /// drives [`close_dot`] directly across the guard boundary and drives
    /// [`DotAcc`] over a term count large enough to overflow 128 bits.
    #[test]
    fn the_deferred_montgomery_reduction_is_the_per_element_one() {
        use ark_ff::PrimeField;
        let p = <B as PrimeField>::MODULUS.0[0];
        let (ri, ri2) = r_inverses();

        // `close_dot(S) == S·R⁻²`, including limbs in the non-canonical window
        // `[p, 2^64)` where `B::from` would otherwise panic.
        for &s0 in &[0u64, 1, p - 1, p, p + 1, u64::MAX] {
            for &s1 in &[0u64, 7, p, u64::MAX] {
                for &s2 in &[0u64, 3, 1 << 20] {
                    let got = close_dot(((s0 as u128) | ((s1 as u128) << 64), s2), ri, ri2);
                    // Reference: reduce each limb mod p FIRST (so `B::from` is
                    // always fed a canonical value), then weight by R^i·R⁻².
                    let red = |x: u64| B::from(if x >= p { x - p } else { x });
                    let want = red(s0) * ri2 + red(s1) * ri + red(s2);
                    assert_eq!(got, want, "close_dot({s0},{s1},{s2})");
                }
            }
        }

        // The accumulator against the per-element fold, at a term count where
        // the 128-bit low word has certainly overflowed (each product is near
        // 2^128, so 4096 of them need the carry word).
        let mut rng = test_rng();
        for n in [1usize, 2, 4095, 4096] {
            let xs: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();
            let es: Vec<E> = (0..n).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
            let mut acc = DotAcc::default();
            for (e, &x) in es.iter().zip(&xs) {
                acc.mac(e, x);
            }
            let want = es.iter().zip(&xs).fold(E::zero(), |s, (e, &x)| s + *e * lift(x));
            assert_eq!(acc.close(), want, "DotAcc over {n} terms");
        }
    }

    /// Redesign B CPU gate: the batched dispatcher
    /// (`restrict_base_by_ext_batched_accel`, batch flag OFF in the test env) must
    /// return EXACTLY N× `restrict_base_by_ext`, in request order, for a
    /// heterogeneous batch (mixed shapes AND both collapse directions — the f/g
    /// mix `prove_matmul_virtual_batch_ext` issues). This is the always-run
    /// correctness gate for the batched operand build (the GPU launch-set path is
    /// separately pinned bit-exact on the box by `restrict_batched_resident_matches_cpu`).
    #[test]
    fn restrict_base_by_ext_batched_matches_per_item() {
        let mut rng = test_rng();
        let specs = [(2usize, 4usize, true), (5, 3, false), (4, 4, true), (3, 5, false)];
        let mats: Vec<Vec<B>> =
            specs.iter().map(|&(rl, cl, _)| (0..(1 << rl) * (1 << cl)).map(|_| B::rand(&mut rng)).collect()).collect();
        let eqs: Vec<Vec<E>> = specs
            .iter()
            .map(|&(rl, cl, cr)| {
                let n_eq = if cr { 1 << rl } else { 1 << cl };
                (0..n_eq).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect()
            })
            .collect();
        let reqs: Vec<(&[B], &[E], usize, usize, bool)> = specs
            .iter()
            .enumerate()
            .map(|(i, &(rl, cl, cr))| (mats[i].as_slice(), eqs[i].as_slice(), 1usize << rl, 1usize << cl, cr))
            .collect();
        let got = restrict_base_by_ext_batched_accel(&reqs);
        assert_eq!(got.len(), specs.len());
        for (i, &(rl, cl, cr)) in specs.iter().enumerate() {
            let want = restrict_base_by_ext(&mats[i], &eqs[i], 1usize << rl, 1usize << cl, cr);
            assert_eq!(got[i], want, "batched dispatcher != per-item restrict_base_by_ext (spec {i})");
        }
        // Empty batch → empty result.
        assert!(restrict_base_by_ext_batched_accel(&[]).is_empty());
    }

    /// The residency-cache fingerprint (`ZKML_GPU_RESIDENT`) must be STABLE for
    /// identical content (a clone hits the cache) and SENSITIVE to a changed
    /// endpoint / length (the (ptr,len)-reuse guard). This is the soundness guard
    /// against serving a stale resident matrix when a freed buffer's address is
    /// reused by different content.
    #[test]
    fn resident_fingerprint_stable_and_sensitive() {
        let mut rng = test_rng();
        for &n in &[1usize, 8, 1024, 1 << 16] {
            let m: Vec<B> = (0..n).map(|_| B::rand(&mut rng)).collect();
            let same = m.clone();
            assert_eq!(resident_fingerprint(&m), resident_fingerprint(&same), "clone must match (n={n})");
            // Changing the first element changes the fingerprint.
            let mut m0 = m.clone();
            m0[0] += B::one();
            assert_ne!(resident_fingerprint(&m), resident_fingerprint(&m0), "first-elem sensitivity (n={n})");
            // Changing the last element changes the fingerprint.
            let mut ml = m.clone();
            let last = ml.len() - 1;
            ml[last] += B::one();
            assert_ne!(resident_fingerprint(&m), resident_fingerprint(&ml), "last-elem sensitivity (n={n})");
            // Different length changes the fingerprint.
            if n > 1 {
                assert_ne!(resident_fingerprint(&m), resident_fingerprint(&m[..n - 1]), "length sensitivity (n={n})");
            }
        }
    }

    /// The residency state machine (promote-on-second-sighting) must (a) return
    /// None on the FIRST sighting of a key (caller runs CPU that once), (b) promote
    /// to a resident handle on the SECOND identical sighting and reuse it on every
    /// later sighting, (c) treat a fresh operand whose fingerprint changes each
    /// step as never-resident (so it is never uploaded), and (d) the resident
    /// handle, restricted, must be BIT-EXACT with `restrict_base_by_ext`. Exercised
    /// on CPU with a `Vec<u64>` mirror standing in for the device `GpuMatrix`, so
    /// the decision logic is validated GPU-free (the GPU restrict itself is pinned
    /// bit-exact by `gpu_ntt::gl2_restrict_matches_cpu`).
    #[test]
    fn residency_cache_promotes_on_second_sighting_bitexact() {
        let mut rng = test_rng();
        let (rows, cols) = (1usize << 5, 1usize << 6);
        let m: Vec<B> = (0..rows * cols).map(|_| B::rand(&mut rng)).collect();
        let eq: Vec<E> = (0..rows).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect();
        let want = restrict_base_by_ext(&m, &eq, rows, cols, true);

        // CPU mirror of the resident handle: owns the buffer, restricts identically.
        let mut cache: ResidencyCache<Vec<B>> = ResidencyCache::default();
        let mut registers = 0usize;
        let key = (m.as_ptr() as usize, m.len(), resident_fingerprint(&m));
        let mut serve = |cache: &mut ResidencyCache<Vec<B>>, registers: &mut usize| -> Option<Vec<E>> {
            cache
                .get_or_promote(key, || {
                    *registers += 1;
                    Some(std::sync::Arc::new(m.clone()))
                })
                .map(|h| restrict_base_by_ext(&h, &eq, rows, cols, true))
        };

        // (a) first sighting: None (CPU), no register.
        assert!(serve(&mut cache, &mut registers).is_none(), "first sighting must be a miss");
        assert_eq!(registers, 0, "no register on first sighting");
        // (b) second sighting: promote + serve, exactly one register.
        let got2 = serve(&mut cache, &mut registers).expect("second sighting resident");
        assert_eq!(registers, 1, "register exactly once (second sighting)");
        assert_eq!(got2, want, "resident restrict must be bit-exact with CPU");
        // later sightings: reuse the cached handle, no further register.
        let got3 = serve(&mut cache, &mut registers).expect("third sighting resident");
        assert_eq!(registers, 1, "no re-register after promotion");
        assert_eq!(got3, want, "cached-handle restrict must be bit-exact");

        // (c) a fresh operand whose fingerprint changes every step never registers.
        let mut fresh_cache: ResidencyCache<Vec<B>> = ResidencyCache::default();
        let mut fresh_registers = 0usize;
        let fresh_ptr = 0xDEAD_BEEFusize; // same address every "step"
        for step in 0..5u64 {
            // content (hence fingerprint) changes each step.
            let key_step = (fresh_ptr, rows * cols, step.wrapping_mul(0x9E37_79B9));
            let served = fresh_cache.get_or_promote(key_step, || {
                fresh_registers += 1;
                Some(std::sync::Arc::new(Vec::<B>::new()))
            });
            assert!(served.is_none(), "changing-fingerprint operand must never be resident (step {step})");
        }
        assert_eq!(fresh_registers, 0, "fresh per-step operand must never be uploaded");
    }

    #[test]
    fn ext_sumcheck_rejects_wrong_sum() {
        let mut rng = test_rng();
        let n = 5;
        let f: Vec<B> = (0..1 << n).map(|_| B::rand(&mut rng)).collect();
        let g: Vec<B> = (0..1 << n).map(|_| B::rand(&mut rng)).collect();
        let mut pt = Transcript::new(b"ws4-sc-ext");
        let (sum, proof, _pt, _ff, _gf) = prove(&f, &g, &mut pt);
        let mut vt = Transcript::new(b"ws4-sc-ext");
        // round-0 consistency (rp[0]+rp[1] == lift(sum)) breaks under a wrong sum.
        assert!(verify(sum + B::one(), n, &proof, &mut vt).is_none());
    }

    // -----------------------------------------------------------------------
    // The GPU BATCH DISPATCH SEAM (`prove_batch_instances_ext` →
    // `gpu_ntt::prove_batch_instances_ext_gpu`). The driver is a SELF-CONTAINED
    // drop-in: it recomputes the per-instance claimed sums and performs the
    // claims-binding absorb itself. So the dispatch MUST happen before this
    // function's own absorb, or the sums are bound TWICE on the GPU path while
    // `verify_batch_instances_ext` binds them once.
    //
    // The dispatch lives inside `#[cfg(any(feature = "cuda", feature =
    // "cuda_kernels"))]`, so on the default build the branch does not exist and
    // no runtime call can take it. The two gates below therefore attack it from
    // both sides: one reproduces the CONSEQUENCE at runtime by driving the
    // driver's GPU-free model through both orderings, the other pins the ORDER in
    // the source text (same technique as `resident::reduce`'s no-transpose gates —
    // `include_str!` reads the file regardless of which cfgs are active).
    // -----------------------------------------------------------------------

    fn batch_case(m: usize, n: usize) -> (Vec<Vec<E>>, Vec<Vec<E>>, Vec<E>) {
        let mut rng = test_rng();
        let len = 1usize << n;
        let fs: Vec<Vec<E>> = (0..m)
            .map(|_| (0..len).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect())
            .collect();
        let gs: Vec<Vec<E>> = (0..m)
            .map(|_| (0..len).map(|_| crate::test_ext::ext_draw(|| B::rand(&mut rng))).collect())
            .collect();
        let sums: Vec<E> =
            fs.iter().zip(&gs).map(|(f, g)| f.iter().zip(g).map(|(&a, &b)| a * b).sum()).collect();
        (fs, gs, sums)
    }

    /// GATE (runtime, GPU-FREE, reproduces the box failure's mechanism at m=1,
    /// n=4): dispatching to `prove_batch_instances_ext_gpu` AFTER this function's
    /// claims absorb double-binds the sums and the production verifier REJECTS the
    /// result; dispatching BEFORE it — where the dispatch now sits — reproduces the
    /// CPU prover bit-for-bit and verifies.
    ///
    /// `batch_instances_gpu_driver_model` is the faithful GPU-free model of the
    /// driver (it recomputes + absorbs the sums, then runs the device core), pinned
    /// against the real kernel by the box gate
    /// `gpu_ntt::gl2_sumcheck2_hw_tests::prove_batch_instances_ext_gpu_matches_model`
    /// and against the CPU prover by
    /// `gpu_ref_models::tests::batch_instances_gpu_driver_model_matches_prove_batch_instances_ext`.
    /// So the ordering fault is fully observable here, with no device in the
    /// machine. Verdict this pins: LIVENESS, not soundness — the claims stay bound
    /// before α (twice over), so nothing is unbound; the proofs are simply dead.
    #[test]
    fn dispatching_after_the_claims_absorb_double_binds_and_is_rejected() {
        use crate::gpu_ref_models::batch_instances_gpu_driver_model;
        for &(m, n) in &[(1usize, 4usize), (3, 6), (8, 5), (1, 13)] {
            let (fs, gs, sums) = batch_case(m, n);

            // The ordering the source now has: dispatch FIRST, driver owns the
            // absorb. Bit-identical to the CPU prover, and it verifies.
            let mut t_ok = Transcript::new(b"gpu-batch-dispatch-seam");
            let (pt_ok, rps_ok, ff_ok, gf_ok) =
                batch_instances_gpu_driver_model(&fs, &gs, &mut t_ok);
            let mut t_cpu = Transcript::new(b"gpu-batch-dispatch-seam");
            let (pt_cpu, proof_cpu) = prove_batch_instances_ext(&fs, &gs, &mut t_cpu);
            assert_eq!(pt_ok, pt_cpu, "dispatch-first point (m={m}, n={n})");
            assert_eq!(rps_ok, proof_cpu.round_polys, "dispatch-first round polys (m={m}, n={n})");
            let proof_ok = BatchInstancesExtProof {
                round_polys: rps_ok,
                f_finals: ff_ok,
                g_finals: gf_ok,
            };
            let mut tv_ok = Transcript::new(b"gpu-batch-dispatch-seam");
            let (pt_v, ..) = verify_batch_instances_ext(&sums, n, &mut tv_ok, &proof_ok)
                .expect("dispatch-before-absorb must VERIFY");
            assert_eq!(pt_v, pt_ok, "verifier point (m={m}, n={n})");

            // The pre-fix ordering: the caller absorbs, THEN dispatches into a
            // driver that absorbs again. 2m extra limbs enter the transcript
            // before α, so the prover's α is not the verifier's.
            let mut t_bad = Transcript::new(b"gpu-batch-dispatch-seam");
            for v in &sums {
                t_bad.absorb_field_elements(&crate::goldilocks::ext_coords(&v));
            }
            let (pt_bad, rps_bad, ff_bad, gf_bad) =
                batch_instances_gpu_driver_model(&fs, &gs, &mut t_bad);
            assert_ne!(pt_bad, pt_cpu, "double-binding must move the point (m={m}, n={n})");
            let proof_bad = BatchInstancesExtProof {
                round_polys: rps_bad,
                f_finals: ff_bad,
                g_finals: gf_bad,
            };
            let mut tv_bad = Transcript::new(b"gpu-batch-dispatch-seam");
            assert!(
                verify_batch_instances_ext(&sums, n, &mut tv_bad, &proof_bad).is_none(),
                "a double-bound dispatch proof must be REJECTED (m={m}, n={n})"
            );
        }
    }

    /// The source text of this module. The GPU dispatch is cfg'd out of the
    /// default build, so its POSITION relative to the claims absorb is not
    /// reachable at runtime here — but it is plainly readable in the file, and a
    /// regression that moves it back below the absorb is exactly the failure
    /// mode above. Same technique as `resident::reduce::tests::SRC`.
    const SRC: &str = include_str!("sumcheck_ext.rs");

    /// GATE (source order, MUTATION-CHECKED): inside `prove_batch_instances_ext`,
    /// the `prove_batch_instances_ext_gpu` dispatch must appear BEFORE the first
    /// `transcript.absorb_field_elements`. Moving it after makes every proof the
    /// GPU batch path emits verifier-REJECTED (demonstrated by
    /// `dispatching_after_the_claims_absorb_double_binds_and_is_rejected`), and no
    /// runtime test on a GPU-free build can see it because the branch is cfg'd out.
    #[test]
    fn gpu_batch_dispatch_precedes_the_claims_absorb() {
        let start = SRC
            .find("pub fn prove_batch_instances_ext(")
            .expect("prove_batch_instances_ext must exist");
        let body = &SRC[start..];
        // End at the function's own closing brace (rustfmt puts a top-level `}` at
        // column 0), NOT at the next item's doc comment. The old sentinel was
        // `"\n/// Verifier for"` — the doc of `verify_batch_instances_ext`, which
        // moved to `zkml-reduction` in the TCB split and silently took the gate's
        // slice boundary with it. A delimiter that depends on which item happens to
        // come NEXT is a gate that any refactor can widen without failing.
        let body = &body[..body.find("\n}\n").expect("function end")];
        let dispatch = body
            .find("return crate::gpu_ntt::prove_batch_instances_ext_gpu(")
            .expect("the GPU batch dispatch must live in prove_batch_instances_ext");
        let absorb = body
            .find("transcript.absorb_ext_slice(")
            .expect("the claims-binding absorb must live in prove_batch_instances_ext");
        assert!(
            dispatch < absorb,
            "prove_batch_instances_ext dispatches to prove_batch_instances_ext_gpu AFTER its \
             claims absorb (dispatch at byte {dispatch}, absorb at byte {absorb}). The driver \
             absorbs the claimed sums itself, so this binds them TWICE while \
             verify_batch_instances_ext binds them once: the GPU path's α diverges from the \
             verifier's and every proof it emits is REJECTED."
        );
    }
}
