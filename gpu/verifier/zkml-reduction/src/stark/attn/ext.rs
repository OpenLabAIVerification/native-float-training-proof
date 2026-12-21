//! **`stark::attn::ext`'s VERIFIER half** — TCB_SPLIT_MAP.md §5.2 step 5, the
//! first of the two hubs.
//!
//! Fifteen `verify_*`, the proof structs their signatures name, and the `S`
//! items that DEFINE the transcript image for this family: `absorb_eval_claims`
//! / `absorb_batch_claims` / `absorb_batch_finals` / `absorb_table`, and
//! `post_reveal_lookup_point` — the squeeze that makes a commit-nothing lookup
//! binding, exactly as `cast::post_reveal_point` does for a cast. A second copy
//! of any of them is a second protocol.
//!
//! `check_table_spec` and `tables_share_alphabet` came with them, and belong on
//! the auditor's side by their nature: they are the difference between a
//! verifier that READS a prover's table and one that CHECKS it against a
//! DERIVATION (archive:verifier-boundary §5.4 findings #5/#6/#9 — a constant-42
//! "SiLU" used to verify).
//!
//! Everything that BUILDS a witness stayed in `zkml-proto`: every `prove_*`,
//! every round-poly builder, and the `hash_pcs::MultilinearPcsProve` / `stark::attn::base::
//! AttnInnerWitness` edges that are the module's only reason to name a prover
//! type.
//!
//! MEASURED BEFORE STARTING, because §7.6 predicted the opposite: the
//! extension-trait tax here is **ZERO**. `stark::attn::ext` declares 12 types and
//! carries NO inherent `impl` block at all — the one `impl` anywhere naming its
//! types is `zkml_proto::proof_wire`'s `ProofWire for GenRopeProofExt`, a LOCAL
//! trait on a now-foreign type, which the orphan rules allow unchanged.

use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::lookup::{ChainedLookupProof, Table};
use crate::matmul::{EvalClaim, Matrix};
use crate::sumcheck_ext::{self, eval_base_at_ext, SumcheckExtProof};
use crate::transcript::Transcript;
use crate::wide::pow2;
use ark_ff::{Field, One, Zero};

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Embed a base element into the extension (X-part zero).
pub use crate::goldilocks::lift;

/// eq(z, ·) weights over the extension, z[0] = LSB (matches sum-check order).
pub use crate::goldilocks::eq_weights as eq_weights_ext;

/// eq(a, b) = ∏_i (a_i b_i + (1-a_i)(1-b_i)) over the extension.
///
/// **The body moved to [`crate::goldilocks::eq_eval`] on 2026-08-12** (the
/// nine-copy collapse); this is a re-export, so every call site below is
/// unchanged. `verifier_twin_pins.rs` PIN 1c and
/// `zkml_verifier::sound_inference::shape_ok` both cite "the `eq_eval_ext`
/// `debug_assert_eq!`, a no-op in release, over a truncating `zip`" as the
/// defect shape their arity guards exist to keep unreachable. **That assert is
/// unchanged and still the one they mean — it is now at
/// `goldilocks.rs`'s `eq_eval`, not at `stark/attn/ext.rs:47`.** Their reasoning
/// is untouched; only the address is.
pub use crate::goldilocks::eq_eval as eq_eval_ext;

#[derive(Clone, Debug)]
pub struct MatmulVirtualProofExt {
    pub sumcheck: SumcheckExtProof,
    pub a_final: E,
    pub b_final: E,
}

/// Verifier for `prove_matmul_virtual_ext`.
pub fn verify_matmul_virtual_ext(
    a_n_row_vars: usize,
    b_n_row_vars: usize,
    b_n_col_vars: usize,
    c_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MatmulVirtualProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    verify_matmul_virtual_core_ext(
        a_n_row_vars, b_n_row_vars, b_n_col_vars, c_claim, &proof.sumcheck, proof.a_final,
        proof.b_final, transcript,
    )
}

/// THE ONE BODY of the virtual-matmul verifier, over the proof's FIELDS rather
/// than over a proof struct.
///
/// It takes the pieces because there were two byte-identical structs carrying
/// them — `MatmulVirtualProofExt` here and `resident::reduce::MatmulReduceProof`
/// there — and two verifiers walking them. `resident::reduce::verify_matmul_reduce`
/// now calls this, so the resident and host matmul reductions are ONE
/// implementation and cannot drift; the step 3a inventory listed this pair as
/// UNPINNED, and the answer to an unpinned duplicate is to stop having one.
///
/// The point layout is where these get confused, so state it: `c_claim.point` is
/// `[cols(B) ‖ rows(A)]`; the contraction axis is RE-RANDOMIZED by the sum-check,
/// so the A-claim lands at `[k_point ‖ r_i]` and the B-claim at `[r_j ‖ k_point]`.
#[allow(clippy::too_many_arguments)]
pub fn verify_matmul_virtual_core_ext(
    a_n_row_vars: usize,
    b_n_row_vars: usize,
    b_n_col_vars: usize,
    c_claim: &EvalClaim<E>,
    sumcheck: &SumcheckExtProof,
    a_final: E,
    b_final: E,
    transcript: &mut Transcript,
) -> Option<(EvalClaim<E>, EvalClaim<E>)> {
    if c_claim.point.len() != b_n_col_vars + a_n_row_vars {
        return None;
    }
    let (r_j, r_i) = c_claim.point.split_at(b_n_col_vars);
    let (k_point, expected) =
        sumcheck_ext::verify_ext(c_claim.value, b_n_row_vars, sumcheck, transcript)?;
    if expected != a_final * b_final {
        return None;
    }
    let a_point: Vec<E> = k_point.iter().chain(r_i.iter()).copied().collect();
    let b_point: Vec<E> = r_j.iter().chain(k_point.iter()).copied().collect();
    Some((EvalClaim { point: a_point, value: a_final }, EvalClaim { point: b_point, value: b_final }))
}

#[derive(Clone, Debug)]
pub struct MatmulVirtualBatchProofExt {
    pub batch: crate::sumcheck_ext::BatchInstancesExtProof,
}

/// Verifier for [`prove_matmul_virtual_batch_ext`]. `shapes[h] =
/// (a_n_row_vars, b_n_row_vars, b_n_col_vars)`; `c_claims[h]` the incoming claims.
pub fn verify_matmul_virtual_batch_ext(
    shapes: &[(usize, usize, usize)],
    c_claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &MatmulVirtualBatchProofExt,
) -> Option<Vec<(EvalClaim<E>, EvalClaim<E>)>> {
    if shapes.len() != c_claims.len() || shapes.is_empty() {
        return None;
    }
    let n_k_vars = shapes[0].1;
    for &(_, b_nr, _) in shapes {
        if b_nr != n_k_vars {
            return None; // all instances must share the contraction arity
        }
    }
    let sums: Vec<E> = c_claims.iter().map(|c| c.value).collect();
    let (k_point, a_finals, b_finals) =
        sumcheck_ext::verify_batch_instances_ext(&sums, n_k_vars, transcript, &proof.batch)?;
    let mut out = Vec::with_capacity(shapes.len());
    for (h, &(a_nr, _b_nr, b_nc)) in shapes.iter().enumerate() {
        if c_claims[h].point.len() != b_nc + a_nr {
            return None;
        }
        let (r_j, r_i) = c_claims[h].point.split_at(b_nc);
        let a_point: Vec<E> = k_point.iter().chain(r_i).copied().collect();
        let b_point: Vec<E> = r_j.iter().chain(k_point.iter()).copied().collect();
        out.push((EvalClaim { point: a_point, value: a_finals[h] }, EvalClaim { point: b_point, value: b_finals[h] }));
    }
    Some(out)
}

#[derive(Clone, Debug)]
pub struct MatmulPublicBProofExt {
    pub sumcheck: SumcheckExtProof,
    pub a_final: E,
}

/// Verifier for `prove_matmul_public_b_ext`: recomputes B's restriction from the
/// public base matrix and evaluates it at the (extension) sum-check point.
pub fn verify_matmul_public_b_ext(
    a_n_row_vars: usize,
    b: &Matrix<B>,
    c_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &MatmulPublicBProofExt,
) -> Option<EvalClaim<E>> {
    if c_claim.point.len() != b.n_col_vars + a_n_row_vars {
        return None;
    }
    let (r_j, r_i) = c_claim.point.split_at(b.n_col_vars);
    let (k_point, expected) = sumcheck_ext::verify_ext(c_claim.value, b.n_row_vars, &proof.sumcheck, transcript)?;
    let eq_bcol = eq_weights_ext(r_j);
    let n_k = 1usize << b.n_row_vars;
    let b_cols = 1usize << b.n_col_vars;
    let g: Vec<E> = (0..n_k).map(|k| (0..b_cols).fold(E::zero(), |s, j| s + eq_bcol[j] * lift(b.get(k, j)))).collect();
    let b_final = sumcheck_ext::eval_ext_mle(&g, &k_point);
    if expected != proof.a_final * b_final {
        return None;
    }
    let a_point: Vec<E> = k_point.iter().chain(r_i.iter()).copied().collect();
    Some(EvalClaim { point: a_point, value: proof.a_final })
}

#[derive(Clone)]
pub struct GenRopeProofExt {
    pub sumcheck: SumcheckExtProof,
    pub x_final: E,
    /// Masked port block (Part F); `None` in the clear form.
    pub masked: Option<crate::resident::reduce::masked_port::MaskedPort>,
}

/// Public rope weight vector `w_i = eq_ρ[i]·C_i + eq_ρ[i^1]·S_{i^1}`.
pub fn gen_rope_weights(point: &[E], c: &[B], s: &[B]) -> Vec<E> {
    let eq = eq_weights_ext(point);
    (0..eq.len()).map(|i| eq[i] * lift(c[i]) + eq[i ^ 1] * lift(s[i ^ 1])).collect()
}

/// `MLE(gen_rope_weights(rho, c, s))(k)` without building the weight vector.
///
/// With `i = h << m | l` (`m >= 1`, so `i ^ 1` stays in the low part):
/// `sum_i w_i eq_k[i] = sum_i eq_rho[i] (eq_k[i] C_i + eq_k[i ^ 1] S_i)`, and
/// `eq` splits into a low and a high factor. Same value as the dense form.
pub fn rope_weights_at(rho: &[E], k: &[E], c: &[B], s: &[B]) -> Option<E> {
    let n = rho.len();
    if n < 2 || k.len() != n || c.len() != 1usize << n || s.len() != 1usize << n {
        let w = gen_rope_weights(rho, c, s);
        return Some(sumcheck_ext::eval_ext_mle(&w, k));
    }
    let m = n / 2;
    let (rho_lo, rho_hi) = (eq_weights_ext(&rho[..m]), eq_weights_ext(&rho[m..]));
    let (k_lo, k_hi) = (eq_weights_ext(&k[..m]), eq_weights_ext(&k[m..]));
    let lo = 1usize << m;
    use crate::goldilocks::ext_mul as mu;
    let a_h: Vec<E> = (0..1usize << (n - m)).map(|h| mu(&rho_hi[h], &k_hi[h])).collect();
    let (a_lo, b_lo) = crate::goldilocks::rope_contract(&a_h, c, s, lo).ok()?;
    Some((0..lo).fold(E::zero(), |acc, l| {
        acc + mu(&rho_lo[l], &(mu(&k_lo[l], &a_lo[l]) + mu(&k_lo[l ^ 1], &b_lo[l])))
    }))
}

/// Verifier: recompute the public weight vector, run the sum-check, check the
/// product, return the X-claim.
pub fn verify_gen_rope_chained_ext(
    n_vars: usize,
    c: &[B],
    s: &[B],
    y_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &GenRopeProofExt,
) -> Option<EvalClaim<E>> {
    if y_claim.point.len() != n_vars || c.len() != (1usize << n_vars) || s.len() != (1usize << n_vars) {
        return None;
    }
    let (k_point, expected) = sumcheck_ext::verify_ext(y_claim.value, n_vars, &proof.sumcheck, transcript)?;
    let w_final = rope_weights_at(&y_claim.point, &k_point, c, s)?;
    if expected != w_final * proof.x_final {
        return None;
    }
    Some(EvalClaim { point: k_point, value: proof.x_final })
}

/// Verifier for `prove_sum_virtual_ext`. The all-ones MLE at `point` is 1, so
/// the reduced product equals `f(point)` directly.
pub fn verify_sum_virtual_ext(
    claimed_sum: B,
    n_vars: usize,
    transcript: &mut Transcript,
    proof: &SumcheckExtProof,
) -> Option<EvalClaim<E>> {
    let (point, expected) = sumcheck_ext::verify(claimed_sum, n_vars, proof, transcript)?;
    Some(EvalClaim { point, value: expected })
}

#[derive(Clone, Debug)]
pub struct BatchTwoProofExt {
    pub sumcheck: SumcheckExtProof,
    pub f_final: E,
}

/// Bind the claims a batched RLC combines BEFORE its challenge is squeezed.
///
/// Without this the reduction is not binding on its inputs: it accepts iff
/// `sum_i alpha^i (y_i - f(p_i)) = 0`, so a prover who sees `alpha` first solves
/// that single linear equation for one `y_i` (or one `p_i`), and in most cases
/// the reduction then emits a byte-IDENTICAL downstream claim. That destroys the
/// backward induction the commit-nothing design rests on ("output claim true =>
/// input claims true"). Demonstrated by execution across all three variants
/// here. The `*_final` scalars that carry claim values between reductions never
/// enter the transcript on their own — `verify_ext` absorbs only round
/// polynomials — so nothing else pins them.
pub fn absorb_eval_claims(transcript: &mut Transcript, claims: &[EvalClaim<E>]) {
    for c in claims {
        transcript.absorb_ext_slice(&c.point);
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&c.value));
    }
}

pub fn absorb_batch_claims(transcript: &mut Transcript, claims: &[(&[E], E)]) {
    for (point, value) in claims {
        transcript.absorb_ext_slice(point);
        transcript.absorb_field_elements(&crate::goldilocks::ext_coords(&value));
    }
}

/// Bind the finals a MULTI-INSTANCE batched walk emits.
///
/// # Why this is mandatory (red-team finding, and the asymmetry that motivates it)
///
/// A SINGLE-instance claim batch ([`prove_batch_n_ext`]) leaves the prover no
/// freedom: its verifier checks `expected == w(point)·f_final` with `w` public,
/// so `f_final` is uniquely `expected/w(point)`.
///
/// A MULTI-instance batched walk is different. `verify_batch_instances_ext`
/// checks only the α-combined product
/// `Σ_h α^h·f_finals[h]·g_finals[h] == expected`, and the wrappers below pin
/// every `f_finals[h]` (public `w_h`) — but that leaves **ONE equation in `m`
/// unknown `g_finals`, i.e. `m−1` degrees of freedom in the EMITTED claims**.
/// A prover can start from an honest proof and shift value between instances
/// (`g_0 += δ`, `g_1 -= δ·f_0/(α·f_1)`) and the walk still verifies with two
/// FALSE output claims. Demonstrated by execution — see
/// `batch_n_multi_emitted_finals_are_transcript_bound`.
///
/// That is not a break of the reduction itself (false inputs still force a
/// false output w.h.p., which is the soundness statement a reduction owes);
/// the emitted values are new CLAIMS, discharged downstream. But without this
/// absorb the shift is **transcript-invisible**: every downstream challenge
/// stays byte-identical, so a prover can hold the rest of the proof fixed and
/// solve for a δ that cancels — exactly this repo's Fiat–Shamir defect class,
/// and exactly the "the arithmetic self-cancels so it is safe" reasoning that
/// has been wrong here twice. Binding the finals costs `4·m` field elements and
/// makes any shift re-randomise the entire remaining transcript, so the
/// "every emitted claim is pinned downstream" argument no longer has to be
/// re-derived by inspection at each of the call sites.
pub fn absorb_batch_finals(transcript: &mut Transcript, f_finals: &[E], g_finals: &[E]) {
    for (f, g) in f_finals.iter().zip(g_finals) {
        transcript.absorb_ext_slice(&[*f, *g]);
    }
}

/// Verifier for `prove_batch_two_ext`.
pub fn verify_batch_two_ext(
    n_vars: usize,
    p1: &[E],
    y1: E,
    p2: &[E],
    y2: E,
    transcript: &mut Transcript,
    proof: &BatchTwoProofExt,
) -> Option<EvalClaim<E>> {
    absorb_batch_claims(transcript, &[(p1, y1), (p2, y2)]);
    let alpha = challenge_goldilocks2(transcript);
    let target = y1 + alpha * y2;
    let (p3, expected) = sumcheck_ext::verify_ext(target, n_vars, &proof.sumcheck, transcript)?;
    let w_p3 = eq_eval_ext(p1, &p3) + alpha * eq_eval_ext(p2, &p3);
    if expected != w_p3 * proof.f_final {
        return None;
    }
    Some(EvalClaim { point: p3, value: proof.f_final })
}

#[derive(Clone, Debug)]
pub struct BatchTwoMultiProofExt {
    pub batch: crate::sumcheck_ext::BatchInstancesExtProof,
}

/// Verifier for [`prove_batch_two_multi_ext`]. Mirrors the prover's FS order:
/// draw each instance's `α_h` first (recomputing its target `y1+α_h·y2`), then
/// run the batched-instances verifier. The `w` operand is PUBLIC (eq structure),
/// so we additionally pin each `w_h(point)` to the batch's `f_final` — the
/// batched-instances check only ties the product `w_h·f_h`, so without this an
/// attacker could shift value between the two finals. Returns per-instance
/// reduced `f_h`-claims, or `None` on any mismatch.
pub fn verify_batch_two_multi_ext(
    n_vars: usize,
    claims: &[((&[E], E), (&[E], E))],
    transcript: &mut Transcript,
    proof: &BatchTwoMultiProofExt,
) -> Option<Vec<EvalClaim<E>>> {
    let m = claims.len();
    if m == 0 || proof.batch.f_finals.len() != m || proof.batch.g_finals.len() != m {
        return None;
    }
    let mut alphas = Vec::with_capacity(m);
    let mut targets = Vec::with_capacity(m);
    for ((_p1, y1), (_p2, y2)) in claims {
        absorb_batch_claims(transcript, &[(*_p1, *y1), (*_p2, *y2)]);
        let alpha = challenge_goldilocks2(transcript);
        targets.push(*y1 + alpha * *y2);
        alphas.push(alpha);
    }
    let (point, f_finals, g_finals) =
        sumcheck_ext::verify_batch_instances_ext(&targets, n_vars, transcript, &proof.batch)?;
    absorb_batch_finals(transcript, &f_finals, &g_finals);
    // Pin each public w_h(point): w_h = eq(p1_h)+α_h·eq(p2_h). f_finals[h] is the
    // w-operand final (fs was passed as the f-operand to the batched sum-check).
    for h in 0..m {
        let ((p1, _), (p2, _)) = claims[h];
        let w_at = eq_eval_ext(p1, &point) + alphas[h] * eq_eval_ext(p2, &point);
        if w_at != f_finals[h] {
            return None;
        }
    }
    Some((0..m).map(|h| EvalClaim { point: point.clone(), value: g_finals[h] }).collect())
}

#[derive(Clone, Debug)]
pub struct BatchNMultiProofExt {
    pub batch: crate::sumcheck_ext::BatchInstancesExtProof,
}

/// Verifier for [`prove_batch_n_multi_ext`]. Mirrors the prover's FS order
/// exactly, then pins every public `w_h(point)`.
pub fn verify_batch_n_multi_ext(
    n_vars: usize,
    claims: &[&[EvalClaim<E>]],
    transcript: &mut Transcript,
    proof: &BatchNMultiProofExt,
) -> Option<Vec<EvalClaim<E>>> {
    let m = claims.len();
    if m == 0 || proof.batch.f_finals.len() != m || proof.batch.g_finals.len() != m {
        return None;
    }
    let mut alphas = Vec::with_capacity(m);
    let mut targets = Vec::with_capacity(m);
    for cs in claims {
        if cs.is_empty() {
            return None;
        }
        // Arity guard. The prover asserts it; `eq_eval_ext` only `debug_assert`s,
        // so in release a short claim point would silently zip-truncate. Host and
        // resident twins must reject identically — the resident twin already
        // asserts this, and host/resident asymmetry is a defect family this repo
        // has been bitten by repeatedly.
        if cs.iter().any(|c| c.point.len() != n_vars) {
            return None;
        }
        absorb_eval_claims(transcript, cs);
        let alpha = challenge_goldilocks2(transcript);
        let mut power = E::one();
        let mut target = E::zero();
        for c in cs.iter() {
            target += power * c.value;
            power *= alpha;
        }
        targets.push(target);
        alphas.push(alpha);
    }
    let (point, f_finals, g_finals) =
        sumcheck_ext::verify_batch_instances_ext(&targets, n_vars, transcript, &proof.batch)?;
    absorb_batch_finals(transcript, &f_finals, &g_finals);
    for (h, cs) in claims.iter().enumerate() {
        let mut w_at = E::zero();
        let mut power = E::one();
        for c in cs.iter() {
            w_at += power * eq_eval_ext(&c.point, &point);
            power *= alphas[h];
        }
        if w_at != f_finals[h] {
            return None;
        }
    }
    Some((0..m).map(|h| EvalClaim { point: point.clone(), value: g_finals[h] }).collect())
}

/// Verifier for `prove_batch_n_ext`.
pub fn verify_batch_n_ext(
    n_vars: usize,
    claims: &[EvalClaim<E>],
    transcript: &mut Transcript,
    proof: &BatchTwoProofExt,
) -> Option<EvalClaim<E>> {
    verify_batch_n_core_ext(n_vars, claims, &proof.sumcheck, proof.f_final, transcript)
}

/// THE ONE BODY of the claim-batching verifier, over the proof's FIELDS.
///
/// `resident::reduce::verify_batch_claims` was a near-verbatim second copy of this
/// and now delegates here, so the pair `verifier_twin_pins` PIN 1 gates is ONE
/// implementation. The gates stay: they now pin the delegation rather than an
/// independent reimplementation, which is a weaker thing to pin and a much
/// harder thing to break.
///
/// # The two guards, and why they moved UP rather than away
///
/// The resident copy had two input guards the host lacked — `claims.is_empty()`
/// and a per-claim `point.len() == n_vars` arity check — and step 3a MEASURED
/// both as defence in depth rather than plugged holes: deleting either left the
/// twin gates GREEN, because the host reaches the same verdict later
/// (`absorb_eval_claims` absorbs a different element count for a wrong-arity
/// point, so the squeezed α diverges and `verify_ext` refuses the RLC target;
/// an empty batch makes the target the empty sum, which the honest proof's
/// sum-check does not discharge).
///
/// They are kept, and kept HERE, for three reasons. (a) The task of a
/// consolidation is to lose duplication, not defence. (b) The host's fallback
/// route depends on a property of `absorb_eval_claims` — that it absorbs a
/// LENGTH-DEPENDENT number of elements — which a padding or fixed-arity
/// optimisation would silently remove; that is precisely the regression PIN 1c
/// warns about, and a structural guard does not depend on it. (c) The host's
/// eq helper `eq_eval_ext` carries a `debug_assert_eq!` over a `zip` that
/// TRUNCATES to the shorter operand: in release the assert is a no-op and the
/// truncation is silent, and a verifier whose contract is to return `None` must
/// not reach either. PIN 1c's failure message asked for exactly this guard on
/// exactly this function.
///
/// This is a behaviour change for the HOST — it now rejects the two malformed
/// shapes EARLIER — and it is a rejection replacing a rejection at both call
/// sites, never an acceptance replacing anything.
pub fn verify_batch_n_core_ext(
    n_vars: usize,
    claims: &[EvalClaim<E>],
    sumcheck: &SumcheckExtProof,
    f_final: E,
    transcript: &mut Transcript,
) -> Option<EvalClaim<E>> {
    if claims.is_empty() {
        return None;
    }
    for c in claims {
        if c.point.len() != n_vars {
            return None;
        }
    }
    crate::profile::timed("sub.batch.absorb", || absorb_eval_claims(transcript, claims));
    let alpha = challenge_goldilocks2(transcript);
    let mut power = E::one();
    let mut target = E::zero();
    for c in claims {
        target += power * c.value;
        power *= alpha;
    }
    let (p, expected) = sumcheck_ext::verify_ext(target, n_vars, sumcheck, transcript)?;
    let wp = crate::profile::timed("sub.batch.eq", || {
        let mut wp = E::zero();
        let mut power = E::one();
        for c in claims {
            wp += power * eq_eval_ext(&c.point, &p);
            power *= alpha;
        }
        wp
    });
    if expected != wp * f_final {
        return None;
    }
    Some(EvalClaim { point: p, value: f_final })
}

// ---------------------------------------------------------------------------
// SLOT-COLLAPSE (#109 P2, wire v32): a fused claim batch reduced over `n`, not
// `n + n_slot_vars`.
// ---------------------------------------------------------------------------

/// A fused claim list `{(z_i ‖ bin(s_i) ‖ 0^pad, y_i)}` regrouped by its `n`-var
/// PREFIX: the distinct `z_k` in first-appearance order, and the
/// `points.len() × 2^n_slot_vars` matrix of slot values it already names
/// (`known[k << n_slot_vars | s]`). The holes are what
/// [`slot_collapse`] takes from the wire.
pub struct SlotLayout {
    pub points: Vec<Vec<E>>,
    pub known: Vec<Option<E>>,
}

impl SlotLayout {
    /// How many slot values the claims do NOT name — the wire's `extra` length.
    pub fn missing(&self) -> usize {
        self.known.iter().filter(|v| v.is_none()).count()
    }
}

/// [`SlotLayout`] of `claims` at arity `nv = n + n_slot_vars + pad`. `None` on
/// any shape a fused list cannot have: a wrong arity, a non-boolean slot bit, a
/// non-zero pad bit, a NONZERO claim on a filler slot, or the SAME
/// `(point, slot)` claimed at two values (the old RLC batch refused that with
/// probability `1 − 1/p²`; here it is a refusal).
///
/// **`n_live`: slots at or past it are ZERO FILLER** (#109 P6) — known `0` at
/// every point, so they are never holes (a claim on one must say `0`). Sound for any
/// committed filler: a nonzero `f_s(z_k)` on a filler slot is one more nonzero
/// coefficient of `Δ_k`, refused at `ρ` exactly like a lie on a real slot, and
/// a filler that vanishes at every `z_k` changes no claim.
pub fn slot_layout(
    n: usize,
    n_slot_vars: usize,
    n_live: usize,
    nv: usize,
    claims: &[EvalClaim<E>],
) -> Option<SlotLayout> {
    if claims.is_empty() || n + n_slot_vars > nv || n_live == 0 || n_live > 1usize << n_slot_vars {
        return None;
    }
    let ns = 1usize << n_slot_vars;
    let (mut points, mut known): (Vec<Vec<E>>, Vec<Option<E>>) = (Vec::new(), Vec::new());
    for c in claims {
        if c.point.len() != nv {
            return None;
        }
        let (z, hi) = c.point.split_at(n);
        let mut s = 0usize;
        for (j, b) in hi.iter().enumerate() {
            if j < n_slot_vars && b.is_one() {
                s |= 1 << j;
            } else if !b.is_zero() {
                return None;
            }
        }
        let k = match points.iter().position(|p| p.as_slice() == z) {
            Some(k) => k,
            None => {
                points.push(z.to_vec());
                known.extend((0..ns).map(|s| (s >= n_live).then(E::zero)));
                points.len() - 1
            }
        };
        match &mut known[(k << n_slot_vars) | s] {
            Some(v) if *v != c.value => return None,
            e => *e = Some(c.value),
        }
    }
    Some(SlotLayout { points, known })
}

/// **THE SLOT POINT `ρ` AND THE COLLAPSED CLAIMS** — the one transcript body
/// prover and verifier share. Absorbs every claim, then `extra` (the slot values
/// the claims did not name, row-major over `(k, s)`) under its own domain tag,
/// THEN squeezes `ρ ∈ GF(p²)^n_slot_vars`, and returns
/// `(ρ, {(z_k, Σ_s eq(ρ,s)·Y[k][s])})`.
///
/// **ORDER IS THE SOUNDNESS ARGUMENT.** The fused root was absorbed at staging,
/// so `ρ` follows every value it weighs. Squeezed any earlier, a prover who
/// knows `ρ` lies about one claimed slot and fixes `Σ_s eq(ρ,s)·Y[k][s]` back
/// up with a hole value — `the_slot_point_follows_every_value_it_weighs`
/// executes that forgery at both earlier positions.
pub fn slot_collapse(
    t: &mut Transcript,
    claims: &[EvalClaim<E>],
    layout: &SlotLayout,
    n_slot_vars: usize,
    extra: &[E],
) -> Option<(Vec<E>, Vec<EvalClaim<E>>)> {
    if extra.len() != layout.missing() {
        return None;
    }
    absorb_eval_claims(t, claims);
    t.absorb_bytes(b"zkml/claimbatch/slot-collapse/v1");
    for v in extra {
        t.absorb_field_elements(&crate::goldilocks::ext_coords(&v));
    }
    let rho: Vec<E> = (0..n_slot_vars).map(|_| challenge_goldilocks2(t)).collect();
    let er = eq_weights_ext(&rho);
    let ns = 1usize << n_slot_vars;
    let mut holes = extra.iter();
    let collapsed = layout
        .points
        .iter()
        .enumerate()
        .map(|(k, z)| {
            let mut value = E::zero();
            for (s, &e) in er.iter().enumerate() {
                let y = match layout.known[k * ns + s] {
                    Some(y) => y,
                    None => *holes.next().expect("length checked above"),
                };
                value += e * y;
            }
            EvalClaim { point: z.clone(), value }
        })
        .collect();
    Some((rho, collapsed))
}

/// `r ‖ ρ ‖ 0^pad`: the fused-commitment point a collapsed batch reduces to.
pub fn slot_collapsed_point(r: &[E], rho: &[E], nv: usize) -> Vec<E> {
    let mut pt = [r, rho].concat();
    pt.resize(nv, E::zero());
    pt
}

/// Verifier of `stark::attn::ext::prove_batch_slots_collapsed_ext`.
///
/// Same claims, same commitment, one batch over `n` instead of `n + n_slot_vars`:
/// absorb the claims and the holes, squeeze `ρ` ([`slot_collapse`]), then
/// [`verify_batch_n_core_ext`] over the `points.len()` collapsed claims. Emits
/// the claim at [`slot_collapsed_point`], which the caller opens against the
/// fused root exactly as it opened the old batch's point.
///
/// # Soundness
///
/// Let `f_s` be the committed slot MLEs and suppose some claimed or hole value
/// `Y[k][s] ≠ f_s(z_k)`. Then `Δ_k(X) = Σ_s eq(X,s)·(Y[k][s] − f_s(z_k))` is a
/// NONZERO multilinear in `n_slot_vars` variables fixed before `ρ`, so
/// `Pr[Δ_k(ρ) = 0] ≤ n_slot_vars/p²` (Schwartz–Zippel). Otherwise the collapsed
/// claim on `g = Σ_s eq(ρ,s)·f_s` is false and the standard batch over `n`
/// accepts it with `≤ (m − 1)/p² + 2n/p²` (RLC, then sum-check). Total
/// `(n_slot_vars + m − 1 + 2n)/p²` against the old batch's
/// `(N − 1 + 2(n + n_slot_vars))/p²` — at the wexp block (`n_slot_vars` 3,
/// `m` 7, `N` 32) `(2n + 9)/p²` against `(2n + 37)/p²`: TIGHTER.
#[allow(clippy::too_many_arguments)]
pub fn verify_batch_slots_collapsed_ext(
    n: usize,
    n_slot_vars: usize,
    n_live: usize,
    nv: usize,
    claims: &[EvalClaim<E>],
    extra: &[E],
    sumcheck: &SumcheckExtProof,
    f_final: E,
    transcript: &mut Transcript,
) -> Option<EvalClaim<E>> {
    let layout = slot_layout(n, n_slot_vars, n_live, nv, claims)?;
    let (rho, collapsed) = slot_collapse(transcript, claims, &layout, n_slot_vars, extra)?;
    let c = verify_batch_n_core_ext(n, &collapsed, sumcheck, f_final, transcript)?;
    Some(EvalClaim { point: slot_collapsed_point(&c.point, &rho, nv), value: c.value })
}

/// The evaluation point a chained (perm-reveal) lookup must emit its INPUT
/// claim at: squeezed from the transcript AFTER the whole `perm` reveal — and
/// the incoming out-claim — are absorbed. Identical construction to
/// [`crate::cast::post_reveal_point`] / [`crate::cast::absorb_claims_ext`], and
/// deliberately built out of those very helpers so the two reveal-based
/// arguments cannot drift apart.
///
/// See [`prove_lookup_chained_ext`] for why the caller's point is not usable.
pub fn post_reveal_lookup_point(
    transcript: &mut Transcript,
    out_claim: &EvalClaim<E>,
    n_vars: usize,
) -> Vec<E> {
    crate::cast::absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
    crate::cast::post_reveal_point(transcript, n_vars)
}

/// **UNSOUND FOR A PROVER-SUPPLIED TABLE — use
/// [`verify_lookup_chained_spec_ext`].**
///
/// Range-checks perm, recomputes both vectors from `table`, checks the
/// outputs-claim at the caller's extension point, and returns the values-claim
/// at the POST-REVEAL point (see `prove_lookup_chained_ext` — the point move is
/// what makes the reveal binding).
///
/// What it does NOT do is check that `table` is the function it claims to be:
/// nothing here (or anywhere downstream) compares `table.outputs[j]` against a
/// public spec of `table.inputs[j]`. On every path where the table ships WITH
/// the proof — the resident MLP's SiLU table and the T7 backward's SiLU'
/// derivative table (`resident::mlp::sound::silu_table_for`), the host MLP spine
/// (`stark::mlp::ext`), the T7 host unit (`stark::train::ext`) — the prover hands
/// the verifier its own object and this routine dutifully checks the proof is
/// consistent with it. It always is.
///
/// Executed against the resident MLP half and the T7 backward spine
/// (2026-07-26), both ACCEPTED:
/// ```text
/// [A5] forged forward output differs from honest: true
/// [A5] the FORWARD MLP half with a constant-42 'SiLU' table VERIFIES: true
/// [A5] forged grad_Wgate is all-zero: true (honest is not: true)
/// [A5] the MLP-backward spine with an all-zero 'silu-derivative' table VERIFIES: true
/// ```
/// i.e. a prover can run the backward with `silu'(·) ≡ 0`, produce a
/// `grad_Wgate` that is identically zero, and have the "proven" SGD step
/// verify with the gate weight silently not updated. Same class as the forged
/// exponential table this module's `stark::layer_ext` caller fixed with
/// `canonical_attn_exp`.
///
/// # The post-reveal point and the table spec are ORTHOGONAL — keep both
///
/// The point move above closes the forgery where the prover keeps an HONEST
/// table and lies with the PERM, repairing the input side by swapping entries
/// inside a table output-class so the emitted claim at a known point is
/// bit-identical (`lookup::chained_lookup_output_forgery_is_executable`). It is
/// powerless against a bad TABLE: with `outputs ≡ 42` the perm is the honest
/// one, every vector the verifier recomputes is the one the prover gathered,
/// and no evaluation point — pre- or post-reveal — can tell. Conversely
/// [`check_table_spec`] is powerless against the class-swap forgery, whose
/// table passes its spec exactly. Neither subsumes the other;
/// [`verify_lookup_chained_spec_ext`] is this routine plus the spec check.
///
/// Still exported because two callers legitimately hold a table that is bound
/// by OTHER means, and must not pay a redundant recompute:
///   * `stark::layer_ext::verify_attn_half_ext` and this module's
///     [`verify_softmax_chained_ext`] — the attention exp table's spec is
///     `canonical_attn_exp`, which is NOT pointwise (it is max-shifted over
///     the whole gathered vector), so it cannot be expressed as this module's
///     `Fn(B) -> B`; both callers do their own element-wise recompute of the
///     GATHERED outputs immediately after this call.
///   * a caller that has already run [`check_table_spec`] on the same table.
/// Every OTHER caller is forging-open and must move to
/// [`verify_lookup_chained_spec_ext`].
///
/// # `pub(crate)` — `archive:verifier-boundary` §5.6 row 6
///
/// A header that says "UNSOUND FOR A PROVER-SUPPLIED TABLE" and then delegates
/// the entire precondition to the caller IN PROSE is the row-1-of-the-class
/// defect (`verify_wide_exp_matrix_given_exp_ext`), and that one was closed by
/// taking the door away rather than by writing a stronger warning. The remedy
/// was never applied here. It is now: the two legitimate callers named above
/// both live in this crate, so nothing outside it needs this symbol, and a
/// third caller getting the precondition wrong is a compile error instead of a
/// silently-verifying all-zero `silu'`. The root crate's red-team gates — which
/// EXECUTE the forgery and must keep executing it — reach it through
/// [`verify_lookup_chained_ext_unbound_for_test`].
pub(crate) fn verify_lookup_chained_ext(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    table: &Table<B>,
    transcript: &mut Transcript,
    proof: &ChainedLookupProof,
) -> Option<EvalClaim<E>> {
    if proof.perm.len() != (1usize << n_vars) {
        return None;
    }
    if proof.perm.iter().any(|&p| p >= table.inputs.len() || p >= table.outputs.len()) {
        return None;
    }
    crate::lookup::absorb_perm(transcript, &proof.perm, table.inputs.len());
    let rho = post_reveal_lookup_point(transcript, out_claim, n_vars);
    let outputs_recomp: Vec<B> = proof.perm.iter().map(|&p| table.outputs[p]).collect();
    let values_recomp: Vec<B> = proof.perm.iter().map(|&p| table.inputs[p]).collect();
    if eval_base_at_ext(&outputs_recomp, &out_claim.point) != out_claim.value {
        return None;
    }
    let v_value = eval_base_at_ext(&values_recomp, &rho);
    Some(EvalClaim { point: rho, value: v_value })
}

/// Why the spec is a `&dyn Fn(B) -> B` and not an enum of the repo's activations
/// ==============================================================================
/// The map a lookup table must implement is never "SiLU": it is "bf16-rounded
/// SiLU read at `in_frac` and written at `out_frac`", and the fracs are block
/// parameters the caller already carries. Every prover-side constructor in the
/// repo already takes exactly this type — `resident::mlp::sound::silu_table_for`'s
/// `silu_out: &dyn Fn(B) -> B`, and its `silu_prime_out` twin — and the block
/// callers build the closure at the call site. So a closure parameter makes the
/// verifier-side wiring a pass-through of a value the caller has in hand, while
/// an enum would have to name `Bf16`, the frac pair, and the derivative variant
/// here, and would grow a case for every future activation.
///
/// The `dyn` (rather than a `impl Fn` generic) is deliberate: it keeps the
/// signature object-safe and identical to the constructors', so no caller has
/// to change a type parameter to adopt it.
///
/// **The spec is a statement parameter, not proof data.** The verifier's caller
/// must build this closure from PUBLIC block constants. Passing a closure that
/// captures anything read out of the proof reintroduces the whole defect.
///
/// Pointwise only, by construction: a spec whose output at one index depends on
/// other entries (the attention exponential's max-shift) is not a table map and
/// must be checked against the GATHERED vector — see
/// `stark::layer_ext::canonical_attn_exp`.
///
/// Cost is O(|table|) closure calls, and the table is already O(|table|) to
/// transmit and to build, so this at most doubles a term the prover already
/// pays. Serial on purpose: `&dyn Fn` is not `Sync`, and making it so would
/// break the constructors' signature for a term that is not on the hot path.
pub type TableSpec<'a> = &'a dyn Fn(B) -> B;

/// Check a PROVER-SUPPLIED lookup table really is the public map it claims:
///
///  1. `outputs[j] == spec(inputs[j])` for every j — the check whose absence is
///     the forgery documented on [`verify_lookup_chained_ext`]. Recomputed here
///     from the table's OWN inputs, deliberately NOT by re-running any
///     table-construction helper the prover uses (a comparison against a
///     reference built by the code under test proves nothing).
///  2. `inputs` strictly increasing in canonical (`into_bigint`) order — the
///     order every table constructor in this repo emits
///     (`resident::mlp::sound::silu_table_for`,
///     `stark::layer_ext::canonical_attn_exp_table`,
///     `stark::mlp::faithful_ext::forward`). Strict increase means NO DUPLICATE
///     INPUTS, which is what makes the table a FUNCTION — the secondary hole
///     `lookup.rs`'s post-reveal fix deliberately left open. A table with one
///     input row appearing twice with two different outputs lets the prover
///     pick either output per occurrence; the gathered INPUT vector is the
///     honest one either way, so the emitted claim is honest at every point
///     including the post-reveal ρ, and the point move cannot see it. (Check 1
///     also happens to kill that particular shape, since only one of the two
///     outputs can equal `spec` of the shared input; the monotonicity check
///     kills it unconditionally, and is what a caller with a partial or coarse
///     spec is left relying on.)
///
///     It is also what makes "the alphabet" a well-defined object — one index
///     per input value — which is what [`tables_share_alphabet`] compares, and
///     what makes a mis-sorted or padded table a rejection rather than a silent
///     re-interpretation.
///  3. the two vectors have equal, non-zero length.
///
/// Note it does NOT constrain WHICH inputs are in the table. It does not need
/// to: the gathered `values` vector this argument emits a claim on is chained
/// onward to a committed anchor, so a table over a wrong alphabet simply fails
/// to gather the true values.
pub fn check_table_spec(table: &Table<B>, spec: TableSpec<'_>) -> bool {
    use ark_ff::PrimeField as _;
    if table.inputs.is_empty() || table.inputs.len() != table.outputs.len() {
        return false;
    }
    for j in 1..table.inputs.len() {
        if table.inputs[j - 1].into_bigint() >= table.inputs[j].into_bigint() {
            return false;
        }
    }
    for (&i, &o) in table.inputs.iter().zip(&table.outputs) {
        if spec(i) != o {
            return false;
        }
    }
    true
}

/// Do two tables index the SAME alphabet? A layer that joins a forward table
/// (`silu`) to a backward derivative table (`silu'`) should assert this: the two
/// gathers are of the SAME `gate` vector, so their input sets must agree, and
/// [`check_table_spec`] on each table says nothing about the other.
///
/// Honest accounting of what it adds: on a composition where BOTH lookups' gate
/// claims are subsequently batched into one claim on the gate buffer, a
/// derivative table over a wrong alphabet already fails downstream, because the
/// vector its perm gathers is then not the true `gate` and the batched claim
/// misses. This makes that an explicit, local rejection on a stated parameter
/// instead of a consequence of the caller's diamond happening to close — which
/// is what you want when the caller is being refactored, and is the difference
/// between a check and a coincidence.
pub fn tables_share_alphabet(a: &Table<B>, b: &Table<B>) -> bool {
    a.inputs == b.inputs
}

/// **TEST-ONLY door onto the `pub(crate)` [`verify_lookup_chained_ext`].**
///
/// The forgery that function documents (`outputs ≡ 42`, an all-zero `silu'`) is
/// gated by executed red-team tests in `zkml-proto` — `lookup.rs`,
/// `logup.rs`, `stark/attn/ext.rs` — and a gate that cannot run is not a gate.
/// `test-support` is enabled ONLY by `zkml-proto`'s `[dev-dependencies]`, so
/// this symbol is absent from every production build of either crate; §5.6's
/// remedy therefore costs the suite nothing.
#[cfg(any(test, feature = "test-support"))]
pub fn verify_lookup_chained_ext_unbound_for_test(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    table: &Table<B>,
    transcript: &mut Transcript,
    proof: &ChainedLookupProof,
) -> Option<EvalClaim<E>> {
    verify_lookup_chained_ext(out_claim, n_vars, table, transcript, proof)
}

/// Verifier for [`prove_lookup_chained_ext`] that also BINDS THE TABLE:
/// [`check_table_spec`] against the public pointwise `spec`, then the exact
/// body of [`verify_lookup_chained_ext`].
///
/// Transcript-identical to [`verify_lookup_chained_ext`] — the table check
/// draws and absorbs nothing — so this is a drop-in replacement that needs no
/// prover-side change. (Absorbing the table would arguably be tidier, but it is
/// unnecessary once the table is a deterministic function of `inputs` and the
/// gathered inputs are pinned by the onward claim, and it would fork the
/// resident prover's byte order for no soundness gain.)
pub fn verify_lookup_chained_spec_ext(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    table: &Table<B>,
    spec: TableSpec<'_>,
    transcript: &mut Transcript,
    proof: &ChainedLookupProof,
) -> Option<EvalClaim<E>> {
    if !check_table_spec(table, spec) {
        return None;
    }
    verify_lookup_chained_ext(out_claim, n_vars, table, transcript, proof)
}

#[derive(Clone, Debug)]
pub struct SoftmaxChainedProofExt {
    pub r: B,
    pub sum: B,
    pub sum_proof: SumcheckExtProof,
    pub batch: BatchTwoProofExt,
    pub lookup: ChainedLookupProof,
}

/// Absorb a prover-supplied lookup table into the transcript.
///
/// The table ships WITH the proof and nothing else puts it in the transcript,
/// so without this every challenge squeezed downstream — including the lookup's
/// own post-reveal point `ρ` — is known to the prover BEFORE it has to fix the
/// table. `ρ` then pins only `eval(gathered, ρ)`, one GF(p²) equation the prover
/// can go back and solve by editing `table.inputs` (the gathered vector is
/// `inputs[perm[·]]`, and `perm` being absorbed does not pin the VALUES it
/// indexes). Absorbing the table makes the gathered vector, and hence the
/// exponential [`verify_softmax_chained_ext`] recomputes from it, non-adaptive.
///
/// Honest accounting: this is the adaptive-prover half of the argument and no
/// gate in this repo executes it (it needs the same short-vector search as
/// `lookup::chained_lookup_output_forgery_is_executable`, over a different
/// unknown). The element-wise canonical recompute is what kills the executed
/// forgery. Kept because the recompute is a statement about `gathered`, and
/// this is what makes `gathered` a fixed object at the time `ρ` is drawn.
pub fn absorb_table(transcript: &mut Transcript, table: &Table<B>) {
    transcript.absorb_field_elements(&table.inputs);
    transcript.absorb_field_elements(&table.outputs);
}

/// Verifier for `prove_softmax_chained_ext`.
///
/// # The exp table is BOUND to the exponential here
///
/// `table` is prover-supplied (it ships with the proof; see this module's
/// header) and every other check in this routine is satisfied by WHATEVER table
/// it is: the `Σexp` sum-check and the two-point batch run against the exp
/// vector the table produced, the reciprocal identity `r·Σexp = 1` is a
/// statement about two revealed scalars, and the chained lookup recomputes both
/// of its vectors from the table itself. So before the recompute below a prover
/// simply CHOSE the attention weights. Executed 2026-07-27 (gate
/// `attention_inner_ext_exp_table_must_be_the_exponential`): a table putting all
/// the mass on the LOWEST-scoring key — an inverted softmax, with `exp`, `Σexp`,
/// `r`, `P` and the output `O` all rebuilt from it — was ACCEPTED, with the
/// three anchor claims still landing on the true committed q/Kᵀ/V. Sibling of
/// the `stark::layer_ext` forgery closed by `canonical_attn_exp`.
///
/// The tie is the same one: `perm` is revealed, so the lookup INPUT vector
/// `scaled_j = table.inputs[perm[j]]` is fully determined in the verifier's
/// view, and it is exactly the vector whose claim chains onward to the
/// committed Kᵀ/Q. Recompute the canonical exponential OF THAT VECTOR and
/// require the gathered outputs to be it, element-wise. Only the rows `perm`
/// uses are constrained — unused rows can never enter a claim — and the max
/// shift is taken over the same gathered vector, which is what makes the result
/// a function of the scores alone.
///
/// Why not [`verify_lookup_chained_spec_ext`]: `canonical_attn_exp` is
/// max-shifted over the whole gathered vector, so it is not a pointwise
/// `Fn(B) -> B` and [`check_table_spec`] cannot express it. This is the second
/// legitimate caller of the bare [`verify_lookup_chained_ext`].
///
/// The POST-REVEAL POINT the other half of the fix needs is already in place
/// here, and is NOT duplicated: [`verify_lookup_chained_ext`] emits its
/// values-claim at `post_reveal_lookup_point`, squeezed after `perm` and the
/// incoming exp-claim are absorbed, and this routine consumes that claim
/// directly (`stark::layer_ext` discards the returned claim and squeezes its own
/// because its caller predates the in-lookup move). `absorb_table` above closes
/// the remaining adaptivity: the table is now fixed before that point exists.
///
/// Still NOT bound, and unchanged by this: the digit tables
/// (`wide_exp::WideExpTables`) are trusted public data, and the fixed-point
/// scale is derived from the gathered scores (`stark::layer_ext::scaled_frac`)
/// rather than declared, so a coarser-than-true scale is reproduced identically
/// by both sides instead of rejected. Both are fidelity items, not forgeries.
pub fn verify_softmax_chained_ext(
    table: &Table<B>,
    n_s: usize,
    half_dim_log2: u32,
    p_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &SoftmaxChainedProofExt,
) -> Option<EvalClaim<E>> {
    transcript.absorb_field_elements(&[proof.r, proof.sum]);
    absorb_table(transcript, table);
    if proof.r * proof.sum != B::one() {
        return None; // reciprocal identity, checked in base
    }
    let exp1_val = p_claim.value * lift(proof.sum);
    let exp2_claim = verify_sum_virtual_ext(proof.sum, n_s, transcript, &proof.sum_proof)?;
    let exp3_claim =
        verify_batch_two_ext(n_s, &p_claim.point, exp1_val, &exp2_claim.point, exp2_claim.value, transcript, &proof.batch)?;
    let scaled_claim = verify_lookup_chained_ext(&exp3_claim, n_s, table, transcript, &proof.lookup)?;
    // BIND THE EXP TABLE TO THE EXPONENTIAL (see the header above). `get` rather
    // than indexing keeps this independent of the perm range-check inside the
    // lookup verifier.
    let gathered: Vec<B> =
        proof.lookup.perm.iter().map(|&p| table.inputs.get(p).copied()).collect::<Option<Vec<B>>>()?;
    let want = crate::stark::layer_ext::canonical_attn_exp(&gathered)?;
    for (j, &p) in proof.lookup.perm.iter().enumerate() {
        if *table.outputs.get(p)? != want[j] {
            return None;
        }
    }
    let raw_claim = EvalClaim {
        point: scaled_claim.point,
        value: scaled_claim.value * lift(pow2::<B>(half_dim_log2 as i32)),
    };
    Some(raw_claim)
}

#[derive(Clone, Debug)]
pub struct AttnInnerProofExt {
    pub av: MatmulVirtualProofExt,
    pub softmax: SoftmaxChainedProofExt,
    pub qk: MatmulVirtualProofExt,
}

/// Verifier: mirror the extension-challenge walk, returning the (q, kᵀ, v)
/// claims for the caller to check against the committed anchors.
pub fn verify_attention_inner_ext(
    table: &Table<B>,
    n_dim_vars: usize,
    n_s_vars: usize,
    half_dim_log2: u32,
    o_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    proof: &AttnInnerProofExt,
) -> Option<(EvalClaim<E>, EvalClaim<E>, EvalClaim<E>)> {
    let (p_claim, v_claim) = verify_matmul_virtual_ext(0, n_s_vars, n_dim_vars, o_claim, transcript, &proof.av)?;
    let scores_claim = verify_softmax_chained_ext(table, n_s_vars, half_dim_log2, &p_claim, transcript, &proof.softmax)?;
    let (q_claim, kt_claim) = verify_matmul_virtual_ext(0, n_dim_vars, n_s_vars, &scores_claim, transcript, &proof.qk)?;
    Some((q_claim, kt_claim, v_claim))
}

#[cfg(test)]
mod rope_weights_at_tests {
    use super::*;
    use crate::goldilocks::{ext_from_coords, EXT_DEGREE};

    fn lcg(x: &mut u64) -> u64 {
        *x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *x >> 1
    }

    /// The closed form equals the dense weights folded at the point, at every
    /// arity from 0 (dense fallback) to 9, odd and even.
    #[test]
    fn closed_form_equals_dense_rope_weights() {
        let mut st = 0x9e3779b97f4a7c15u64;
        for n in 0..=9usize {
            let c: Vec<B> = (0..1usize << n).map(|_| B::from(lcg(&mut st))).collect();
            let s: Vec<B> = (0..1usize << n).map(|_| B::from(lcg(&mut st))).collect();
            let mut pt = |st: &mut u64| -> Vec<E> {
                (0..n)
                    .map(|_| {
                        let mut cs = [B::from(0u64); EXT_DEGREE];
                        for x in cs.iter_mut() {
                            *x = B::from(lcg(st));
                        }
                        ext_from_coords(cs)
                    })
                    .collect()
            };
            let (rho, k) = (pt(&mut st), pt(&mut st));
            if n < 2 {
                continue;
            }
            let dense = sumcheck_ext::eval_ext_mle(&gen_rope_weights(&rho, &c, &s), &k);
            assert_eq!(rope_weights_at(&rho, &k, &c, &s), Some(dense), "n = {n}");
        }
    }

    /// All-(p-1) and all-zero tables and points agree with the dense form.
    #[test]
    fn closed_form_equals_dense_at_max_and_zero_inputs() {
        let pm1 = B::from(crate::fasr_next::field::P - 1);
        let mx = ext_from_coords([pm1; EXT_DEGREE]);
        for n in 2..=10usize {
            let z = B::from(0u64);
            for (cv, sv, pt) in [(pm1, pm1, mx), (z, z, mx), (pm1, pm1, ext_from_coords([z; EXT_DEGREE]))] {
                let (c, s) = (vec![cv; 1 << n], vec![sv; 1 << n]);
                let (rho, k) = (vec![pt; n], vec![mx; n]);
                let dense = sumcheck_ext::eval_ext_mle(&gen_rope_weights(&rho, &c, &s), &k);
                assert_eq!(rope_weights_at(&rho, &k, &c, &s), Some(dense), "n = {n}");
            }
        }
    }
}
