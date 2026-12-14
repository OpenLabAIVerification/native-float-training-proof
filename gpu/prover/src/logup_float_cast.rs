//! Committed LogUp — the FLOATING-ulp fp8/bf16 cast (COMMITTED_LOGUP_DESIGN.md
//! §6 Increment 3, the research crux). This is the argument that lets the
//! ACTIVATION casts drop their O(n) per-entry reveal, not just the fixed
//! master-weight casts.
//!
//! ## What relation it captures
//!
//! The target is the OPERAND rescale cast `cast::prove_rescale_chained_ext`
//! (BF16 activation → pow2-scaled FP8), whose per-entry rounding relation is the
//! private integer predicate `cast::rescale_rounding_ok(inp, scale_log2, out)`:
//! `out == round(inp · 2^scale_log2)` (round-to-nearest, tie-tolerant) or a
//! saturation to `Tout`'s max, with the zero rule `inp = 0 ⇒ out = 0`. Unlike
//! the FIXED cast (`logup::prove_fixed_cast_lookup`, one residual table at a
//! single ulp `2^D`), BOTH the input and the output here carry a PER-ENTRY
//! exponent, so the half-ulp acceptance window `2^(ko−1)` is data-dependent —
//! there is no single flat residual table.
//!
//! `rescale_rounding_ok` is reproduced VERBATIM below as [`rescale_rounding_ok`]
//! (the cast.rs one is private and cannot be called across the module boundary).
//! A gate test (`replica_matches_cast_rs_predicate_exactly`) pins the replica to
//! cast.rs's actual verdict — via `cast::verify_rescale_chained`, which runs the
//! real private predicate — across the fp8/bf16 alphabets, so the argument is
//! bit-exact w.r.t. the integer rounding relation (argmax==HF preservable).
//!
//! ## The exponent-keyed relation, as an enumerable valid-pair lookup
//!
//! The design (§6) suggests limb-decomposing the residual and arguing the
//! rounding with an exponent-KEYED per-limb range LogUp. There is a cleaner and
//! provably-EXACT realization for the activation cast specifically, exploited
//! here: **fp8 and bf16 are small, fully-enumerable alphabets** (256 and 65 536
//! values, `Dyadic::table_bits()`). For a FIXED public `scale_log2`, the set of
//! valid `(inp, out)` pairs is therefore a finite, enumerable table
//!
//! ```text
//!   T_valid = { (a, b) : a ∈ Tin alphabet, b ∈ Tout alphabet,
//!                        rescale_rounding_ok(a, scale_log2, b) }
//! ```
//!
//! built by literally calling the predicate — so "the (mantissa, exponent,
//! round-bit) tuple lies in the per-exponent valid set" becomes plain multiset
//! membership `{(inp_i, out_i)} ⊆ T_valid`, discharged by the committed LogUp
//! core (Haböck fractional identity, two ext sum-checks) already used in
//! `logup.rs`. The per-entry exponent is not a problem because it is simply part
//! of the (small) alphabet each entry is drawn from. No approximation, no limb
//! decomposition — the accept-set of the lookup is exactly the accept-set of
//! `rescale_rounding_ok`.
//!
//! ## Preserving the EvalClaim chain
//!
//! The chain semantics match `cast::prove_rescale_chained_ext` exactly: consume
//! an out-claim about the OUTPUT tensor MLE, return an in-claim about the INPUT
//! tensor MLE at the SAME point. Both `in_field[i] = inp[i].to_field()` and
//! `out_field[i] = out[i].to_field()` (the dyadic embeddings the chain binds)
//! are committed (Ligero base columns); the out-claim is discharged by opening
//! `out_field` at the out-claim point (== its value), and the returned in-claim
//! is `in_field` opened at that same point. This is the design's stated trade
//! (§2/§4): the cast now COMMITS the columns instead of revealing them.
//!
//! ## Soundness (paramount — this is the crux)
//!
//! The membership must be over the EMBEDDINGS `(in_field, out_field)` (what the
//! chain binds), but `T_valid` is naturally keyed on the format values. We tie
//! the two with a random-linear-combination (RLC) reduction and prove membership
//! of ONE combined column:
//!
//! ```text
//!   draw γ ∈ GF(p²) AFTER committing in_field, out_field ;
//!   witness  w_i = in_field_i + γ · out_field_i           (∈ GF(p²)) ;
//!   table    T_γ = { a.to_field() + γ · b.to_field() : (a,b) ∈ T_valid } ;
//!   prove    {w_i} ⊆ T_γ   (committed LogUp over GF(p²)).
//! ```
//!
//! Why this is EXACT (no false accepts vs `rescale_rounding_ok`):
//!
//! 1. **Table = accept-set, verbatim.** `T_valid` is built by calling the exact
//!    integer predicate; `T_γ` is its image under a fixed affine map. Every
//!    entry corresponds to a genuinely valid rounding pair, and every valid pair
//!    is present. A 1-ulp-wrong / out-of-range / saturated-wrong / zero-rule
//!    violating output produces a pair NOT in `T_valid`, hence a `w_i` whose RLC
//!    value is (whp) not in `T_γ` — the honest prover cannot build
//!    multiplicities (structurally unprovable), and a cheating prover forces
//!    sum-check A to discharge to the wrong public `S` (rejected).
//!
//! 2. **RLC tie binds the PAIR, not just the sum.** Suppose the committed
//!    `(in_field_i, out_field_i)` (fixed BEFORE γ) satisfies `w_i = t_j` for some
//!    table entry `t_j = a.to_field() + γ·b.to_field()`. Then
//!    `lift(in_field_i − a) + γ·lift(out_field_i − b) = 0` in GF(p²). Writing
//!    γ = γ0 + γ1·u with the extension generator u: the u-component gives
//!    `γ1·(out_field_i − b) = 0`, and since γ1 ≠ 0 whp this forces
//!    `out_field_i = b.to_field()`, whereupon the base component forces
//!    `in_field_i = a.to_field()`. So a match pins the pair to an actual valid
//!    embedding pair. The failure event (a match with `(in_field_i,out_field_i)`
//!    ≠ the embeddings of the matched pair) requires γ to hit a single specific
//!    value per (entry, table-row) — probability ≤ n·|T_valid|/|GF(p²)| ≈
//!    2⁻⁷² for n ≤ 2⁴⁰, |T_valid| ≤ 2¹⁶ (bf16), dominated well under the
//!    other ~2⁻¹²⁷ Schwartz–Zippel terms in realistic ranges.
//!
//! 3. **LogUp core soundness** (unchanged from `logup.rs`): sum-check A ties
//!    Σ 1/(α−w_i) to the verifier-computed public `S = Σ m_j/(α−t_j)`;
//!    sum-check B pins `h(x)·(α−w(x)) = 1` pointwise. Both over GF(p²)
//!    (~2⁻¹²⁷). The witness `w` is never committed directly — it is
//!    reconstructed at sum-check B's reduced point from the committed
//!    `in_field`/`out_field` openings (`w(pt) = in_field(pt) + γ·out_field(pt)`,
//!    MLE linearity), and the helper `h` is committed as its two base components
//!    (recombined via `open_ext`), exactly as `logup::prove_committed_lookup`.
//!    The helper/witness/embedding openings are all checked against binding
//!    Ligero commitments (no recompute-trust).
//!
//! 4. **argmax==HF preserved.** The proven output is the same fp8/bf16 tensor
//!    (`out_field`, opened at the chain point). The relation is unchanged — only
//!    HOW it is proved changes (membership vs reveal). No fusion, no
//!    approximation.
//!
//! ## Honest scope / residual case
//!
//! This construction is EXACT and complete for the small-alphabet float→float
//! cast (`rescale_rounding_ok`, the activation operand cast — the task target).
//! It relies on the INPUT alphabet being enumerable. The OTHER floating cast in
//! the stack — wide→fp8/bf16 at a fixed `frac_bits` (`cast::rounding_ok`,
//! `prove_chained_multi_ext`, where the wide input spans up to 2⁶⁴) — is NOT
//! enumerable on the input side, so the valid-pair table trick does not apply
//! there; that case genuinely needs the design's exponent-keyed limb-range
//! decomposition and is left as documented follow-up (see the verdict at the
//! bottom of this module / SESSION_LOG). The master-weight casts the task refers
//! to as "fixed" are the `logup::prove_fixed_cast_lookup` fixed-ulp ones.

use crate::dyadic::Dyadic;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Ext as E};
use crate::hash_pcs::MultilinearPcsExt;
use crate::hash_pcs::{MultilinearPcsProve, LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcs};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::{prove3_ext, prove_ext, verify3_ext, verify_ext, Sumcheck3ExtProof, SumcheckExtProof};
use crate::transcript::Transcript;
use ark_ff::{Field, One, Zero};
use std::any::TypeId;
use std::collections::HashMap;

/// Ligero query count — the protocol's `T`, for the same reason as
/// [`crate::logup`]'s. The old comment here said "40 ≈ 2⁻⁴⁰ at rate 1/2"; the
/// formula it quoted gives `0.75^40 = 2^-16.6`. See
/// [`zkml_verifier::sound_inference::MIN_PCS_QUERIES`].
use zkml_verifier::sound_inference::MIN_PCS_QUERIES as LOOKUP_QUERIES;

use crate::goldilocks::lift;

/// The Fp2 generator `u` (u² = 7); `h(pt) = h0(pt) + u·h1(pt)` recombines the
/// base-split helper column into GF(p²).
#[inline]
fn ext_unit() -> E {
    crate::goldilocks::ext_basis(1)
}

/// eq(z, ·) weights over GF(p²); z[0] is the LSB variable (matches `fold_ext`).
use crate::goldilocks::eq_weights as eq_weights_ext;

/// Value of eq(τ, ·) at an extension point. ONE body for the repo.
use crate::goldilocks::eq_eval as eq_point;

// ---------------------------------------------------------------------------
// The rounding relation — a VERBATIM copy of the private `cast::rescale_rounding_ok`
// (cast.rs). Bit-for-bit identical (pinned by `replica_matches_cast_rs_predicate_exactly`).
// ---------------------------------------------------------------------------

/// `m · 2^sh` as an i128 (sh ≥ 0), or `None` if the MAGNITUDE would not fit
/// (bit-width + sh > 125, leaving room for a signed subtraction of two such
/// values). Zero always fits. This is the only deviation from the verbatim
/// cast.rs code: cast.rs guards solely on the SHIFT AMOUNT (`>= 127`) and can
/// overflow i128 on values whose exponent spread exceeds ~119 with a nonzero
/// mantissa. Those inputs never arise from the FTZ'd activation stream
/// (`bf16::FTZ_EXP` bounds every nonzero k ≥ −21), so cast.rs never overflows in
/// production; here we sweep the WHOLE `from_bits` alphabet to build the table,
/// which does reach them, so a magnitude-aware guard is required.
///
/// # T5: the `m == 0` branch was MISSING here, and the pin test could not see it
///
/// `cast::shl_fit` carries an explicit COMPLETENESS branch — "an honest FP32
/// zero target carries `k = −149`, so aligning a frac-8 wide zero against it
/// needs a 142-bit shift of zero" — and this replica did not get it, while the
/// module header above claimed the pair is "bit-for-bit identical (pinned by
/// `replica_matches_cast_rs_predicate_exactly`)". MEASURED: 75 disagreements
/// over `m ∈ {0,1,2,255,u64::MAX} × sh ∈ 0..=200`, first at `m=0 sh=126`
/// (`cast=Some(0)`, `logup=None`) — the whole divergence being `m == 0` at
/// `sh > 125`. Even the doc paragraph directly above ("Zero always fits") was
/// describing a branch that was not there.
///
/// Direction: liveness, not soundness — the replica REFUSED a correct
/// flush-to-zero that cast.rs accepts. The pin test compares the whole
/// `rescale_rounding_ok` verdict over an alphabet cross-product that never
/// reaches `sh > 125`, so it passed throughout; `shl_fit_twins_agree_bit_for_bit`
/// is the direct differential that does reach it.
#[inline]
fn shl_fit(m: u64, sh: i32) -> Option<i128> {
    debug_assert!(sh >= 0);
    if m == 0 {
        return Some(0);
    }
    let bits = 64 - m.leading_zeros() as i32;
    if bits + sh > 125 {
        None
    } else {
        Some((m as i128) << sh)
    }
}

/// Exact integer check that `out == round(in · 2^scale_log2)` (round-to-nearest,
/// tie-tolerant) or saturates to `Tout`'s max. Semantically a VERBATIM copy of
/// the private `cast::rescale_rounding_ok`, with the shift arithmetic made
/// magnitude-aware (see [`shl_fit`]): every branch returns the SAME boolean as
/// cast.rs wherever cast.rs's i128 code is defined (does not overflow), and a
/// mathematically-correct boolean (never a panic) on the pathological
/// out-of-stream inputs the table sweep reaches:
///   * saturation side overflow ⇒ input magnitude astronomically exceeds the
///     format max ⇒ `saturates = true` (correct);
///   * threshold-side overflow ⇒ input far below the min ⇒ `saturates = false`;
///   * round-branch operand overflow ⇒ output exponent dwarfs the (bounded,
///     non-saturating) input ⇒ residual ≫ half-ulp ⇒ `false` (correct).
/// Pinned to cast.rs's real verdict on its safe domain by
/// `replica_matches_cast_rs_predicate_exactly`.
pub fn rescale_rounding_ok<Tin: Dyadic, Tout: Dyadic>(inp: Tin, scale_log2: i32, out: Tout) -> bool {
    let (si, mi, ki) = inp.dyadic();
    let (so, mo, ko) = out.dyadic();
    if mi == 0 {
        return mo == 0; // 0 -> 0 only
    }
    let (max_mant, max_k) = Tout::max_dyadic();
    let e_in = ki + scale_log2;

    // Saturation: |mi * 2^e_in| >= max_mant * 2^max_k ?
    let e_c = e_in.min(max_k);
    let saturates = match (shl_fit(mi as u64, e_in - e_c), shl_fit(max_mant as u64, max_k - e_c)) {
        (None, _) => true,      // input side enormous => saturates
        (_, None) => false,     // threshold enormous => input below it
        (Some(l), Some(r)) => l >= r,
    };
    if saturates {
        return mo == max_mant && ko == max_k && so == si;
    }

    // Round-to-nearest: |mi*2^e_in - mo*2^ko| <= half-ulp(out) = 2^(ko-1).
    let e_min = e_in.min(ko - 1);
    let a = match shl_fit(mi as u64, e_in - e_min) {
        Some(v) => if si { -v } else { v },
        None => return false, // non-saturating input can't be this large
    };
    let b = match shl_fit(mo as u64, ko - e_min) {
        Some(v) => if so { -v } else { v },
        None => return false, // output exponent dwarfs input => residual ≫ half-ulp
    };
    let half_ulp = 1i128 << (ko - 1 - e_min); // fits: sh_h = (ko-e_min) - 1 and b fit
    (a - b).abs() <= half_ulp
}

// ---------------------------------------------------------------------------
// Enumerable valid-pair table (base embeddings). Cached per (Tin, Tout,
// scale_log2): the O(|Tin|·|Tout|) predicate sweep runs once per process.
// ---------------------------------------------------------------------------

/// Every `(a.to_field(), b.to_field())` embedding pair with
/// `rescale_rounding_ok(a, scale_log2, b)`. Cached (leaked) per key.
fn valid_pairs<Tin: Dyadic, Tout: Dyadic>(scale_log2: i32) -> &'static Vec<(B, B)> {
    use rayon::prelude::*;
    use std::sync::{Mutex, OnceLock};
    static CACHE: OnceLock<Mutex<HashMap<(TypeId, TypeId, i32), &'static Vec<(B, B)>>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (TypeId::of::<Tin>(), TypeId::of::<Tout>(), scale_log2);
    if let Some(v) = cache.lock().unwrap().get(&key) {
        return v;
    }
    let in_bits = Tin::table_bits().expect("float cast requires a small enumerable input alphabet");
    let out_bits = Tout::table_bits().expect("float cast requires a small enumerable output alphabet");
    let built: Vec<(B, B)> = (0..1u32 << in_bits)
        .into_par_iter()
        .flat_map_iter(|ab| {
            let a = Tin::from_bits(ab);
            let a_f = a.to_field::<B>();
            (0..1u32 << out_bits).filter_map(move |bb| {
                let b = Tout::from_bits(bb);
                if rescale_rounding_ok(a, scale_log2, b) {
                    Some((a_f, b.to_field::<B>()))
                } else {
                    None
                }
            })
        })
        .collect();
    let leaked: &'static Vec<(B, B)> = Box::leak(Box::new(built));
    cache.lock().unwrap().insert(key, leaked);
    leaked
}

/// The RLC table `T_γ = { a_embed + γ·b_embed }` over the cached base pairs.
fn rlc_table(pairs: &[(B, B)], gamma: E) -> Vec<E> {
    pairs.iter().map(|&(a, b)| lift(a) + gamma * lift(b)).collect()
}

/// Multiplicities of each `table` entry among the `w` values (GF(p²)), or `None`
/// if any witness value is not in the table. Same one body as the base-field
/// `logup::multiplicities` — this was the third copy of the serial-`HashMap`
/// defect.
use zkml_reduction::committed_cast_logup::multiplicities_ext as multiplicities_e;

/// Absorb `scale_log2` + the revealed multiplicities before drawing α.
fn absorb_public(transcript: &mut Transcript, scale_log2: i32, m: &[u64]) {
    transcript.absorb_bytes(&scale_log2.to_le_bytes());
    transcript.absorb_u64s(m);
}

/// S = Σ_j m_j/(α − t_j) from the (verifier-reconstructable) table + multiplicities.
fn rhs_sum(alpha: E, table: &[E], m: &[u64]) -> Option<E> {
    let mut s = E::zero();
    for (&tj, &mj) in table.iter().zip(m) {
        let inv = (alpha - tj).inverse()?; // α = t_j only with negligible prob
        s += lift(B::from(mj)) * inv;
    }
    Some(s)
}

// ---------------------------------------------------------------------------
// Proof + prove/verify.
// ---------------------------------------------------------------------------

/// A fully committed floating-ulp cast argument. Nothing is trusted to the
/// caller: the in/out embedding columns and the helper column are Ligero-committed
/// and every opening is checked against the commitment.
pub struct FloatCastLookupProof {
    // Committed embedding columns (base) + helper (base-split).
    pub in_comm: LigeroCommitment,
    pub out_comm: LigeroCommitment,
    pub h0_comm: LigeroCommitment,
    pub h1_comm: LigeroCommitment,
    // Revealed (small) multiplicities over the deduped valid-pair table.
    pub multiplicities: Vec<u64>,
    // LogUp sum-checks.
    pub sc_a: SumcheckExtProof,
    pub sc_b: Sumcheck3ExtProof,
    // Chain openings at the out-claim point.
    pub in_cp: E,
    pub out_cp: E,
    pub in_cp_proof: LigeroProofExt,
    pub out_cp_proof: LigeroProofExt,
    // Helper openings at sum-check A's point.
    pub h0_a: E,
    pub h1_a: E,
    pub h0_a_proof: LigeroProofExt,
    pub h1_a_proof: LigeroProofExt,
    // Helper + embedding openings at sum-check B's point (w reconstructed there).
    pub h0_b: E,
    pub h1_b: E,
    pub in_b: E,
    pub out_b: E,
    pub h0_b_proof: LigeroProofExt,
    pub h1_b_proof: LigeroProofExt,
    /// `field_k3`: the third base column of `h`.
    #[cfg(feature = "field_k3")]
    pub h2: zkml_reduction::committed_cast_logup::HelperCol2,
    pub in_b_proof: LigeroProofExt,
    pub out_b_proof: LigeroProofExt,
}

/// Prove the floating fp8/bf16 cast `out = round(inp · 2^scale_log2)` via a
/// committed lookup (no per-entry reveal). Consumes `out_claim` (about the output
/// MLE), returns the in-claim (about the input MLE) at the transcript-squeezed
/// point `ρ`. `inp.len()` must be a power of two. `None` if the witness is not a
/// correct rounding (structurally unprovable) — the honest prover always succeeds.
///
/// Why `ρ` and not `out_claim.point`: the input column is COMMITTED here, so the
/// in-claim would be binding at either point. But the reveal-based sibling
/// (`cast::prove_rescale_chained_ext`) MUST emit at a post-reveal point (see
/// `cast`'s module doc), and `ZKML_LOGUP_CAST` swaps the two discharges under one
/// chain. Squeezing here too keeps that swap shape-preserving: exactly one
/// transcript-derived in-claim per cast, whichever discharge ran.
pub fn prove_float_cast_lookup<Tin: Dyadic, Tout: Dyadic>(
    inp: &[Tin],
    scale_log2: i32,
    out: &[Tout],
    out_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> Option<(EvalClaim<E>, FloatCastLookupProof)> {
    let n = inp.len().trailing_zeros() as usize;
    assert_eq!(1usize << n, inp.len(), "witness length must be a power of two");
    assert_eq!(out.len(), inp.len(), "in/out length mismatch");
    assert_eq!(out_claim.point.len(), n, "out claim arity mismatch");

    let in_field: Vec<B> = inp.iter().map(|v| v.to_field::<B>()).collect();
    let out_field: Vec<B> = out.iter().map(|v| v.to_field::<B>()).collect();

    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    // Commit the two embedding columns up front (fixed before any challenge).
    let (in_prover, in_comm) = MultilinearPcs::<B>::commit(&pcs, &in_field, n);
    let (out_prover, out_comm) = MultilinearPcs::<B>::commit(&pcs, &out_field, n);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &in_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &out_comm, transcript);

    // Chain openings: the OUTPUT at the incoming claim's point (ties it), then
    // the INPUT at the squeezed point ρ (emits the in-claim).
    let (out_cp, out_cp_proof) = pcs.open_ext(&out_prover, &out_claim.point, transcript);
    debug_assert_eq!(out_cp, out_claim.value, "out-claim must equal committed out MLE at its point");
    crate::cast::absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
    let rho = crate::cast::post_reveal_point(transcript, n);
    let (in_cp, in_cp_proof) = pcs.open_ext(&in_prover, &rho, transcript);

    // γ binds the committed columns (drawn after their commitments + chain opens).
    let gamma = challenge_goldilocks2(transcript);
    let pairs = valid_pairs::<Tin, Tout>(scale_log2);
    let table = rlc_table(pairs, gamma);

    // Combined witness w_i = in_field_i + γ·out_field_i and its multiplicities.
    let w: Vec<E> = in_field.iter().zip(&out_field).map(|(&a, &b)| lift(a) + gamma * lift(b)).collect();
    let m = multiplicities_e(&w, &table)?;

    absorb_public(transcript, scale_log2, &m);
    let alpha = challenge_goldilocks2(transcript);

    // Helper h_i = 1/(α − w_i) and public RHS grand sum S.
    let h: Vec<E> = w.iter().map(|&wi| (alpha - wi).inverse().expect("α ≠ w_i whp")).collect();
    let s = rhs_sum(alpha, &table, &m)?;

    // Commit h as its two base components (depends on α → committed only now).
    let h0: Vec<B> = h.iter().map(|e| e.c0).collect();
    let h1: Vec<B> = h.iter().map(|e| e.c1).collect();
    let (h0_prover, h0_comm) = MultilinearPcs::<B>::commit(&pcs, &h0, n);
    let (h1_prover, h1_comm) = MultilinearPcs::<B>::commit(&pcs, &h1, n);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_prover, h2_comm) = {
        let h2: Vec<B> = h.iter().map(|e| e.c2).collect();
        MultilinearPcs::<B>::commit(&pcs, &h2, n)
    };
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(&pcs, &h2_comm, transcript);

    // Sum-check A: Σ_x h(x) = S.
    let ones = vec![E::one(); inp.len()];
    let (sum_a, sc_a, pt_a, _h_a, _) = prove_ext(&h, &ones, transcript);
    debug_assert_eq!(sum_a, s, "grand sum must equal the public RHS");

    // Sum-check B: Σ_x eq(τ,x)·h(x)·(α − w(x)) = 1.
    let tau: Vec<E> = (0..n).map(|_| challenge_goldilocks2(transcript)).collect();
    let eq = eq_weights_ext(&tau);
    let g: Vec<E> = w.iter().map(|&wi| alpha - wi).collect();
    let (sum_b, sc_b, pt_b, _eq_b, _h_b, _g_b) = prove3_ext(&eq, &h, &g, transcript);
    debug_assert_eq!(sum_b, E::one(), "well-formedness sum must be 1");

    // Discharge the reduced claims: helper at pt_a; helper + embeddings at pt_b.
    let (h0_a, h0_a_proof) = pcs.open_ext(&h0_prover, &pt_a, transcript);
    let (h1_a, h1_a_proof) = pcs.open_ext(&h1_prover, &pt_a, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_a, h2_a_proof) = pcs.open_ext(&h2_prover, &pt_a, transcript);
    let (h0_b, h0_b_proof) = pcs.open_ext(&h0_prover, &pt_b, transcript);
    let (h1_b, h1_b_proof) = pcs.open_ext(&h1_prover, &pt_b, transcript);
    #[cfg(feature = "field_k3")]
    let (h2_b, h2_b_proof) = pcs.open_ext(&h2_prover, &pt_b, transcript);
    let (in_b, in_b_proof) = pcs.open_ext(&in_prover, &pt_b, transcript);
    let (out_b, out_b_proof) = pcs.open_ext(&out_prover, &pt_b, transcript);

    let in_claim = EvalClaim { point: rho, value: in_cp };
    Some((
        in_claim,
        FloatCastLookupProof {
            in_comm,
            out_comm,
            h0_comm,
            h1_comm,
            multiplicities: m,
            sc_a,
            sc_b,
            in_cp,
            out_cp,
            in_cp_proof,
            out_cp_proof,
            h0_a,
            h1_a,
            h0_a_proof,
            h1_a_proof,
            h0_b,
            h1_b,
            in_b,
            out_b,
            h0_b_proof,
            h1_b_proof,
            #[cfg(feature = "field_k3")]
            h2: zkml_reduction::committed_cast_logup::HelperCol2 {
                comm: h2_comm,
                a: h2_a,
                a_proof: h2_a_proof,
                b: h2_b,
                b_proof: h2_b_proof,
            },
            in_b_proof,
            out_b_proof,
        },
    ))
}

/// Verify a [`FloatCastLookupProof`]. `n_vars` = log2 length; `scale_log2` is the
/// public pow2 scale. Returns the reduced in-claim (the input MLE at the
/// transcript-squeezed point ρ — see [`prove_float_cast_lookup`]) iff sound, else
/// `None`.
pub fn verify_float_cast_lookup<Tin: Dyadic, Tout: Dyadic>(
    out_claim: &EvalClaim<E>,
    n_vars: usize,
    scale_log2: i32,
    transcript: &mut Transcript,
    proof: &FloatCastLookupProof,
) -> Option<EvalClaim<E>> {
    if out_claim.point.len() != n_vars {
        return None;
    }
    let pcs = LigeroPcs { queries: LOOKUP_QUERIES };
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.in_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.out_comm, transcript);

    // Chain openings (mirror of the prover): output at the incoming claim's
    // point, then input at the squeezed point ρ.
    if !pcs.verify_ext(&proof.out_comm, &out_claim.point, proof.out_cp, &proof.out_cp_proof, n_vars, transcript) {
        return None;
    }
    // Downstream tie: the committed output MLE at the out-claim point IS the claim.
    if proof.out_cp != out_claim.value {
        return None;
    }
    crate::cast::absorb_claims_ext(transcript, std::slice::from_ref(out_claim));
    let rho = crate::cast::post_reveal_point(transcript, n_vars);
    if !pcs.verify_ext(&proof.in_comm, &rho, proof.in_cp, &proof.in_cp_proof, n_vars, transcript) {
        return None;
    }

    let gamma = challenge_goldilocks2(transcript);
    let pairs = valid_pairs::<Tin, Tout>(scale_log2);
    let table = rlc_table(pairs, gamma);
    if proof.multiplicities.len() != table.len() {
        return None;
    }

    absorb_public(transcript, scale_log2, &proof.multiplicities);
    let alpha = challenge_goldilocks2(transcript);
    let s = rhs_sum(alpha, &table, &proof.multiplicities)?;

    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.h0_comm, transcript);
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.h1_comm, transcript);
    #[cfg(feature = "field_k3")]
    MultilinearPcs::<B>::absorb_commitment(&pcs, &proof.h2.comm, transcript);

    // Sum-check A must discharge to the verifier-computed S; its value is h(ptA).
    let (pt_a, h_a) = verify_ext(s, n_vars, &proof.sc_a, transcript)?;
    // Sum-check B: well-formedness, claimed sum fixed to 1.
    let tau: Vec<E> = (0..n_vars).map(|_| challenge_goldilocks2(transcript)).collect();
    let (pt_b, prod_b) = verify3_ext(E::one(), n_vars, &proof.sc_b, transcript)?;

    // Verify the PCS openings (same order the prover emitted).
    if !pcs.verify_ext(&proof.h0_comm, &pt_a, proof.h0_a, &proof.h0_a_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&proof.h1_comm, &pt_a, proof.h1_a, &proof.h1_a_proof, n_vars, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&proof.h2.comm, &pt_a, proof.h2.a, &proof.h2.a_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&proof.h0_comm, &pt_b, proof.h0_b, &proof.h0_b_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&proof.h1_comm, &pt_b, proof.h1_b, &proof.h1_b_proof, n_vars, transcript) {
        return None;
    }
    #[cfg(feature = "field_k3")]
    if !pcs.verify_ext(&proof.h2.comm, &pt_b, proof.h2.b, &proof.h2.b_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&proof.in_comm, &pt_b, proof.in_b, &proof.in_b_proof, n_vars, transcript) {
        return None;
    }
    if !pcs.verify_ext(&proof.out_comm, &pt_b, proof.out_b, &proof.out_b_proof, n_vars, transcript) {
        return None;
    }

    // Tie sum-check A's reduced value to the committed helper opening at ptA.
    if ({ let v = proof.h0_a + ext_unit() * proof.h1_a; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * proof.h2.a; v }) != h_a {
        return None;
    }
    // Tie sum-check B's product to the committed helper + reconstructed witness.
    // w(pt_b) = in_field(pt_b) + γ·out_field(pt_b) by MLE linearity.
    let w_at_b = proof.in_b + gamma * proof.out_b;
    let h_b = { let v = proof.h0_b + ext_unit() * proof.h1_b; #[cfg(feature = "field_k3")] let v = v + crate::goldilocks::ext_basis(2) * proof.h2.b; v };
    let eq_b = eq_point(&tau, &pt_b);
    if prod_b != eq_b * h_b * (alpha - w_at_b) {
        return None;
    }

    Some(EvalClaim { point: rho, value: proof.in_cp })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bf16::Bf16;
    use crate::cast;
    use crate::fp8::Fp8;
    use crate::sumcheck_ext::eval_base_at_ext;
    use ark_ff::UniformRand;
    use ark_std::{rand::Rng, test_rng};

    /// Build the honest witness (input tensor + correctly-rounded output) for a
    /// float→float rescale cast, plus a matching out-claim at a random point.
    fn honest_witness<Tin: Dyadic, Tout: Dyadic>(
        inp: &[Tin],
        scale_log2: i32,
        rng: &mut impl Rng,
    ) -> (Vec<Tout>, EvalClaim<E>) {
        let n = inp.len().trailing_zeros() as usize;
        let out: Vec<Tout> = inp
            .iter()
            .map(|v| {
                let (s, m, k) = v.dyadic();
                Tout::quantize_dyadic(s, m as u64, k + scale_log2)
            })
            .collect();
        let out_field: Vec<B> = out.iter().map(|v| v.to_field::<B>()).collect();
        let point: Vec<E> = (0..n).map(|_| E::rand(rng)).collect();
        let value = eval_base_at_ext(&out_field, &point);
        (out, EvalClaim { point, value })
    }

    /// Random bf16 activation values (post-quantize, so canonical + FTZ'd).
    fn rand_bf16(n: usize, rng: &mut impl Rng) -> Vec<Bf16> {
        (0..1usize << n).map(|_| Bf16::quantize((f64::rand(rng) - 0.5) * 20.0)).collect()
    }

    fn rand_fp8(n: usize, rng: &mut impl Rng) -> Vec<Fp8> {
        (0..1usize << n).map(|_| Fp8::quantize((f64::rand(rng) - 0.5) * 20.0)).collect()
    }

    // -- the bit-exactness gate: our replica == cast.rs's private predicate --

    #[test]
    /// T5 GATE — the DIRECT differential of the two `shl_fit` twins.
    ///
    /// `replica_matches_cast_rs_predicate_exactly` compares the whole
    /// `rescale_rounding_ok` verdict over an fp8/bf16 alphabet cross-product
    /// whose exponent spread never reaches `sh > 125`, so it passed with the
    /// twins genuinely divergent — the vacuous-gate antipattern, and a live
    /// instance of "a test comparing against a reference that shares the code
    /// under test proves nothing". This one calls BOTH functions and sweeps the
    /// domain where they differed.
    ///
    /// MUTATION LOG: delete the `m == 0` branch from `logup_float_cast::shl_fit`
    /// => RED with 75 disagreements, first at `m=0 sh=126`.
    #[test]
    fn shl_fit_twins_agree_bit_for_bit() {
        let mut diffs = Vec::new();
        for m in [0u64, 1, 2, 3, 255, 256, 1 << 31, (1 << 53) - 1, u64::MAX] {
            for sh in 0i32..=200 {
                let (a, b) = (crate::cast::shl_fit(m, sh), shl_fit(m, sh));
                if a != b {
                    diffs.push((m, sh, a, b));
                }
            }
        }
        assert!(diffs.is_empty(), "{} shl_fit disagreements, first {:?}", diffs.len(), diffs.first());
        // The specific point the divergence lived at, asserted by value so a
        // future rewrite cannot re-introduce it under a passing sweep.
        assert_eq!(shl_fit(0, 126), Some(0), "an honest FP32 zero target carries k = -149");
        assert_eq!(shl_fit(0, 200), Some(0));
        assert_eq!(shl_fit(1, 126), None, "…while a NONZERO magnitude still must not fit");
    }

    #[test]
    fn replica_matches_cast_rs_predicate_exactly() {
        // For each (a, b, scale), our `rescale_rounding_ok` must agree with the
        // verdict of `cast::verify_rescale_chained`, which runs cast.rs's REAL
        // (private) predicate. A 1-element (n_vars=0) tensor whose out-claim is
        // the exact output embedding makes verify return Ok iff rounding holds.
        fn check<Tin: Dyadic + std::fmt::Debug, Tout: Dyadic + std::fmt::Debug>(scale: i32, a: Tin, b: Tout) {
            let mine = rescale_rounding_ok(a, scale, b);
            // cast::verify_rescale_chained is the BASE-field reducer: a 1-element
            // (n_vars=0) tensor whose out-claim is the exact output embedding makes
            // it return Ok iff cast.rs's private rescale_rounding_ok holds.
            let out_claim = EvalClaim::<B> { point: vec![], value: b.to_field::<B>() };
            let proof = cast::RescaleProof::<B, Tin, Tout> {
                scale_log2: scale,
                revealed: vec![(a, b)],
                _marker: std::marker::PhantomData,
            };
            let mut t = Transcript::new(b"replica-cross-check");
            let theirs = cast::verify_rescale_chained::<B, Tin, Tout>(&out_claim, 0, &mut t, &proof).is_ok();
            assert_eq!(mine, theirs, "predicate mismatch scale={scale} a={a:?} b={b:?}");
        }
        // fp8 -> fp8, FULL alphabet cross-product over several scales (all
        // exponents small, so cast.rs's i128 path is always defined here).
        for scale in [-3i32, -1, 0, 2, 5, 9] {
            for ab in 0u32..256 {
                for bb in 0u32..256 {
                    check::<Fp8, Fp8>(scale, Fp8::from_bits(ab), Fp8::from_bits(bb));
                }
            }
        }
        // bf16 -> fp8 across the OPERATIONAL domain (quantized moderate reals =
        // exactly what the FTZ'd activation stream produces), against the full
        // fp8 output alphabet. Raw `from_bits` bf16 subnormals (k=-133) are
        // outside cast.rs's i128 domain (it would overflow), so they are not fed
        // to the cross-check — the replica handles them safely (see shl_fit) but
        // there is no defined cast.rs verdict to compare against.
        let bf16_reals = [
            0.0, 1e-4, -1e-4, 0.03, -0.03, 0.1, 0.5, -0.5, 1.0, -2.5, 7.3, -13.0, 64.0, -300.0, 5000.0,
        ];
        for scale in [-4i32, -1, 0, 3, 7] {
            for &r in &bf16_reals {
                let a = Bf16::quantize(r);
                for bb in 0u32..256 {
                    check::<Bf16, Fp8>(scale, a, Fp8::from_bits(bb));
                }
            }
        }
    }

    // -- honest verifies (fp8->fp8 and bf16->fp8) + the returned in-claim is sound --

    #[test]
    fn float_cast_fp8_to_fp8_verifies_and_returns_input_claim() {
        let mut rng = test_rng();
        let n = 6;
        let inp = rand_fp8(n, &mut rng);
        let scale = 2i32;
        let (out, out_claim) = honest_witness::<Fp8, Fp8>(&inp, scale, &mut rng);

        let mut pt = Transcript::new(b"float-cast");
        let (in_claim, proof) = prove_float_cast_lookup(&inp, scale, &out, &out_claim, &mut pt).expect("prove");

        let mut vt = Transcript::new(b"float-cast");
        let got = verify_float_cast_lookup::<Fp8, Fp8>(&out_claim, n, scale, &mut vt, &proof).expect("verify");
        assert_eq!(got.point, in_claim.point);
        assert_eq!(got.value, in_claim.value);
        // The in-claim really is the INPUT tensor MLE at the point it names —
        // which is the transcript-squeezed ρ, NOT the caller's out-claim point
        // (see `prove_float_cast_lookup`).
        let in_field: Vec<B> = inp.iter().map(|v| v.to_field::<B>()).collect();
        assert_eq!(got.value, eval_base_at_ext(&in_field, &got.point));
        assert_ne!(got.point, out_claim.point, "the in-claim point must be transcript-derived");
    }

    #[test]
    fn float_cast_bf16_to_fp8_verifies() {
        let mut rng = test_rng();
        let n = 5;
        let inp = rand_bf16(n, &mut rng);
        let scale = 4i32;
        let (out, out_claim) = honest_witness::<Bf16, Fp8>(&inp, scale, &mut rng);

        let mut pt = Transcript::new(b"float-cast-bf16");
        let (_c, proof) = prove_float_cast_lookup(&inp, scale, &out, &out_claim, &mut pt).expect("prove");
        let mut vt = Transcript::new(b"float-cast-bf16");
        assert!(verify_float_cast_lookup::<Bf16, Fp8>(&out_claim, n, scale, &mut vt, &proof).is_some());
    }

    // -- edge cases: zero, saturation, subnormal-ish all live in the table --

    #[test]
    fn float_cast_edge_values_verify() {
        let mut rng = test_rng();
        let n = 4;
        let scale = 6i32; // large scale => many inputs saturate fp8
        // A hand-picked mix: zero, tiny (subnormal-ish / FTZ), max, and normals.
        let mut inp = vec![
            Bf16::ZERO,
            Bf16::quantize(1e-4),
            Bf16::quantize(-1e-4),
            Bf16::quantize(1e6), // huge -> saturates after scaling
            Bf16::quantize(-1e6),
            Bf16::quantize(1.0),
            Bf16::quantize(-2.5),
            Bf16::quantize(0.03),
        ];
        while inp.len() < (1 << n) {
            inp.push(Bf16::quantize((f64::rand(&mut rng) - 0.5) * 4.0));
        }
        let (out, out_claim) = honest_witness::<Bf16, Fp8>(&inp, scale, &mut rng);
        // Confirm the mix really exercises zero + saturation.
        assert!(out.iter().any(|o| o.dyadic().1 == 0), "expected a zero output");
        assert!(out.iter().any(|&o| o == Fp8 { sign: false, exp: 15, mantissa: 7 }
            || o == Fp8 { sign: true, exp: 15, mantissa: 7 }), "expected a saturated output");

        let mut pt = Transcript::new(b"float-cast-edge");
        let (_c, proof) = prove_float_cast_lookup(&inp, scale, &out, &out_claim, &mut pt).expect("prove");
        let mut vt = Transcript::new(b"float-cast-edge");
        assert!(verify_float_cast_lookup::<Bf16, Fp8>(&out_claim, n, scale, &mut vt, &proof).is_some());
    }

    // -- rejects: 1-ulp-wrong output is structurally unprovable --

    #[test]
    fn one_ulp_wrong_output_is_structurally_unprovable() {
        let mut rng = test_rng();
        let n = 5;
        let inp = rand_fp8(n, &mut rng);
        let scale = 1i32;
        let (mut out, _c) = honest_witness::<Fp8, Fp8>(&inp, scale, &mut rng);
        // Bump one output by ~1 ulp so its (in,out) pair leaves T_valid, but only
        // where the input is a nonzero normal (so the ±1 ulp is genuinely wrong).
        let i = inp.iter().position(|v| v.dyadic().1 >= 8).expect("a normal input");
        let bad = Fp8 { sign: out[i].sign, exp: out[i].exp, mantissa: out[i].mantissa.wrapping_add(1) & 0x7 };
        assert!(!rescale_rounding_ok(inp[i], scale, bad) || bad == out[i], "the bump must actually be wrong");
        if bad != out[i] && !rescale_rounding_ok(inp[i], scale, bad) {
            out[i] = bad;
            // Rebuild a matching out-claim for the tampered output.
            let out_field: Vec<B> = out.iter().map(|v| v.to_field::<B>()).collect();
            let point: Vec<E> = (0..n).map(|_| challenge_goldilocks2(&mut Transcript::new(b"pt"))).collect();
            let value = eval_base_at_ext(&out_field, &point);
            let out_claim = EvalClaim { point, value };
            // The honest prover cannot build multiplicities => no proof.
            let mut pt = Transcript::new(b"float-cast-bad");
            assert!(prove_float_cast_lookup(&inp, scale, &out, &out_claim, &mut pt).is_none());
        }
    }

    // -- rejects: tampered multiplicities, helper, witness openings, out-claim --

    #[test]
    fn float_cast_rejects_tampered_multiplicities() {
        let mut rng = test_rng();
        let n = 6;
        let inp = rand_fp8(n, &mut rng);
        let scale = 0i32;
        let (out, out_claim) = honest_witness::<Fp8, Fp8>(&inp, scale, &mut rng);

        let mut pt = Transcript::new(b"float-cast");
        let (_c, mut proof) = prove_float_cast_lookup(&inp, scale, &out, &out_claim, &mut pt).expect("prove");
        let src = proof.multiplicities.iter().position(|&x| x > 0).unwrap();
        let len = proof.multiplicities.len();
        proof.multiplicities[src] -= 1;
        proof.multiplicities[(src + 1) % len] += 1;

        let mut vt = Transcript::new(b"float-cast");
        assert!(verify_float_cast_lookup::<Fp8, Fp8>(&out_claim, n, scale, &mut vt, &proof).is_none());
    }

    #[test]
    fn float_cast_rejects_tampered_helper_and_witness_openings() {
        let mut rng = test_rng();
        let n = 6;
        let inp = rand_fp8(n, &mut rng);
        let scale = 3i32;
        let (out, out_claim) = honest_witness::<Fp8, Fp8>(&inp, scale, &mut rng);

        // Tampered helper opening.
        let mut pt = Transcript::new(b"float-cast");
        let (_c, mut p1) = prove_float_cast_lookup(&inp, scale, &out, &out_claim, &mut pt).expect("prove");
        p1.h0_b += E::one();
        let mut v1 = Transcript::new(b"float-cast");
        assert!(verify_float_cast_lookup::<Fp8, Fp8>(&out_claim, n, scale, &mut v1, &p1).is_none());

        // Tampered witness (input embedding) opening at pt_b.
        let mut pt2 = Transcript::new(b"float-cast");
        let (_c, mut p2) = prove_float_cast_lookup(&inp, scale, &out, &out_claim, &mut pt2).expect("prove");
        p2.in_b += E::one();
        let mut v2 = Transcript::new(b"float-cast");
        assert!(verify_float_cast_lookup::<Fp8, Fp8>(&out_claim, n, scale, &mut v2, &p2).is_none());
    }

    #[test]
    fn float_cast_rejects_wrong_out_claim() {
        let mut rng = test_rng();
        let n = 5;
        let inp = rand_fp8(n, &mut rng);
        let scale = 2i32;
        let (out, mut out_claim) = honest_witness::<Fp8, Fp8>(&inp, scale, &mut rng);

        let mut pt = Transcript::new(b"float-cast");
        let (_c, proof) = prove_float_cast_lookup(&inp, scale, &out, &out_claim, &mut pt).expect("prove");
        // Corrupt the out-claim value (downstream binding): the committed out MLE
        // at the point no longer equals the claim.
        out_claim.value += E::one();
        let mut vt = Transcript::new(b"float-cast");
        assert!(verify_float_cast_lookup::<Fp8, Fp8>(&out_claim, n, scale, &mut vt, &proof).is_none());
    }
}
