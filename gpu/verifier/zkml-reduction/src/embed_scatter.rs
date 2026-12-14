//! **The PUBLIC one-hot MLE** — the embedding-scatter datum a verifier DERIVES
//! from the token ids instead of reading off the proof.
//!
//! Crossed with `stark::train::ext::verify_ce_grad_ext`, which was its only
//! auditor-side caller (TCB_SPLIT_MAP.md §5.2 step 5). It belongs here on its
//! merits, not just its call graph: the ids are public input, so the one-hot
//! matrix has a closed form, and evaluating it directly is what stops the
//! scatter's `onehotᵀ` factor being a prover-supplied matrix. It is also
//! CHEAPER than the alternative — `O(S·(log S + log V))` against `O(S·V)`, which
//! is 4.2 M elements per step at Llama-3.2-1B dims.
//!
//! Everything else in `zkml_proto::resident::embed_scatter_sound` is the
//! witness: it builds `grad_E = onehotᵀ·grad_x0` on the device.
//!
//! # …and, since 2026-08-22, the FORWARD gather too
//!
//! [`verify_embed_gather`] is the INFERENCE side of the same primitive. The
//! backward scatters a gradient into the rows the ids touched; the forward reads
//! those rows out:
//!
//! ```text
//!   x0 = onehot · E            (S×dm = S×Vocab · Vocab×dm)
//! ```
//!
//! Until it existed the inference chain simply STOPPED at `x0`: the statement
//! pinned a Merkle root over an arbitrary `S × d_model` matrix and no token id
//! appeared anywhere in the proof, so an accepted `.zkp` said nothing about which
//! prompt ran. The training path had bound its tokens at both ends for weeks
//! (`resident::model::train_sound`'s `Joins::embed_gather`); this is the same
//! reduction, driven from the inference chain's final `x0` claim instead of a
//! training one.

use crate::goldilocks::challenge_goldilocks2;
use crate::hash_pcs::{
    hiding_is_a_promise_here, LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt,
};
use crate::logup_ftree_verify::{verify_ftree_virtual_with, FTreeVirtualProof};
use crate::matmul::EvalClaim;
use crate::resident::reduce::{verify_matmul_reduce_bt, MatmulBtReduceProof};
use crate::sumcheck_ext::{eval_ext_mle, verify_ext as verify_sumcheck_ext, SumcheckExtProof};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};

type E = crate::goldilocks::Ext;

// ---------------------------------------------------------------------------
// THE PRIVATE-PROMPT ARM: membership instead of gather
// ---------------------------------------------------------------------------

/// **THE FOLD POINT.** `n_model_vars` fresh extension challenges, squeezed here
/// and nowhere else.
///
/// The whole private-prompt argument turns on one observation: a row of a
/// row-major matrix is a sub-cube of that matrix's multilinear extension, so
/// "fold every row to one field element" and "evaluate the MLE at a point whose
/// low half is fixed" are the SAME operation. Fix `r_λ ∈ (GF(p²))^{n_model_vars}`
/// and set
///
/// ```text
///   w_i = Σ_k eq(r_λ, k)·x0[i][k]      t_j = Σ_k eq(r_λ, k)·E[k][j]
/// ```
///
/// Then `w̃(ζ) = x̃0(r_λ ‖ ζ)` and `t̃(ζ') = Ẽ(ζ' ‖ r_λ)` EXACTLY — no scalar, no
/// inverse, no degenerate case — so both folded sides are one Ligero opening
/// each, at points the verifier computes, of commitments the statement already
/// carries.
///
/// `docs/findings/private-prompt.md` §B derives the same object as a GEOMETRIC
/// fold `Σ_k λ^k x0[i][k]`, rescaled per coordinate into an eq kernel by
/// `r_j = λ^{2^j}/(1+λ^{2^j})` and multiplied back by `c_λ = Π_j (1+λ^{2^j})`.
/// That is this function's image under a change of variable, and it is strictly
/// worse in two ways, which is why it is not what is built:
///
/// * **It is 7.5 bits less sound.** Two distinct rows collide under the geometric
///   fold with probability `(d_model−1)/p²` (a degree-`d_model` polynomial in one
///   variable); under `n_model_vars` INDEPENDENT coordinates it is
///   `n_model_vars/p²` by Schwartz–Zippel. At the reference shape that is
///   `2^11/p²` against `11/p²`.
/// * **It has a failure case and an inverse per coordinate** (`λ^{2^j} = −1`), and
///   a public scalar to carry through every tie.
///
/// # Soundness of the fold, and why there are [`MEMBERSHIP_FOLDS`] of them
///
/// The bad event is: some row of `x0` is NOT a row of `E`, yet its folded value
/// equals some folded table value. For ONE such pair the difference is a nonzero
/// multilinear polynomial in `n_model_vars` variables, so Schwartz–Zippel gives
/// `n_model_vars/|GF(p²)|`. With ONE fold point the union runs over all
/// `2^n_s_vars · 2^n_vocab_vars` pairs:
///
/// ```text
///   Pr[fold collision, one point] <= 2^(n_s_vars + n_vocab_vars) · n_model_vars / p²
/// ```
///
/// which at the reference shape (`S = 2^12`, vocab `2^17`, `d_model = 2^11`) is
/// `2^29 · 11 / 2^128 = 2^-95.5` — **BELOW this repo's 2^-100 floor**
/// ([`crate::hash_pcs::MIN_SOUNDNESS_BITS`]) — and the dominant term of the whole
/// argument (the fraction tree's own `α` collision is
/// `(2^n_s_vars + 2^n_vocab_vars)/p² = 2^-111`). No single-`GF(p²)`-element row
/// fingerprint can do better than `2^29/2^128 = 2^-99` at that shape however it
/// is built: the PAIR COUNT is what binds, so folding a pair of points into one
/// element with a `β` challenge is still one element and still `2^-99`.
///
/// **So the argument runs TWICE, at independent points, both required to
/// accept** (2026-09-16, `wire::VERSION` 20). Fix a bad row `i`. Both
/// commitments are in the statement seed, hence bound before either point is
/// squeezed, and the second point is squeezed after the whole of the first
/// instance's transcript, so the two points are independent given them. Row `i`
/// survives instance `k` only by colliding with SOME table row under that
/// instance's point — probability at most `2^n_vocab_vars · n_model_vars / p²`
/// each — and it must survive both, so the union is taken over WITNESS ROWS
/// ONLY, outside the square:
///
/// ```text
///   Pr[both folds collide] <= 2^n_s_vars · (2^n_vocab_vars · n_model_vars / p²)²
/// ```
///
/// [`membership_soundness_bits`] is that, plus the `α` cross terms, COMPUTED from
/// the shape constants — a gate rather than a doc:
///
/// | shape | one fold | two folds |
/// |---|---|---|
/// | reference (`S = 2^12`, vocab `2^17`, `d_model = 2^11`) | `2^-95.5` | **`2^-202.8`** |
/// | gate fixture (`S = 2^6`, vocab `2^7`, `d_model = 2^7`) | `2^-112.2` | **`2^-229.9`** |
///
/// The fixture cleared 100 bits on one fold and the reference shape did not,
/// which is exactly what a doc-only bound cannot catch and a computed one does.
pub fn fold_point(t: &mut Transcript, n_model_vars: usize) -> Vec<E> {
    (0..n_model_vars).map(|_| challenge_goldilocks2(t)).collect()
}

/// **HOW MANY INDEPENDENT FOLD POINTS THE MEMBERSHIP ARGUMENT RUNS AT.** Not a
/// tuning knob: `1` is `2^-95.5` at the reference shape, below the floor, and `3`
/// would buy bits against a proof whose other terms are `2^-111` (the tree's `α`)
/// and `2^-100` (every Ligero opening). See [`fold_point`].
pub const MEMBERSHIP_FOLDS: usize = 2;

/// **THE ARGUMENT'S SOUNDNESS IN BITS, FROM PUBLIC SHAPE ALONE** — the twin of
/// [`crate::hash_pcs::pcs_soundness_bits`], floored against the same
/// [`crate::hash_pcs::MIN_SOUNDNESS_BITS`].
///
/// Summed rather than quoted at its leading term, because which term leads is
/// not the same at every shape. With `A = (2^n_s + 2^n_vocab)/p²` the fraction
/// tree's `α` collision for one instance and
/// `B = 2^(n_s+n_vocab)·n_model/p²` the one-point fold collision:
///
/// ```text
///   Pr[accept ∧ some x0 row is off-table]
///        <= 2^n_s·(2^n_vocab·n_model/p²)²    both folds collide (the leading term)
///         + 2·A·B                             α on one instance, a fold on the other
///         + A²                                α on both
/// ```
///
/// `p` is the Goldilocks modulus and the tree's leaves live in `GF(p²)`, so every
/// denominator is `p²`. `2^-128` is the round number, `1/p²` is what is computed,
/// and the difference is 5e-10 bits in the conservative direction.
pub fn membership_soundness_bits(n_s_vars: usize, n_model_vars: usize, n_vocab_vars: usize) -> f64 {
    const P: f64 = 18_446_744_069_414_584_321.0; // 2^64 − 2^32 + 1
    let inv_p2 = 1.0 / (P * P);
    let pow2 = |n: usize| (n as f64).exp2();
    let a = (pow2(n_s_vars) + pow2(n_vocab_vars)) * inv_p2;
    let b = pow2(n_s_vars + n_vocab_vars) * n_model_vars as f64 * inv_p2;
    // The per-row conjunction, unioned over witness rows ONLY — see `fold_point`.
    // This sum is written out for `MEMBERSHIP_FOLDS == 2` and is not a series: a
    // third instance would add cross terms this line does not have.
    debug_assert_eq!(MEMBERSHIP_FOLDS, 2, "this sum is the two-fold case, term by term");
    let both = pow2(n_s_vars) * (pow2(n_vocab_vars) * n_model_vars as f64 * inv_p2).powi(2);
    -(both + 2.0 * a * b + a * a).log2()
}

/// **DOES THE MULTIPLICITY COLUMN HIDE?** Derived from public shape on BOTH
/// sides, and checked against the proof's declaration.
///
/// The column has one entry per vocabulary row and exactly `2^n_s_vars`
/// non-zeros, so revealing it publishes the prompt's token MULTISET — which is
/// most of a private prompt. It therefore joins the `X0` class: it hides exactly
/// when [`crate::sound_inference_hiding_x0`]-equivalent `hiding.x0` is set.
///
/// `ponytail:` the `hiding_is_a_promise_here` conjunct is a COMPLETENESS escape
/// hatch of exactly `cast::committed_cast_site`'s kind, and it has a ceiling. A
/// vocabulary below `2^13` cannot carry a hiding pad at the shipped `T` at all
/// (`hash_pcs::lc_split` has no legal split there), so at such a shape this
/// returns `false` and the multiset is in the clear. Every SHIPPED vocabulary is
/// `2^17`; the toy fixtures are not, and pretending otherwise would make the
/// private arm unprovable on them rather than honest about them. Upgrade path:
/// commit the column at `n_vocab_vars.max(13)` with the tail zero.
pub fn multiplicity_hides(n_vocab_vars: usize, pcs_queries: usize, hiding_x0: bool) -> bool {
    hiding_x0 && hiding_is_a_promise_here(n_vocab_vars, pcs_queries, true)
}

/// The table-side opening point: `E` is `dm × vocab` row-major, so the folded
/// table's MLE at `ζ_t` is `E`'s MLE at `[ζ_t ‖ r_λ]` — the same layout the public
/// arm's `w_open` uses. Shared by both sides so they cannot drift.
pub fn table_fold_point(zeta_t: &[E], r_lambda: &[E]) -> Vec<E> {
    zeta_t.iter().chain(r_lambda.iter()).copied().collect()
}

/// The witness-side opening point: `x0` is `S × dm` row-major, so the folded
/// rows' MLE at `ζ_w` is `x0`'s MLE at `[r_λ ‖ ζ_w]`.
pub fn witness_fold_point(r_lambda: &[E], zeta_w: &[E]) -> Vec<E> {
    r_lambda.iter().chain(zeta_w.iter()).copied().collect()
}

/// **ONE INSTANCE OF THE MEMBERSHIP ARGUMENT**, at one fold point.
///
/// Three objects and no claimed values: the fraction tree, and one opening per
/// side. Every value either party could claim is DERIVED — the witness fold from
/// the tree's own leaf reduction, the table fold from `α − q_t(ζ_t)` — so there
/// is nothing here for a prover to choose.
pub struct EmbedMembershipFold {
    /// `{fold(x0 rows)} ⊆ {fold(E rows)}` as a multiset, with the multiplicity
    /// column COMMITTED.
    pub ftree: FTreeVirtualProof,
    /// `x0` opened at `[r_λ ‖ ζ_w]`, at the value the tree hands back.
    pub x0_fold: LigeroProofExt,
    /// `E` opened at `[ζ_t ‖ r_λ]`, at `α − q_t(ζ_t)`.
    pub e_fold: LigeroProofExt,
}

/// **THE INPUT BINDING WITHOUT A PROMPT** — the private arm of
/// [`verify_embed_gather`]: [`MEMBERSHIP_FOLDS`] independent instances, ALL
/// required to accept. One is `2^-95.5` at the reference shape; see
/// [`fold_point`] and [`membership_soundness_bits`].
///
/// # The multiplicity column is NOT shared between the instances
///
/// It could be, on soundness: `m[j]` is "how many witness rows land on table row
/// `j`", which for an HONEST prover is fold-independent, and a shared column is
/// strictly MORE constrained than two free ones — each tree still checks its own
/// multiset identity against it, and the two-fold bound above never mentions `m`
/// at all. A cheating prover gains nothing, because the conclusion drawn from
/// instance `k` ("every fold-`k` witness value is a fold-`k` table value") is
/// drawn from instance `k` alone.
///
/// It is COMPLETENESS that pays for sharing, and the prover's own construction is
/// where: `committed_cast_logup::multiplicities_ext` derives `m` by looking each
/// witness VALUE up in the table, so when two distinct table rows happen to fold
/// to the same element under `r_λ¹` it may charge the count to either of them.
/// That column is still valid for instance 1 and is WRONG for instance 2, where
/// those rows separate — an honest proof that fails to verify, at
/// `2^(2·n_vocab_vars)·n_model_vars/p² ≈ 2^-90` per proof at the reference shape.
/// Buying that back means deriving `m` from the prompt's ids rather than from
/// values, i.e. a second construction of the column, and threading a
/// caller-supplied column through `logup_ftree::prove_ftree_virtual_with` and
/// `logup_ftree_verify::verify_ftree_virtual_with` — a seam three reveal families
/// share and none of them wants the parameter.
///
/// The price of not sharing is ONE extra `2^n_vocab_vars` commitment (≈ 0.007 s
/// at the reference shape `[D]`) and ONE extra `n_vars = 17` opening (≈ 0.32 MB
/// of the increment's ≈ 8.6 MB `[D]`, itself ≈ 0.0005 % of a ≈ 58 GiB `.zkp`).
/// Two columns it is.
pub struct EmbedMembershipProof {
    pub folds: [EmbedMembershipFold; MEMBERSHIP_FOLDS],
}

/// **EVERY ROW OF `x0` IS SOME ROW OF `E`** — and that is all it says.
///
/// The public arm ([`verify_embed_gather`]) proves `x0 = onehot(ids)·E` for ids
/// the statement spells out. This one proves the existential: there EXISTS an id
/// sequence with that property. It is strictly weaker, deliberately, and it is
/// the strongest statement available to an auditor that is not allowed to learn
/// the prompt — an expectation works by RECOGNISING, and a prompt the auditor can
/// recognise is a prompt the auditor knows.
///
/// # What it does NOT establish
///
/// * **That the row came from a token below the real vocabulary.** The committed
///   table is `2^n_vocab_vars` rows and the checkpoint's vocabulary is 128 256 of
///   `2^17`, so the loader's 2 816 pad rows are admissible "SOME row". If they are
///   committed as zeros, an all-zero `x0` row verifies. Accepted and documented
///   rather than excluded: excluding them needs the table committed at a
///   non-power-of-two row count, which this PCS does not offer, or a second range
///   argument on an index this arm deliberately does not have.
/// * **Anything about ORDER or MULTIPLICITY beyond the multiset.** A permutation
///   of the prompt is the same statement. That is a feature here.
/// * **That the prompt is private.** The PROOF still publishes it at layer 0
///   through three plaintext channels (`docs/findings/private-prompt.md` §A rows
///   3, 5, 8). This closes the STATEMENT, and the statement only.
///
/// # Fiat–Shamir
///
/// `x0_root` and `w_embed_root` are the first two entries of the statement seed
/// (`resident::model::sound`'s `roots()`), so both are bound long before the first
/// `r_λ` is squeezed here — and the SECOND `r_λ` is squeezed after the whole of
/// the first instance's transcript (its tree, its two openings), which is what
/// makes the two points independent and the bound a square. Nothing about the
/// table is absorbed inside the tree — the committed arm's `absorb_table` is
/// empty — because there is nothing the verifier is HANDED: the root is in the
/// seed and the fold point is a challenge. Every claimed value inside is derived;
/// the openings are checked at derived values; each instance's multiplicity
/// commitment's hiding bit is compared against [`multiplicity_hides`] BEFORE it
/// is absorbed.
#[allow(clippy::too_many_arguments)]
pub fn verify_embed_membership(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    w_embed_c: &LigeroCommitment,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    hiding_x0: bool,
    t: &mut Transcript,
    proof: &EmbedMembershipProof,
) -> bool {
    verify_embed_membership_inner(
        pcs,
        x0_c,
        w_embed_c,
        n_s_vars,
        n_model_vars,
        n_vocab_vars,
        hiding_x0,
        t,
        proof,
        MEMBERSHIP_FOLDS,
    )
}

/// [`verify_embed_membership`] with the number of instances checked switchable —
/// the same device, and for the same reason, as
/// [`verify_embed_gather_inner`]'s `check_onehot`: a gate that does not show the
/// forgery VERIFYING once the second instance is skipped has not established that
/// the second instance is what caught it. Every public caller passes
/// [`MEMBERSHIP_FOLDS`].
#[allow(clippy::too_many_arguments)]
pub fn verify_embed_membership_inner(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    w_embed_c: &LigeroCommitment,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    hiding_x0: bool,
    t: &mut Transcript,
    proof: &EmbedMembershipProof,
    folds_checked: usize,
) -> bool {
    if n_s_vars < 1 || n_model_vars < 1 || n_vocab_vars < 1 {
        return false;
    }
    for f in &proof.folds[..folds_checked.min(MEMBERSHIP_FOLDS)] {
        // THE MULTISET IS THE PROMPT. A revealed multiplicity column names every
        // token that occurs and how often; refused before the root is absorbed,
        // by the policy the statement declares and not by the proof's own say-so.
        //
        // **THIS USED TO BE A COMPARISON AND THAT WAS A LATENT OUT-OF-PROCESS
        // BUG.** `proof_wire`'s `LigeroCommitment::get` decodes every
        // intermediate root as `open`, so `f.ftree.m_comm.hide` is `false`
        // unconditionally on an auditor that read the proof from a file, and
        // `!=` would have refused every honest hiding proof the moment the
        // vocabulary was wide enough for `multiplicity_hides` to say `true`. It
        // never fired because every fixture's vocabulary is under `2^13`, where
        // the completeness hatch returns `false` and the two sides agreed by
        // accident. The bit is now DERIVED and the commitment REBUILT inside
        // `verify_ftree_virtual_with`, which is the same screen and refuses in
        // both directions — see that function's `hide_m`.
        let hide_m = multiplicity_hides(n_vocab_vars, pcs.queries, hiding_x0);
        let r_lambda = fold_point(t, n_model_vars);
        let e_point = |zeta_t: &[E]| -> Vec<E> { table_fold_point(zeta_t, &r_lambda) };
        let Some((zeta_w, w_at)) = verify_ftree_virtual_with(
            n_vocab_vars,
            n_s_vars,
            pcs,
            t,
            &f.ftree,
            hide_m,
            None,
            |_| {},
            |zeta_t, want, t| {
                pcs.verify_ext(
                    w_embed_c,
                    &e_point(zeta_t),
                    want,
                    &f.e_fold,
                    n_model_vars + n_vocab_vars,
                    t,
                )
            },
        ) else {
            return false;
        };
        // THE WITNESS-SIDE TIE the virtual arm's contract leaves to the caller.
        let x0_point = witness_fold_point(&r_lambda, &zeta_w);
        if !pcs.verify_ext(x0_c, &x0_point, w_at, &f.x0_fold, n_model_vars + n_s_vars, t) {
            return false;
        }
    }
    true
}

// ---------------------------------------------------------------------------
// THE SUFFIX TIE (`wire::VERSION` 30): the PUBLIC rows of a private-prompt window
// ---------------------------------------------------------------------------

/// **THE PAD ID.** Every in-window position past the last FED response token
/// carries it. It was a convention of `generation_window` and of the auditor's
/// `zkml_expect_from_model` window derivation; under the suffix tie it is a
/// public constant of the argument, so a prover that pads with anything else is
/// refused by the tie (red team A14, closed by construction).
pub const SUFFIX_PAD_ID: usize = 0;

/// The suffix tie's domain tag. Absorbed ONLY on the private-prompt arm with
/// `prompt_len < 2^n_s_vars` — nowhere else — so every open-profile transcript,
/// and the six `fs_transcript_fingerprint_golden*`, are untouched.
pub const SUFFIX_TIE_TAG: &[u8] = b"zkml/embed/suffix-tie/v1";

/// **THE PUBLIC RUN `[prompt_len, S)` OF A PRIVATE-PROMPT WINDOW, TIED ROW BY ROW
/// TO THE TABLE ROW ITS PUBLIC ID NAMES.**
///
/// The fed window is `prompt ‖ response[0..R-1] ‖ PAD^(S-P-R+1)`: the private
/// prefix `[0, P)` stays under [`verify_embed_membership`] (unchanged, byte for
/// byte), and the contiguous public run `[P, S)` gains an EQUALITY — row `j` of
/// `x0` is row `u_j` of `E`, `u =` [`suffix_ids`]. That is the private arm's
/// teacher forcing (T2), one layer down, and it pins the pad tail for free.
///
/// With one fold point `r_σ`, `w_j = x̃0(r_σ ‖ j)` and `t_v = Ẽ(v ‖ r_σ)` (the
/// membership's two folds), and one squeezed `ρ`, the claim is
///
/// ```text
///   Σ_j q_j·w_j  =  sum  =  Σ_v W_v·t_v,    q_j = ρ^(j-P) on [P,S), 0 below;
///                                            W_v = Σ_{i : u_i = v} ρ^i
/// ```
///
/// Both weight vectors are PUBLIC (built from `prompt_len`, `response`, the pad
/// constant and `ρ`), so each side is one degree-2 sum-check landing on one
/// Ligero opening — `x0` at [`witness_fold_point`], `E` at [`table_fold_point`].
/// `sum` is the one declared scalar and both sum-checks must reproduce it.
///
/// # Why no batch of per-id claims on `E`
///
/// The design (`suffix-gather-design-2026-09-23.md` §2.1.2 step 4) had the prover
/// declare `c_u = Ẽ(bin(u) ‖ r_σ)` per distinct id and reduce them with
/// `verify_batch_claims`. Those points are boolean only in the VOCABULARY half —
/// `r_σ` is random — so `batch_claims`' boolean fast path never fires and the
/// prover builds one `2^(n_model+n_vocab)` eq buffer PER ID (`R` of them at
/// `2^28`, the `batch_claims` eq-buffer-per-claim cost the sampling design already
/// found blocking at reference). The vocabulary sum-check here is the same
/// algebra in one fold of `E` (the membership's own `restrict`), a `2^n_vocab`
/// sum-check, and one opening, with nothing declared but `sum`.
pub struct SuffixTieProof {
    /// The claimed common value of both sides — absorbed after `ρ`, before either
    /// sum-check's first round.
    pub sum: E,
    /// `n_s_vars` rounds of `Σ_j q_j·w_j`.
    pub x0_side: SumcheckExtProof,
    /// `x̃0(r_σ ‖ ζ_w)`, pinned by `x0_open` and by the side's final product check.
    pub x0_at: E,
    pub x0_open: LigeroProofExt,
    /// `n_vocab_vars` rounds of `Σ_v W_v·t_v`.
    pub e_side: SumcheckExtProof,
    /// `Ẽ(ζ_t ‖ r_σ)`, pinned by `e_open` and by the side's final product check.
    pub e_at: E,
    pub e_open: LigeroProofExt,
}

/// **THE PUBLIC ID OF EVERY ROW IN `[prompt_len, S)`**, in position order:
/// `response[0..R-1]`, then [`SUFFIX_PAD_ID`] to the window end. DERIVED — from
/// `prompt_len`, `response` and the pad constant — on both sides, never handed,
/// and never routed through `token_ids` (a partially-populated `token_ids` is
/// what would make red team A15 live).
///
/// `response[R-1]` is not in it: the last claimed token is generated BEYOND the
/// span and is bound by the index tie (T1) alone, exactly as on the public arm.
/// Nor is row `P-1`: it is the first QUERY position, private, membership-bound.
///
/// `None` on any arity the statement screens should already have refused
/// (`prompt_len` outside `[1, S]`, an empty response, a span past the window) —
/// a refusal, never a panic, because out of process these come from a file.
/// EMPTY exactly when `prompt_len == S`, which is the arm with no tie.
pub fn suffix_ids(prompt_len: usize, response: &[usize], n_s_vars: usize) -> Option<Vec<usize>> {
    let s = 1usize.checked_shl(n_s_vars as u32)?;
    if prompt_len < 1 || prompt_len > s || response.is_empty() || prompt_len - 1 + response.len() > s {
        return None;
    }
    let fed = &response[..response.len() - 1];
    Some((0..s - prompt_len).map(|i| fed.get(i).copied().unwrap_or(SUFFIX_PAD_ID)).collect())
}

/// **THE TIE'S FIAT–SHAMIR HEADER**, both sides, before `r_σ`: the domain tag,
/// then `prompt_len` and the public row count. Both integers are already in the
/// record (the head absorbs `prompt_len` under `zkml/head/output-span/v1`), so
/// this binds nothing new — it makes the tie's transcript self-describing, so no
/// other argument's bytes can spell the same prefix.
pub fn absorb_suffix_tie_header(t: &mut Transcript, prompt_len: usize, n_public: usize) {
    t.absorb_bytes(SUFFIX_TIE_TAG);
    t.absorb_u64s(&[prompt_len as u64, n_public as u64]);
}

/// The `x0` side's PUBLIC weight: `q[j] = ρ^(j-P)` on the public run `[P, S)`,
/// zero on the private prefix — so `Σ_j q_j·w_j` reads the public rows ONLY and
/// the prefix stays the membership argument's alone. Position-weighted, so the
/// tie binds ORDER on the suffix, which the membership multiset does not.
pub fn suffix_row_weights(prompt_len: usize, rho: E, n_s_vars: usize) -> Vec<E> {
    let mut q = vec![E::zero(); 1usize << n_s_vars];
    let mut p = E::one();
    for x in q.iter_mut().skip(prompt_len) {
        *x = p;
        p *= rho;
    }
    q
}

/// The `E` side's PUBLIC weight, DENSE over the vocabulary, for the prover:
/// `W[v] = Σ_{i : ids[i] = v} ρ^i` — the pad run collapses into one entry.
/// The verifier never builds it; it evaluates the MLE directly
/// ([`suffix_table_weight_at`]).
pub fn suffix_table_weights(ids: &[usize], rho: E, n_vocab_vars: usize) -> Vec<E> {
    let mut w = vec![E::zero(); 1usize << n_vocab_vars];
    let mut p = E::one();
    for &u in ids {
        w[u] += p;
        p *= rho;
    }
    w
}

/// `W̃(ζ_t) = Σ_i ρ^i·eq(ζ_t, ids[i])` — the MLE of [`suffix_table_weights`]
/// at a point, straight from the public ids in `O(|ids|·n_vocab_vars)`, with no
/// `2^n_vocab_vars` vector. The same closed-form move as [`public_onehot_eval`].
pub fn suffix_table_weight_at(ids: &[usize], rho: E, zeta_t: &[E]) -> E {
    let mut acc = E::zero();
    let mut p = E::one();
    for &u in ids {
        acc += p * eq_at_index(zeta_t, u);
        p *= rho;
    }
    acc
}

/// **THE SUFFIX TIE, VERIFIED.** Does every row of the public run
/// `[prompt_len, 2^n_s_vars)` of the committed `x0` equal the row of the
/// committed `E` its PUBLIC id names — `response[0..R-1]`, then
/// [`SUFFIX_PAD_ID`]? See [`SuffixTieProof`] for the algebra and
/// `zkml_proto::resident::embed_scatter_sound::prove_embed_suffix` for the
/// Fiat–Shamir order, which this mirrors line for line.
///
/// Everything the verifier compares is DERIVED: the public ids from
/// `prompt_len` and `response`, both weight vectors from them and the squeezed
/// `ρ`, both opening points from the squeezed `r_σ` and the sum-checks' own
/// points. The proof contributes `sum`, two sum-check transcripts, two final
/// values and two openings, and each final value is pinned twice — by its side's
/// final product check and by its opening.
///
/// TOTAL: every arity is screened before anything that could assert, and the
/// bound is FLOORED here, not only in a test — a shape whose one-fold bound
/// falls below [`crate::hash_pcs::MIN_SOUNDNESS_BITS`] is refused.
///
/// It says nothing about the private prefix `[0, prompt_len)`: that is
/// [`verify_embed_membership`]'s, unchanged. In particular row `prompt_len - 1`
/// — the first QUERY row — is NOT constrained here.
#[allow(clippy::too_many_arguments)]
pub fn verify_embed_suffix(
    pcs: &LigeroPcs,
    x0_c: &LigeroCommitment,
    w_embed_c: &LigeroCommitment,
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    prompt_len: usize,
    response: &[usize],
    t: &mut Transcript,
    proof: &SuffixTieProof,
) -> bool {
    if n_s_vars < 1 || n_model_vars < 1 || n_vocab_vars < 1 {
        return false;
    }
    if suffix_soundness_bits(n_s_vars, n_model_vars, n_vocab_vars)
        < crate::hash_pcs::MIN_SOUNDNESS_BITS
    {
        return false;
    }
    let Some(ids) = suffix_ids(prompt_len, response, n_s_vars) else { return false };
    // A full window has no public run: the caller's arm screen refuses a tie
    // there, and this is its residue.
    if ids.is_empty() || ids.iter().any(|&u| u >= 1usize << n_vocab_vars) {
        return false;
    }
    // (1)-(3): header, `r_σ`, `ρ`.
    absorb_suffix_tie_header(t, prompt_len, ids.len());
    let r_sigma = fold_point(t, n_model_vars);
    let rho = challenge_goldilocks2(t);
    // (4) the one declared scalar, before either side's first round.
    t.absorb_field_elements(&crate::goldilocks::ext_coords(&proof.sum));
    // (5) THE `x0` SIDE: `Σ_j q_j·x̃0(r_σ ‖ j) = sum`, landing on one opening.
    let q = suffix_row_weights(prompt_len, rho, n_s_vars);
    let Some((zeta_w, want_x0)) = verify_sumcheck_ext(proof.sum, n_s_vars, &proof.x0_side, t)
    else {
        return false;
    };
    if want_x0 != eval_ext_mle(&q, &zeta_w) * proof.x0_at {
        return false;
    }
    let x0_point = witness_fold_point(&r_sigma, &zeta_w);
    if !pcs.verify_ext(x0_c, &x0_point, proof.x0_at, &proof.x0_open, n_model_vars + n_s_vars, t) {
        return false;
    }
    // (6) THE `E` SIDE: `Σ_v W_v·Ẽ(v ‖ r_σ) = sum` — the SAME `sum`, which is
    // the whole tie — landing on one opening.
    let Some((zeta_t, want_e)) = verify_sumcheck_ext(proof.sum, n_vocab_vars, &proof.e_side, t)
    else {
        return false;
    };
    if want_e != suffix_table_weight_at(&ids, rho, &zeta_t) * proof.e_at {
        return false;
    }
    pcs.verify_ext(
        w_embed_c,
        &table_fold_point(&zeta_t, &r_sigma),
        proof.e_at,
        &proof.e_open,
        n_model_vars + n_vocab_vars,
        t,
    )
}

/// **THE SUFFIX TIE'S SOUNDNESS IN BITS, FROM PUBLIC SHAPE ALONE** — the twin of
/// [`membership_soundness_bits`], floored against the same
/// [`crate::hash_pcs::MIN_SOUNDNESS_BITS`] by the verifier itself.
///
/// Fix the committed `x0` and `E` (both in the statement seed, bound before
/// `r_σ`). If some public row is off its named table row, let `q*` be the FIRST
/// such row — a function of the commitments, fixed before any challenge. Accept
/// then needs one of:
///
/// ```text
///   the fold kills row q*        Δ̃_q*(r_σ) = 0, a nonzero multilinear   n_model / p²
///   ρ is a root                  a nonzero poly of degree < S             (S-1)  / p²
///   a sum-check starts false     degree 2, n_s and n_vocab rounds    2(n_s+n_vocab) / p²
/// ```
///
/// **There is no union over rows, and none over table rows** — the second is
/// the whole difference from the membership argument (the id is NAMED, not
/// searched for), and the first because one surviving bad row already makes the
/// `ρ`-polynomial nonzero. `2^-116.0` at the reference shape, `2^-104.0` at the
/// widest shape `shape_ok` admits, so ONE fold point suffices everywhere. The
/// design doc's table (§2.1.3) unions over the public rows and is ~3 bits more
/// conservative; both clear the floor at every shipped shape.
pub fn suffix_soundness_bits(n_s_vars: usize, n_model_vars: usize, n_vocab_vars: usize) -> f64 {
    const P: f64 = 18_446_744_069_414_584_321.0; // 2^64 − 2^32 + 1
    let num = n_model_vars as f64
        + ((n_s_vars as f64).exp2() - 1.0)
        + 2.0 * (n_s_vars + n_vocab_vars) as f64;
    -(num / (P * P)).log2()
}

/// `eq(z, idx) = Π_j [bit_j(idx) ? z_j : 1−z_j]` — the multilinear eq kernel at a
/// point and a fixed BOOLEAN index (little-endian, matching
/// `resident::reduce::eq_weights_ext`).
pub fn eq_at_index(z: &[E], idx: usize) -> E {
    let mut acc = E::one();
    for (j, &zj) in z.iter().enumerate() {
        acc *= if (idx >> j) & 1 == 1 { zj } else { E::one() - zj };
    }
    acc
}

/// The **public** one-hot MLE, evaluated straight from the token ids:
///
/// ```text
///   onehot(r_v ‖ r_s) = Σ_i eq(r_s, i) · eq(r_v, ids[i])
/// ```
///
/// (`point` is `[r_v (vocab cols) ‖ r_s (S rows)]`, the codebase's
/// `[c_vars ‖ r_vars]` layout for an `S×Vocab` row-major matrix.)
///
/// This IS the verifier's check — see the module doc. It costs
/// `O(S·(log S + log V))`, versus `O(S·V)` for a dense `eval_base_at_ext`, which
/// matters at real dims (`S·V = 32·2^17 = 4.2 M` per step for Llama-3.2-1B).
pub fn public_onehot_eval(ids: &[usize], n_s_vars: usize, n_vocab_vars: usize, point: &[E]) -> E {
    assert_eq!(ids.len(), 1usize << n_s_vars, "public_onehot_eval: ids length");
    assert_eq!(point.len(), n_vocab_vars + n_s_vars, "public_onehot_eval: point arity [vocab ‖ s]");
    let (r_v, r_s) = point.split_at(n_vocab_vars);
    let mut acc = E::zero();
    for (i, &tok) in ids.iter().enumerate() {
        assert!(tok < 1usize << n_vocab_vars, "token id {tok} out of vocab");
        acc += eq_at_index(r_s, i) * eq_at_index(r_v, tok);
    }
    acc
}

/// The forward embedding gather's proof: the `A·Bᵀ` sum-check
/// ([`crate::resident::reduce::matmul_reduce_bt`], reused verbatim from the
/// training backward's input matmul) plus the opening that discharges its
/// weight claim.
///
/// Two fields and not four because the sum-check half is the SHARED type: the
/// verifier below calls the same `verify_matmul_reduce_bt` the training path
/// calls, so a divergence between the two reductions is a compile error rather
/// than a soundness difference nobody notices.
pub enum EmbedGatherProof {
    /// **THE PUBLIC-PROMPT ARM**, unchanged since 2026-08-22.
    Public {
        bt: MatmulBtReduceProof,
        /// Ligero opening of the embedding table at `[j_point ‖ r_k]`.
        w_open: LigeroProofExt,
    },
    /// **THE PRIVATE-PROMPT ARM** (`wire::VERSION` 19): there is no prompt to
    /// derive a one-hot from, so the gather becomes a MEMBERSHIP argument. See
    /// [`verify_embed_membership`].
    ///
    /// The arm is not a policy input. `SoundInferenceStatement::token_ids` says
    /// which statement is being made, and
    /// `resident::model::sound::verify_model_sound_views` refuses a proof whose arm
    /// disagrees with it — a prover cannot downgrade a public-prompt statement to
    /// the existential by shipping the cheaper proof.
    ///
    /// **…PLUS THE SUFFIX TIE** (`wire::VERSION` 30), `Some` EXACTLY when
    /// `prompt_len < 2^n_s_vars`. The presence is decided by the STATEMENT, not
    /// by the proof: `verify_model_sound_views` refuses a missing tie on a short
    /// prompt and a present one on a full window, both directions and by name.
    /// It cannot appear on the public arm at all — the type has nowhere to put it.
    Private(EmbedMembershipProof, Option<SuffixTieProof>),
}

/// **THE INPUT BINDING.** Does the chain's final `x0` claim come from gathering
/// the PUBLIC `ids` out of the committed embedding table?
///
/// `x0_claim` is the claim the whole inference reduction lands on — the one that
/// used to be discharged by an opening against `x0_root` and nothing else.
/// Discharging it HERE instead ties it to two things the opening never could: a
/// committed table, and a public prompt.
///
/// ```text
///   x0(r_k ‖ r_i) = Σ_j onehot(j ‖ r_i) · E(j ‖ r_k)
/// ```
///
/// The one-hot factor is not read from the proof. `a_final` is compared against
/// [`public_onehot_eval`] of the ids — the same three lines, and the same
/// function, that stop a training step being taken against labels the prover
/// chose (`VERIFIER-BOUNDARY finding #1`). Change one id and the derived scalar
/// moves; the sum-check's own final product check then fails.
///
/// The embedding table is stored `dm × Vocab` row-major — the same layout as
/// `W_unemb`, so the `A·Bᵀ` reduction contracts the Vocab axis with no transpose
/// materialized anywhere.
///
/// TOTAL: every arity and range is screened before anything that could assert.
/// `public_onehot_eval` PANICS on a bad id, and out of process the ids come from
/// a hostile file.
#[allow(clippy::too_many_arguments)]
pub fn verify_embed_gather(
    pcs: &LigeroPcs,
    w_embed_c: &LigeroCommitment,
    ids: &[usize],
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    x0_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &EmbedGatherProof,
) -> bool {
    verify_embed_gather_inner(
        pcs, w_embed_c, ids, n_s_vars, n_model_vars, n_vocab_vars, x0_claim, t, proof, true,
    )
}

/// [`verify_embed_gather`] with the PUBLIC-ONEHOT comparison switchable off.
///
/// The same device, and for the same reason, as
/// `resident::embed_scatter_sound`'s `check_onehot` on the backward scatter: a
/// negative gate that does not show the forgery VERIFYING once the check is
/// removed has not established that the check is what caught it. Every public
/// caller passes `true`.
#[allow(clippy::too_many_arguments)]
pub fn verify_embed_gather_inner(
    pcs: &LigeroPcs,
    w_embed_c: &LigeroCommitment,
    ids: &[usize],
    n_s_vars: usize,
    n_model_vars: usize,
    n_vocab_vars: usize,
    x0_claim: &EvalClaim<E>,
    t: &mut Transcript,
    proof: &EmbedGatherProof,
    check_onehot: bool,
) -> bool {
    if ids.len() != 1usize << n_s_vars
        || ids.iter().any(|&i| i >= 1usize << n_vocab_vars)
        || x0_claim.point.len() != n_model_vars + n_s_vars
    {
        return false;
    }
    let EmbedGatherProof::Public { bt, w_open } = proof else {
        // The caller has already refused an arm mismatch by name; this is the
        // type-level residue of that check and cannot be reached through
        // `verify_model_sound_views`.
        return false;
    };
    // Private weights (version 4): the masked gather DS (E-17), the last MSC
    // instance; the one-hot side stays the public check below.
    use crate::skel::v4v::msc_ds;
    let got = if msc_ds::active() {
        let m = msc_ds::Masked { mu_t: bt.mu_t, rounds: &bt.sumcheck, c: bt.grad_out_final, w_final: bt.w_final };
        msc_ds::verify_masked_ds(
            crate::skel::v4port::Site::Embed, None, n_s_vars, n_vocab_vars, n_model_vars,
            msc_ds::WOrder::ContractedFirst, x0_claim, t, &m,
        )
    } else if bt.mu_t.is_some() {
        eprintln!("[V4] REFUSED {} (Embed)", msc_ds::NAME_OPEN_STMT);
        None
    } else {
        verify_matmul_reduce_bt(n_s_vars, n_vocab_vars, n_model_vars, x0_claim, t, bt)
    };
    let Some((onehot_claim, w_claim)) = got else {
        return false;
    };
    // THE BINDING. `onehot_claim.point` is `[j_point (vocab) ‖ r_i (S)]`, which is
    // exactly the `[r_v ‖ r_s]` layout `public_onehot_eval` documents.
    if check_onehot
        && onehot_claim.value != public_onehot_eval(ids, n_s_vars, n_vocab_vars, &onehot_claim.point)
    {
        return crate::skel::v4port::named::<()>("embed gather: the one-hot side differs").is_some();
    }
    crate::skel::v4port::open(
        pcs,
        crate::skel::v4port::Site::Embed,
        w_embed_c,
        &w_claim.point,
        w_claim.value,
        w_open,
        n_model_vars + n_vocab_vars,
        t,
    )
}

/// The `f` operand of the gather sum-check, built from the ids in `O(S)`:
/// `f[j] = Σ_{i : ids[i] = j} eq_i[i]`.
///
/// This is `restrict(onehot, eq_i, S, V, collapse_rows)` without the `S × Vocab`
/// dense one-hot the training path uploads — at seq 2048 × vocab 128256 that
/// matrix is 2 GiB of zeros with 2048 ones in it. Lives on the auditor's side of
/// the split only because both provers want it and this crate is the one they
/// share; it reads no proof.
pub fn gather_operand(ids: &[usize], eq_i: &[E], n_vocab_vars: usize) -> Vec<E> {
    let mut f = vec![E::zero(); 1usize << n_vocab_vars];
    for (i, &tok) in ids.iter().enumerate() {
        assert!(tok < f.len(), "token id {tok} out of vocab");
        f[tok] += eq_i[i];
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ff::UniformRand;
    use ark_std::test_rng;

    /// Dense reference: build the `S × 2^V` one-hot matrix and evaluate its MLE
    /// the `O(S·V)` way the closed form above replaces.
    ///
    /// It computes the eq kernel by TENSOR-DOUBLING rather than by calling
    /// `eq_at_index`, and that independence is load-bearing: with a shared
    /// helper, inverting the bit test inside `eq_at_index` mutates both sides of
    /// the assertion and the mutant survives. (Measured — it did.)
    fn dense_onehot_eval(ids: &[usize], n_s_vars: usize, n_vocab_vars: usize, point: &[E]) -> E {
        /// `eq_table(r)[i] = Π_j (bit_j(i) ? r_j : 1−r_j)`, built by doubling.
        fn eq_table(r: &[E]) -> Vec<E> {
            let mut t = vec![E::one()];
            for &rj in r {
                let mut next = Vec::with_capacity(t.len() * 2);
                next.extend(t.iter().map(|&e| e * (E::one() - rj))); // bit 0
                next.extend(t.iter().map(|&e| e * rj)); // bit 1
                t = next;
            }
            t
        }
        let (v, s) = (1usize << n_vocab_vars, 1usize << n_s_vars);
        let mut evals = vec![E::zero(); s * v];
        for (i, &tok) in ids.iter().enumerate() {
            evals[i * v + tok] = E::one();
        }
        // [c_vars ‖ r_vars] little-endian: index = row*V + col, col from point[..V].
        let (r_v, r_s) = point.split_at(n_vocab_vars);
        let (tv, ts) = (eq_table(r_v), eq_table(r_s));
        let mut acc = E::zero();
        for row in 0..s {
            for col in 0..v {
                acc += evals[row * v + col] * ts[row] * tv[col];
            }
        }
        acc
    }

    /// `eq_at_index` at a BOOLEAN point is the Kronecker delta. Pins the bit
    /// test itself, independently of any caller that might cancel an error in
    /// it against the same error elsewhere.
    #[test]
    fn eq_at_index_is_the_kronecker_delta_on_the_hypercube() {
        for n in 1usize..=4 {
            for a in 0..(1usize << n) {
                let z: Vec<E> = (0..n).map(|j| if (a >> j) & 1 == 1 { E::one() } else { E::zero() }).collect();
                for b in 0..(1usize << n) {
                    let want = if a == b { E::one() } else { E::zero() };
                    assert_eq!(eq_at_index(&z, b), want, "eq_at_index(z={a:b}, idx={b:b}) at n={n}");
                }
            }
        }
    }

    fn rand_point(n: usize) -> Vec<E> {
        let mut rng = test_rng();
        (0..n).map(|_| E::rand(&mut rng)).collect()
    }

    /// **THE FLOOR IS A GATE, NOT A PARAGRAPH.** The membership argument's bound
    /// is computed from the shape constants and held against the same
    /// `MIN_SOUNDNESS_BITS` every Ligero opening is held against — at the
    /// REFERENCE shape, which is the one that failed, and at the gate fixture,
    /// which did not.
    ///
    /// The one-fold figures are asserted too, as the control: without them a
    /// second instance that silently did nothing would leave this green.
    #[test]
    fn two_fold_points_take_the_membership_argument_over_the_repo_floor() {
        use crate::hash_pcs::MIN_SOUNDNESS_BITS;
        // One fold point, the bound this argument SHIPPED at until wire v20.
        let one = |ns: usize, nm: usize, nv: usize| {
            -((2f64).powi((ns + nv) as i32) * nm as f64 / (2f64).powi(128)).log2()
        };
        for (name, ns, nm, nv, want_one, want_two) in [
            ("reference (S=2^12, vocab 2^17, dm 2^11)", 12usize, 11usize, 17usize, 95.5, 202.8),
            ("gate fixture (S=2^6, vocab 2^7, dm 2^7)", 6, 7, 7, 112.2, 229.9),
        ] {
            let (got_one, got_two) = (one(ns, nm, nv), membership_soundness_bits(ns, nm, nv));
            assert!(
                (got_one - want_one).abs() < 0.1,
                "{name}: one fold point is {got_one:.2} bits, the doc says {want_one}"
            );
            assert!(
                (got_two - want_two).abs() < 0.1,
                "{name}: two fold points are {got_two:.2} bits, the doc says {want_two}"
            );
            assert!(
                got_two >= MIN_SOUNDNESS_BITS,
                "{name}: the membership argument is {got_two:.2} bits, BELOW the repo's \
                 {MIN_SOUNDNESS_BITS}-bit floor"
            );
        }
        // …and the reference shape is exactly where one fold point was not
        // enough. If this ever stops being true the increment was pointless.
        assert!(
            one(12, 11, 17) < MIN_SOUNDNESS_BITS,
            "one fold point was BELOW the floor at the reference shape — that is why there are \
             {MEMBERSHIP_FOLDS}"
        );
        assert!(one(6, 7, 7) >= MIN_SOUNDNESS_BITS, "…and the fixture was always above it");
    }

    /// **THE TWO FOLD POINTS ARE DISTINCT, AND FOR THE RIGHT REASON**: the
    /// transcript has advanced between them. Equal points would make the second
    /// instance a copy of the first and the bound a lie — it would not be a
    /// square.
    ///
    /// Squeezing from the SAME transcript is the honest form of the check: the
    /// live verifier squeezes the second point after the first instance's whole
    /// tree and both its openings, which is strictly more absorbing than this.
    #[test]
    fn the_second_fold_point_is_not_the_first() {
        let mut t = Transcript::new(b"fold-point-gate");
        let (r1, r2) = (fold_point(&mut t, 5), fold_point(&mut t, 5));
        assert_ne!(r1, r2, "two fold points squeezed in sequence must differ");
        assert_eq!(r1.len(), 5, "…and each is `n_model_vars` wide");
    }

    /// The closed form must equal the dense one it exists to avoid. Without this
    /// the module's whole justification ("cheaper AND the same") is unchecked.
    #[test]
    fn closed_form_matches_the_dense_onehot_mle() {
        for (n_s_vars, n_vocab_vars) in [(1usize, 2usize), (2, 3), (3, 4)] {
            let s = 1usize << n_s_vars;
            let v = 1usize << n_vocab_vars;
            let ids: Vec<usize> = (0..s).map(|i| (i * 5 + 1) % v).collect();
            let point = rand_point(n_vocab_vars + n_s_vars);
            assert_eq!(
                public_onehot_eval(&ids, n_s_vars, n_vocab_vars, &point),
                dense_onehot_eval(&ids, n_s_vars, n_vocab_vars, &point),
                "closed form diverged from the dense MLE at S=2^{n_s_vars}, V=2^{n_vocab_vars}"
            );
        }
    }

    /// Positive control for the two `should_panic` gates below: the same shape
    /// with an IN-range id does not panic, so those two are refusing the id and
    /// not something incidental about the fixture.
    #[test]
    fn the_largest_in_range_token_id_is_accepted() {
        let (n_s_vars, n_vocab_vars) = (2usize, 3usize);
        let mut ids = vec![0usize; 1 << n_s_vars];
        ids[1] = (1 << n_vocab_vars) - 1; // 7, the last valid id
        let point = rand_point(n_vocab_vars + n_s_vars);
        let got = public_onehot_eval(&ids, n_s_vars, n_vocab_vars, &point);
        assert_eq!(got, dense_onehot_eval(&ids, n_s_vars, n_vocab_vars, &point));
    }

    /// **PORTED from `zkml_proto::model::tests::out_of_range_token_is_rejected`**,
    /// deleted with the BN254-era whole-model spine. That was the tree's ONLY
    /// gate on "a token id outside the vocabulary is refused"; this module
    /// enforces it at line 49 and had no tests at all.
    ///
    /// The live inference path (`resident::model::sound`,
    /// `stark::model::faithful_ext`) cannot host this gate — it takes `x0` as a
    /// COMMITTED input by design and never derives the embedding from ids, so
    /// there is no id to be out of range. The scatter is where public ids
    /// re-enter the statement, so this is where the property lives now.
    #[test]
    #[should_panic(expected = "out of vocab")]
    fn a_token_id_at_the_vocab_boundary_is_refused() {
        let (n_s_vars, n_vocab_vars) = (2usize, 3usize);
        let mut ids = vec![0usize; 1 << n_s_vars];
        ids[1] = 1 << n_vocab_vars; // 8: one past the last valid id
        public_onehot_eval(&ids, n_s_vars, n_vocab_vars, &rand_point(n_vocab_vars + n_s_vars));
    }

    /// The same refusal well past the boundary — an id that would index a wholly
    /// different row of the embedding table.
    #[test]
    #[should_panic(expected = "out of vocab")]
    fn a_token_id_far_outside_the_vocab_is_refused() {
        let (n_s_vars, n_vocab_vars) = (2usize, 3usize);
        let mut ids = vec![0usize; 1 << n_s_vars];
        ids[3] = 12_366; // the ' Paris' id, against a vocab of 8
        public_onehot_eval(&ids, n_s_vars, n_vocab_vars, &rand_point(n_vocab_vars + n_s_vars));
    }

    /// A permuted prompt must move the evaluation: this is the arithmetic reason
    /// `resident::model::train_sound::a_step_that_declares_token_ids_it_did_not_train_on_rejects`
    /// can reject a reversed prompt at all.
    #[test]
    fn permuting_the_ids_changes_the_evaluation() {
        let (n_s_vars, n_vocab_vars) = (2usize, 3usize);
        let ids = vec![1usize, 2, 5, 7];
        let rev: Vec<usize> = ids.iter().rev().copied().collect();
        let point = rand_point(n_vocab_vars + n_s_vars);
        assert_ne!(
            public_onehot_eval(&ids, n_s_vars, n_vocab_vars, &point),
            public_onehot_eval(&rev, n_s_vars, n_vocab_vars, &point),
            "the one-hot MLE must distinguish a prompt from its reversal"
        );
    }

    // ---------------------------------------------------------------------
    // RED TEAM 2026-09-16 (`redteam-prompt-0916`) — the fold-point LAYOUT and
    // the soundness floor at every admissible shape.
    // ---------------------------------------------------------------------

    /// **THE TWO FOLD POINTS ARE NOT INTERCHANGEABLE, AND THE ARITIES DO NOT
    /// SAY SO.**
    ///
    /// `x0` is `S x dm` row-major and `E` is `dm x Vocab` row-major, so the
    /// `d_model` axis is the LOW half of one and the HIGH half of the other:
    /// [`witness_fold_point`] is `[r_lambda || zeta]` and [`table_fold_point`]
    /// is `[zeta || r_lambda]`. A verifier that used one order for both would
    /// still pass every arity check in
    /// [`verify_embed_membership_inner`] — the point lengths are
    /// `n_model_vars + n_s_vars` and `n_model_vars + n_vocab_vars` whichever way
    /// round the halves are concatenated — and would be proving membership in a
    /// DIFFERENT table.
    ///
    /// What catches it is arithmetic, so the gate is arithmetic: each fold
    /// identity holds at ITS point and FAILS at the transposed one. Asymmetric
    /// arities throughout (`n_s = 2`, `n_model = 3`, `n_vocab = 4`), because at
    /// equal arities a transposed point is a different point that could still
    /// accidentally agree in a degenerate fixture.
    #[test]
    fn the_witness_and_table_folds_use_OPPOSITE_coordinate_orders() {
        use crate::resident::reduce::{eq_weights_ext, lift};
        use crate::sumcheck_ext::eval_ext_mle;
        let (n_s, n_m, n_v) = (2usize, 3usize, 4usize);
        let (s, dm, v) = (1usize << n_s, 1usize << n_m, 1usize << n_v);
        // `E` is dm x Vocab row-major; `x0` is S x dm row-major, row `i` being
        // the embedding column of token `ids[i]`.
        let e: Vec<E> = (0..dm * v).map(|i| lift(crate::goldilocks::Goldilocks::from(i as u64 * 7 + 3))).collect();
        let ids: Vec<usize> = (0..s).map(|i| (i * 5 + 2) % v).collect();
        let x0: Vec<E> =
            (0..s).flat_map(|i| (0..dm).map(move |k| (i, k))).map(|(i, k)| e[k * v + ids[i]]).collect();

        let r_lambda = rand_point(n_m);
        let eq = eq_weights_ext(&r_lambda);
        // The two folds, exactly as the prover builds them.
        let w: Vec<E> = (0..s).map(|i| (0..dm).map(|k| eq[k] * x0[i * dm + k]).sum()).collect();
        let t: Vec<E> = (0..v).map(|j| (0..dm).map(|k| eq[k] * e[k * v + j]).sum()).collect();

        let zeta_w = rand_point(n_s);
        let zeta_t = rand_point(n_v);
        let transposed = |a: &[E], b: &[E]| -> Vec<E> { b.iter().chain(a.iter()).copied().collect() };

        // The witness side: `w~(zeta) = x0~(r_lambda || zeta)`.
        assert_eq!(
            eval_ext_mle(&x0, &witness_fold_point(&r_lambda, &zeta_w)),
            eval_ext_mle(&w, &zeta_w),
            "the witness fold must be `x0`'s MLE at `[r_lambda || zeta_w]`"
        );
        assert_ne!(
            eval_ext_mle(&x0, &transposed(&r_lambda, &zeta_w)),
            eval_ext_mle(&w, &zeta_w),
            "…and the TRANSPOSED point (`[zeta_w || r_lambda]`) must not be the same claim — it \
             has the same arity, so nothing but this identity distinguishes them"
        );
        // The table side: `t~(zeta) = E~(zeta || r_lambda)`.
        assert_eq!(
            eval_ext_mle(&e, &table_fold_point(&zeta_t, &r_lambda)),
            eval_ext_mle(&t, &zeta_t),
            "the table fold must be `E`'s MLE at `[zeta_t || r_lambda]`"
        );
        assert_ne!(
            eval_ext_mle(&e, &transposed(&zeta_t, &r_lambda)),
            eval_ext_mle(&t, &zeta_t),
            "…and the TRANSPOSED point must not be the same claim either"
        );
    }

    /// **THE FLOOR HOLDS AT EVERY SHAPE THE STATEMENT CAN DECLARE**, not just at
    /// the two in the table above.
    ///
    /// `membership_soundness_bits` is computed from `n_s_vars`, `n_model_vars`
    /// and `n_vocab_vars`, all three of which are the PROVER's declaration —
    /// screened only by `SoundInferenceStatement::shape_ok`, i.e. by
    /// `MAX_LOG2_DIM`. The bound falls as any of them rises, so the corner
    /// `(MAX, MAX, MAX)` is the worst admissible case; asserting it turns "the
    /// reference shape clears the floor" into "no admissible shape does not".
    ///
    /// Monotonicity is asserted too, because it is what makes ONE corner a
    /// proof about `MAX^3` shapes.
    #[test]
    fn the_membership_bound_clears_the_floor_at_the_WORST_admissible_shape() {
        use crate::hash_pcs::MIN_SOUNDNESS_BITS;
        let m = zkml_verifier::sound_inference::MAX_LOG2_DIM;
        let worst = membership_soundness_bits(m, m, m);
        assert!(
            worst >= MIN_SOUNDNESS_BITS,
            "at the widest shape `shape_ok` admits (2^{m} everywhere) the membership argument is \
             {worst:.1} bits, below the {MIN_SOUNDNESS_BITS}-bit floor — a hostile statement \
             could declare it"
        );
        // …and the corner IS the worst: the bound decreases in each argument.
        for (ns, nm, nv) in [(m - 1, m, m), (m, m - 1, m), (m, m, m - 1)] {
            assert!(
                membership_soundness_bits(ns, nm, nv) > worst,
                "the bound must fall as a dimension grows, or the corner is not the worst case \
                 ({ns}, {nm}, {nv})"
            );
        }
    }

    // ---------------------------------------------------------------------
    // THE SUFFIX TIE (wire v30) — the public ids and the computed floor.
    // ---------------------------------------------------------------------

    /// **THE PUBLIC RUN IS THE FED RESPONSE, THEN PAD — AND NOTHING ELSE.** The
    /// last claimed token is not fed (it is generated beyond the span), row
    /// `P-1` is not in the run (it is the first QUERY row, private), and a full
    /// window has no run at all. Every arity the statement screens is a `None`
    /// here too, because out of process these come from a file.
    #[test]
    fn the_suffix_ids_are_the_fed_response_then_pad() {
        // S = 8. An EOS-stopped span: P = 4, R = 3, so rows 4,5 are fed and
        // rows 6,7 are pad.
        assert_eq!(suffix_ids(4, &[5, 6, 7], 3), Some(vec![5, 6, SUFFIX_PAD_ID, SUFFIX_PAD_ID]));
        // A span that fills: P = 6, R = 3 — rows 6,7 carry response[0], [1].
        assert_eq!(suffix_ids(6, &[1, 2, 3], 3), Some(vec![1, 2]));
        // R = 1 at a short prompt: the whole run is pad.
        assert_eq!(suffix_ids(5, &[3], 3), Some(vec![0, 0, 0]));
        // A full window: no public run, which is the arm with no tie.
        assert_eq!(suffix_ids(8, &[3], 3), Some(vec![]));
        // Refusals, never panics.
        assert_eq!(suffix_ids(0, &[3], 3), None, "prompt_len 0");
        assert_eq!(suffix_ids(9, &[3], 3), None, "prompt_len past the window");
        assert_eq!(suffix_ids(4, &[], 3), None, "empty response");
        assert_eq!(suffix_ids(4, &[1, 1, 1, 1, 1, 1], 3), None, "span past the window");
    }

    /// **ONE FOLD POINT IS ENOUGH, AND THAT IS COMPUTED, NOT ASSERTED** — the
    /// membership argument learned at wire v20 that a fixture can clear a
    /// bound the reference shape does not. Asserted at the reference shape, at
    /// the chat-demo shape, and at the widest shape `shape_ok` admits, with the
    /// monotonicity that makes that corner the worst case.
    #[test]
    fn the_suffix_tie_clears_the_floor_with_one_fold_point_at_every_admissible_shape() {
        use crate::hash_pcs::MIN_SOUNDNESS_BITS;
        for (name, ns, nm, nv, want) in [
            ("reference (S=2^12, dm 2^11, vocab 2^17)", 12usize, 11usize, 17usize, 116.0),
            ("chat demo (S=2^5, dm 2^11, vocab 2^17)", 5, 11, 17, 121.6),
        ] {
            let got = suffix_soundness_bits(ns, nm, nv);
            assert!((got - want).abs() < 0.1, "{name}: {got:.2} bits, the doc says {want}");
            assert!(got >= MIN_SOUNDNESS_BITS, "{name}: {got:.2} bits is below the floor");
        }
        let m = zkml_verifier::sound_inference::MAX_LOG2_DIM;
        let worst = suffix_soundness_bits(m, m, m);
        assert!(
            worst >= MIN_SOUNDNESS_BITS,
            "at the widest admissible shape the suffix tie is {worst:.2} bits, below the floor"
        );
        for (ns, nm, nv) in [(m - 1, m, m), (m, m - 1, m), (m, m, m - 1)] {
            assert!(
                suffix_soundness_bits(ns, nm, nv) > worst,
                "the bound must fall as a dimension grows ({ns}, {nm}, {nv})"
            );
        }
    }
}
