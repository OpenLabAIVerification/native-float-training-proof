//! **The auditor's half of `zkml_proto::resident::head::sound`** — the LM-head
//! reduction verifier, the transcript SEED both sides call identically, and the
//! proof record.
//!
//! What did NOT cross: `prove_resident_head_sound` and `SoundHeadOutcome` name a
//! `GpuPipeline` / `DeviceResident` / `LigeroProverState`.
//!
//! Impl-block tax (TCB_SPLIT_MAP.md §9.3): the prover file declares ZERO
//! inherent impls. Predicted zero, paid zero.
//!
//! `lift` and `eq_weights_ext` are `pub` here where they were private there,
//! because `prove_resident_head_sound` still calls both. Neither reads a proof:
//! one embeds a base element in the extension, the other is the eq tensor. They
//! are the FIFTH and SIXTH byte-identical copies of those two bodies in this
//! crate — see the `ext_algebra` note in `lib.rs`.

use crate::goldilocks::{challenge_goldilocks2, Goldilocks};
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt};
use crate::matmul::EvalClaim;
use crate::resident::reduce as reduce;
use crate::resident::reduce::masked_port;
use crate::sumcheck_ext::{eval_ext_mle, verify_ext, SumcheckExtProof};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};
use std::sync::atomic::{AtomicBool, Ordering};

/// Domain tag binding `logits_final` when training mode omits the argmax tie.
pub const HEAD_NO_ARGMAX_TAG: &[u8] = b"zkml/head/no-argmax/v1";

static TRAINING_NO_ARGMAX: AtomicBool = AtomicBool::new(false);

/// Prover-only knob for `--training-mode` (omits argmax reveal on `LD_BWD`).
pub fn set_training_no_argmax(on: bool) {
    TRAINING_NO_ARGMAX.store(on, Ordering::SeqCst);
}

/// True when the prover has enabled training no-argmax mode via CLI or env.
pub fn training_no_argmax_enabled() -> bool {
    TRAINING_NO_ARGMAX.load(Ordering::SeqCst) || crate::runtime::flag("ZKML_TRAINING_MODE")
}

/// Absorb the claimed logits MLE evaluation at `(r_v, r_s)` in no-argmax mode.
pub fn absorb_no_argmax_logits(t: &mut Transcript, logits_final: E) {
    t.absorb_bytes(HEAD_NO_ARGMAX_TAG);
    t.absorb_ext_slice(&[logits_final]);
}

type B = Goldilocks;
type E = crate::goldilocks::Ext;

pub use crate::goldilocks::lift;

/// eq-weights of an extension point, little-endian (`bit_j(i) ↔ z[j]`) — the
/// indexing every MLE in this codebase uses (`sumcheck_ext::eval_base_at_ext`,
/// `pcs::eq_evals`).
pub use crate::goldilocks::eq_weights as eq_weights_ext;

/// Log2 dims the head reduction needs.
#[derive(Clone, Copy, Debug)]
pub struct HeadDims {
    pub n_s_vars: usize,
    pub n_model_vars: usize,
    pub n_vocab_vars: usize,
}

/// Seed the single shared Fiat–Shamir transcript from the PUBLIC statement: the
/// dims plus every commitment the proof is about (the committed embedding x0 and
/// every committed weight). Prover and verifier call this identically, so the
/// challenges that follow bind the committed data — the fix for D1.
///
/// Order matters and is part of the protocol: pass the commitments in a fixed
/// canonical order (x0 first, then weights in layer order, unembed last is the
/// convention used by the head gates here).
pub fn seed_head_transcript(t: &mut Transcript, dims: HeadDims, commitments: &[&LigeroCommitment]) {
    t.absorb_bytes(b"zkml-resident-sound-head-v1");
    t.absorb_field_elements(&[
        B::from(dims.n_s_vars as u64),
        B::from(dims.n_model_vars as u64),
        B::from(dims.n_vocab_vars as u64),
        B::from(commitments.len() as u64),
    ]);
    for c in commitments {
        t.absorb_bytes(&c.root);
    }
}

/// **THE OUTPUT CLAIM — THE WHOLE RESPONSE, NOT ONE TOKEN.**
///
/// `prompt_len` is the number of PROMPT tokens, so the FIRST claimed position is
/// `prompt_len - 1` (the position whose logits row predicts the first generated
/// token) and claim `i` is about position `prompt_len - 1 + i`. `response` holds
/// one generated token per claimed position, `R = response.len()` of them.
///
/// `R = 1` at `prompt_len = seq_len` is the single-token claim this type used to
/// be, exactly — [`Self::single`] builds it.
///
/// A struct and not loose arguments because the parts travel together through
/// five call sites and are absorbed as one unit; swapping them at a call site is
/// a type error rather than a silent protocol divergence.
///
/// # Sampling (future, committed)
///
/// GREEDY only is built: every claimed position is an ARGMAX of its row. The
/// committed next increment is non-greedy sampling via DERIVED randomness — a
/// Fiat–Shamir seed gives `u_p` per position, the server samples with `u_p`, and
/// the proof claims `cdf_{t-1} <= u_p·Z < cdf_t` over `softmax(logits_p / T)`,
/// with top-k / nucleus as a mask. Plausibility-only claims, and
/// reveal-the-whole-row-as-the-claim, were both REJECTED. **Do not build
/// sampling by revealing rows.**
#[derive(Clone, Debug, PartialEq, Eq, Default)]
pub struct OutputClaim {
    /// Number of PROMPT tokens; the first claimed position is `prompt_len - 1`.
    /// At least 1 — position 0 is the first row that predicts anything.
    pub prompt_len: usize,
    /// The generated tokens, in order, one per claimed position. Non-empty.
    pub response: Vec<usize>,
    /// **THE PUBLIC END-OF-SEQUENCE SET.** Empty = the span must reach the
    /// window end; non-empty = it may stop earlier, but only on one of these
    /// tokens. See [`Self::span_ends_legally`] and
    /// `zkml_verifier::sound_inference::SoundInferenceStatement::eos_ids`.
    pub eos_ids: Vec<usize>,
}

impl OutputClaim {
    /// The single-position claim: position `pos` predicts `token`, nothing else
    /// is claimed. What every call site built before the whole-response
    /// statement landed.
    pub fn single(pos: usize, token: usize) -> Self {
        OutputClaim { prompt_len: pos + 1, response: vec![token], eos_ids: Vec::new() }
    }

    /// The sequence position claim `i` is about.
    pub fn pos(&self, i: usize) -> usize {
        self.prompt_len - 1 + i
    }

    /// `R`, the number of claimed positions.
    pub fn len(&self) -> usize {
        self.response.len()
    }

    pub fn is_empty(&self) -> bool {
        self.response.is_empty()
    }

    /// Is this claim expressible inside a `seq_len`-long sequence and a
    /// `vocab`-wide head? ARITY BEFORE ARITHMETIC — every consumer shifts
    /// `pos(i)` into an index and indexes a row by `response[i]`.
    ///
    /// **[`Self::eos_ids`] IS CANONICAL OR IT IS MALFORMED.** It was the one
    /// vector in the claim with no arity pin at all and no order (`redteam-eos-
    /// hcap-2026-09-23.md` A6/A11): every entry was bounded, the LENGTH was not,
    /// and `[2,1]`, `[1,2]` and `[1,1,2]` were three spellings of one rule that
    /// `ModelExpectation`'s `!=` reads as three different auditor parameters.
    /// STRICTLY INCREASING is both pins at once — it is duplicate-free,
    /// order-free, and bounded by `vocab` because there are only that many
    /// distinct ids below it. Both producers canonicalise (`ZKML_EOS_IDS`,
    /// `zkml_expect_from_model --eos-ids`), so this refuses only sets no honest
    /// producer writes. It NARROWS the accepted set: no wire bump.
    pub fn in_range(&self, seq_len: usize, vocab: usize) -> bool {
        self.prompt_len >= 1
            && !self.response.is_empty()
            && self.prompt_len - 1 + self.response.len() <= seq_len
            && self.response.iter().all(|&t| t < vocab)
            && self.eos_ids.iter().all(|&t| t < vocab)
            && self.eos_ids.len() <= vocab
            && self.eos_ids.windows(2).all(|w| w[0] < w[1])
    }

    /// **THE EOS STOP RULE** — is this span allowed to be SHORT?
    ///
    /// ```text
    ///   prompt_len - 1 + R == seq_len        the span fills the window, always legal
    ///   OR  response.last() in eos_ids       the model said it was done
    /// ```
    ///
    /// With an EMPTY [`Self::eos_ids`] this is exactly the pre-2026-09-22 rule:
    /// the span must reach the window end. It is a SEPARATE method from
    /// [`Self::in_range`] because it is not arity — a short span is perfectly
    /// expressible, it is just not licensed — and because the two are checked at
    /// different moments for different reasons.
    ///
    /// **Why a rule at all.** A prover free to truncate anywhere truncates one
    /// token before the divergence it does not want claimed, so `R` argmax facts
    /// stop being an answer. The set is PUBLIC and auditor-pinned, so a
    /// truncation is a claim someone asked about.
    ///
    /// Call it only after [`Self::in_range`]: it reads `response.last()`.
    pub fn span_ends_legally(&self, seq_len: usize) -> bool {
        self.prompt_len - 1 + self.response.len() == seq_len
            || self.response.last().is_some_and(|t| self.eos_ids.contains(t))
    }

    /// Range screen parameterized by `training_bwd`: admits empty response only
    /// on training designs at full `prompt_len == seq_len` with empty `eos_ids`.
    pub fn in_range_for_training(&self, seq_len: usize, vocab: usize, training_bwd: bool) -> bool {
        if training_bwd && self.response.is_empty() {
            return self.prompt_len == seq_len && self.eos_ids.is_empty();
        }
        self.in_range(seq_len, vocab)
    }

    /// EOS stop-rule screen parameterized by `training_bwd`.
    pub fn span_ends_legally_for_training(&self, seq_len: usize, training_bwd: bool) -> bool {
        if training_bwd && self.response.is_empty() {
            return self.prompt_len == seq_len && self.eos_ids.is_empty();
        }
        self.span_ends_legally(seq_len)
    }
}

/// Absorb the whole output claim and ALL `R` revealed logits rows, BEFORE the
/// vocabulary challenge is squeezed. Prover and verifier call this identically.
///
/// Order is the protocol: the claim leads (it is the smaller, fixed-size part and
/// it says what the rows are *about*), then the rows themselves. `r_v` follows,
/// and `ρ` follows `r_v`, so a prover that picks a row after seeing either does
/// not exist.
///
/// `row_scales` is `rf[out.pos(i)]` for each claimed `i`, and it is here rather
/// than only in the later `reduce::absorb_row_scales` because it is a public
/// parameter OF THE OUTPUT CLAIM: the claim is `argmax(rf[p]·x_final[p]·W)` and
/// `rf[p]` is what [`decoded_row`] divides the revealed row by. A public
/// parameter that reaches the record only AFTER the challenge that tests it is
/// this repo's dominant defect shape, so it goes in first. The later absorb is
/// unchanged and this is an additional one, not a move —
/// `reduce::rowscale_reduce` still mirrors itself on both sides.
pub fn absorb_output_claim(t: &mut Transcript, out: &OutputClaim, row_scales: &[B], logit_rows: &[B]) {
    // A NEW DOMAIN TAG, not a second use of `…/output-claim/v1`. Reusing it
    // would let a v26 and a v27 transcript COLLIDE on an `R = 1` proof — the
    // "one absorb away from re-admitting them" hazard `absorb_token_ids`
    // documents, in the one place where the two shapes coincide.
    t.absorb_bytes(b"zkml/head/output-span/v1");
    // `prompt_len` and `R`, then the tokens: the POSITION LIST IS DERIVED, never
    // handed. A prover-supplied list of positions would re-open "the prover
    // claims the positions it can answer".
    t.absorb_u64s(&[out.prompt_len as u64, out.response.len() as u64]);
    t.absorb_u64s(&out.response.iter().map(|&x| x as u64).collect::<Vec<u64>>());
    absorb_eos_ids(t, out);
    t.absorb_field_elements(row_scales);
    t.absorb_field_elements(logit_rows);
}

/// The EOS set, under its OWN domain tag, and **nothing at all when it is
/// empty**.
///
/// Same move as [`absorb_token_ids`]'s empty slice and for the same reason: an
/// empty set is not "the rule with no tokens in it", it is THE ABSENCE OF THE
/// RULE — the pre-2026-09-22 statement, whose transcript must stay byte for byte
/// what it was or the six `fs_transcript_fingerprint_golden*` move for a feature
/// nobody turned on. A non-empty set is a public parameter of the claim, so it
/// goes into the record before any challenge, tagged so that no other absorb can
/// spell the same bytes.
fn absorb_eos_ids(t: &mut Transcript, out: &OutputClaim) {
    if out.eos_ids.is_empty() {
        return;
    }
    t.absorb_bytes(b"zkml/head/output-span-eos/v1");
    t.absorb_u64s(&[out.eos_ids.len() as u64]);
    t.absorb_u64s(&out.eos_ids.iter().map(|&x| x as u64).collect::<Vec<u64>>());
}

/// [`absorb_output_claim`] with the COMMITMENT ROOT in the rows' place
/// (`ZKML_COMMITTED_LOGIT_ROW=1`, `crate::committed_logit_row`).
///
/// Same domain tag, same claim, same row scales, same point in the stream — then
/// the `R` DECLARED MAXIMA (`c_i = M[i][response[i]]`, the one scalar per
/// claimed position the argmax argument is stated in, a public parameter of the
/// claim and therefore in the record before any challenge) and the 32-byte root
/// where the rows' `8·R·vocab` bytes were. `absorb_row_scale_root` is the same
/// move at the same repo's other committed vector, and for the same reason:
/// **flag-off the transcript is byte-identical to v27**, so the six
/// `fs_transcript_fingerprint_golden*` do not move.
pub fn absorb_output_claim_root(
    t: &mut Transcript,
    out: &OutputClaim,
    row_scales: &[B],
    max: &[B],
    c: &LigeroCommitment,
) {
    absorb_output_claim_fields(t, out, row_scales, max);
    t.absorb_bytes(&c.root);
}

/// The S2 absorb without the root bytes (version 4, E-18 form C).
pub fn absorb_output_claim_fields(t: &mut Transcript, out: &OutputClaim, row_scales: &[B], max: &[B]) {
    t.absorb_bytes(b"zkml/head/output-span/v1");
    t.absorb_u64s(&[out.prompt_len as u64, out.response.len() as u64]);
    t.absorb_u64s(&out.response.iter().map(|&x| x as u64).collect::<Vec<u64>>());
    absorb_eos_ids(t, out);
    t.absorb_field_elements(row_scales);
    t.absorb_field_elements(max);
}

/// Absorb the PROMPT. Same discipline as [`absorb_output_claim`] and for the same
/// reason: the ids are spent at the BOTTOM of the chain (the embedding gather),
/// but they have to be in the record before the TOP of it squeezes anything, or a
/// prover picks the prompt to suit the challenges.
/// **AN EMPTY SLICE IS THE PRIVATE-PROMPT ARM, AND ABSORBS NOTHING** — not even
/// the domain tag. `token_ids` leaving the STATEMENT (`wire::VERSION` 19) is only
/// half of the change; a proof whose transcript still separated a domain for them
/// would be one absorb away from re-admitting them, and the reveal law is written
/// over what is in the record.
///
/// Unambiguous because `SoundInferenceStatement::shape_ok` floors `n_s_vars` at
/// 1, so a public prompt is `2^n_s_vars >= 2` ids and this slice is never empty
/// on that arm. `zkml_reduction::resident::model::sound::TokenBinding::ids` is the
/// `Option` that carries the decision; this is where it lands.
pub fn absorb_token_ids(t: &mut Transcript, ids: &[usize]) {
    if ids.is_empty() {
        return;
    }
    t.absorb_bytes(b"zkml/head/token-ids/v1");
    t.absorb_u64s(&ids.iter().map(|&i| i as u64).collect::<Vec<u64>>());
}

/// The magnitude budget a decoded logit is held to: [`crate::scale::MANTISSA_BITS`],
/// the 62-bit budget every declared exponent in this proof is already held to.
///
/// It is a fail-closed sanity screen, not the thing that makes [`decoded_row`]
/// correct — that is the DERIVED frac. A decode that overflows it is a refusal.
pub const MAX_LOGIT_BITS: u32 = crate::scale::MANTISSA_BITS;

/// **THE ROW, AS COMPARABLE INTEGERS.**
///
/// A revealed logit is NOT a small integer, and comparing raw field elements
/// would be the [`crate::wide::is_centered_nonnegative`] hazard in a new place:
/// this codebase represents a real as the DYADIC `±m·2^-k` *in the field*, so
/// `0.5` is a modular inverse whose canonical representative is a 63-bit-looking
/// number with no relation to its size. MEASURED on the `n_s_vars = 3` head
/// fixture: `max |centered|` came out at 63 bits.
///
/// So the row is decoded at its frac, and **the frac is DERIVED, not searched**:
///
/// ```text
///   logits[pos][v] = Σ_k normed[pos][k]·W[k][v],   normed = diag(rf)·x_final
///   frac           = x_final_frac + frac(rf[pos]) + leaf(W_unemb)
/// ```
///
/// Every entry of one row shares it — none of the three terms varies with the
/// vocabulary index, which is why an argmax over a row is well defined at all —
/// and `2^frac > 0`, so the mantissa order IS the real order.
///
/// # Why not SEARCH for the frac
///
/// An earlier draft scanned `f` upward and took the first at which every entry
/// decoded. It had two ceilings and both bite at real dimensions: the scan
/// stopped at `LEAF_FRAC_MAX = 40` while the real frac is
/// `x3 + r_frac + leaf(W)` ≈ 50, and a cap tight enough to make a *wrong* `f`
/// improbable (`2^52`) is below the honest mantissa (`≈2^55`). Fail-closed, so
/// it was liveness rather than soundness — it would have refused every honest
/// real-checkpoint proof, and nothing in the toy estate (L≤4, vocab≤2^10, fp8
/// leaves at frac 1) reaches far enough to show it. Deriving the frac deletes
/// both ceilings and the aliasing argument with them.
///
/// `w_unemb_frac` is the one term that is DECLARED rather than derived — the
/// same trust boundary as `LeafFracs`, and an auditor pins it from its own copy
/// of the checkpoint (`ModelExpectation::w_unemb_frac`). It is fail-closed in
/// both directions: over-declared by `d`, every mantissa is `2^d` larger and the
/// ORDER is unchanged (until the cap refuses); under-declared, the entries are
/// not integers at that frac and the decode refuses.
///
/// `None` — a REFUSAL, not a comparison on nonsense — if `rf[pos]` has no
/// inverse, if the derived frac overflows, or if any entry fails to decode.
pub fn decoded_row(row: &[B], row_scale: B, frac: u32) -> Option<Vec<i128>> {
    use ark_ff::Field;
    // Divide out the row scale in the FIELD rather than folding its frac into
    // `frac`: `rf[pos]` is `m·2^-k` with `m` free, so only the `2^-k` part is an
    // exponent and `m` has to go somewhere. Positive, hence order-preserving —
    // `row_scales_are_positive_dyadics` has already screened `rf`.
    let inv = row_scale.inverse()?;
    row.iter()
        .map(|&x| {
            let (neg, m) = crate::wide::decompose_exact_dyadic::<B>(x * inv, frac, MAX_LOGIT_BITS)?;
            let m = m as i128;
            Some(if neg { -m } else { m })
        })
        .collect()
}

/// The frac [`decoded_row`] decodes at, once `rf[pos]` has been divided out:
/// `x_final_frac + leaf(W_unemb)`. `None` if it overflows the budget.
///
/// `pub` since wire v28: the committed logit-row arm needs it on BOTH sides —
/// the prover to build the mantissa column, the verifier to build the ρ-fold's
/// per-row weight `a_i = rf[p_i]^-1·2^f`.
pub fn logit_frac(x_final_frac: u32, w_unemb_frac: u32) -> Option<u32> {
    let f = x_final_frac.checked_add(w_unemb_frac)?;
    (f <= MAX_LOGIT_BITS).then_some(f)
}

/// **THE INDEX TIE.** Is `out.token` the argmax of `row`?
///
/// An INDEX, not a maximum. "Some coordinate attains the max" is all a
/// delta-nonnegativity argument gives you on its own, and it is not the claim
/// anyone wants to make; "coordinate 12366 attains it" is.
///
/// **FIRST maximum wins** — `torch.argmax` / `np.argmax` semantics, and
/// therefore the semantics every `ref_argmax` in this repo was produced under.
/// The predicate is deliberately NOT symmetric: strictly greater than everything
/// BEFORE it, greater-or-equal to everything after. A tie is therefore ACCEPTED
/// and broken to the lowest index rather than refused, which also makes the
/// predicate TOTAL — exactly one index satisfies it for any decodable row,
/// including a row of equal values.
pub fn row_argmax_is(
    row: &[B],
    row_scale: B,
    x_final_frac: u32,
    w_unemb_frac: u32,
    token: usize,
    n_vocab_vars: usize,
) -> bool {
    if row.len() != 1usize << n_vocab_vars || token >= row.len() {
        return false;
    }
    let Some(f) = logit_frac(x_final_frac, w_unemb_frac) else { return false };
    let Some(c) = decoded_row(row, row_scale, f) else { return false };
    let best = c[token];
    c.iter().enumerate().all(|(v, &x)| if v < token { x < best } else { x <= best })
}

/// [`row_argmax_is`] for the WHOLE response: `rows` is `R·2^n_vocab_vars` field
/// elements, row `i` decoded at `row_scales[i]` and claimed to argmax to
/// `out.response[i]`.
///
/// One loop and not `R` call sites, for the same reason the single-row predicate
/// is one function: the refusal must be total over the claim, and a caller that
/// checks "the last row" is the defect this replaces.
pub fn response_argmax_is(
    rows: &[B],
    row_scales: &[B],
    x_final_frac: u32,
    w_unemb_frac: u32,
    out: &OutputClaim,
    n_vocab_vars: usize,
) -> bool {
    let vocab = 1usize << n_vocab_vars;
    if rows.len() != out.len() * vocab || row_scales.len() != out.len() {
        return false;
    }
    out.response.iter().enumerate().all(|(i, &tok)| {
        row_argmax_is(
            &rows[i * vocab..(i + 1) * vocab],
            row_scales[i],
            x_final_frac,
            w_unemb_frac,
            tok,
            n_vocab_vars,
        )
    })
}

/// The index [`row_argmax_is`] accepts, for the prover. `torch.argmax`: the FIRST
/// coordinate attaining the maximum of the decoded row.
///
/// Returns `None` when the row does not decode — which is a PROVER-side bug (a
/// mis-derived `w_unemb_frac`, or a logit past the mantissa budget), not a
/// forgery, so the caller should say so rather than ship a claim the verifier
/// will refuse.
pub fn row_argmax(row: &[B], row_scale: B, x_final_frac: u32, w_unemb_frac: u32) -> Option<usize> {
    let c = decoded_row(row, row_scale, logit_frac(x_final_frac, w_unemb_frac)?)?;
    let mut best = 0usize;
    for v in 1..c.len() {
        if c[v] > c[best] {
            best = v;
        }
    }
    Some(best)
}

/// Squeeze the VOCABULARY half of the logits restriction point. Layout is the
/// codebase's row-major MLE convention: the LOW variables index the columns
/// (vocab), the HIGH variables index the rows (sequence) — i.e. the full point
/// is `[r_v (n_vocab_vars) ‖ r_s (n_s_vars)]` for `logits[row][col]` stored at
/// `row·vocab + col`.
///
/// The SEQUENCE half is no longer a function of the claim: `r_s` comes out of
/// [`response_tie_weights`]'s sum-check, which is what binds the `R` revealed
/// rows to the logits multilinear at once. Between 2026-08-22 and the
/// whole-response statement it was `bin(out.pos)`, a single binary row index;
/// before that it was squeezed. It is squeezed again now, and the reason a
/// random `r_s` is sound is the tie, not the point.
pub fn head_logits_r_v(t: &mut Transcript, dims: HeadDims) -> Vec<E> {
    (0..dims.n_vocab_vars).map(|_| challenge_goldilocks2(t)).collect()
}

/// **THE BATCHED TIE'S PUBLIC WEIGHT POLYNOMIAL.**
///
/// `q(s) = Σ_i ρ^i · eq(bin(p_i), s)` over the `2^n_s_vars` sequence axis, where
/// `p_i = out.pos(i)`. Both sides build it from PUBLIC data — the claim and one
/// squeezed `ρ` — so the prover contributes nothing to it.
///
/// This is what turns `R` separate row claims into ONE evaluation of the logits
/// multilinear: `Σ_s q(s)·L(r_v, s) = Σ_i ρ^i · L(r_v, bin(p_i))`, and the
/// right-hand side is the number the verifier computes for itself from the
/// revealed rows. `R` head reductions would cost `R×` the head; this costs one
/// `n_s_vars`-round sum-check.
pub fn response_tie_weights(out: &OutputClaim, rho: E, n_s_vars: usize) -> Vec<E> {
    let mut q = vec![E::zero(); 1usize << n_s_vars];
    let mut p = E::one();
    for i in 0..out.len() {
        q[out.pos(i)] += p;
        p *= rho;
    }
    q
}

/// [`response_tie_weights`] with each claimed position's weight divided by the
/// row's own scale: `q'(s) = Σ_i ρ^i·a_i·eq(bin(p_i), s)`, `a_i = rf[p_i]^-1·2^f`.
///
/// **THE COMMITTED ARM'S ONE LINE OF ARITHMETIC, AND IT IS PUBLIC.** The
/// committed column is the DECODED MANTISSA `M = logits·rf^-1·2^f`
/// (`committed_logit_row`'s module doc says why), and `row_i = M_i·a_i^-1`, so
/// weighting by `a_i` here makes the tie's claimed sum `Σ_i ρ^i·M̃_i(r_v)` —
/// GEOMETRIC weights, which `committed_logit_row::geom_point` turns into ONE
/// evaluation of the commitment. With the plaintext weights it would be a
/// per-row diagonal, which is `R` claims the verifier would have to be handed
/// the values of.
///
/// Both sides build it from the claim, the squeezed `ρ` and the public row
/// scales; the prover contributes nothing to it, exactly as before. `None` if
/// some row scale has no inverse — the refusal `decoded_row` makes on the
/// plaintext arm.
pub fn response_tie_weights_scaled(
    out: &OutputClaim,
    rho: E,
    n_s_vars: usize,
    a: &[E],
) -> Option<Vec<E>> {
    if a.len() != out.len() {
        return None;
    }
    let mut q = vec![E::zero(); 1usize << n_s_vars];
    let mut p = E::one();
    for i in 0..out.len() {
        q[out.pos(i)] += p * a[i];
        p *= rho;
    }
    Some(q)
}

/// `a_i = rf[p_i]^-1 · 2^f` for every claimed position — the PUBLIC per-row
/// factor that turns a raw logits row into its decoded mantissa column. `None`
/// if the frac overflows the budget or a row scale has no inverse, which are the
/// two refusals [`decoded_row`] already makes.
pub fn row_mantissa_factors(
    rf_out: &[B],
    x_final_frac: u32,
    w_unemb_frac: u32,
) -> Option<Vec<E>> {
    use ark_ff::Field;
    let f = logit_frac(x_final_frac, w_unemb_frac)?;
    let two_f = crate::wide::pow2::<B>(f as i32);
    rf_out.iter().map(|&r| Some(lift(r.inverse()? * two_f))).collect()
}

/// The tie's CLAIMED SUM, `Σ_i ρ^i · Σ_v eq(r_v,v)·row_i[v]`, computed from the
/// revealed rows. Nothing here is read off the proof as a scalar: the rows are
/// absorbed before `r_v` and `ρ` are squeezed, and this value is what the
/// sum-check must reproduce.
pub fn response_tie_sum(rows: &[B], r_v: &[E], rho: E, n_vocab_vars: usize) -> E {
    let vocab = 1usize << n_vocab_vars;
    let mut acc = E::zero();
    let mut p = E::one();
    for chunk in rows.chunks(vocab) {
        acc += p * crate::sumcheck_ext::eval_base_at_ext(chunk, r_v);
        p *= rho;
    }
    acc
}

/// The head reduction proof. Everything here is either a sum-check transcript or
/// a value the verifier re-derives/checks — no trusted scalars.
pub struct SoundHeadProof {
    /// **THE REVEALED LOGITS ROWS** — the `R` claimed rows of the `S × vocab`
    /// logits, FLAT, `R · 2^n_vocab_vars` field elements in claim order. `R` is
    /// not on the wire: it is `out.response.len()`, which the STATEMENT carries,
    /// so a proof and a statement that disagree about how many tokens were
    /// generated fail the arity screen rather than reparse.
    ///
    /// Each row is tied to the logits multilinear by ONE `n_s_vars`-round
    /// sum-check ([`Self::tie`]), not by `R` head reductions.
    ///
    /// This is what makes the output binding possible at all. The head's
    /// reduction never materializes the logits — its claim value IS the unembed
    /// sum-check's claimed sum — so without a reveal there is nothing an argmax
    /// could be *about*. It is not trusted: `r_v` is squeezed AFTER it is
    /// absorbed and the reduction is driven from `Σ_v eq(r_v,v)·row[v]`, so a row
    /// that is not the model's own fails the very first sum-check round.
    ///
    /// COST: `2^n_vocab_vars` field elements once per proof — 128 KB at the toy
    /// vocabulary, 1.0 MB at the real one, and O(1) in the layer count. It also
    /// PUBLISHES that row; on an open-weights, public-prompt run the auditor can
    /// recompute it anyway.
    ///
    /// **WHAT THE BYTES ARE WORTH** (`docs/findings/logit-row.md`, 2026-09-15):
    /// the operand `normed[out.pos]` is public (the Bf16 `x3` reveal times
    /// `rf[out.pos]`), so this row is `vocab` exact linear equations in
    /// `W_unemb` per proof and the unembedding falls in `d_model` honest proofs
    /// (`functional-extraction.md` §2, measured). It CANNOT be narrowed: the
    /// verifier reads every entry for the index tie AND for the
    /// `eval_base_at_ext` that drives the reduction. Closing it is a committed
    /// row plus an argmax range argument — designed and priced in the finding.
    pub logit_rows: Vec<B>,
    /// **THE BATCHED TIE.** An `n_s_vars`-round product sum-check for
    /// `Σ_s q(s)·L(r_v, s)`, where `q` is [`response_tie_weights`] (PUBLIC, both
    /// sides build it) and `L(r_v, ·)` is the logits restricted to the squeezed
    /// vocabulary point. Its claimed sum is [`response_tie_sum`], which the
    /// verifier computes from the revealed rows.
    ///
    /// COST: `n_s_vars` degree-2 round polynomials — 3 extension elements each,
    /// 48 B per round, 576 B at the reference `n_s_vars = 12` — ONCE, whatever
    /// `R` is. That is the whole reason this is a sum-check and not `R` head
    /// reductions.
    ///
    /// SOUNDNESS: the ρ-combination costs `(R-1)/|F|` and the sum-check
    /// `2·n_s_vars/|F|` over `|F| = p² ≈ 2^128`. At `R = 512`, `n_s_vars = 12`
    /// that is `535/2^128 = 2^-118.9`, the same order as every other sum-check
    /// on this chain and not the binding term of the proof.
    pub tie: SumcheckExtProof,
    /// `L(r_v, r_s)` — the tie's final evaluation of the logits, and the claim
    /// value the unembed reduction is driven from. Checked, not trusted: the
    /// tie's final expected product must equal `q(r_s) · logits_final`, and
    /// `q(r_s)` is recomputed by the verifier from public data. Same shape as
    /// [`Self::u_final`] / [`Self::x_final_final`] on the norm sum-check.
    pub logits_final: E,
    /// **THE ROW-SCALE CERTIFICATE** (`BREAK3_RIDERS.md` rider 1), site 3 of 3 —
    /// the head, which `archive:soundness:829-834` records as "the site everyone
    /// forgets". `Some` exactly when `rowscale_cert_version() >= 1`.
    pub rowscale_cert: Option<crate::rowscale_certify::RowScaleCertProof>,
    /// **THE HEAD'S BATCH, and it did not exist before rider 1.**
    ///
    /// The other two sites append the certificate's `x` claim to a
    /// `batch_claims` they already run. The head runs NONE:
    /// `prove_resident_head_sound` returned `x_final_claim` straight to its
    /// caller, so `BREAK3_RIDERS.md` §2.2's "add the claim to that existing
    /// batch" had no referent here (`COMMITTED_CAST_BUILD.md` §12.3).
    ///
    /// RESOLVED by giving the head the batch, at version 1 only. The two claims
    /// on `x_final` — the norm sum-check's and the certificate's — are fused
    /// here, so the head's public interface still returns exactly ONE claim and
    /// nothing downstream changes. The alternative (return both and let the
    /// caller fuse) pushes a second claim through every consumer of
    /// `x_final_claim` and moves the problem instead of solving it; and two
    /// batches on one buffer is the cost §2.5 measures as "step 5", paid twice.
    ///
    /// The cost is real and it is NEW at this site: 3.3 / 20.4 / 131.8 ms at
    /// seq 32 / 512 / 4096. It is paid only at version 1.
    pub x_final_batch: Option<crate::resident::reduce::BatchClaimsProof>,
    /// Masked unembedding DS (11.6 (h), E-17): `mu_t`; then no `w_final` on the wire.
    pub mu_t: Option<E>,
    /// Matmul sum-check over the contracted `d_model` axis (n_model_vars rounds).
    pub unembed: SumcheckExtProof,
    /// `normed` MLE at `(k_point ‖ r_s)` — the claim that continues into the norm.
    pub normed_final: E,
    /// `W_unemb` MLE at `(r_v ‖ k_point)` — discharged by `w_open`.
    pub w_final: E,
    /// Ligero opening of `W_unemb` at `(r_v ‖ k_point)`.
    pub w_open: LigeroProofExt,
    /// Row sum-check pushing the `normed` claim through the RMSNorm row-scale
    /// (n_s_vars rounds).
    pub norm: SumcheckExtProof,
    /// Final evaluation of the PUBLIC row-weight vector `u` — the verifier
    /// recomputes this from `rf` and rejects a mismatch.
    pub u_final: E,
    /// `x_final` MLE at `(k_point ‖ r_s2)` — the claim handed to the layer chain.
    pub x_final_final: E,
    /// **`final_rf` AT EVERY CLAIMED POSITION, DECLARED** — `R` scalars in claim
    /// order, `rowscale_out[i] = final_rf[out.pos(i)]`. `Some` exactly on the
    /// committed row-scale arm (`ZKML_COMMITTED_ROWSCALE=1`), `None` otherwise,
    /// and the mismatch is refused by name. It was ONE scalar while one row was
    /// claimed; the whole-response statement claims `R`.
    ///
    /// The argmax claim is STATED in the final row scale: `absorb_output_claim`
    /// absorbs the vector and `response_argmax_is` decodes row `i` with entry
    /// `i`. On the committed arm there is no vector here to index, so the
    /// entries the head genuinely needs travel as public scalars — absorbed
    /// before any challenge, and each TIED to the commitment by a claim at the
    /// BOOLEAN point `[bin(out.pos(i)) ‖ bin(SLOT_FINAL)]` that joins the same
    /// batch as every other site's. A prover who declares a different scalar
    /// than it committed raises a claim the one opening cannot satisfy.
    ///
    /// **It is an `R`-scalar residual of the channel, and it is stated as one.**
    /// `final_rf` is the RMSNorm scale of the LAST layer's residual stream, i.e.
    /// a function of the whole causal prefix — prefix-fingerprint scalars of
    /// the same class as the exponent ledger's rows (`private-prompt.md` §A row
    /// 15), not the per-token bucket oracle of row 3. `R` values out of
    /// `(2L+1)·S = 135 168`. Removing them needs committed `logit_rows` and the
    /// argmax range argument of that finding's §D, which is a different build.
    pub rowscale_out: Option<Vec<B>>,
    /// **THE ROWS, COMMITTED** (`ZKML_COMMITTED_LOGIT_ROW=1`, wire v28,
    /// [`crate::committed_logit_row`]). `Some` exactly on that arm, and
    /// [`Self::logit_rows`] is EMPTY exactly then — the mismatch is refused by
    /// name, in both directions.
    ///
    /// It carries one commitment root, the `R` declared maxima, two evaluation
    /// scalars, the shared-α range lookup, one batch and ONE opening. What it
    /// REMOVES is `R·2^n_vocab_vars` plaintext field elements, i.e. `R·vocab`
    /// exact linear equations in `W_unemb` per proof.
    pub logit_rows_c: Option<crate::committed_logit_row::CommittedLogitRowProof>,
}

/// Verify the sound head reduction. Returns the transcript-derived logits point
/// and the `x_final` claim the caller must continue to reduce (increment 2) — or
/// `None` if anything fails.
///
/// `logits_value` is the claim about the PUBLIC output: the caller supplies the
/// value it expects at the returned point (obtained by evaluating the published
/// logits, or from a logits commitment). The FS point is a deterministic function
/// of the transcript, so the caller can recompute it independently via
/// [`seed_head_transcript`] + [`head_logits_point`].
#[allow(clippy::too_many_arguments)]
pub fn verify_resident_head_sound(
    pcs: &LigeroPcs,
    dims: HeadDims,
    commitments: &[&LigeroCommitment],
    w_unemb_c: &LigeroCommitment,
    rf: &[B],
    // **THE COMMITTED ROW-SCALE LINK** at `committed_rowscale::SLOT_FINAL`.
    // `Some` = `rf` is EMPTY and `final_rf` lives in the per-proof commitment.
    // A parameter here and not a field on a struct because the head, unlike the
    // two halves, is handed no public-parameter struct to hide it in.
    rowscale: Option<crate::committed_rowscale::RowScaleRef<'_>>,
    x_final_frac: u32,
    // The unembedding's LEAF EXPONENT — the one term of the revealed row's
    // frac that is DECLARED rather than derived. See [`decoded_row`].
    w_unemb_frac: u32,
    ids: &[usize],
    out: &OutputClaim,
    logits_value: E,
    proof: &SoundHeadProof,
    t: &mut Transcript,
) -> Option<(Vec<E>, EvalClaim<E>)> {
    verify_resident_head_sound_inner(
        pcs, dims, commitments, w_unemb_c, rf, rowscale, x_final_frac, w_unemb_frac, ids, out,
        logits_value, proof, t, true,
    )
}

/// [`verify_resident_head_sound`] with the INDEX TIE switchable off.
///
/// `check_argmax = false` exists for exactly one reason: the mutation control of
/// `tests::a_forged_output_token_rejects_and_the_index_tie_is_the_only_thing_catching_it`.
/// A negative gate that does not also show the proof VERIFIES once the check is
/// removed has not established that the check is what caught the forgery — it
/// may have been caught by Fiat-Shamir, by an arity clause, or by luck. Every
/// public caller passes `true`.
#[allow(clippy::too_many_arguments)]
fn active_bwd_design() -> bool {
    if crate::skel::v4drv::installed() {
        crate::skel::v4drv::with(|v| Ok(v.st.bwd())).unwrap_or(false)
    } else {
        crate::skel::stages().bwd
    }
}

pub fn verify_resident_head_sound_inner(
    pcs: &LigeroPcs,
    dims: HeadDims,
    commitments: &[&LigeroCommitment],
    w_unemb_c: &LigeroCommitment,
    rf: &[B],
    rowscale: Option<crate::committed_rowscale::RowScaleRef<'_>>,
    x_final_frac: u32,
    w_unemb_frac: u32,
    ids: &[usize],
    out: &OutputClaim,
    logits_value: E,
    proof: &SoundHeadProof,
    t: &mut Transcript,
    check_argmax: bool,
) -> Option<(Vec<E>, EvalClaim<E>)> {
    verify_resident_head_sound_with_mode(
        pcs,
        dims,
        commitments,
        w_unemb_c,
        rf,
        rowscale,
        x_final_frac,
        w_unemb_frac,
        ids,
        out,
        logits_value,
        proof,
        t,
        check_argmax,
        active_bwd_design(),
    )
}

#[allow(clippy::too_many_arguments)]
pub fn verify_resident_head_sound_with_mode(
    pcs: &LigeroPcs,
    dims: HeadDims,
    commitments: &[&LigeroCommitment],
    w_unemb_c: &LigeroCommitment,
    rf: &[B],
    rowscale: Option<crate::committed_rowscale::RowScaleRef<'_>>,
    // `x_final`'s public exponent — the head's `in_frac` for the row-scale
    // certificate (`BREAK3_RIDERS.md` §2.3). `x_final` IS the last layer's `x3`,
    // so the caller passes that layer's DECLARED `x3` frac: the value
    // `validate_exponent_rows`'s `head.rms_in` row already binds, and the same
    // value `derive_inference_row_scales` hands its rule. Unused at version 0.
    x_final_frac: u32,
    // The unembedding's LEAF EXPONENT — the one term of the revealed row's frac
    // that is DECLARED rather than derived. See [`decoded_row`].
    w_unemb_frac: u32,
    // THE PROMPT and THE COMPLETION. `ids` are absorbed here and SPENT at the
    // bottom of the chain by `embed_scatter::verify_embed_gather`; `out` is
    // absorbed here and spent here, against `proof.logit_row`.
    ids: &[usize],
    out: &OutputClaim,
    logits_value: E,
    proof: &SoundHeadProof,
    t: &mut Transcript,
    check_argmax: bool,
    training_bwd: bool,
) -> Option<(Vec<E>, EvalClaim<E>)> {
    let s = 1usize << dims.n_s_vars;
    // Z2-A1 (C1b, part 12): `rowscale_out` is a clear head value; at 0xF5 it passes only while
    // part 12 is on CLEAR_AT_C1B (inert at every other byte).
    if proof.rowscale_out.as_ref().is_some_and(|v| !v.is_empty())
        && !masked_port::c1b_check(masked_port::ClearPart::RowscaleOutHead, "head rowscale_out")
    {
        return None;
    }
    // THE ARM SCREEN, both directions, before anything else: the shape of the
    // declared scalar must agree with the arm THIS VERIFIER derived from its own
    // flag, not with anything the file says. Same discipline as
    // `check_bf16_arm` — derive the arm, refuse a proof whose shape disagrees.
    if rowscale.is_some() != proof.rowscale_out.is_some() {
        crate::skel::full::port_refused(None, "head body, return at line 734");
        return None;
    }
    if rowscale.is_none() && rf.len() != s {
        crate::skel::full::port_refused(None, "head body, return at line 737");
        return None;
    }
    if rowscale.as_ref().is_some_and(|rs| !crate::skel::v4drv::check_bwd_rf_fracs(rs.fracs)) {
        return None;
    }
    // ARITY BEFORE ARITHMETIC, and before the absorb: `out.pos(i)` indexes `rf`
    // and the tie's weight vector, `out.response[i]` indexes a revealed row,
    // `public_onehot_eval` asserts on the ids downstream, and none of them may
    // be reached from a hostile file.
    if !out.in_range_for_training(s, 1usize << dims.n_vocab_vars, training_bwd) {
        crate::skel::full::port_refused(None, "head body, return at line 744");
        return None;
    }
    // **THE EOS STOP RULE, IN THE BODY BOTH PATHS REACH.** A span that does not
    // fill the window is admissible only when its last claimed token is in the
    // PUBLIC EOS set. `SoundInferenceStatement::shape_ok` screens the same rule
    // on the auditor's side; this is the one the in-process prover's own verify
    // runs too, which is the pairing the private-prompt refusal already uses.
    if !out.span_ends_legally_for_training(s, training_bwd) {
        crate::skel::full::port_refused(None, "head body, return at line 752");
        return None;
    }
    // EMPTY is the PRIVATE-PROMPT arm — see [`absorb_token_ids`]. It is not a
    // hole: `SoundInferenceStatement::shape_ok` floors `n_s_vars` at 1, so a
    // PUBLIC statement always carries `2^n_s_vars >= 2` ids, and the caller
    // (`resident::model::sound::verify_model_sound_views`) derives the arm from
    // the statement's `Option` before it gets here.
    if !(ids.is_empty() || ids.len() == s) {
        crate::skel::full::port_refused(None, "head body, return at line 760");
        return None;
    }
    // **THE PRIVATE-PROMPT ARM'S TEACHER FORCING IS NOT HERE** (wire v30).
    // This body used to refuse `ids.is_empty() && prompt_len < s` by name,
    // because (T2) below needs `ids`. On that arm (T2) is now the SUFFIX TIE —
    // `embed_scatter::verify_embed_suffix`, one layer down, every public row of
    // `x0` tied to the table row its public id names — and the head cannot see
    // the embedding proof. So the requirement moved to
    // `resident::model::sound::verify_model_sound_views`' arm screen, which is
    // the body both the in-process path and the auditor's boundary reach for a
    // WHOLE proof: a short prompt without the tie is refused there. The head on
    // its own verifies (T1) on this arm and nothing about the fed tokens —
    // which is what it always did at `prompt_len == s`.
    // **TEACHER FORCING — THE FED-BACK TOKEN IS THE GENERATED ONE.** For every
    // claimed position but the last, the token this proof says was generated at
    // `p_i` must be the token the sequence actually CARRIES at `p_i + 1`. (T1)
    // alone says "the argmax at `p` was `t`", `R` times; (T2) is what makes the
    // `R` claims one RESPONSE. The last claimed position has no successor in the
    // span — it is the token generated BEYOND it — and is bound by (T1) alone.
    //
    // FREE on the public arm: the ids are already in the statement, already
    // absorbed, and already spent by `embed_scatter::verify_embed_gather`.
    if !ids.is_empty() {
        for i in 0..out.len().saturating_sub(1) {
            if ids[out.pos(i) + 1] != out.response[i] {
                crate::skel::full::port_refused(None, "head body, return at line 785");
                return None;
            }
        }
    }
    if ids.iter().any(|&i| i >= 1usize << dims.n_vocab_vars) {
        crate::skel::full::port_refused(None, "head body, return at line 790");
        return None;
    }
    // **THE HEAD'S ROW SCALE IS SCREENED** (`archive:verifier-boundary` finding #4,
    // the cheap half, closed 2026-08-04). `attn_r` has been through
    // `row_scales_are_positive_dyadics` since the `f3b33f0` free-diagonal fix, in
    // `public_params_match_specs`; `final_rf` had NO screen anywhere, only the
    // Fiat-Shamir absorb below. `mlp_rf` had none either, despite what this
    // comment used to say — the MLP half now screens its OWN `rf`, at the top of
    // `resident::mlp::sound::verify_mlp_half_sound_general` (2026-08-22).
    //
    // EXECUTED before the fix, on the L=1 2q/2kv fixture: a prover using
    // `final_rf[0] = 0` — which deletes the whole final normalization for that
    // row and forces every logit in it to zero — got `prover self-check true |
    // boundary verify true`. So did `final_rf[0] < 0`. The chain closes because
    // `rf` is a PUBLIC parameter both sides rebuild the row-weight operand from:
    // prover and verifier are wrong together, consistently.
    //
    // This does NOT certify `r = 1/sqrt(mean x^2)` — the inference forward still
    // carries no `sum_sq` reduction for `check_rsqrt_approx` (that reduction is
    // scoped and priced in `archive:soundness`, 2026-08-04 §2-3: +73x per site,
    // ~+9% prove at L=16). It refuses the DEGENERATE cases, which is exactly the
    // guarantee the other two sites already had, and closes the asymmetry.
    //
    // NOT ON THE COMMITTED ARM — `committed_rowscale::verify_rowscale_range`
    // runs once per proof instead. See the twin note in
    // `resident::attn::sound::public_params_match_specs`.
    if rowscale.is_none() && !crate::resident::attn::sound::row_scales_are_positive_dyadics(rf) {
        crate::skel::full::port_refused(None, "head body, return at line 817");
        return None;
    }
    // The row scales the argmax claims are STATED in, one per claimed position.
    // See `SoundHeadProof::rowscale_out`.
    let rf_out: Vec<B> = match (rowscale, &proof.rowscale_out) {
        (None, None) => (0..out.len()).map(|i| rf[out.pos(i)]).collect(),
        (Some(rs), Some(v)) => {
            if v.len() != out.len() {
                crate::skel::full::port_refused(None, "head body, return at line 825");
                return None;
            }
            for (i, &x) in v.iter().enumerate() {
                rs.push_at_row(out.pos(i), x);
            }
            v.clone()
        }
        _ => return None,
    };
    // Training no-argmax mode: omit argmax reveal and tie while keeping the full
    // unembed (normed_final @ W_unemb^T) and norm sum-check bindings intact.
    let no_argmax = training_bwd && out.response.is_empty();
    let (lrp, lr_c, lr_dims_opt, lr_claims, r_v, r_s) = if no_argmax {
        if !proof.logit_rows.is_empty()
            || proof.logit_rows_c.is_some()
            || !proof.tie.round_polys.is_empty()
        {
            crate::skel::full::port_refused(None, "head no-argmax carries argmax payload");
            return None;
        }
        seed_head_transcript(t, dims, commitments);
        absorb_token_ids(t, ids);
        absorb_output_claim(t, out, &rf_out, &[]);
        let r_v = head_logits_r_v(t, dims);
        let r_s: Vec<E> = (0..dims.n_s_vars).map(|_| challenge_goldilocks2(t)).collect();
        absorb_no_argmax_logits(t, proof.logits_final);
        (None, None, None, Vec::new(), r_v, r_s)
    } else {
        // ---- THE COMMITTED LOGIT-ROW ARM (`ZKML_COMMITTED_LOGIT_ROW`) ---------
        //
        // **THE ARM IS DERIVED, NOT READ**, the same discipline the row-scale arm
        // ten lines up takes: this verifier decides which arm it speaks from its OWN
        // flag and refuses a proof whose shape disagrees, in BOTH directions and by
        // name. A verifier that took the arm from `proof.logit_rows_c.is_some()`
        // would let a prover pick the weaker protocol — and the weaker protocol here
        // is the one that publishes `R·vocab` exact equations in `W_unemb`.
        // LR-1 (spec v1.3.1 10.16): hiding WEIGHTS make the committed arm mandatory.
        let lr_on = w_unemb_c.hide || crate::committed_logit_row::committed_logit_row_on();
        let lrp = match (lr_on, &proof.logit_rows_c) {
            (false, None) => None,
            (true, None) if w_unemb_c.hide => {
                eprintln!("REFUSED LR-1: plaintext logit rows while the statement hides the weights");
                crate::skel::full::port_refused(None, "head body, return at line 848");
                return None;
            }
            (true, Some(p)) => {
                // …and ON the arm the PLAINTEXT MUST BE GONE. This is the line the
                // whole flag exists for: a proof carrying both the rows and the
                // commitment is refused here, not silently preferred.
                if !proof.logit_rows.is_empty() || p.max.len() != out.len() {
                    crate::skel::full::port_refused(None, "head body, return at line 855");
                    return None;
                }
                Some(p)
            }
            _ => return None,
        };
        // HIDING IS DERIVED FROM THE STATEMENT, through the unembedding commitment
        // this auditor was already handed: a logits row's equations are about
        // `W_unemb`, so the column hides exactly when the weights do
        // (`HidingPolicy::weights`, which IS `w_unemb_c.hide`). Nothing off the wire,
        // nothing off the environment.
        let v4 = crate::skel::v4port::active();
        if lrp.is_some_and(|p| !crate::skel::v4port::root_ok("logit row", &p.root)) {
            return None;
        }
        if v4 && lrp.is_some() && out.len() != 1 {
            return crate::skel::v4port::named(crate::skel::v4v::NAME_R_NOT_1);
        }
        // E-18 (b)(4): the verifier's own zero root, with the statement's bit.
        let lr_c = lrp.map(|p| match v4 {
            true => crate::skel::v4port::stand_in(w_unemb_c.hide),
            false => LigeroCommitment::with_hiding(p.root, w_unemb_c.hide),
        });
        let lr_dims = crate::committed_logit_row::LogitRowDims::new(
            dims.n_vocab_vars,
            out.len(),
            pcs.queries,
            w_unemb_c.hide,
        );
        if v4 && lrp.is_some() {
            crate::skel::v4drv::pad_check(crate::skel::v4port::Joined::LogitRow, lr_dims.n_pad_vars)?;
        }
        seed_head_transcript(t, dims, commitments);
        // (1') THE TOKENS ENTER THE RECORD, at both ends, before any challenge.
        absorb_token_ids(t, ids);
        match (lrp, &lr_c) {
            (None, _) => {
                if proof.logit_rows.len() != out.len() << dims.n_vocab_vars {
                    crate::skel::full::port_refused(None, "head body, return at line 879");
                    return None;
                }
                absorb_output_claim(t, out, &rf_out, &proof.logit_rows);
            }
            // THE ROOT STANDS EXACTLY WHERE THE ROWS STOOD — same tag, same claim,
            // same row scales, then the declared maxima and 32 bytes.
            // E-18 (b)(2), form C: at version 4 the root leaves the absorb.
            (Some(p), Some(_)) if crate::skel::v4port::active() => absorb_output_claim_fields(t, out, &rf_out, &p.max),
            (Some(p), Some(c)) => absorb_output_claim_root(t, out, &rf_out, &p.max, c),
            _ => return None,
        }
        // (1'') THE INDEX TIE, ONCE PER CLAIMED POSITION.
        //
        // On the plaintext arm it is refused here, in the clear, on the revealed
        // rows — their own honesty is what the rest of this function establishes.
        //
        // On the committed arm there is nothing here to compare: the SAME predicate
        // (first-max-wins, total, one index) is PROVEN by the range argument at the
        // bottom of this function, and what is checked here is the one thing the
        // clear text still carries — that each declared maximum is an integer inside
        // the mantissa budget, the same `decompose_exact_dyadic` screen `decoded_row`
        // runs on every entry. `check_argmax = false` switches BOTH arms off, which
        // is what makes the mutation control meaningful on either.
        let lr_claims: Vec<EvalClaim<E>> = match lrp {
            None => {
                if check_argmax
                    && !response_argmax_is(
                        &proof.logit_rows,
                        &rf_out,
                        x_final_frac,
                        w_unemb_frac,
                        out,
                        dims.n_vocab_vars,
                    )
                {
                    crate::skel::full::port_refused(None, "head body, return at line 912");
                    return None;
                }
                Vec::new()
            }
            Some(p) => {
                if check_argmax
                    && p.max.iter().any(|&c| {
                        crate::wide::decompose_exact_dyadic::<B>(c, 0, MAX_LOGIT_BITS).is_none()
                    })
                {
                    crate::skel::full::port_refused(None, "head body, return at line 922");
                    return None;
                }
                // THE DECLARED MAXIMA, TIED. `c_i = M[i][response[i]]` is a claim at
                // the BOOLEAN entry of the committed column — the same move
                // `RowScaleRef::push_at_row` makes for `final_rf[p_i]`, and what
                // stops a prover declaring a maximum it did not commit.
                out.response
                    .iter()
                    .enumerate()
                    .map(|(i, &tok)| EvalClaim {
                        point: lr_dims.point_entry(i, tok),
                        value: lift(p.max[i]),
                    })
                    .collect()
            }
        };
        let r_v = head_logits_r_v(t, dims);

        // (1''') …AND THE ROWS ARE WHAT THE WHOLE REDUCTION IS ABOUT — ALL OF THEM,
        // through ONE sum-check.
        //
        // `ρ` is squeezed after `r_v`, both after the rows are absorbed, so a prover
        // picks neither. The claimed sum is computed HERE from the revealed rows, and
        // the public weight polynomial `q` is built HERE from the claim: the only
        // thing the proof contributes is the sum-check transcript and
        // `logits_final`, and `logits_final` is pinned by the final product check
        // against a `q(r_s)` this verifier recomputes.
        //
        // A row that is not the model's therefore produces a claimed sum the tie
        // cannot discharge, exactly as a single wrong row used to fail the unembed
        // sum-check's first round.
        //
        // ON THE COMMITTED ARM the claimed sum is not computable from the wire, so
        // it is ONE EVALUATION of the committed column: the ρ-fold's weights are
        // geometric, and `geom_point` turns `Σ_i ρ^i·M̃_i(r_v)` into `C_ρ·M̃(r_v ‖ y_ρ)`.
        // `rho_at` is DECLARED and then PINNED by the batch and the one opening
        // below — the same standing as every other `*_final` on this proof — and the
        // tie's public weight polynomial absorbs the per-row `a_i` so that the
        // committed column can be the MANTISSAS (see `response_tie_weights_scaled`).
        let rho = challenge_goldilocks2(t);
        let (tie_sum, q, lr_claims) = match lrp {
            None => (
                response_tie_sum(&proof.logit_rows, &r_v, rho, dims.n_vocab_vars),
                response_tie_weights(out, rho, dims.n_s_vars),
                lr_claims,
            ),
            Some(p) => {
                let a = row_mantissa_factors(&rf_out, x_final_frac, w_unemb_frac)?;
                let (c_rho, y_rho) =
                    crate::committed_logit_row::geom_point(rho, lr_dims.n_r_vars)?;
                let mut claims = lr_claims;
                let low: Vec<E> = r_v.iter().chain(&y_rho).copied().collect();
                claims.push(EvalClaim {
                    point: lr_dims.point_mantissa(&low),
                    value: p.rho_at,
                });
                (
                    c_rho * p.rho_at,
                    response_tie_weights_scaled(out, rho, dims.n_s_vars, &a)?,
                    claims,
                )
            }
        };
        // Z2-A1 (C1b, part 3): the clear head tie passes at 0xF5 only while on CLEAR_AT_C1B.
        if !masked_port::c1b_check(masked_port::ClearPart::HeadTie, "head tie") {
            return None;
        }
        let (r_s, tie_expected) = verify_ext(tie_sum, dims.n_s_vars, &proof.tie, t)?;
        if tie_expected != eval_ext_mle(&q, &r_s) * proof.logits_final {
            crate::skel::full::port_refused(None, "head body, return at line 987");
            return None;
        }
        (lrp, lr_c, Some(lr_dims), lr_claims, r_v, r_s)
    };
    let logits_point: Vec<E> = r_v.iter().chain(&r_s).copied().collect();
    let (r_v, r_s) = logits_point.split_at(dims.n_vocab_vars);
    // The statement's copy is kept and COMPARED (rather than deleted, which would
    // touch every in-process call site) so a disagreement is a clean refusal.
    if logits_value != proof.logits_final {
        crate::skel::full::port_refused(None, "head body, return at line 994");
        return None;
    }

    // (2') Unembed sum-check: it must discharge exactly the logits claim.
    // Private weights (version 4): the masked DS (E-17), MSC instance 0.
    use crate::skel::v4v::msc_ds;
    let (k_point, w_open_point, w_value) = if msc_ds::active() {
        let lc = EvalClaim { point: logits_point.clone(), value: logits_value };
        let m = msc_ds::Masked { mu_t: proof.mu_t, rounds: &proof.unembed, c: proof.normed_final, w_final: proof.w_final };
        let (a, w) = msc_ds::verify_masked_ds(
            crate::skel::v4port::Site::Unembed, None, dims.n_s_vars, dims.n_model_vars, dims.n_vocab_vars,
            msc_ds::WOrder::ColsFirst, &lc, t, &m,
        )?;
        // A chained file ties its oracle-6 `normed_final` to this claim.
        #[cfg(feature = "field_k3")]
        if crate::skel::v4drv::head_tie_owed() {
            crate::skel::v4drv::tie_head_normed(&a.point, a.value, t)?;
        }
        (a.point[..dims.n_model_vars].to_vec(), w.point, w.value)
    } else {
        if proof.mu_t.is_some() {
            eprintln!("[V4] REFUSED {} (Unembed)", msc_ds::NAME_OPEN_STMT);
            return None;
        }
        let (k_point, expected) = verify_ext(logits_value, dims.n_model_vars, &proof.unembed, t)?;
        if expected != proof.normed_final * proof.w_final {
            crate::skel::full::port_refused(None, "head body, return at line 1000");
            return None;
        }
        let w_open_point: Vec<E> = r_v.iter().chain(&k_point).copied().collect();
        (k_point, w_open_point, proof.w_final)
    };

    // (3') The weight claim must open against the commitment.
    if !crate::skel::v4port::open(
        pcs,
        crate::skel::v4port::Site::Unembed,
        w_unemb_c,
        &w_open_point,
        w_value,
        &proof.w_open,
        dims.n_model_vars + dims.n_vocab_vars,
        t,
    ) {
        crate::skel::full::port_refused(None, "head body, return at line 1015");
        return None;
    }

    // (4') Norm sum-check: it must discharge exactly the normed claim, and its
    // public operand's final evaluation must be the one the PUBLIC `rf` implies.
    //
    // This verifier INLINES `reduce::verify_rowscale_reduce` rather than calling
    // it (it reads `proof.norm` / `proof.u_final` straight off `SoundHeadProof`),
    // so it must also mirror the primitive's Fiat–Shamir absorb of the row-scale
    // vector by hand — same bytes, same point in the stream, right before the
    // sum-check's first challenge. Omitting it diverges the transcript from
    // `reduce::rowscale_reduce`, which the prover DOES call. See
    // `reduce::absorb_row_scales`.
    match rowscale {
        None => reduce::absorb_row_scales(t, rf),
        Some(rs) => crate::committed_rowscale::absorb_row_scale_link(t, s, rs.c),
    }
    // Z2-A1 (C1b, part 4): the clear head norm passes at 0xF5 only while on CLEAR_AT_C1B.
    if !masked_port::c1b_check(masked_port::ClearPart::HeadNorm, "head norm") {
        return None;
    }
    let (r_s2, expected_n) = verify_ext(proof.normed_final, dims.n_s_vars, &proof.norm, t)?;
    if expected_n != proof.u_final * proof.x_final_final {
        crate::skel::full::port_refused(None, "head body, return at line 1034");
        return None;
    }
    match rowscale {
        None => {
            let eq_s = eq_weights_ext(r_s);
            let u: Vec<E> = eq_s.iter().zip(rf).map(|(&e, &r)| e * lift(r)).collect();
            if proof.u_final != eval_ext_mle(&u, &r_s2) {
                crate::skel::full::port_refused(None, "head body, return at line 1041");
                return None;
            }
        }
        // The committed twin of those three lines, and the SAME body the two
        // halves reach through `reduce::verify_rowscale_reduce_arm`: the head
        // inlines the primitive (see the note above), so it inlines both arms.
        Some(rs) => rs.push_u_final(r_s, &r_s2, proof.u_final)?,
    }

    let x_point: Vec<E> = k_point.iter().chain(&r_s2).copied().collect();
    let x_claim = EvalClaim { point: x_point, value: proof.x_final_final };

    // THE ROW-SCALE CERTIFICATE — site 3 of 3, and the ONE site that had no
    // batch to append to (`COMMITTED_CAST_BUILD.md` §12.3). The head gets one,
    // at version 1 only, so its public interface still returns exactly ONE
    // `x_final` claim and nothing downstream changes.
    //
    // Both mismatch arms refuse, and the two optional fields must agree with
    // each other as well as with the version — a certificate without its batch
    // would leave a second, undischarged claim on `x_final`.
    let out_claim = match (&proof.rowscale_cert, &proof.x_final_batch, crate::rowscale_certify::rowscale_cert_version() >= 1) {
        (Some(cert), Some(batch), true) => {
            let rms = crate::rowscale_certify::site_params(dims.n_model_vars, x_final_frac, rf)?;
            let cert_claim =
                crate::rowscale_certify::verify_rowscale_certificate(&rms, rf, dims.n_s_vars, t, cert)?;
            let fused = crate::resident::reduce::verify_batch_claims(
                dims.n_s_vars + dims.n_model_vars,
                &[x_claim, cert_claim],
                t,
                batch,
            )?;
            (logits_point, fused)
        }
        (None, None, false) => (logits_point, x_claim),
        _ => return None,
    };
    // **THE ARGMAX, PROVEN — LAST, AND ONCE.** (`ZKML_COMMITTED_LOGIT_ROW`.)
    //
    // The `R` boolean maximum claims and the ρ-fold claim were raised as this
    // function walked; here the differences are reconstructed at a squeezed
    // point, every limb of every difference is looked up in the public range
    // table, and the whole claim list is reduced by ONE batch to ONE opening.
    //
    // LAST because its `ξ` and its `α` must be squeezed downstream of every root
    // this head absorbs — nothing the verifier is handed is used before it is
    // bound — and ONCE because `K_MAX_OPENINGS` is not a budget to spend on a
    // per-position argument.
    if let (Some(p), Some(c), Some(lr_dims)) = (lrp, &lr_c, lr_dims_opt) {
        crate::profile::timed("verify.logit_row", || {
            crate::committed_logit_row::verify_committed_logit_rows(
                pcs, c, lr_dims, &out.response, p, lr_claims, t,
            )
        })?;
    }
    Some(out_claim)
}

#[cfg(test)]
mod training_no_argmax_tests {
    use super::*;
    use crate::sumcheck_ext::{eval_base_at_ext, fold_ext, round_msg3};

    struct ResetV4Port;
    impl Drop for ResetV4Port {
        fn drop(&mut self) {
            let _ = crate::skel::v4port::end();
            crate::skel::v4port::force(None);
        }
    }

    fn prove_prod_ext(mut a: Vec<E>, mut b: Vec<E>, t: &mut Transcript) -> (SumcheckExtProof, Vec<E>, E, E) {
        let mut round_polys = Vec::new();
        let mut point = Vec::new();
        while a.len() > 1 {
            let mut s0 = E::zero();
            let mut s1 = E::zero();
            let mut s2 = E::zero();
            for k in 0..(a.len() / 2) {
                let (a0, a1) = (a[2 * k], a[2 * k + 1]);
                let (b0, b1) = (b[2 * k], b[2 * k + 1]);
                s0 += a0 * b0;
                s1 += a1 * b1;
                let a2 = a1 + a1 - a0;
                let b2 = b1 + b1 - b0;
                s2 += a2 * b2;
            }
            let rp = [s0, s1, s2];
            let _ = round_msg3(&rp, s0 + s1, t).expect("round_msg3");
            let r = challenge_goldilocks2(t);
            a = fold_ext(&a, r);
            b = fold_ext(&b, r);
            round_polys.push(rp);
            point.push(r);
        }
        (SumcheckExtProof { round_polys }, point, a[0], b[0])
    }

    fn build_no_argmax_head_proof(
        dims: HeadDims,
        w_unemb: &[B],
        x_final: &[B],
        rf: &[B],
        ids: &[usize],
        out: &OutputClaim,
        w_unemb_c: &LigeroCommitment,
    ) -> (E, SoundHeadProof) {
        let s = 1usize << dims.n_s_vars;
        let d_model = 1usize << dims.n_model_vars;
        let vocab = 1usize << dims.n_vocab_vars;
        let mut t = Transcript::new(b"head-no-argmax-test");
        let commitments = [w_unemb_c];
        seed_head_transcript(&mut t, dims, &commitments);
        absorb_token_ids(&mut t, ids);
        absorb_output_claim(&mut t, out, &[], &[]);
        let r_v = head_logits_r_v(&mut t, dims);
        let r_s: Vec<E> = (0..dims.n_s_vars).map(|_| challenge_goldilocks2(&mut t)).collect();

        let eq_v = eq_weights_ext(&r_v);
        let eq_s = eq_weights_ext(&r_s);
        let u: Vec<E> = eq_s.iter().zip(rf).map(|(&e, &r)| e * lift(r)).collect();

        let mut normed_at_rs = vec![E::zero(); d_model];
        let mut w_at_rv = vec![E::zero(); d_model];
        for k in 0..d_model {
            let mut acc_n = E::zero();
            for pos in 0..s {
                acc_n += u[pos] * lift(x_final[pos * d_model + k]);
            }
            normed_at_rs[k] = acc_n;
            let mut acc_w = E::zero();
            for v in 0..vocab {
                acc_w += eq_v[v] * lift(w_unemb[k * vocab + v]);
            }
            w_at_rv[k] = acc_w;
        }
        let logits_final: E = normed_at_rs.iter().zip(&w_at_rv).map(|(&a, &b)| a * b).sum();
        absorb_no_argmax_logits(&mut t, logits_final);

        let (unembed, k_point, normed_final, w_final) = prove_prod_ext(normed_at_rs, w_at_rv, &mut t);
        reduce::absorb_row_scales(&mut t, rf);
        let eq_k = eq_weights_ext(&k_point);
        let x_at_k: Vec<E> = (0..s)
            .map(|pos| (0..d_model).map(|k| eq_k[k] * lift(x_final[pos * d_model + k])).sum())
            .collect();
        let (norm, _r_s2, u_final, x_final_final) = prove_prod_ext(u, x_at_k, &mut t);

        let proof = SoundHeadProof {
            logit_rows: Vec::new(),
            tie: SumcheckExtProof { round_polys: Vec::new() },
            logits_final,
            rowscale_cert: None,
            x_final_batch: None,
            mu_t: None,
            unembed,
            normed_final,
            w_final,
            w_open: LigeroProofExt::from_wire_parts_masked(Vec::new(), Vec::new(), None, Vec::new()),
            norm,
            u_final,
            x_final_final,
            rowscale_out: None,
            logit_rows_c: None,
        };
        (logits_final, proof)
    }

    #[test]
    fn head_no_argmax_refused_on_inference_and_binds_unembed_and_norm_on_training() {
        let _guard = ResetV4Port;
        crate::skel::v4port::force(Some(true));

        let dims = HeadDims { n_s_vars: 2, n_model_vars: 2, n_vocab_vars: 2 };
        let s = 1usize << dims.n_s_vars;
        let d_model = 1usize << dims.n_model_vars;
        let vocab = 1usize << dims.n_vocab_vars;
        let w_unemb: Vec<B> = (0..(d_model * vocab)).map(|i| B::from((i * 7 + 3) as u64)).collect();
        let x_final: Vec<B> = (0..(s * d_model)).map(|i| B::from((i * 5 + 11) as u64)).collect();
        let rf = vec![B::from(1u64); s];
        let ids = vec![0usize, 1, 2, 3];
        let out = OutputClaim { prompt_len: s, response: Vec::new(), eos_ids: Vec::new() };
        let w_unemb_c = LigeroCommitment::with_hiding([0u8; 32], false);
        let commitments = [&w_unemb_c];
        let pcs = LigeroPcs::shipped();

        let (logits_val, proof) = build_no_argmax_head_proof(dims, &w_unemb, &x_final, &rf, &ids, &out, &w_unemb_c);

        // (a) Inference design (training_bwd = false) MUST refuse empty response.
        crate::skel::v4port::begin();
        let mut t_inf = Transcript::new(b"head-no-argmax-test");
        let inf_res = verify_resident_head_sound_with_mode(
            &pcs, dims, &commitments, &w_unemb_c, &rf, None, 0, 0, &ids, &out, logits_val, &proof, &mut t_inf, true,
            false,
        );
        let _ = crate::skel::v4port::end();
        assert!(inf_res.is_none(), "inference must refuse empty response");

        // (b) Training design accepts empty response and binds W_unemb + x_final.
        crate::skel::v4port::begin();
        let mut t_trn = Transcript::new(b"head-no-argmax-test");
        let (logits_pt, x_claim) = verify_resident_head_sound_with_mode(
            &pcs, dims, &commitments, &w_unemb_c, &rf, None, 0, 0, &ids, &out, logits_val, &proof, &mut t_trn, true,
            true,
        )
        .expect("training no-argmax head proof must verify");
        let claims = crate::skel::v4port::end().expect("v4port sink ok");
        assert_eq!(claims.len(), 1);
        assert_eq!(claims[0].site, crate::skel::v4port::Site::Unembed);
        assert_eq!(claims[0].value, eval_base_at_ext(&w_unemb, &claims[0].point), "W_unemb claim matches MLE");
        assert_eq!(x_claim.value, eval_base_at_ext(&x_final, &x_claim.point), "x_final claim matches MLE");

        // Also check logits_val equals the true logits MLE at logits_pt.
        let mut logits_mle = vec![B::zero(); s * vocab];
        for pos in 0..s {
            for v in 0..vocab {
                let mut acc = B::zero();
                for k in 0..d_model {
                    acc += rf[pos] * x_final[pos * d_model + k] * w_unemb[k * vocab + v];
                }
                logits_mle[pos * vocab + v] = acc;
            }
        }
        assert_eq!(logits_val, eval_base_at_ext(&logits_mle, &logits_pt), "logits_final binds exact head matmul");

        // (c) Soundness negative controls: every single tamper MUST refuse.
        let verify_mut = |lv: E, out_m: &OutputClaim, p_m: &SoundHeadProof| -> bool {
            crate::skel::v4port::begin();
            let mut tr = Transcript::new(b"head-no-argmax-test");
            let ok = verify_resident_head_sound_with_mode(
                &pcs, dims, &commitments, &w_unemb_c, &rf, None, 0, 0, &ids, out_m, lv, p_m, &mut tr, true, true,
            )
            .is_some();
            let _ = crate::skel::v4port::end();
            ok
        };

        assert!(!verify_mut(logits_val + E::one(), &out, &proof), "tampered logits_value");

        let mut p_bad_n = SoundHeadProof {
            normed_final: proof.normed_final + E::one(),
            logit_rows: proof.logit_rows.clone(),
            tie: proof.tie.clone(),
            logits_final: proof.logits_final,
            rowscale_cert: None,
            x_final_batch: None,
            mu_t: proof.mu_t,
            unembed: proof.unembed.clone(),
            w_final: proof.w_final,
            w_open: LigeroProofExt::from_wire_parts_masked(Vec::new(), Vec::new(), None, Vec::new()),
            norm: proof.norm.clone(),
            u_final: proof.u_final,
            x_final_final: proof.x_final_final,
            rowscale_out: None,
            logit_rows_c: None,
        };
        assert!(!verify_mut(logits_val, &out, &p_bad_n), "tampered normed_final");
        p_bad_n.normed_final = proof.normed_final;

        p_bad_n.w_final += E::one();
        assert!(!verify_mut(logits_val, &out, &p_bad_n), "tampered w_final");
        p_bad_n.w_final = proof.w_final;

        p_bad_n.u_final += E::one();
        assert!(!verify_mut(logits_val, &out, &p_bad_n), "tampered u_final");
        p_bad_n.u_final = proof.u_final;

        p_bad_n.x_final_final += E::one();
        assert!(!verify_mut(logits_val, &out, &p_bad_n), "tampered x_final_final");
        p_bad_n.x_final_final = proof.x_final_final;

        p_bad_n.logit_rows = vec![B::from(1u64)];
        assert!(!verify_mut(logits_val, &out, &p_bad_n), "non-empty logit_rows in no-argmax");
        p_bad_n.logit_rows.clear();

        p_bad_n.tie.round_polys.push([E::zero(); 3]);
        assert!(!verify_mut(logits_val, &out, &p_bad_n), "non-empty tie in no-argmax");
        p_bad_n.tie.round_polys.clear();

        let bad_len = OutputClaim { prompt_len: s - 1, response: Vec::new(), eos_ids: Vec::new() };
        assert!(!verify_mut(logits_val, &bad_len, &proof), "short prompt_len in no-argmax");

        let bad_eos = OutputClaim { prompt_len: s, response: Vec::new(), eos_ids: vec![0] };
        assert!(!verify_mut(logits_val, &bad_eos, &proof), "non-empty eos_ids in no-argmax");
    }
}

