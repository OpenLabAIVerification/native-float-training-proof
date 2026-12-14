//! **THE LOGIT ROWS, COMMITTED.** `ZKML_COMMITTED_LOGIT_ROW`, class S, default 0.
//!
//! # The channel this closes
//!
//! [`SoundHeadProof::logit_rows`](crate::resident::head::sound::SoundHeadProof::logit_rows)
//! publishes `R · 2^n_vocab_vars` field elements in PLAINTEXT — the whole logits
//! row of every claimed position. The operand `normed[p] = x_final[p]·rf[p]` is
//! public (the last layer's Bf16 `x3` reveal times a public row scale), so
//! `logits = normed·W_unemb` is an ordinary linear site and each published row
//! is `vocab` EXACT linear equations in `W_unemb`. At `R` claimed positions that
//! is `R·vocab` equations per proof against `d_model·vocab` unknowns:
//! **`W_unemb` falls bit-exactly in `⌈d_model/R⌉` honest proofs — 4 at
//! `R = 513`, `d_model = 2048`** (`docs/findings/whole-response-statement.md`
//! §2.6; MEASURED at `R = 1` by
//! `zkml_proto::activation_leak::tests::the_head_publishes_its_whole_logit_row_and_the_unembedding_falls`,
//! which solves at exactly `d_model`).
//!
//! The design and its price are `docs/findings/logit-row.md` §3–§4; what is
//! built here is that §4 at `R > 1`, and `docs/findings/committed-logit-row-built.md`
//! is the landing.
//!
//! # The shape: ONE commitment, ONE opening, and the MANTISSAS are what is in it
//!
//! The committed column is **not** the raw logits row. It is the DECODED
//! MANTISSA
//!
//! ```text
//!   M[i][v] = logits[p_i][v] · rf[p_i]^-1 · 2^f,    f = x_final_frac + w_unemb_frac
//! ```
//!
//! i.e. exactly what [`crate::resident::head::sound::decoded_row`] produces on
//! the plaintext arm, as a field element. **Why the mantissa and not the row**:
//! the argmax argument is a range statement about DIFFERENCES of mantissas, and
//! a difference of mantissas is a public AFFINE map of this column (the per-row
//! `rf[p_i]^-1·2^f` has already been divided out). Committing the raw row would
//! leave that per-row diagonal in the way of every tie, and a diagonal is not an
//! evaluation — it is `R` claims with values the verifier would have to be
//! HANDED, which is `verifier-has-no-input-channel` wearing a different hat.
//!
//! The price is paid on the OTHER side, and it is one line: the head's ρ-fold
//! weight polynomial becomes `q'(s) = Σ_i ρ^i·a_i·eq(bin(p_i), s)` with
//! `a_i = rf[p_i]^-1·2^f` PUBLIC, so the tie's claimed sum is
//! `Σ_i ρ^i·M̃_i(r_v)` — geometric weights, which [`geom_point`] turns into ONE
//! evaluation of the committed column.
//!
//! Layout, slot-major exactly as [`crate::committed_rowscale::concat_message`]:
//!
//! ```text
//!   msg[slot·2^(n_vocab_vars + n_r_vars) + i·2^n_vocab_vars + v]
//!     slot 0            = M[i][v]                     (the mantissas)
//!     slot 1, 2, 3      = 0                           (see the `ponytail:` note)
//!     slot 4 + j        = limb_j(d[i][v]),  j = 0..3  (the argmax differences)
//! ```
//!
//! plus [`crate::committed_rowscale::n_pad_vars`] zero variables on top when the
//! commitment hides. Rows `i ≥ R` are zero, and so are their differences.
//!
//! ponytail: three of the eight slots are zeros — `1 + LIMBS = 5` is not a power
//! of two and a Ligero message is. That is `3/8` of the commit and nothing else
//! (no lookup leaf, no claim, no opening byte). The upgrade is TWO commitments
//! (`N` and `4N`, exact) at the cost of a second batch and a second opening;
//! take it when `head.logit_row.commit` is the thing being cut.
//!
//! # T1 is PROVEN, not asserted
//!
//! On the plaintext arm the verifier decodes every entry of every row and
//! compares (`response_argmax_is`). Under commitment it cannot read one, so the
//! claim becomes a RANGE statement on a virtual column:
//!
//! ```text
//!   d[i][v] = c_i − M[i][v] − [v < t_i] ,    c_i = M[i][t_i] DECLARED, t_i = response[i]
//! ```
//!
//! and `d[i][v] ∈ [0, 2^LOGIT_DIFF_BITS)` for every `(i, v)` IS first-max-wins:
//! `M[i][v] ≤ c_i − [v < t_i]` says strictly-less before `t_i` and
//! less-or-equal after, which is [`crate::resident::head::sound::row_argmax_is`]'s
//! predicate, term for term. `c_i = M[i][t_i]` is pinned by a claim at the
//! BOOLEAN point `[bin(t_i) ‖ bin(i) ‖ slot 0]`, the same move
//! `RowScaleRef::push_at_row` makes for `final_rf[p_i]`.
//!
//! **Why the field cannot be used to cheat the order.** `c_i` is screened as an
//! integer `|c_i| < 2^MAX_LOGIT_BITS = 2^62` in the clear (one scalar per
//! claimed position, the same `decompose_exact_dyadic` screen `decoded_row`
//! runs). A prover who wants a mantissa `m > c_i` to pass must supply
//! `d ≡ c_i − m` with `d ∈ [0, 2^60)`; over the integers that value is negative,
//! so its field representative is `p − (m − c_i) ≥ p − 2^63 ≈ 2^63 − 2^32`,
//! which is not in `[0, 2^60)` — and no limb decomposition of it exists. The
//! bound is what buys this: `2^LOGIT_DIFF_BITS ≤ p − 2^63` is the inequality,
//! and `60 ≤ 62` is the margin it leaves.
//!
//! What the committed arm does NOT reproduce is the plaintext arm's
//! `MAX_LOGIT_BITS` screen on every ENTRY (it screens only the `R` declared
//! maxima). That screen is fail-closed liveness, not soundness — its own doc
//! says so — and the range argument pins every entry to
//! `(−2^60 − 2^62, 2^62]` anyway, which is a window the integer order is the
//! field order on. The ORDER, which is the claim, is established on the nose.
//!
//! # The range argument is the SHARED-α arm, and that is not a choice
//!
//! `4·R·2^n_vocab_vars` leaves is `2^29` at the reference shape
//! (`R = 513 → 1024`, `vocab = 2^17`), so a single α's Schwartz–Zippel bound is
//! `(2^29 + 2^15)/p² = 2^-99.0` — BELOW
//! [`crate::hash_pcs::MIN_SOUNDNESS_BITS`]. That is exactly the defect
//! `wire::VERSION` 25 fixed for the wide exp, so this arm is born on the fixed
//! side of it: [`crate::logup_ftree_verify::verify_ftree_shared_with`] with ONE
//! witness side and [`crate::logup_ftree_verify::SHARED_ALPHA_INSTANCES`]
//! independent α's, which squares the bound to `2^-198.0`. The floor is
//! SCREENED on both sides, so a shape that cannot clear it produces no proof
//! rather than an unverifiable one.
//!
//! Even ONE limb per entry is `2^27` leaves at the reference shape and `2^-101`
//! per α, so no limb width makes the single-α arm safe there. There is nothing
//! to trade.
//!
//! # Fiat–Shamir: the root stands EXACTLY where the rows stood
//!
//! [`crate::resident::head::sound::absorb_output_claim_root`] writes the same
//! domain tag, the same `prompt_len`/`R`, the same response and the same row
//! scales, then the `R` declared maxima and the 32-byte root where
//! `absorb_output_claim` wrote `8·R·vocab` bytes of rows. Same site, same point
//! in the stream. **Flag-off the transcript is byte-identical to v27** — the six
//! `fs_transcript_fingerprint_golden*` do not move, and one that moved would be
//! the defect.
//!
//! # Hiding: iff the WEIGHTS hide, and the bit is DERIVED
//!
//! A logits row is a function of the prompt AND the checkpoint; what it
//! EXTRACTS is the checkpoint. So the commitment hides exactly when the weights
//! do — [`HidingPolicy::weights`](zkml_verifier::sound_inference::HidingPolicy),
//! which the head verifier already holds as `w_unemb_c.hide`, the hiding bit of
//! the very matrix this row publishes equations about. Nothing is read off the
//! wire and nothing off the environment, exactly as
//! [`crate::committed_rowscale`] derives its bit from `x0`.

use ark_ff::{Field, One, Zero};

use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs, MultilinearPcsExt};
use crate::logup_ftree_verify::{
    verify_ftree_shared_with, FTreeSharedTableProof, FTreeSideProof, SharedBlockSides,
    SHARED_ALPHA_INSTANCES,
};
use crate::matmul::EvalClaim;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// The prover's arm under rule LR-1 (spec v1.3.1 10.16): hiding weights force the
/// committed arm. A test override still wins, so a test can build the refused proof.
pub fn prover_arm(weights_hide: bool) -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(v) = CommittedLogitRowOverride::get() {
        return v;
    }
    weights_hide || committed_logit_row_on()
}

/// Env knob: `0` (default, today's plaintext rows) or `1` (committed).
///
/// Same shape as [`crate::committed_rowscale::committed_rowscale_on`] and for
/// the same reason: it is a protocol ARM selector, absorbed nowhere and read by
/// both parties, so a prover and a verifier on different arms produce different
/// proof SHAPES which the arm screen refuses by name. **Panics on anything
/// else**, because silently reading an unknown string as "off" would let a
/// deployment believe the unembedding is closed when it is published.
pub fn committed_logit_row_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(v) = CommittedLogitRowOverride::get() {
        return v;
    }
    // THROUGH THE PROFILE SHIM, not `std::env::var`: this is a bundle flag
    // (`zkml_verifier::profile`), and a reader that goes straight to the
    // environment cannot be reached by a profile.
    match crate::privacy_profile::var("ZKML_COMMITTED_LOGIT_ROW") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => panic!(
                "ZKML_COMMITTED_LOGIT_ROW={other:?} is not a known logit-row commitment arm \
                 (expected 0 or 1)"
            ),
        },
    }
}

// ---------------------------------------------------------------------------
// THE SHAPE
// ---------------------------------------------------------------------------

/// Bits per limb of the argmax difference, and therefore the range table's
/// width: `{0, …, 2^LOGIT_LIMB_BITS − 1}`.
pub const LOGIT_LIMB_BITS: u32 = 15;
/// How many limbs a difference is cut into.
pub const LOGIT_LIMBS: usize = 4;

/// **THE PUBLIC BOUND ON AN ARGMAX DIFFERENCE**, `LOGIT_LIMBS · LOGIT_LIMB_BITS`.
///
/// # Both walls, and the gap between them
///
/// * SOUNDNESS wants it SMALL: a prover cheating the order has to produce
///   `d ≥ p − 2^63 ≈ 2^63 − 2^32` (see the module doc), so any
///   `LOGIT_DIFF_BITS ≤ 62` refuses the wrap. 60 clears it by two binades.
/// * LIVENESS wants it LARGE: the honest `d` is a difference of two decoded
///   logits at `f = x_final_frac + w_unemb_frac`. At the real checkpoint
///   `f ≈ 50` and the mantissa is `≈2^55` (`decoded_row`'s "Why not SEARCH for
///   the frac"), so `d ≲ 2^56` — **four binades of head-room**. At every CPU
///   fixture in this tree the mantissas are under `2^28`.
///
/// A prover whose honest difference exceeds the bound fails LOUDLY in
/// [`limbs_of`] with the offending value, exactly as
/// [`crate::committed_rowscale::range_witness`] does — it does not quietly
/// produce a proof of something weaker.
///
/// **OWED to the box**: like `ROW_SCALE_MAG_BITS`, this is measured on CPU
/// fixtures and derived for the reference run; the real spread at L=16 seq 4096
/// has never been read out.
pub const LOGIT_DIFF_BITS: u32 = LOGIT_LIMB_BITS * LOGIT_LIMBS as u32;

/// Variables of the range table.
pub const fn range_table_vars() -> usize {
    LOGIT_LIMB_BITS as usize
}

/// Domain tag for the range argument. The verifier is HANDED nothing about this
/// table — it is `{0, …, 2^LOGIT_LIMB_BITS − 1}`, fixed by a compiled-in
/// constant — so what binds before α is the constant itself.
pub const LOGIT_RANGE_TAG: &[u8] = b"zkml/logit-row-range/v1";

/// Slot variables: `1` mantissa slot + `LOGIT_LIMBS` limb slots, rounded up.
pub const N_SLOT_VARS: usize = 3;
/// Slot of the mantissa column.
pub const SLOT_MANTISSA: usize = 0;
/// First limb slot. The limbs are the UPPER HALF of the slot cube, so they form
/// a sub-cube and the lookup's witness tie is ONE claim at `[ζ_w ‖ 1]`.
pub const SLOT_LIMB0: usize = 1 << (N_SLOT_VARS - 1);

/// `⌈log2 R⌉`, the variables indexing the claimed positions. `R = 1` gets ONE
/// variable, not zero: a Ligero message is `2^k ≥ 2` and every point in this
/// module is built by concatenation, so a zero-width half would have to be
/// special-cased in six places.
pub fn n_row_idx_vars(r: usize) -> usize {
    r.max(2).next_power_of_two().trailing_zeros() as usize
}

/// The committed message's full arity.
pub fn n_vars(n_vocab_vars: usize, r: usize, n_pad_vars: usize) -> usize {
    n_vocab_vars + n_row_idx_vars(r) + N_SLOT_VARS + n_pad_vars
}

/// **THE SHAPE, ONCE.** Both sides build it from the STATEMENT (`R`, the
/// vocabulary width) and the derived hiding bit — never from the proof.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LogitRowDims {
    pub n_vocab_vars: usize,
    pub n_r_vars: usize,
    pub n_pad_vars: usize,
}

impl LogitRowDims {
    /// From the public shape and the derived hiding bit.
    pub fn new(n_vocab_vars: usize, r: usize, queries: usize, hide: bool) -> Self {
        let n_r_vars = n_row_idx_vars(r);
        LogitRowDims {
            n_vocab_vars,
            n_r_vars,
            // THE SAME derivation the row-scale column uses, asked of the same
            // function: how many zero variables a hiding commitment has to buy
            // before `hiding_is_a_promise_here` holds at the shipped `T`.
            n_pad_vars: crate::committed_rowscale::n_pad_vars(
                n_vocab_vars + n_r_vars + N_SLOT_VARS,
                queries,
                hide,
            ),
        }
    }
    /// Variables below the slot half — `[v ‖ i]`.
    pub fn n_low_vars(&self) -> usize {
        self.n_vocab_vars + self.n_r_vars
    }
    /// Full arity of the committed message.
    pub fn n_vars(&self) -> usize {
        self.n_low_vars() + N_SLOT_VARS + self.n_pad_vars
    }
    /// Arity of the lookup's witness — the limb sub-cube.
    pub fn n_witness_vars(&self) -> usize {
        self.n_low_vars() + N_SLOT_VARS - 1
    }
    /// One slot's stride.
    pub fn slot_len(&self) -> usize {
        1usize << self.n_low_vars()
    }
    /// A claim point in the MANTISSA slot at the low point `low`.
    pub fn point_mantissa(&self, low: &[E]) -> Vec<E> {
        let mut z = low.to_vec();
        z.extend(std::iter::repeat_n(E::zero(), N_SLOT_VARS));
        z.resize(self.n_vars(), E::zero());
        z
    }
    /// A claim point in the LIMB half at the low point `low`, the two free slot
    /// coordinates taken from `y2`.
    pub fn point_limbs(&self, low: &[E], y2: &[E]) -> Vec<E> {
        let mut z = low.to_vec();
        z.extend_from_slice(y2);
        z.push(E::one());
        z.resize(self.n_vars(), E::zero());
        z
    }
    /// The witness-side tie's point: the lookup's own `ζ_w` lives on the limb
    /// sub-cube, so the claim on the commitment is that point with the slot's
    /// high bit set.
    pub fn point_witness(&self, zeta_w: &[E]) -> Vec<E> {
        let mut z = zeta_w.to_vec();
        z.push(E::one());
        z.resize(self.n_vars(), E::zero());
        z
    }
    /// The boolean point of entry `(i, v)` in the mantissa slot — where a
    /// declared maximum is tied.
    pub fn point_entry(&self, i: usize, v: usize) -> Vec<E> {
        let bits = |x: usize, n: usize| {
            (0..n).map(move |j| if (x >> j) & 1 == 1 { E::one() } else { E::zero() })
        };
        let low: Vec<E> =
            bits(v, self.n_vocab_vars).chain(bits(i, self.n_r_vars)).collect();
        self.point_mantissa(&low)
    }
}

// ---------------------------------------------------------------------------
// THE TWO PUBLIC POLYNOMIALS
// ---------------------------------------------------------------------------

/// **GEOMETRIC WEIGHTS ARE AN EVALUATION POINT.**
///
/// `Σ_{i < 2^n} base^i · f(i) = C · f̃(y)` with `C = Π_j (1 + base^(2^j))` and
/// `y_j = base^(2^j) / (1 + base^(2^j))`.
///
/// Per coordinate the weight is `base^(2^j)` when `i_j = 1` and `1` when it is
/// `0`; dividing that two-term factor by its sum turns it into `eq(y_j, i_j)`,
/// and the discarded sums multiply out to `C`. It is
/// [`crate::committed_rowscale::fuse_eq_points`]'s move on a different pair of
/// weights.
///
/// This is what makes the head's ρ-fold ONE claim on the committed column
/// instead of `R`, and the limb reconstruction ONE claim instead of
/// [`LOGIT_LIMBS`].
///
/// `None` iff some `1 + base^(2^j)` vanishes — a refusal, not a fallback. For
/// the squeezed `ρ` that is a `≤ n/|GF(p²)| ≈ 2^-122` event an honest prover
/// never meets; for the compiled-in `2^LOGIT_LIMB_BITS` it is a property of the
/// constant, pinned by `the_limb_weights_are_a_legal_eq_point`.
pub fn geom_point(base: E, n: usize) -> Option<(E, Vec<E>)> {
    let mut prod = E::one();
    let mut y = Vec::with_capacity(n);
    let mut b = base;
    for _ in 0..n {
        let e = b + E::one();
        if e.is_zero() {
            return None;
        }
        prod *= e;
        y.push(b * e.inverse()?);
        b = b * b;
    }
    Some((prod, y))
}

/// The limb reconstruction's weights `2^(LOGIT_LIMB_BITS·j)`, as an evaluation
/// point over the two free slot coordinates.
pub fn limb_point() -> Option<(E, Vec<E>)> {
    let base = crate::resident::reduce::lift(crate::wide::pow2::<B>(LOGIT_LIMB_BITS as i32));
    geom_point(base, N_SLOT_VARS - 1)
}

/// **THE PREFIX INDICATOR'S MLE**: `Σ_{v < t} eq(ζ, v)`, in `O(n)`.
///
/// This is the `[v < t_i]` term of `d` — what makes the predicate FIRST-max-wins
/// rather than any-max-wins — and the verifier computes it for itself from `t`,
/// which is in the statement. `O(2^n_vocab_vars)` would defeat the point of
/// taking the row off the wire.
pub fn prefix_lt_mle(zeta: &[E], t: usize) -> E {
    let mut acc = E::zero();
    let mut suffix = E::one();
    for j in (0..zeta.len()).rev() {
        let z = zeta[j];
        if (t >> j) & 1 == 1 {
            acc += suffix * (E::one() - z);
            suffix *= z;
        } else {
            suffix *= E::one() - z;
        }
    }
    acc
}

/// `Σ_i eq(ζ_i, i)·c_i` — the declared maxima's MLE over the row axis, and
/// `Σ_i eq(ζ_i, i)·lt_{t_i}(ζ_v)` — the prefix indicator's. Both PUBLIC, both
/// `O(R · n_vocab_vars)`, and both are what the reconstruction check at `ξ`
/// subtracts.
pub fn public_diff_terms(zeta: &[E], max: &[B], response: &[usize], d: LogitRowDims) -> (E, E) {
    let (zv, zi) = zeta.split_at(d.n_vocab_vars);
    let eq_i = crate::goldilocks::eq_weights(zi);
    let mut c_at = E::zero();
    let mut lt_at = E::zero();
    for (i, (&c, &t)) in max.iter().zip(response).enumerate() {
        c_at += eq_i[i] * crate::resident::reduce::lift(c);
        lt_at += eq_i[i] * prefix_lt_mle(zv, t);
    }
    (c_at, lt_at)
}

// ---------------------------------------------------------------------------
// THE PROVER'S MESSAGE
// ---------------------------------------------------------------------------

/// The `LOGIT_LIMBS` limbs of one difference, or a LOUD failure.
///
/// `d < 0` is a FORGERY — the caller claimed a token that is not the row's
/// argmax — and it must stay expressible, or the negative gates cannot show the
/// verifier refusing it (the same reason `prove_resident_head_sound` takes the
/// output claim as a parameter). It produces the low `LOGIT_DIFF_BITS` of the
/// value, which is not a decomposition of the field element the verifier
/// reconstructs, so the check at `ξ` refuses it.
///
/// `d ≥ 2^LOGIT_DIFF_BITS` is an HONEST OVERFLOW — a real logit spread past the
/// bound — and it PANICS with the value, because the honest prover has no
/// multiplicity to build and a silent fallback would be a proof of something
/// weaker. See [`LOGIT_DIFF_BITS`].
pub fn limbs_of(d: i128) -> [u64; LOGIT_LIMBS] {
    let bound = 1i128 << LOGIT_DIFF_BITS;
    assert!(
        d < bound,
        "an argmax difference of {d} is past the public bound 2^{LOGIT_DIFF_BITS} — the \
         honest spread of one decoded logits row is `2·2^mantissa_bits` and the reference \
         checkpoint's is ≈2^56, so this is either a mis-derived `w_unemb_frac` or a row the \
         plaintext arm would also have refused. See committed_logit_row::LOGIT_DIFF_BITS and \
         raise it there if a real site needs it."
    );
    let u = d.rem_euclid(bound) as u64;
    std::array::from_fn(|j| (u >> (LOGIT_LIMB_BITS * j as u32)) & ((1u64 << LOGIT_LIMB_BITS) - 1))
}

/// A signed mantissa as a field element.
fn signed(m: i128) -> B {
    if m < 0 {
        -B::from((-m) as u64)
    } else {
        B::from(m as u64)
    }
}

/// **THE COMMITTED MESSAGE, AND THE `R` DECLARED MAXIMA.**
///
/// `rows` is the `R · 2^n_vocab_vars` RAW logits rows in claim order (what the
/// plaintext arm puts on the wire), `rf_out[i]` the row scale claim `i` is
/// stated in, `frac` the derived `x_final_frac + w_unemb_frac`.
///
/// `None` if some row does not decode at `frac` — the same refusal
/// [`crate::resident::head::sound::decoded_row`] makes, and a PROVER-side bug
/// rather than a forgery.
pub fn concat_message(
    rows: &[B],
    rf_out: &[B],
    frac: u32,
    response: &[usize],
    d: LogitRowDims,
) -> Option<(Vec<B>, Vec<B>)> {
    let vocab = 1usize << d.n_vocab_vars;
    let r = response.len();
    if rows.len() != r * vocab || rf_out.len() != r {
        return None;
    }
    let n = d.slot_len();
    let mut msg = vec![B::zero(); n << (N_SLOT_VARS + d.n_pad_vars)];
    let mut max = Vec::with_capacity(r);
    for (i, (&t, &rf)) in response.iter().zip(rf_out).enumerate() {
        let m = crate::resident::head::sound::decoded_row(
            &rows[i * vocab..(i + 1) * vocab],
            rf,
            frac,
        )?;
        let c = *m.get(t)?;
        max.push(signed(c));
        for (v, &x) in m.iter().enumerate() {
            let at = i * vocab + v;
            msg[at] = signed(x);
            let limbs = limbs_of(c - x - i128::from(v < t));
            for (j, &l) in limbs.iter().enumerate() {
                msg[(SLOT_LIMB0 + j) * n + at] = B::from(l);
            }
        }
    }
    Some((msg, max))
}

/// The lookup's witness: the limb sub-cube, lifted. A borrow of the message
/// rather than a rebuild — the limbs ARE the committed column here, and the
/// virtual seam's "public affine map" is the identity.
pub fn range_witness(msg: &[B], d: LogitRowDims) -> Vec<E> {
    let n = d.slot_len();
    msg[SLOT_LIMB0 * n..(SLOT_LIMB0 + LOGIT_LIMBS) * n]
        .iter()
        .map(|&x| crate::resident::reduce::lift(x))
        .collect()
}

/// The public range table `{0, …, 2^LOGIT_LIMB_BITS − 1}`, lifted. Only the
/// PROVER builds it; the verifier evaluates its MLE in `O(n_t)` through
/// [`crate::committed_rowscale::identity_mle`], which is the same closed form
/// and the same table family.
pub fn range_table() -> Vec<E> {
    (0..1u64 << range_table_vars())
        .map(|j| crate::resident::reduce::lift(B::from(j)))
        .collect()
}

/// The arm's soundness floor, screened on BOTH sides
/// (`fix-one-grep-for-siblings`): the shared-α bound over this shape's witness
/// and table, against [`crate::hash_pcs::MIN_SOUNDNESS_BITS`]. Public-shape
/// arithmetic, identical for prover and verifier.
pub fn soundness_bits(d: LogitRowDims) -> f64 {
    crate::logup_ftree_verify::shared_alpha_soundness_bits(
        &[d.n_witness_vars()],
        range_table_vars(),
    )
}

/// Does this shape clear the floor?
pub fn shape_clears_the_floor(d: LogitRowDims) -> bool {
    soundness_bits(d) >= crate::hash_pcs::MIN_SOUNDNESS_BITS
}

// ---------------------------------------------------------------------------
// THE PROOF, AND THE VERIFIER
// ---------------------------------------------------------------------------

/// **THE COMMITTED LOGIT ROWS**, everything the plaintext rows are replaced by.
pub struct CommittedLogitRowProof {
    /// The commitment over the mantissas and the argmax limbs. Absorbed where
    /// the rows were; the HIDING BIT IS NOT ON THIS WIRE and the auditor
    /// rebuilds it from `w_unemb_c.hide`.
    pub root: zkml_verifier::Root,
    /// `c_i = M[i][response[i]]`, the claimed MAXIMUM mantissa at each claimed
    /// position — `R` scalars, absorbed with the claim and each TIED to the
    /// commitment at its boolean entry.
    ///
    /// **It is an `R`-scalar residual of the channel, and it is stated as one.**
    /// One linear functional of `W_unemb` per claimed position, against the
    /// `R·vocab` the plaintext rows were: the extraction goes from
    /// `⌈d_model/R⌉` proofs to `⌈d_model·vocab/(R + 2·n_model_vars + 3)⌉`.
    pub max: Vec<B>,
    /// `M̃(r_v ‖ y_ρ)` — the ρ-fold of the rows at the vocabulary challenge, as
    /// ONE evaluation of the committed column. The tie's claimed sum is
    /// `C_ρ ·` this, and this is pinned by the batch and the opening.
    pub rho_at: E,
    /// `M̃(ξ)` — the mantissa half of the limb reconstruction at the squeezed
    /// point. The limb half is DERIVED from it and the public terms, so only one
    /// of the two is declared.
    pub xi_at: E,
    /// The lookup's witness side, one per independent α.
    pub sides: [FTreeSideProof; SHARED_ALPHA_INSTANCES],
    /// …and the table half it shares.
    pub shared: FTreeSharedTableProof,
    /// `R + 4` claims on one commitment, reduced to one point.
    pub batch: crate::resident::reduce::BatchClaimsProof,
    /// ONE opening. `k = 1`, so the hiding pad is nowhere near
    /// [`crate::hash_pcs::K_MAX_OPENINGS`].
    pub open: crate::hash_pcs::LigeroProofExt,
}

/// **THE ARGMAX RANGE ARGUMENT AND THE ONE OPENING**, run at the END of the
/// head by both sides.
///
/// `claims` already holds the `R` boolean maximum claims and the ρ-fold claim
/// the head raised earlier; this adds the two reconstruction claims and the
/// [`SHARED_ALPHA_INSTANCES`] witness ties, then discharges the lot.
///
/// Order is the protocol, and it is the row-scale arm's: squeeze `ξ` (after
/// every root the head absorbs, so nothing the verifier is handed is used
/// before it is bound), check the reconstruction, run the lookup, then the batch
/// and the opening.
#[allow(clippy::too_many_arguments)]
pub fn verify_committed_logit_rows(
    pcs: &LigeroPcs,
    c: &LigeroCommitment,
    d: LogitRowDims,
    response: &[usize],
    proof: &CommittedLogitRowProof,
    mut claims: Vec<EvalClaim<E>>,
    t: &mut Transcript,
) -> Option<()> {
    if proof.max.len() != response.len() || !shape_clears_the_floor(d) {
        return None;
    }
    // ---- THE RECONSTRUCTION, at a point neither side chose ----------------
    let xi: Vec<E> = (0..d.n_low_vars())
        .map(|_| crate::goldilocks::challenge_goldilocks2(t))
        .collect();
    let (c_at, lt_at) = public_diff_terms(&xi, &proof.max, response, d);
    // `d̃(ξ) = C̃(ξ) − M̃(ξ) − L̃T(ξ)` on one side and `C₂·limb̃(ξ ‖ y₂)` on the
    // other. Two claims on the same commitment, ONE of which is declared — the
    // other is what the identity DERIVES, which is why a prover cannot pick
    // both.
    let (c2, y2) = limb_point()?;
    let limb_at = (c_at - proof.xi_at - lt_at) * c2.inverse()?;
    claims.push(EvalClaim { point: d.point_mantissa(&xi), value: proof.xi_at });
    claims.push(EvalClaim { point: d.point_limbs(&xi, &y2), value: limb_at });

    // ---- THE RANGE LOOKUP, SHARED-α ---------------------------------------
    let ties = verify_ftree_shared_with(
        range_table_vars(),
        &[d.n_witness_vars()],
        &[SharedBlockSides(std::array::from_fn(|k| &proof.sides[k]))],
        &proof.shared,
        pcs,
        t,
        // **THE MULTIPLICITY COLUMN HIDES IFF THE ROWS DO.** It counts how often
        // each 15-bit limb value occurs across the `R` claimed rows — a coarser
        // function of exactly the logits the commitment hides, so the same class
        // and the same derived bit. `c.hide` is the auditor's own derivation
        // from `w_unemb_c`, never read off the proof.
        crate::logup_ftree_verify::multiplicity_hides(range_table_vars(), pcs.queries, c.hide),
        Some(crate::skel::v4port::Site::LimbMult),
        |t| {
            t.absorb_bytes(LOGIT_RANGE_TAG);
            t.absorb_u64s(&[LOGIT_LIMB_BITS as u64]);
        },
        |zeta_t, want, _| want == crate::committed_rowscale::identity_mle(zeta_t),
    )
    .or_else(|| crate::skel::v4port::named("logit row: the limb range FT refused"))?;
    for (zeta_w, w_at) in ties.first()?.iter() {
        claims.push(EvalClaim { point: d.point_witness(zeta_w), value: *w_at });
    }
    if claims.len() != response.len() + 3 + SHARED_ALPHA_INSTANCES {
        return None;
    }

    // ---- ONE BATCH, ONE OPENING -------------------------------------------
    let saved_layer = crate::skel::v4port::take_layer();
    let joined = crate::resident::reduce::verify_batch_claims_at("logit_row_batch", d.n_vars(), &claims, t, &proof.batch);
    crate::skel::v4port::restore_layer(saved_layer);
    let joined = joined.or_else(|| crate::skel::v4port::named("logit row: the claim batch refused"))?;
    use crate::skel::v4port::{open_joined, Joined};
    open_joined(pcs, Joined::LogitRow, c, &joined.point, joined.value, &proof.open, d.n_vars(), t).then_some(())
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static ARM_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`committed_logit_row_on`]. RAII, and
/// thread-local rather than the environment for the reason
/// `CommittedRowscaleOverride` documents.
#[cfg(any(test, feature = "test-support"))]
pub struct CommittedLogitRowOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedLogitRowOverride {
    pub fn on(v: bool) -> Self {
        Self(ARM_OVERRIDE.with(|c| c.replace(Some(v))))
    }
    pub fn get() -> Option<bool> {
        ARM_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedLogitRowOverride {
    fn drop(&mut self) {
        ARM_OVERRIDE.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sumcheck_ext::eval_ext_mle;

    fn pt(seed: u64, n: usize) -> Vec<E> {
        (0..n)
            .map(|j| crate::goldilocks::ext_from_coords(core::array::from_fn(|c| [B::from(seed * 7 + j as u64 + 1), B::from(seed + 3 * j as u64 + 2), B::from(91u64)][c])))
            .collect()
    }

    /// **THE IDENTITY THE ρ-FOLD AND THE LIMB RECONSTRUCTION BOTH REST ON.**
    /// Geometric weights over a boolean cube are an evaluation point, up to a
    /// public constant. Checked against the O(2ⁿ) sum it replaces.
    #[test]
    fn geometric_weights_are_one_evaluation_point() {
        for n in 1..=5usize {
            let f: Vec<E> = (0..1usize << n).map(|i| pt(i as u64 + 3, 1)[0]).collect();
            for base in [pt(11, 1)[0], crate::resident::reduce::lift(B::from(32768u64))] {
                let (c, y) = geom_point(base, n).expect("a non-degenerate base");
                let mut want = E::zero();
                let mut w = E::one();
                for &x in &f {
                    want += w * x;
                    w *= base;
                }
                assert_eq!(want, c * eval_ext_mle(&f, &y), "n = {n}");
            }
        }
    }

    /// The compiled-in limb weights are a LEGAL eq point — `1 + 2^(15·2^j)`
    /// never vanishes in `GF(p²)`. A property of the constant, so it is pinned
    /// rather than argued.
    #[test]
    fn the_limb_weights_are_a_legal_eq_point() {
        let (c, y) = limb_point().expect("2^15 is a legal geometric base");
        assert_eq!(y.len(), N_SLOT_VARS - 1);
        assert!(!c.is_zero());
        // …and it really is the reconstruction: `Σ_j 2^(15j)·f(j) = C·f̃(y)`.
        let f: Vec<E> = (0..LOGIT_LIMBS).map(|j| pt(j as u64 + 1, 1)[0]).collect();
        let mut want = E::zero();
        for (j, &x) in f.iter().enumerate() {
            want += crate::resident::reduce::lift(crate::wide::pow2::<B>(
                (LOGIT_LIMB_BITS * j as u32) as i32,
            )) * x;
        }
        assert_eq!(want, c * eval_ext_mle(&f, &y));
    }

    /// `Σ_{v<t} eq(ζ,v)`, against the O(2ⁿ) sum. This is the term that makes the
    /// predicate FIRST-max-wins, and an off-by-one in it is an argmax argument
    /// that accepts the wrong index on a tie.
    #[test]
    fn the_prefix_indicator_is_the_sum_it_replaces() {
        for n in 1..=5usize {
            let z = pt(23, n);
            let eq = crate::goldilocks::eq_weights(&z);
            for t in 0..1usize << n {
                let want: E = eq[..t].iter().copied().sum();
                assert_eq!(prefix_lt_mle(&z, t), want, "n = {n}, t = {t}");
            }
        }
    }

    /// The message places the mantissas and the limbs where the claim points say
    /// they are, and the limbs really do reconstruct the difference.
    #[test]
    fn the_message_reconstructs_every_difference() {
        let d = LogitRowDims { n_vocab_vars: 3, n_r_vars: 2, n_pad_vars: 0 };
        let (vocab, r) = (8usize, 3usize);
        // rows = rf_i · mantissa, so the decode is exact at frac 0.
        let rf: Vec<B> = (0..r).map(|i| crate::wide::pow2::<B>(-(i as i32) - 1)).collect();
        let mant: Vec<i128> =
            (0..r * vocab).map(|k| (k as i128 * 37 % 91) - 45).collect();
        let rows: Vec<B> =
            (0..r * vocab).map(|k| signed(mant[k]) * rf[k / vocab]).collect();
        let response: Vec<usize> = (0..r)
            .map(|i| {
                (0..vocab)
                    .max_by_key(|&v| (mant[i * vocab + v], std::cmp::Reverse(v)))
                    .unwrap()
            })
            .collect();
        let (msg, max) = concat_message(&rows, &rf, 0, &response, d).expect("well-shaped");
        assert_eq!(msg.len(), 1 << d.n_vars());
        let n = d.slot_len();
        for i in 0..r {
            assert_eq!(max[i], signed(mant[i * vocab + response[i]]));
            for v in 0..vocab {
                let at = i * vocab + v;
                assert_eq!(msg[at], signed(mant[at]), "mantissa slot {i},{v}");
                let mut acc = 0i128;
                for j in 0..LOGIT_LIMBS {
                    let (_, l) = crate::wide::decompose_exact_dyadic::<B>(
                        msg[(SLOT_LIMB0 + j) * n + at],
                        0,
                        64,
                    )
                    .expect("a limb is a small non-negative integer");
                    assert!(l < 1 << LOGIT_LIMB_BITS, "limb {j} in range");
                    acc += (l as i128) << (LOGIT_LIMB_BITS * j as u32);
                }
                let want = mant[i * vocab + response[i]] - mant[at] - i128::from(v < response[i]);
                assert_eq!(acc, want, "the limbs must reconstruct d at {i},{v}");
                assert!(acc >= 0, "an honest argmax has no negative difference");
            }
        }
        // the three unused slots are ZERO and nothing reads them
        assert!(msg[n..SLOT_LIMB0 * n].iter().all(|x| x.is_zero()));
    }

    /// **AN HONEST PROVER PAST THE BOUND FAILS LOUDLY**, with the value, and does
    /// not quietly produce a proof of something weaker — `ROW_SCALE_MAG_BITS`'s
    /// rule, applied to the second bound this repo compiles in.
    #[test]
    #[should_panic(expected = "past the public bound 2^60")]
    fn a_difference_one_binade_over_the_bound_fails_LOUDLY() {
        let _ = limbs_of(1i128 << LOGIT_DIFF_BITS);
    }

    /// …and the CONTROL, at both ends: the largest admissible difference
    /// decomposes, and a NEGATIVE one (the forgery) stays expressible so the
    /// negative gates can watch the verifier refuse it.
    #[test]
    fn the_bound_is_attained_and_a_forgery_is_still_expressible() {
        let top = limbs_of((1i128 << LOGIT_DIFF_BITS) - 1);
        assert!(top.iter().all(|&l| l == (1 << LOGIT_LIMB_BITS) - 1));
        let neg = limbs_of(-1);
        assert!(neg.iter().all(|&l| l < 1 << LOGIT_LIMB_BITS), "still limbs, just not d's");
    }

    /// **THE FLOOR IS A GATE, NOT A PARAGRAPH.** The reference shape needs the
    /// shared-α arm; a single α would be below `MIN_SOUNDNESS_BITS` there, which
    /// is the defect `wire::VERSION` 25 fixed for the wide exp.
    #[test]
    fn the_reference_shape_clears_the_floor_only_because_alpha_is_shared() {
        // R = 513 claimed positions at the reference vocabulary.
        let d = LogitRowDims { n_vocab_vars: 17, n_r_vars: n_row_idx_vars(513), n_pad_vars: 0 };
        assert_eq!(d.n_witness_vars(), 17 + 10 + 2);
        assert!(shape_clears_the_floor(d), "{} bits", soundness_bits(d));
        assert!(soundness_bits(d) > 190.0, "two independent α square the bound");
        // the ONE-α bound at the same shape, from the same arithmetic
        let one = crate::logup_ftree_verify::shared_alpha_soundness_bits(
            &[d.n_witness_vars()],
            range_table_vars(),
        ) / SHARED_ALPHA_INSTANCES as f64;
        assert!(
            one < crate::hash_pcs::MIN_SOUNDNESS_BITS,
            "a single α is {one:.1} bits at the reference shape — if this ever passes, the \
             shared arm is no longer load-bearing and the doc has to say why"
        );
    }
}
