//! **THE ROW SCALES, COMMITTED.** `ZKML_COMMITTED_ROWSCALE`, class S, default 0.
//!
//! # The channel this closes
//!
//! `ModelSoundProof::attn_r` / `mlp_rf` / `final_rf` publish `(2L+1)·S` RMSNorm
//! row scales in PLAINTEXT — **1.031 MiB/proof at the reference shape**
//! (`zkml-reduction/src/resident/model/sound.rs:336`). Layer 0's are
//! `r_i = round(2^k / rms(E[ids[i]])) | 1`: a function of the token at position
//! `i` ALONE, reproducible bit-exactly from the public embedding table. That is
//! channel (a) of `src/activation_leak.rs` — an exact, free,
//! per-position BUCKET oracle worth `t + log2(R−1)` bits, MEASURED surviving all
//! six committed arms AND `ZKML_HIDE=x0,weights`
//! (`zkml_proto::activation_leak::tests::prompt_recovery_a_the_row_scales_survive_every_arm_and_hiding`).
//! Deeper layers' scales are the same function of the whole causal PREFIX, i.e.
//! an exact prefix fingerprint. **No flag in this tree emptied any of them.**
//! This is that flag.
//!
//! # The shape: ONE commitment, ONE opening
//!
//! All `2L+1` vectors are concatenated into ONE message, slot-major:
//!
//! ```text
//!   msg[slot · 2^n_row_vars + i] = scale_slot[i]
//!   slot 0        = final_rf
//!   slot 1 + 2·l  = attn_r[l]
//!   slot 2 + 2·l  = mlp_rf[l]
//! ```
//!
//! padded with zeros to `2^(n_row_vars + n_slot_vars)`. The low variables index
//! the ROW, the high ones the SLOT — this repo's row-major MLE convention
//! (`rowscale_certify::row_selector_eval`'s doc).
//!
//! **Why one commitment and not one per vector.** Two independent reasons, and
//! they point the same way:
//!
//! * `hash_pcs::lc_split` has NO legal split below `n_vars = 13` at the shipped
//!   `T = 342`, so a per-vector commitment at `n_s_vars = 12` would have its
//!   hiding pad CAPPED and the hiding promise would lapse — the exact condition
//!   `the_hiding_pad_is_never_capped_at_a_shipped_width` exists to keep out of
//!   the shipped widths. The concatenation is `n_s_vars + n_slot_vars` = 18 at
//!   the reference shape, comfortably above.
//! * `2L+1 = 33` openings is `33 × ~370 kB ≈ 12 MB`, an order of magnitude WORSE
//!   on the wire than the plaintext it replaces — and `k = 33` blows
//!   [`K_MAX_OPENINGS`](crate::hash_pcs::K_MAX_OPENINGS) = 6, so the pad would
//!   stop masking the queried columns and the Ligero column-extraction channel
//!   would recover the very vectors this flag hides.
//!
//! **Why ONE opening is enough for `2L+1` claim points.** Each site raises a
//! claim on the concatenation at `[z ‖ bin(slot)]`, a full point of the same
//! arity; [`crate::resident::reduce::verify_batch_claims`] is exactly the
//! multi-point-to-one-point reduction for that, and it already exists. The
//! discharge is one `BatchClaimsProof` (`n_vars` rounds) plus one
//! `LigeroProofExt`.
//!
//! # Why a site needs no extra proof bytes
//!
//! `verify_rowscale_reduce` reads the vector for exactly two things: the
//! Fiat–Shamir absorb, and the final evaluation
//!
//! ```text
//!   u_final = Σ_i eq(r_r, i)·eq(r_r2, i)·scale[i]
//! ```
//!
//! and that weight FACTORS. For boolean `i`, `eq(a,i)·eq(b,i) = Π_j (c_j i_j +
//! d_j (1−i_j))` with `c_j = a_j b_j`, `d_j = (1−a_j)(1−b_j)`; dividing each
//! factor by `e_j = c_j + d_j` turns it into `eq(z, i)` with `z_j = c_j/e_j`.
//! Hence `u_final = C · scalẽ(z)` with `C = Π_j e_j` — [`fuse_eq_points`]. So
//! the site's ALREADY-SHIPPED `u_final` IS the claim; the committed arm adds
//! nothing per site, only the one batch and the one opening per proof.
//!
//! A vanishing `e_j` is a refusal, not a fallback: it happens with probability
//! `≤ n_vars/|GF(p²)| ≈ 2^-122` over the challenges and an honest prover never
//! meets it.
//!
//! # Fiat–Shamir: the root stands EXACTLY where the vector stood
//!
//! [`absorb_row_scale_root`] writes `ROWSCALE_TAG`, the same length framing, and
//! then the 32-byte root where `absorb_row_scales` wrote `8·len` bytes of
//! vector. Same site, same point in the stream, same order. **Flag-off the
//! transcript is byte-identical to v17** — the six `fs_transcript_fingerprint_golden*`
//! do not move, and a golden that MOVED would be the defect. Flag-on the
//! transcript differs from flag-off at exactly those `2L+1` absorbs and nowhere
//! else: root-for-vector, plus the one batch and the one opening at the end.
//!
//! # Hiding: iff `x0` hides, and the bit is DERIVED
//!
//! The row scales are a function of the PROMPT, so for a private prompt they
//! must be hiding; for closed weights + a PUBLIC prompt they need not be — the
//! auditor already holds the prompt and can recompute layer 0's scales itself.
//! That is exactly [`HidingPolicy::X0`](zkml_verifier::sound_inference::HidingPolicy),
//! so the commitment's `hide` bit is taken from the `x0` commitment the auditor
//! ALREADY built from `SoundInferenceStatement::hiding`
//! (`verifier_boundary::verify_sound_inference_layers`). Nothing new is read off
//! the wire and nothing is read off the environment: the auditor DERIVES the pad
//! width, which is the whole point of the per-commitment bit
//! (`LigeroCommitment`'s doc, "Auditor — … the bit is DERIVED from the
//! statement").
//!
//! The commitment is opened exactly ONCE per proof, so `k = 1` and the pad is
//! never near its budget.
//!
//! # The STRUCTURAL screen, re-expressed as a lookup (wire v21)
//!
//! `row_scales_are_positive_dyadics` (zero / negative / non-dyadic) and
//! `scale::leaf_frac` are both O(2ⁿ) reads of the plaintext vector, and neither
//! survives commitment. From wire v18 to v20 that was a NAMED SOUNDNESS
//! REGRESSION: a v20 verifier accepts a committed ZERO row scale, which deletes
//! one token row's normalization. It is closed here.
//!
//! * The committed column is the INTEGER MANTISSA `u = r·2^k_slot`, not `r`
//!   ([`concat_message`]), and **every entry of it is looked up in the public
//!   table `{0, …, 2^(ROW_SCALE_MAG_BITS−1)−1}` under the affine map
//!   `w = (u−1)/2`** ([`verify_rowscale_range`]) through the same
//!   `logup_ftree_verify::verify_ftree_virtual_with` seam the cast, the requant
//!   and the private-prompt membership argument use. That establishes positive,
//!   non-zero, integral, odd and bounded — see [`verify_rowscale_range`] for what
//!   each clause buys. The tree's witness-side tie is ONE extra claim on the
//!   commitment, folded into the batch that already existed, so the arm still
//!   costs ONE commitment and ONE opening.
//! * the leaf exponent travels as a DECLARED public scalar per slot
//!   (`ModelSoundProof::rowscale_fracs`), consumed by the `attn.n1` /
//!   `mlp.normed` EQUALITY rows of `validate_exponent_rows` exactly as
//!   `leaf_frac(vector)` was, and absorbed with the rest of the ledger before
//!   the first challenge. **The oddness clause is what pins it**: `leaf_frac` is
//!   the frac at which the mantissas have no common factor of two, so an all-odd
//!   committed column at a declared `k` IS a column at its own `leaf_frac`, and a
//!   declaration off by `d` in either direction is refused by the lookup.
//!
//! What the arm is still SILENT about is what the plaintext arm was silent about
//! too: that `r` is `1/√(mean x²)`. That is `crate::rowscale_certify`, which this
//! arm refuses by name for an unrelated (privacy) reason.
//!
//! # `ZKML_ROWSCALE_CERT` is REFUSED with this flag, by name
//!
//! The certificate CERTIFIES the diagonal by REVEALING `sum_sq[i] = Σ_c x[i][c]²`
//! at 8 B/row (`rowscale_certify.rs:26-30`) — the UNROUNDED version of the same
//! per-token function, MEASURED at 120 distinct values over the same 128 vocab
//! rows where the rounded scale has 13. Committing `r` while publishing `sum_sq`
//! closes nothing and would be a privacy claim this tree could not honour.
//! Making `sum_sq` non-revealing is a second commitment plus a second degree-3
//! tie at every site — strictly more work than this arm — so the combination is
//! refused instead, in [`committed_rowscale_on`], by name.

use std::cell::RefCell;

use ark_ff::{Field, One, Zero};

use crate::goldilocks::Goldilocks;
use crate::hash_pcs::{LigeroCommitment, LigeroPcs};
use crate::logup_ftree_verify::{verify_ftree_virtual_with, FTreeVirtualProof};
use crate::matmul::EvalClaim;
use crate::transcript::Transcript;

type B = Goldilocks;
type E = crate::goldilocks::Ext;

/// Env knob: `0` (default, today's plaintext row scales) or `1` (committed).
///
/// Same shape as [`crate::rowscale_certify::rowscale_cert_version`] and
/// `cast::committed_cast_version`, and for the same reason: it is a protocol
/// ARM selector, absorbed nowhere and read by both parties, so a prover and a
/// verifier on different arms produce different proof SHAPES which the arm
/// screen refuses by name. **Panics on anything else**, because silently reading
/// an unknown string as "off" would let a deployment believe the prompt channel
/// is closed when it is open.
///
/// **Panics on `ZKML_ROWSCALE_CERT >= 1` as well** — see the module doc.
pub fn committed_rowscale_on() -> bool {
    #[cfg(any(test, feature = "test-support"))]
    if let Some(v) = CommittedRowscaleOverride::get() {
        return v && refuse_cert_with_commitment(v);
    }
    // THROUGH THE PROFILE SHIM, not `std::env::var`: this is a bundle flag
    // (`zkml_verifier::profile`), and a reader that goes straight to the
    // environment cannot be reached by a profile. No-op while the bundle line is
    // commented out; the point is that the uncomment is then all it takes.
    let on = match crate::privacy_profile::var("ZKML_COMMITTED_ROWSCALE") {
        Err(_) => false,
        Ok(v) => match v.trim() {
            "" | "0" => false,
            "1" => true,
            other => panic!(
                "ZKML_COMMITTED_ROWSCALE={other:?} is not a known row-scale commitment arm \
                 (expected 0 or 1)"
            ),
        },
    };
    on && refuse_cert_with_commitment(on)
}

/// The named refusal of the one combination this arm cannot honour. Returns
/// `true` (so the caller can `&&` it) or panics.
fn refuse_cert_with_commitment(on: bool) -> bool {
    assert!(
        !(on && crate::rowscale_certify::rowscale_cert_version() >= 1),
        "ZKML_COMMITTED_ROWSCALE=1 is REFUSED together with ZKML_ROWSCALE_CERT=1: the \
         certificate's `sum_sq` reveal (8 B/row, rowscale_certify.rs:26-30) is a FINER \
         plaintext function of the same token rows than the row scale it certifies — \
         committing `r` while publishing `sum_sq` closes nothing. Run one or the other."
    );
    true
}

/// Domain tag reused from [`crate::resident::reduce::ROWSCALE_TAG`] on purpose:
/// the root stands in the vector's place at the same site, and a second tag
/// would make the two absorbs look like two different protocol events when they
/// are one event with two representations.
pub use crate::resident::reduce::ROWSCALE_TAG;

/// [`crate::resident::reduce::absorb_row_scales`] with the COMMITMENT ROOT in the
/// vector's place. Same tag, same length framing, same point in the stream.
pub fn absorb_row_scale_root(t: &mut Transcript, rows: usize, c: &LigeroCommitment) {
    t.absorb_bytes(ROWSCALE_TAG);
    t.absorb_u64s(&[rows as u64]);
    t.absorb_bytes(&c.root);
}

/// The verifier's S1 absorb: no root bytes at version 4 (E-18 form C).
pub fn absorb_row_scale_link(t: &mut Transcript, rows: usize, c: &LigeroCommitment) {
    if crate::skel::v4port::active() {
        t.absorb_bytes(ROWSCALE_TAG);
        t.absorb_u64s(&[rows as u64]);
    } else {
        absorb_row_scale_root(t, rows, c);
    }
}

/// Slot of `final_rf` in the concatenation.
pub const SLOT_FINAL: usize = 0;
/// Slot of `attn_r[l]`.
pub fn slot_attn(l: usize) -> usize {
    1 + 2 * l
}
/// Slot of `mlp_rf[l]`. Adjacent to the attention slot so that
/// `resident::layer_sound::verify_layer_sound` can DERIVE it from the attention
/// one it was handed, instead of threading a layer index through every half.
pub fn slot_mlp(l: usize) -> usize {
    2 + 2 * l
}
/// Number of slots the concatenation holds: `2L+1`, before padding.
pub fn n_slots(n_layers: usize) -> usize {
    2 * n_layers + 1
}
/// Variables indexing the slot half: `ceil(log2(2L+1))`.
pub fn n_slot_vars(n_layers: usize) -> usize {
    n_slots(n_layers).next_power_of_two().trailing_zeros() as usize
}

/// **HOW MANY ZERO VARIABLES A HIDING COMMITMENT HAS TO BUY**, derived.
///
/// `hash_pcs::lc_split` has NO legal split below a certain width at the shipped
/// `T` — `hiding_is_a_promise_here` refuses the opening outright there, because
/// `hiding_pad_len`'s `m_cols/2` cap truncates the pad below `K·T` and the
/// commitment would mask fewer openings than it is allowed to serve. At the
/// REFERENCE shape the concatenation is `n_s_vars + n_slot_vars = 12 + 6 = 18`
/// and the question does not arise; at a gate fixture (`S = 64`, `L = 1`) it is
/// 8 and it does.
///
/// The restriction of a multilinear extension to `x_j = 0` is the extension of
/// the restriction, so appending `k` zero coordinates to every claim point names
/// the original message whatever the upper half holds — and it costs nothing but
/// the commit. (Since wire v21 the upper half holds ONES, not zeros: every entry
/// of the committed column is range-checked and `0` is not an odd integer in
/// `[1, 2^ROW_SCALE_MAG_BITS)`. Nothing above depends on the filler.) The width is DERIVED from
/// `(base, T, hide)` — all public, all held by both parties — by asking
/// `hiding_is_a_promise_here` itself rather than by spelling a constant that
/// would go stale the next time `T` moves.
///
/// Zero when the commitment does not hide: an open commitment keeps whatever
/// width the shape gives it, exactly as every other open commitment does.
pub fn n_pad_vars(base: usize, queries: usize, hide: bool) -> usize {
    if !hide {
        return 0;
    }
    (base..=zkml_verifier::sound_inference::MAX_LOG2_DIM)
        .find(|&nv| crate::hash_pcs::hiding_is_a_promise_here(nv, queries, true))
        .map_or(0, |nv| nv - base)
}

/// **THE COMMITTED COLUMN IS `u`, NOT `r`** — the INTEGER MANTISSAS.
///
/// `msg[slot·2^n_row_vars + i] = r_slot[i] · 2^(k_slot)` with
/// `k_slot = scale::leaf_frac(r_slot)`, returned alongside as
/// [`ModelSoundProof::rowscale_fracs`](crate::resident::model::sound::ModelSoundProof::rowscale_fracs).
/// Every consumer of a row scale then reads `u · 2^-k_slot`, a PUBLIC rescaling
/// of an opened value ([`RowScaleRef::push`]), so the site arithmetic is
/// unchanged and the model does not move.
///
/// **Why `u` and not `r`.** The range argument
/// ([`verify_rowscale_range`]) has to tie its witness to this commitment's own
/// opening, and a fraction tree's witness must be a PUBLIC LINEAR map of a
/// committed column for that tie to be one extra claim rather than one extra
/// claim PER SLOT. Committing `r` and looking up `r·2^k(slot)` makes the map a
/// per-slot diagonal, which is `eq`-separable only by opening the column once
/// per slot — `2^(n_slot_vars + n_pad_vars)` extra points in the batch (128 at
/// the gate fixture, against the 34 the arm raises today), and each of their
/// VALUES would have to be handed to the verifier, which is the
/// `verifier-has-no-input-channel` shape. Committing `u` makes the witness the
/// column ITSELF under the affine map `w = (u−1)/2`, whose MLE tie is
/// `ũ(ζ) = 2·w̃(ζ) + 1` — ONE claim, in the batch that already exists, still ONE
/// opening.
///
/// Padded with **ONES**, not zeros, for the same reason: every entry of the
/// committed column is looked up, and `0` is not an odd integer in
/// `[1, 2^ROW_SCALE_MAG_BITS)`. A padding entry is `u = 1`, i.e. the row scale
/// `2^-k`. Nothing reads one: the zero-extension argument needs only that the
/// sub-cube where the pad coordinates are 0 IS the original message, and the
/// restriction of a multilinear extension to `x_j = 0` is the extension of the
/// restriction whatever the other half holds.
///
/// `None` if any vector is not exactly `2^n_row_vars` long — the arity pin the
/// plaintext arm gets from `verify_rowscale_reduce`'s `scale.len()` equality,
/// which has nothing to check under commitment — or if some vector is not a
/// dyadic leaf at all (`leaf_frac` refuses it, exactly as the plaintext screen's
/// first clause does).
pub fn concat_message(
    final_rf: &[B],
    attn_r: &[Vec<B>],
    mlp_rf: &[Vec<B>],
    n_row_vars: usize,
    n_pad_vars: usize,
) -> Option<(Vec<B>, Vec<u32>)> {
    if attn_r.len() != mlp_rf.len() {
        return None;
    }
    let rows = 1usize << n_row_vars;
    let nsv = n_slot_vars(attn_r.len()) + n_pad_vars;
    let mut msg = vec![B::one(); rows << nsv];
    let mut fracs = vec![0u32; n_slots(attn_r.len())];
    let mut place = |slot: usize, v: &[B]| -> Option<()> {
        if v.len() != rows {
            return None;
        }
        let k = crate::scale::leaf_frac(v)?;
        let two_k = crate::wide::pow2::<B>(k.get() as i32);
        for (dst, &s) in msg[slot * rows..(slot + 1) * rows].iter_mut().zip(v) {
            *dst = s * two_k;
        }
        *fracs.get_mut(slot)? = k.get();
        Some(())
    };
    place(SLOT_FINAL, final_rf)?;
    for (l, v) in attn_r.iter().enumerate() {
        place(slot_attn(l), v)?;
    }
    for (l, v) in mlp_rf.iter().enumerate() {
        place(slot_mlp(l), v)?;
    }
    Some((msg, fracs))
}

// ---------------------------------------------------------------------------
// THE RANGE ARGUMENT — what makes the committed column a row-scale vector
// ---------------------------------------------------------------------------

/// **THE PUBLIC BOUND ON A COMMITTED ROW-SCALE MANTISSA.** Every entry of the
/// committed column is an ODD integer in `[1, 2^ROW_SCALE_MAG_BITS)`.
///
/// # Where the number comes from
///
/// The honest derivation is `scale::rmsnorm_row_scales`:
/// `u_i = (round(2^k / rms_i).max(1)) | 1` at the SMALLEST `k` for which every
/// live row clears `2^t`, `t = scale::ROW_SCALE_TARGET_BITS` (the fixtures run
/// `t = 12`). Minimality is the upper bound: some live row `j` fails at `k−1`,
/// so `2^(k−1)/rms_j < 2^t`, hence
///
/// ```text
///   u_i ≈ 2^k / rms_i < 2^(t+1) · rms_max / rms_i ≤ 2^(t+1) · (rms_max/rms_min)
/// ```
///
/// and a DEAD row (`rms = 0`, whose scale is the fallback `2^k`) is bounded by
/// the same `2^(t+1)·rms_max`. So the honest maximum is **not** a constant: it is
/// `t + 1 + ⌈log2 spread⌉` bits, where `spread` is the site's row-RMS dynamic
/// range. MEASURED at every CPU fixture in this tree (`r_frac = 12`, L=1..3,
/// small and blocked): mantissas `5983 … 7001`, i.e. **13 bits**, spread 1.17.
/// `20` therefore carries **7 binades of head-room** over the widest fixture, and
/// at the production `t = 6` it admits a row-RMS spread up to `2^13`.
///
/// It is not `scale::LEAF_MAG_MAX = 52` — the plaintext screen's cap — because
/// the table is `2^(B−1)` entries and `2^51` is not a table. The committed arm is
/// therefore STRICTLY STRICTER than
/// `resident::attn::sound::row_scales_are_positive_dyadics` on the magnitude, and
/// that is safe in the only way this repo accepts: a prover that would exceed it
/// **cannot silently produce a weaker proof**, it fails LOUDLY with the numbers
/// in [`range_witness`], exactly as `scale::row_scale_frac`'s wall-#4 panic does.
///
/// **OWED to the box**: this is measured on CPU fixtures only. The reference run
/// (real Llama-3.2-1B, L=16, seq 4096) has never had its row-RMS spread read out.
pub const ROW_SCALE_MAG_BITS: u32 = 20;

/// Variables of the range table. The mantissa is odd, so it is looked up as
/// `w = (u−1)/2 ∈ [0, 2^(B−1))` — the oddness is not a second argument, it is
/// what the halving BUYS.
pub const fn range_table_vars() -> usize {
    (ROW_SCALE_MAG_BITS - 1) as usize
}

/// Domain tag for the range argument. The verifier is HANDED nothing about this
/// table — it is `{0, …, 2^(B−1)−1}`, fixed by a compiled-in constant — so what
/// binds before `α` is the constant itself, not `2^19` values nobody chose.
pub const ROWSCALE_RANGE_TAG: &[u8] = b"zkml/rowscale-range/v1";

/// The public table `{0, …, 2^(B−1) − 1}`, lifted. Only the PROVER builds it
/// (multiplicities and the table-side tree need it element-wise); the verifier
/// evaluates its MLE in `O(n_t)` — see [`identity_mle`].
pub fn range_table() -> Vec<E> {
    (0..1u64 << range_table_vars()).map(|j| crate::resident::reduce::lift(B::from(j))).collect()
}

/// **THE TABLE'S MLE, CLOSED FORM.** The table is the identity on
/// `[0, 2^n_t)`, and the multilinear extension of `f(j) = j` over the
/// little-endian boolean cube is `Σ_b 2^b · ζ_b`. So the verifier never
/// materialises, absorbs or scans `2^(B−1)` entries: `O(n_t)` field operations
/// replace `O(2^n_t)`, and the `absorb_table` hook absorbs the WIDTH instead of
/// the values.
pub fn identity_mle(zeta: &[E]) -> E {
    let mut acc = E::zero();
    let mut w = E::one();
    let two = crate::resident::reduce::lift(B::from(2u64));
    for &z in zeta {
        acc += w * z;
        w *= two;
    }
    acc
}

/// The virtual witness the tree looks up: `w_i = (u_i − 1)/2`.
///
/// **PROVER-SIDE, AND IT PANICS.** A column entry that is not an odd integer in
/// `[1, 2^ROW_SCALE_MAG_BITS)` cannot be proved — the honest prover has no
/// multiplicity to build — so failing here with the offending value beats
/// failing three frames down inside `multiplicities_ext` with `None`.
///
/// The one row-scale RULE in this tree that does NOT force an odd mantissa is
/// `resident::model::faithful_inference::certified_row_scale_rule` (it rounds an rsqrt
/// and keeps whatever parity falls out), and that rule is reachable only at
/// `rowscale_certify::rowscale_cert_version() >= 1`, which
/// [`committed_rowscale_on`] already REFUSES together with this arm, by name.
pub fn range_witness(msg: &[B]) -> Vec<E> {
    let bound = 1u128 << ROW_SCALE_MAG_BITS;
    msg.iter()
        .enumerate()
        .map(|(i, &u)| {
            let m = match crate::wide::decompose_exact_dyadic::<B>(u, 0, 64) {
                Some((false, m)) if (m as u128) < bound && m % 2 == 1 => m,
                other => panic!(
                    "row-scale column entry {i} is {other:?}, not an ODD integer in \
                     [1, 2^{ROW_SCALE_MAG_BITS}). The honest derivation \
                     (scale::rmsnorm_row_scales) forces `| 1` and bounds the magnitude by \
                     t+1+log2(row-RMS spread); see committed_rowscale::ROW_SCALE_MAG_BITS \
                     for the derivation and raise it there if a real site needs it."
                ),
            };
            crate::resident::reduce::lift(B::from(m >> 1))
        })
        .collect()
}

/// **THE RANGE ARGUMENT, VERIFIED** — every committed row scale is a positive,
/// non-zero, odd-mantissa dyadic at the frac its slot DECLARES.
///
/// This is the screen `row_scales_are_positive_dyadics` runs on the plaintext
/// arm, re-expressed as a lookup because the vector is not on the wire. It
/// establishes, for every entry of the committed column:
///
/// * `u_i` is an INTEGER — so `r_i = u_i·2^-k` is a dyadic, not an arbitrary
///   field element;
/// * `u_i ≥ 1` — so no row scale is ZERO, and no token's normalization is
///   deleted;
/// * `u_i < 2^ROW_SCALE_MAG_BITS` — so `u_i` is not a NEGATIVE value wearing its
///   centered representative `p − |u|`, and the magnitude is bounded;
/// * `u_i` is ODD — so the DECLARED `k_slot` is exactly `leaf_frac(r_slot)`. A
///   prover who inflates the declared frac by `d` commits mantissas divisible by
///   `2^d` and is refused here; one who deflates it commits non-integers and is
///   refused by the same lookup. The plaintext arm got that for free because it
///   DERIVED the frac.
///
/// The tie the virtual arm leaves to the caller is `ũ(ζ) = 2·w(ζ) + 1`, pushed
/// into the row-scale claim sink as one more claim on the SAME commitment at the
/// SAME arity, so it is discharged by the batch and the ONE opening that already
/// exist. No second opening, no second commitment.
pub fn verify_rowscale_range(
    pcs: &LigeroPcs,
    rs: &RowScaleRef<'_>,
    t: &mut Transcript,
    proof: &FTreeVirtualProof,
) -> bool {
    let Some((zeta, w_at)) = verify_ftree_virtual_with(
        range_table_vars(),
        rs.n_vars(),
        pcs,
        t,
        proof,
        // **THE MULTIPLICITY COLUMN HIDES IFF THIS COMMITMENT DOES.** The tree's
        // `m[w]` is "how many of the `2L+1` row-scale vectors' mantissas equal
        // `2w+1`" — a coarser function of exactly the PROMPT that `rs.c` is
        // hidden for, so it is the same class (`HidingPolicy::X0`) and not a new
        // one. `rs.c.hide` is the auditor's own derivation
        // (`resident::model::sound`'s `with_hiding(root, x0_c.hide)`), never read
        // off the proof; the prover reads `hiding.x0()` at the same predicate.
        // The `range_table_vars()` width is the TABLE's, not the column's, which
        // is why the promise is asked again here — see `multiplicity_hides`.
        crate::logup_ftree_verify::multiplicity_hides(
            range_table_vars(),
            pcs.queries,
            rs.c.hide,
        ),
        Some(crate::skel::v4port::Site::RowscaleMult),
        |t| {
            t.absorb_bytes(ROWSCALE_RANGE_TAG);
            t.absorb_u64s(&[ROW_SCALE_MAG_BITS as u64]);
        },
        |zeta_t, want, _| want == identity_mle(zeta_t),
    ) else {
        return crate::skel::v4port::named::<()>("row scales: the range FT refused").is_some();
    };
    // Z2-A1 (C1b, part 9): the clear range tie `w_at` passes at 0xF5 only while on CLEAR_AT_C1B.
    if !crate::resident::reduce::masked_port::c1b_check(crate::resident::reduce::masked_port::ClearPart::RangeTie, "row scales range tie") {
        return false;
    }
    rs.sink.borrow_mut().push(EvalClaim { point: zeta, value: w_at + w_at + E::one() });
    true
}

/// `Σ_i eq(a,i)·eq(b,i)·f[i] = C · f̃(z)` — the two eq weights of a row-scale
/// reduction collapsing into ONE evaluation point. See the module doc for the
/// derivation. `None` iff some coordinate's `e_j = a_j b_j + (1−a_j)(1−b_j)`
/// vanishes, which is a refusal.
pub fn fuse_eq_points(a: &[E], b: &[E]) -> Option<(E, Vec<E>)> {
    if a.len() != b.len() {
        return None;
    }
    let mut c = E::one();
    let mut z = Vec::with_capacity(a.len());
    for (&aj, &bj) in a.iter().zip(b) {
        let cj = aj * bj;
        let ej = cj + (E::one() - aj) * (E::one() - bj);
        if ej.is_zero() {
            return None;
        }
        let inv = ej.inverse()?;
        c *= ej;
        z.push(cj * inv);
    }
    Some((c, z))
}

/// The slot half of a claim point: `bin(slot)` little-endian, lifted.
pub fn slot_bits(slot: usize, n_slot_vars: usize) -> Vec<E> {
    (0..n_slot_vars)
        .map(|j| if (slot >> j) & 1 == 1 { E::one() } else { E::zero() })
        .collect()
}

/// **THE LINK ONE SITE IS HANDED.** `Copy`, so it rides inside `AttnPublic` and
/// `MlpFwdExtras` without changing a signature.
///
/// `sink` is the shared claim accumulator: the verifier and the prover each push
/// the same `2L+2` claims in the same order and discharge them with one
/// [`crate::resident::reduce::verify_batch_claims`] at the end of the model.
#[derive(Clone, Copy)]
pub struct RowScaleRef<'a> {
    pub c: &'a LigeroCommitment,
    /// **THE DECLARED LEAF EXPONENT PER SLOT**, `2L+1` entries in slot order —
    /// `ModelSoundProof::rowscale_fracs`, whose arity and domain the arm screen
    /// has already checked. The committed column holds `u = r·2^k_slot`, so this
    /// is the public scalar every claim is rescaled by ([`Self::push`]).
    pub fracs: &'a [u32],
    pub n_row_vars: usize,
    pub n_slot_vars: usize,
    /// Zero coordinates the HIDING arm bought to reach a width the pad can be
    /// kept at. See [`n_pad_vars`]; zero on an open commitment.
    pub n_pad_vars: usize,
    pub slot: usize,
    pub sink: &'a RefCell<Vec<EvalClaim<E>>>,
}

/// Every declared row-scale exponent is inside the domain every ledger exponent
/// passes ([`crate::resident::reduce::FRAC_DOMAIN_MAX`]); [`RowScaleRef::push`]
/// feeds `fracs[slot] as i32` to `wide::pow2`, which asserts `|e| < 1024`.
pub fn rowscale_fracs_in_domain(fracs: &[u32]) -> bool {
    fracs.iter().all(|&f| f <= crate::resident::reduce::FRAC_DOMAIN_MAX)
}

impl<'a> RowScaleRef<'a> {
    /// The same link pointed at another slot.
    pub fn at(self, slot: usize) -> Self {
        RowScaleRef { slot, ..self }
    }

    /// Full arity of the committed concatenation.
    pub fn n_vars(&self) -> usize {
        self.n_row_vars + self.n_slot_vars + self.n_pad_vars
    }

    /// Raise the claim `scale_slot̃(z) = value` on the concatenation.
    ///
    /// The committed column is `u = r·2^k_slot` ([`concat_message`]), so the
    /// claim a site raises about the ROW SCALE becomes a claim about the MANTISSA
    /// by one public multiplication. `k_slot` is `fracs[slot]`; the arm screen
    /// pins `fracs.len() == n_slots` before this type is built, and every `slot`
    /// this repo constructs is `SLOT_FINAL`, `slot_attn(l)` or `slot_mlp(l)`, all
    /// `< n_slots`.
    pub fn push(&self, mut z: Vec<E>, value: E) {
        let value = value * crate::resident::reduce::lift(crate::wide::pow2::<B>(
            self.fracs[self.slot] as i32,
        ));
        z.extend(slot_bits(self.slot, self.n_slot_vars));
        // …and the hiding arm's extension: the claim point's pad coordinates are
        // ZERO, which selects the lower half — the message — whatever filler the
        // upper half carries (ONES, see `concat_message`).
        z.resize(self.n_vars(), E::zero());
        self.sink.borrow_mut().push(EvalClaim { point: z, value });
    }

    /// The whole of a site's committed-arm work: turn `u_final` into the one
    /// claim it is. `r_r` is the incoming claim's ROW half, `r_r2` the
    /// sum-check's output point.
    pub fn push_u_final(&self, r_r: &[E], r_r2: &[E], u_final: E) -> Option<()> {
        if r_r.len() != self.n_row_vars {
            return None;
        }
        let (c, z) = fuse_eq_points(r_r, r_r2)?;
        self.push(z, u_final * c.inverse()?);
        Some(())
    }

    /// Raise the claim `scale_slot[row] = value` at a BOOLEAN row — the head's
    /// `final_rf[out_pos]`, the one entry a published argmax claim is stated in.
    pub fn push_at_row(&self, row: usize, value: B) {
        let z = slot_bits(row, self.n_row_vars);
        self.push(z, crate::resident::reduce::lift(value));
    }
}

#[cfg(any(test, feature = "test-support"))]
thread_local! {
    static ARM_OVERRIDE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// **TEST-ONLY, THREAD-LOCAL** override of [`committed_rowscale_on`]. RAII.
/// Thread-local and not the environment, for the reason
/// `cast::CommittedCastOverride` documents: `libtest` runs tests in parallel and
/// `set_var` is `unsafe` in edition 2024.
#[cfg(any(test, feature = "test-support"))]
pub struct CommittedRowscaleOverride(Option<bool>);

#[cfg(any(test, feature = "test-support"))]
impl CommittedRowscaleOverride {
    pub fn on(v: bool) -> Self {
        Self(ARM_OVERRIDE.with(|c| c.replace(Some(v))))
    }
    pub fn get() -> Option<bool> {
        ARM_OVERRIDE.with(|c| c.get())
    }
}

#[cfg(any(test, feature = "test-support"))]
impl Drop for CommittedRowscaleOverride {
    fn drop(&mut self) {
        ARM_OVERRIDE.with(|c| c.set(self.0));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resident::reduce::{eq_weights_ext, lift};
    use crate::sumcheck_ext::eval_ext_mle;

    fn pt(seed: u64, n: usize) -> Vec<E> {
        (0..n).map(|j| crate::goldilocks::ext_from_coords(core::array::from_fn(|c| [B::from(seed * 7 + j as u64 + 1), B::from(seed + 3 * j as u64 + 2), B::from(91u64)][c])))
            .collect()
    }

    /// THE IDENTITY THE WHOLE ARM RESTS ON: the site's `u_final` is `C` times a
    /// single-point evaluation of the row-scale MLE, so a committed arm needs no
    /// extra proof bytes at the site. Checked against the O(2ⁿ) form the
    /// plaintext arm actually computes.
    #[test]
    fn the_fused_point_reproduces_the_plaintext_u_final() {
        for n in 1..=6usize {
            let scale: Vec<B> = (0..1usize << n).map(|i| B::from(2 * i as u64 + 1)).collect();
            let (a, b) = (pt(11, n), pt(29, n));
            // the plaintext arm, verbatim from `verify_rowscale_reduce`
            let eq_r = eq_weights_ext(&a);
            let u: Vec<E> = eq_r.iter().zip(&scale).map(|(&e, &s)| e * lift(s)).collect();
            let u_final = eval_ext_mle(&u, &b);
            // the committed arm
            let (c, z) = fuse_eq_points(&a, &b).expect("a random fused point is non-degenerate");
            let lifted: Vec<E> = scale.iter().map(|&s| lift(s)).collect();
            assert_eq!(u_final, c * eval_ext_mle(&lifted, &z), "n = {n}");
        }
    }

    /// The concatenation places every slot where the claim point says it is, so
    /// a claim at `[z ‖ bin(slot)]` really is a claim on THAT vector.
    #[test]
    fn a_boolean_slot_point_selects_exactly_that_vector() {
        let (n_row, n_layers) = (3usize, 2usize);
        let rows = 1usize << n_row;
        let v = |k: u64| -> Vec<B> { (0..rows).map(|i| B::from(k * 100 + i as u64 + 1)).collect() };
        let attn = vec![v(1), v(2)];
        let mlp = vec![v(3), v(4)];
        let fin = v(5);
        let (msg, fracs) = concat_message(&fin, &attn, &mlp, n_row, 0).expect("well-shaped");
        assert_eq!(msg.len(), rows << n_slot_vars(n_layers));
        // integer vectors: `leaf_frac` is 0, so the mantissa column IS the vectors
        assert!(fracs.iter().all(|&k| k == 0), "integer row scales declare frac 0");
        let lifted: Vec<E> = msg.iter().map(|&s| lift(s)).collect();
        let z = pt(5, n_row);
        for (slot, want) in [
            (SLOT_FINAL, &fin),
            (slot_attn(0), &attn[0]),
            (slot_attn(1), &attn[1]),
            (slot_mlp(0), &mlp[0]),
            (slot_mlp(1), &mlp[1]),
        ] {
            let mut p = z.clone();
            p.extend(slot_bits(slot, n_slot_vars(n_layers)));
            let w: Vec<E> = want.iter().map(|&s| lift(s)).collect();
            assert_eq!(eval_ext_mle(&lifted, &p), eval_ext_mle(&w, &z), "slot {slot}");
        }
    }

    /// **THE ONE COMBINATION THIS ARM CANNOT HONOUR**, refused by name and on
    /// BOTH sides (the predicate is what the prover and the verifier each read
    /// to decide which arm they speak). Committing `r` while the certificate
    /// publishes `sum_sq` — a FINER plaintext function of the same token rows —
    /// closes nothing, and a flag that silently bought nothing is the defect
    /// `ZKML_COMMITTED_ROWSCALE` exists to avoid.
    #[test]
    #[should_panic(expected = "REFUSED together with ZKML_ROWSCALE_CERT=1")]
    fn the_certificate_and_the_commitment_are_refused_together() {
        let _a = CommittedRowscaleOverride::on(true);
        let _c = crate::rowscale_certify::RowScaleCertOverride::on();
        let _ = committed_rowscale_on();
    }

    /// …and the CONTROL: either one alone is fine, in both orders.
    #[test]
    fn either_flag_alone_is_admitted() {
        {
            let _a = CommittedRowscaleOverride::on(true);
            assert!(committed_rowscale_on(), "the arm alone is admitted");
        }
        {
            let _c = crate::rowscale_certify::RowScaleCertOverride::on();
            assert!(!committed_rowscale_on(), "the certificate alone leaves the arm off");
        }
    }

    /// A vector of the wrong length is the arity refusal the committed arm owes:
    /// under commitment nothing else checks `scale.len() == 1 << n_row_vars`.
    #[test]
    fn a_mis_shaped_vector_is_refused_by_the_concatenation() {
        let v = vec![B::from(1u64); 8];
        assert!(concat_message(&v, &[v.clone()], &[v.clone()], 3, 0).is_some());
        assert!(concat_message(&v[..7], &[v.clone()], &[v.clone()], 3, 0).is_none());
        assert!(concat_message(&v, &[v.clone()], &[], 3, 0).is_none());
        // the hiding arm's extension doubles the message per pad variable
        assert_eq!(concat_message(&v, &[v.clone()], &[v.clone()], 3, 2).unwrap().0.len(), 8 << 4);
    }

    // ---------------------------------------------------------------------
    // RED TEAM 2026-09-16 (`redteam-prompt-0916`)
    // ---------------------------------------------------------------------

    /// **AN HONEST PROVER WHOSE ROW-RMS SPREAD EXCEEDS THE BOUND FAILS LOUDLY**,
    /// with the offending entry, and does NOT quietly produce a proof of
    /// something weaker.
    ///
    /// [`ROW_SCALE_MAG_BITS`] = 20 is `t + 1 + log2(spread)`: at the production
    /// `t = 6` it admits a row-RMS spread up to `2^13`, which is head-room and
    /// not a theorem — the reference run has never had its spread read out
    /// (OWED, see the constant). So the question a red team has to answer is not
    /// "is 20 enough" but "what happens at 21": a bound that silently truncated,
    /// wrapped or dropped the entry would turn a completeness limit into a
    /// soundness one.
    ///
    /// It panics, which is the [`crate::scale::row_scale_frac`] wall-#4
    /// behaviour and the right one — the honest prover has no multiplicity to
    /// build for an off-table value, so the alternative is a `None` three frames
    /// down inside `multiplicities_ext` with no number in it.
    #[test]
    #[should_panic(expected = "not an ODD integer in [1, 2^20)")]
    fn a_mantissa_one_binade_over_the_bound_fails_LOUDLY_and_not_silently() {
        let mut col: Vec<B> = (0..8).map(|i| B::from(2 * i as u64 + 1)).collect();
        col[3] = B::from((1u64 << ROW_SCALE_MAG_BITS) + 1); // odd, positive, one past the bound
        let _ = range_witness(&col);
    }

    /// The CONTROL for the panic above, and the boundary itself: the largest
    /// admissible mantissa is accepted, so the refusal is of the BOUND and not
    /// of something incidental about the fixture.
    #[test]
    fn the_largest_admissible_mantissa_is_accepted() {
        let mut col: Vec<B> = (0..8).map(|i| B::from(2 * i as u64 + 1)).collect();
        col[3] = B::from((1u64 << ROW_SCALE_MAG_BITS) - 1); // odd, the last legal value
        let w = range_witness(&col);
        assert_eq!(w.len(), col.len());
        // …and it lands on the last entry of the table `{0, …, 2^(B−1)−1}`.
        assert_eq!(
            w[3],
            crate::resident::reduce::lift(B::from((1u64 << range_table_vars()) - 1)),
            "the affine map `(u−1)/2` must carry the bound to the table's last row"
        );
    }

    /// **THE TIE IS `u~(z) = 2·w(z) + 1`, AND BOTH TERMS MATTER.** The claim
    /// [`verify_rowscale_range`] pushes is the only thing connecting the range
    /// tree to the committed column, and it is DERIVED — so the arithmetic of
    /// the derivation is the whole gate.
    ///
    /// Pinned as an identity on the map itself rather than through a proof,
    /// because a round-trip cannot see it: the prover builds its witness with
    /// the same `(u−1)/2`, so dropping the `+1` on both sides is invisible to
    /// `range_arm_roundtrip` and shows up only as an off-by-one in what the
    /// LOOKUP establishes (`w ∈ [0, 2^19)` would then bound `u` by `2^20` while
    /// admitting the EVEN mantissas the declared-frac clause rests on excluding).
    #[test]
    fn the_range_tie_inverts_the_affine_map_exactly() {
        let two = crate::resident::reduce::lift(B::from(2u64));
        for u in [1u64, 3, 5, 12_345, (1 << ROW_SCALE_MAG_BITS) - 1] {
            let w = range_witness(&[B::from(u)])[0];
            assert_eq!(
                two * w + E::one(),
                crate::resident::reduce::lift(B::from(u)),
                "`2·w+1` must be `u` for the odd mantissa {u} — this is the value \
                 `verify_rowscale_range` pushes into the batch"
            );
        }
    }
}
