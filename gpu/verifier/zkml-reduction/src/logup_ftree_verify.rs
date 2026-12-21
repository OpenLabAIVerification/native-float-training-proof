//! **LogUp-GKR fraction tree — the VERIFIER half, and the VIRTUAL-witness seam.**
//!
//! The prover, the specialised field arm, the GPU dispatch and the whole design
//! are `zkml_proto::logup_ftree`, which re-exports everything here so call sites
//! spell one path. What lives in this crate is only what the AUDITOR runs, plus
//! the proof types it has to name — the `archive:verifier-boundary` split, applied to
//! the fraction tree for the same reason `committed_requant` is already split.
//!
//! # THE SEAM: `FTreeVirtualProof`, and why it is not `FTreeLookupProof`
//!
//! [`crate::logup_ftree_verify::FTreeVirtualProof`] is the drop-in twin of
//! [`crate::committed_cast_logup::verify_logup_virtual_ext`]'s
//! `LogupInstVirtual`. Both prove the same statement — a multiset of `N`
//! GF(p²)-valued witness entries is covered by a public GF(p²)-valued table —
//! and both return the SAME pair `(ζ, w(ζ))`, so a family that already runs the
//! committed-helper LogUp can swap arms with one `match`. That contract is what
//! the other two reveal families (`cast`, `wide_exp`) inherit; it is deliberately
//! narrower than `FTreeLookupProof`, in exactly two ways:
//!
//! 1. **The witness column is VIRTUAL and is never committed here.** A merged
//!    range lookup's witness is `col[c_j][i] + μ·tag_j` — a `μ`-tagged fold of
//!    columns the CALLER has already committed. Committing it again would be a
//!    second `N`-element Ligero commit of data the proof already binds, and
//!    `arg.ftree.wcommit` is 19.71 ns/leaf of the tree's 88 (the module doc's
//!    leaf split). So this arm ships no `w_comm` and no `w_at`: it hands back
//!    `w(ζ)` as DERIVED from the witness side's root reduction (`w(ζ) = α − q_n(ζ)`)
//!    and the caller ties it to its own column openings — the identical
//!    obligation `verify_logup_virtual_ext`'s doc already states.
//! 2. **The leaves are GF(p²), not base.** `α − w_i` over an extension witness;
//!    the table side is unchanged except that its values are `E` too.
//!
//! What it keeps is the tree's whole point: **the multiplicity vector is
//! COMMITTED, not revealed.** `verify_logup_virtual_ext` absorbs
//! `inst.multiplicities` — `|table|` `u64` on the wire, 786 448 B at the deployed
//! requant widths. This arm absorbs a 32-byte Merkle root and opens the column at
//! one point. That is the byte half of the swap; the prove-time half is that
//! there is no helper column to invert, commit and open four times.

use crate::goldilocks::{challenge_goldilocks2, eq_eval, Ext as E};
use crate::hash_pcs::{
    hiding_is_a_promise_here, LigeroCommitment, LigeroPcs, LigeroProofExt, MultilinearPcsExt,
};
use crate::sumcheck_ext::{eval_ext_mle, verify3_ext, Sumcheck3ExtProof};
use crate::transcript::Transcript;
use ark_ff::{One, Zero};

/// One GKR layer: the sum-check plus the four child finals it reduces to.
#[derive(Clone, Debug)]
pub struct FTreeLayerProof {
    pub sc: Sumcheck3ExtProof,
    /// `p_{k+1}(0, y)`, `q_{k+1}(0, y)`, `p_{k+1}(1, y)`, `q_{k+1}(1, y)`.
    pub a0: E,
    pub b0: E,
    pub a1: E,
    pub b1: E,
}

/// One side of the identity: the root fraction and the `n` layer reductions
/// that tie it to the leaf layer.
#[derive(Clone, Debug)]
pub struct FTreeSideProof {
    pub root_p: E,
    pub root_q: E,
    pub layers: Vec<FTreeLayerProof>,
}

/// Absorb extension elements as their base limbs (the repo's convention, e.g.
/// `absorb_ext4`).
pub fn absorb_e(transcript: &mut Transcript, xs: &[E]) {
    transcript.absorb_ext_slice(xs);
}

/// Verifier twin of `zkml_proto::logup_ftree`'s `prove_side`. Returns the leaf
/// claim `(ζ, P, Q)`, or `None` if any layer fails.
pub fn verify_side(
    n: usize,
    side: &FTreeSideProof,
    transcript: &mut Transcript,
) -> Option<(Vec<E>, E, E)> {
    if side.layers.len() != n {
        return None;
    }
    absorb_e(transcript, &[side.root_p, side.root_q]);

    let mut z: Vec<E> = Vec::new();
    let (mut claim_p, mut claim_q) = (side.root_p, side.root_q);

    for (k, lp) in side.layers.iter().enumerate() {
        let lam = challenge_goldilocks2(transcript);
        let (y, reduced) = verify3_ext(claim_p + lam * claim_q, k, &lp.sc, transcript)?;
        // The GKR layer relation, at the sum-check's reduced point.
        if reduced != eq_eval(&z, &y) * (lp.a0 * lp.b1 + lp.a1 * lp.b0 + lam * (lp.b0 * lp.b1)) {
            return None;
        }
        absorb_e(transcript, &[lp.a0, lp.b0, lp.a1, lp.b1]);
        let r = challenge_goldilocks2(transcript);
        claim_p = lp.a0 + r * (lp.a1 - lp.a0);
        claim_q = lp.b0 + r * (lp.b1 - lp.b0);
        let mut z_next = Vec::with_capacity(k + 1);
        z_next.push(r);
        z_next.extend_from_slice(&y);
        z = z_next;
    }
    Some((z, claim_p, claim_q))
}

// ---------------------------------------------------------------------------
// WHICH MULTIPLICITY COLUMNS HIDE
// ---------------------------------------------------------------------------

/// **DOES A FRACTION TREE'S MULTIPLICITY COLUMN CARRY A HIDING PAD?** — the
/// ACTIVATION families' twin of [`crate::embed_scatter::multiplicity_hides`],
/// and derived the same way: from PUBLIC SHAPE (`n_t`, `T`) and the STATEMENT's
/// [`HidingPolicy`](zkml_verifier::sound_inference::HidingPolicy). Never from the
/// proof, never from the environment.
///
/// # Why the column is not free to reveal
///
/// `prove_ftree_virtual_with` used to hard-code `hide_m = false` on the stated
/// ground that "their tables are public and their multiplicities say nothing the
/// reveal does not". **For a COMMITTED family that ground is backwards**: the
/// committed arm exists precisely because its reveal was ELIMINATED, so there is
/// no reveal for the multiplicities to say nothing beyond. What the column holds
/// is the eliminated reveal's own payload with the position labels removed —
/// measured, bit-exact, for the wide exp in
/// `docs/findings/exp-histogram-channel.md` §1, which asserts the vector IS the
/// softmax residual matrix `rho` as a multiset at the reveal arm's own 25-bit
/// resolution. A non-hiding Ligero column then falls to channel C
/// (`LIGERO_HIDING_STATUS.md` Q1): `open_ext` ships `v = eq_rowᵀ·M` in the clear
/// and `⌈m_rows/2⌉` honest openings solve the message.
///
/// # `private` — which policy bit governs, per family
///
/// * **wide exp** (`WexpLookup::FTree`, and the shared-α arm's aggregated table
///   side): the merged table is indexed by the RESIDUAL `rho = scores −
///   max`, a function of `Q·Kᵀ` — i.e. of the WEIGHTS and of the PROMPT
///   together. Hides iff `hiding.weights() || hiding.x0()`.
/// * **requant** (`RequantLookup::FTree`): the witness is the μ-fold of the
///   committed requant columns — quotient, remainder, sign, limbs of an
///   ACTIVATION. Same two inputs, same disjunction.
/// * **cast** (`CastLookup::FTree`): same disjunction in principle, and **`false`
///   in fact at every shape this build can reach** — see the ceiling below.
/// * **row-scale range** (`committed_rowscale::verify_rowscale_range`): the
///   column counts how often each odd mantissa of `1/sqrt(mean x²)` occurs, a
///   function of the PROMPT alone on a public-weight run and of the prompt under
///   any policy. It is the same class as the commitment it ranges over, so it
///   hides iff that commitment does — `HidingPolicy::X0`. Its caller passes
///   `rs.c.hide`, which IS `x0_c.hide`, so the two cannot drift.
///
/// The disjunction is not conservatism. Under `private-weights` the prompt is
/// public, so the column is a function of the hidden weights alone and revealing
/// it is the constraint-counting channel of §4 of the histogram finding; under
/// `private-prompt` the weights are hidden too and it is additionally a
/// per-prompt fingerprint (§3). Either bit alone makes the column private data.
///
/// # THE CEILING, and why the cast answers `false`
///
/// `ponytail:` the `hiding_is_a_promise_here` conjunct is the same COMPLETENESS
/// escape hatch [`crate::embed_scatter::multiplicity_hides`] documents, and here
/// it BINDS: `hash_pcs::pad_len` returns 0 whenever `queries <
/// MIN_PCS_QUERIES`, and **`committed_cast_lean::QUERIES` is 241, below 342**. So at the two
/// cast families this function is `false` for every `n_t`, whatever the policy
/// says — the cast's multiplicity column cannot be padded at all until the cast
/// runs at the shipped `T` (342 or more). That is a REAL hole, not a fixed one; it is priced in
/// `docs/findings/activation-commitment-hiding.md` and gated below by
/// `the_cast_family_cannot_hide_its_multiplicities_at_t_40`, which goes red the
/// day the cast's `T` moves. The requant, wide-exp and row-scale families all run
/// at `MIN_PCS_QUERIES`, where the hatch is open (`n_t >= 13`; their tables are
/// `2^19` and up).
pub fn multiplicity_hides(n_t: usize, pcs_queries: usize, private: bool) -> bool {
    private && hiding_is_a_promise_here(n_t, pcs_queries, true)
}

// ---------------------------------------------------------------------------
// The VIRTUAL-witness arm
// ---------------------------------------------------------------------------

/// A fraction-tree lookup of a VIRTUAL GF(p²) witness into a public GF(p²)
/// table. See the module doc for what is absent and why.
pub struct FTreeVirtualProof {
    /// The multiplicity column, COMMITTED (the LogUp arm reveals its twin).
    pub m_comm: LigeroCommitment,
    pub wit: FTreeSideProof,
    pub tab: FTreeSideProof,
    /// `m(ζ')` — the multiplicity column at the table tree's leaf point.
    pub m_at: E,
    pub m_at_proof: LigeroProofExt,
}

impl FTreeVirtualProof {
    /// The in-memory byte census, split the way `PROOF_SIZE` insists — name the
    /// quantity or it is not a number. `(roots+values, sumcheck rounds, openings)`.
    ///
    /// A STRUCTURAL walk, kept as a cross-check against the exact encoder: since
    /// `wire::VERSION` 16 the proof has a codec and
    /// `proof_wire::part_bytes(self)` is the measured wire length (which also
    /// counts the sum-checks' length prefixes this walk omits). It is the twin
    /// of `examples/creq_ab.rs`'s `core_bytes` and is counted the same way so
    /// the two arms' totals are comparable.
    pub fn census(&self) -> (usize, usize, usize) {
        let ext = 16;
        let rounds = |s: &FTreeSideProof| -> usize {
            s.layers.iter().map(|l| l.sc.round_polys.len() * 4 + 4).sum::<usize>() * ext
        };
        let roots = 4 * ext + 32; // two root fractions + the Merkle root
        (roots, rounds(&self.wit) + rounds(&self.tab), ext + self.m_at_proof.proof_bytes())
    }
}

/// Verify an [`FTreeVirtualProof`] against the public `table`.
///
/// Returns `(ζ, w(ζ))` — **the same pair
/// [`crate::committed_cast_logup::verify_logup_virtual_ext`] returns, at a point
/// squeezed from the same transcript position**, so the caller's discharge is
/// unchanged between arms. The caller must still tie `w(ζ)` to its own
/// reconstruction from the committed constituents; nothing here knows what the
/// virtual witness is a fold of.
///
/// `n_vars` is log2 of the witness length. The table is padded internally to a
/// power of two with its own first entry at multiplicity 0 — the verifier
/// RE-DERIVES that padding rather than being handed it.
///
/// **Fiat–Shamir order.** The public table and the multiplicity commitment are
/// absorbed before `α`; each side's roots before its first `λ`; each layer's
/// finals before its `r`. Nothing the verifier is HANDED is used before it is
/// bound.
pub fn verify_ftree_virtual(
    table: &[E],
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    proof: &FTreeVirtualProof,
    // **DOES THE MULTIPLICITY COLUMN HIDE?** [`multiplicity_hides`], evaluated by
    // the CALLER because only the caller's family knows which policy bit governs
    // its column. Not a screen of a declared bit — there is no declared bit, the
    // wire carries only the root (`proof_wire`'s `LigeroCommitment::get`) — but a
    // DERIVATION: the commitment `verify_ftree_virtual_with` checks is rebuilt
    // with this width, so a prover who padded differently is refused by
    // `verify_ext` in both directions. See that function's doc.
    hide_m: bool,
) -> Option<(Vec<E>, E)> {
    if table.is_empty() {
        return None;
    }
    let padded = table.len().next_power_of_two();
    let n_t = padded.trailing_zeros() as usize;
    verify_ftree_virtual_with(
        n_t,
        n_vars,
        pcs,
        transcript,
        proof,
        hide_m,
        None,
        |t| absorb_e(t, table),
        |zeta_t, want, _| {
            let mut t_pad = Vec::with_capacity(padded);
            t_pad.extend_from_slice(table);
            t_pad.resize(padded, table[0]);
            want == eval_ext_mle(&t_pad, zeta_t)
        },
    )
}

/// [`verify_ftree_virtual`] with the TABLE SIDE abstracted — the seam a
/// **committed** table needs.
///
/// Two closures, both run at a fixed point in the stream so prover and verifier
/// agree byte for byte:
///
/// * `absorb_table` — everything the verifier is HANDED about the table, bound
///   BEFORE `α`. For a public table that is its `2^n_t` values
///   ([`verify_ftree_virtual`]); for a committed one it is nothing at all, because
///   the root is already in the statement seed and the fold point is already a
///   transcript challenge. Absorbing nothing is a promise the caller makes and
///   the type cannot: see [`crate::embed_scatter::verify_embed_membership`] for
///   the one call site and the argument that its table is bound.
/// * `table_at(ζ_t, want, transcript)` — is the table's MLE at the table tree's
///   leaf point equal to `want`? Public: evaluate and compare. Committed: verify
///   an opening AT that value, which is why the transcript is passed and why this
///   runs after the multiplicity opening rather than before (one canonical order,
///   both sides).
///
///   **`want` is `α − q_t(ζ_t)`, DERIVED here and not read off the proof.** That
///   is deliberate and it is why the committed arm ships no claimed value beside
///   its opening: the tree already pins the table denominator, so a claimed
///   `t̃(ζ_t)` would be a second copy of a number the verifier holds — the
///   `verifier-has-no-input-channel` shape, in miniature.
///
/// `n_t` is log2 of the PADDED table length and is the caller's, not the table's,
/// for the same reason: a committed table has no `&[E]` here to measure.
#[allow(clippy::too_many_arguments)]
pub fn verify_ftree_virtual_with(
    n_t: usize,
    n_vars: usize,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    proof: &FTreeVirtualProof,
    // **THE SCREEN, AND WHY IT IS A CONSTRUCTION AND NOT A COMPARISON.**
    //
    // `proof.m_comm` is decoded by `proof_wire`'s `LigeroCommitment::get`, which
    // ships the 32-byte root and NOTHING ELSE — "the hiding bit is not on this
    // wire, and must not be". So an out-of-process auditor's `proof.m_comm.hide`
    // is `false` unconditionally, and `if proof.m_comm.hide != derived` would be
    // a screen that refuses every honest hiding proof the moment it crosses a
    // file. The screen that WORKS is to throw the decoded bit away and rebuild
    // the commitment at the DERIVED width, which is what the auditor does for
    // every weight and for `x0` (`verifier_boundary`'s `with_hiding`) and for the
    // row-scale column (`resident::model::sound`'s `x0_c.hide`).
    //
    // It refuses in BOTH directions, and `verify_ext` is what refuses:
    //
    // * derived `true`, prover did not pad — `proof.v.len()` is `m_cols`, the
    //   check wants `m_cols + pad_len(n_t, T, true)`, and the missing mask row
    //   fails the `(true, Some(r))` arm;
    // * derived `false`, prover padded — the opening is `m_cols + pad` long
    //   against a wanted `m_cols`, and the mask row present on an open
    //   commitment fails the `(false, None)` arm.
    //
    // A prover cannot pick its own class here any more than it can pick `x0`'s.
    hide_m: bool,
    // Version 4: the port site of the multiplicity opening (a slot claim).
    m_site: Option<crate::skel::v4port::Site>,
    absorb_table: impl FnOnce(&mut Transcript),
    table_at: impl FnOnce(&[E], E, &mut Transcript) -> bool,
) -> Option<(Vec<E>, E)> {
    if n_vars < 1 || n_t < 1 {
        return None;
    }
    // E-18 (b): version 4 needs a registered site and a zero, unabsorbed root.
    let v4 = crate::skel::v4port::active();
    if v4 && m_site.is_none() {
        return crate::skel::v4port::named(crate::skel::v4port::NAME_FT_FAMILY);
    }
    // Z2-A1 (C1b, part 11): the row-scale range multiplicity `m_at` is a clear value; at 0xF5 it
    // passes only while part 11 is on CLEAR_AT_C1B (inert at every other byte and every other site).
    if matches!(m_site, Some(crate::skel::v4port::Site::RowscaleMult))
        && !crate::resident::reduce::masked_port::c1b_check(crate::resident::reduce::masked_port::ClearPart::RangeMult, "row scales m_at")
    {
        return None;
    }
    if m_site.is_some() && !crate::skel::v4port::root_ok("range FT multiplicities", &proof.m_comm.root) {
        return None;
    }
    let m_comm = if v4 { crate::skel::v4port::stand_in(hide_m) } else { LigeroCommitment::with_hiding(proof.m_comm.root, hide_m) };

    absorb_table(transcript);
    if !v4 {
        pcs.absorb_commitment_root(&m_comm, transcript);
    }
    let alpha = challenge_goldilocks2(transcript);

    // `Q = Π(α − ·)`, so this is exactly "every leaf denominator is nonzero".
    if proof.wit.root_q.is_zero() || proof.tab.root_q.is_zero() {
        return None;
    }

    let (zeta_w, pw, qw) = verify_side(n_vars, &proof.wit, transcript)?;
    let (zeta_t, pt, qt) = verify_side(n_t, &proof.tab, transcript)?;

    let opened = match m_site {
        Some(site) => crate::skel::v4port::open(pcs, site, &m_comm, &zeta_t, proof.m_at, &proof.m_at_proof, n_t, transcript),
        None => pcs.verify_ext(&m_comm, &zeta_t, proof.m_at, &proof.m_at_proof, n_t, transcript),
    };
    if !opened {
        return None;
    }

    // Leaf ties. The witness numerators are all 1; the table numerators are the
    // committed multiplicity column; the table denominators are the table's MLE
    // at the leaf point, evaluated or opened per the caller's arm.
    if pw != E::one() || pt != proof.m_at {
        return None;
    }
    if !table_at(&zeta_t, alpha - qt, transcript) {
        return None;
    }

    // The identity itself.
    if proof.wit.root_p * proof.tab.root_q != proof.tab.root_p * proof.wit.root_q {
        return None;
    }

    // `q_n(ζ) = α − w(ζ)` is the witness-side leaf tie; the caller owns the other
    // half of it. Handing back `α − q_n(ζ)` rather than an opened value is the
    // whole point of the virtual arm.
    Some((zeta_w, alpha - qw))
}

// ---------------------------------------------------------------------------
// THE SHARED-α ARM — B witness sides over ONE table side
// ---------------------------------------------------------------------------

/// **HOW MANY INDEPENDENT α THE SHARED LOOKUP RUNS AT.** Not a tuning knob, and
/// the exact twin of [`crate::embed_scatter::MEMBERSHIP_FOLDS`]: `1` is
/// `2^-97.5` at the reference layer, BELOW this repo's
/// [`crate::hash_pcs::MIN_SOUNDNESS_BITS`] floor, which is what
/// `wire::VERSION` 25 fixed. See [`shared_alpha_soundness_bits`] and
/// [`verify_ftree_shared_with`].
///
/// **The instance count is NOT on the wire** — no length prefix, no declared
/// count. It is a property of the protocol, and a prover that could write it
/// could write `1`.
pub const SHARED_ALPHA_INSTANCES: usize = 2;

/// **THE SHARED-α ARM'S SOUNDNESS IN BITS, FROM PUBLIC SHAPE ALONE** — the twin
/// of [`crate::embed_scatter::membership_soundness_bits`], floored against the
/// same [`crate::hash_pcs::MIN_SOUNDNESS_BITS`], and the thing the arm shipped
/// without: the number lived in a doc comment and nothing computed it.
///
/// `n_side_vars` is each WITNESS side's padded leaf count as a log2 (what
/// [`verify_ftree_shared_with`] is handed as `n_vars`) and `n_t` the padded
/// table's; both are the multisets the trees are actually built over.
///
/// # The per-instance event
///
/// The cleared identity `Σ_b P_b·Π_{b'≠b}Q_{b'}·Q_t = P_t·Π_b Q_b` is a
/// polynomial in α of degree `Σ_b N_b + |table|` over the leaves of every side.
/// Fix a witness multiset that the table with multiplicities `M` does NOT cover:
/// that polynomial is nonzero, so a uniform α over `GF(p²)` is a root with
/// probability at most `(Σ_b N_b + |table|)/p²`. An instance can also accept
/// because one side's GKR reduction accepted a false root pair — `verify_side`
/// runs `n` layers and layer `k` is a degree-3 sum-check over `k` variables, so
/// `3·n(n−1)/2` per side, unioned over the sides. That second term is two orders
/// below the first (`2^-111.5` against `2^-97.5` at the reference layer) and is
/// summed rather than dropped, because which term leads is not the same at every
/// shape.
///
/// # …and why [`SHARED_ALPHA_INSTANCES`] of them SQUARE it
///
/// Both the committed columns (phase 1) and the aggregated `M` (its root, before
/// the first α) are bound before any α is squeezed, and the second α is squeezed
/// after the WHOLE of the first instance's transcript — its `B` witness sides,
/// its table side and its `m` opening — so the two α's are independent given
/// them. The polynomial is the SAME one for both instances, so there is no union
/// over anything and the per-instance probability simply multiplies:
///
/// ```text
///   Pr[every instance accepts]  <=  ((Σ_b N_b + |table|)/p² + GKR)^INSTANCES
/// ```
///
/// | shape | one α | [`SHARED_ALPHA_INSTANCES`] = 2 |
/// |---|---|---|
/// | reference layer (`B = 128`, `Σ_b N_b = 2^30.4`, `|table| = 2^26`) | `2^-97.5` | **`2^-195.0`** |
/// | ONE block (the largest of the four) | `2^-101.4` | `2^-202.8` |
/// | gate fixture (3 blocks, `|table| = 2^18`) | `2^-110.0` | **`2^-220.0`** |
/// | **v31** reference layer, `s_max` per row (`B = 128` blocks, `2B` sides, `Σ N = 2^29.43`) | `2^-98.45` | **`2^-196.9`** |
///
/// The fixture cleared 100 bits on one α and the reference layer did not, which
/// is exactly what a doc-only bound cannot catch and a computed one does — the
/// same blind spot `wire::VERSION` 20 had.
///
/// # THE HYPOTHESIS THE CALLER OWES
///
/// "The polynomial is the same one for both instances" is a statement about the
/// LEAVES, and this primitive does not bind them: a side's leaves are VIRTUAL
/// and are never absorbed. Every instance's per-block leaf claim `(ζ_k, w(ζ_k))`
/// must be discharged against the SAME committed columns, or instance 2 is an
/// argument about a multiset the prover picked after seeing α₂ and the bound is
/// the one-α one. [`crate::committed_wide_exp::verify_wexp_block_finish`] is
/// where that is paid, one set of column openings per instance, and
/// `a_second_instance_side_that_is_not_the_blocks_own_is_refused` is the gate.
pub fn shared_alpha_soundness_bits(n_side_vars: &[usize], n_t: usize) -> f64 {
    const P: f64 = 18_446_744_069_414_584_321.0; // 2^64 − 2^32 + 1
    let inv_p2 = 1.0 / (P * P);
    let pow2 = |n: usize| (n as f64).exp2();
    // Schwartz–Zippel over α, with the union of every side's PADDED leaves.
    let deg: f64 = n_side_vars.iter().map(|&v| pow2(v)).sum::<f64>() + pow2(n_t);
    // `verify_side`: `n` layers, layer `k` a degree-3 sum-check over `k` vars.
    let sc = |n: usize| 1.5 * (n as f64) * (n as f64 - 1.0).max(0.0);
    let gkr: f64 = n_side_vars.iter().map(|&v| sc(v)).sum::<f64>() + sc(n_t);
    // `powi` and not a written-out sum: there IS no union here (the polynomial
    // is fixed by commitments taken before the first α), so a third instance
    // would need no new cross term — unlike `membership_soundness_bits`.
    -((deg + gkr) * inv_p2).powi(SHARED_ALPHA_INSTANCES as i32).log2()
}

/// The LAYER-level half of a shared-α fraction-tree lookup: the aggregated
/// multiplicity column and the ONE table side every block's witness side is
/// checked against.
///
/// The per-block half is a bare [`FTreeSideProof`] (the witness side) and stays
/// on the block's own proof; this is what the layer carries once.
pub struct FTreeSharedTableProof {
    /// `M = Σ_b m_b`, COMMITTED. **ONE column for the whole layer, and one for
    /// BOTH instances**: `M` is a sum of per-block counts and is α-independent,
    /// so the second instance re-opens the same commitment at its own `ζ_t`
    /// rather than committing again. Two openings against
    /// [`crate::hash_pcs::K_MAX_OPENINGS`] = 6.
    pub m_comm: LigeroCommitment,
    /// One table side per independent α — see [`SHARED_ALPHA_INSTANCES`].
    pub tab: [FTreeSideProof; SHARED_ALPHA_INSTANCES],
    pub m_at: [E; SHARED_ALPHA_INSTANCES],
    pub m_at_proof: [LigeroProofExt; SHARED_ALPHA_INSTANCES],
}

impl FTreeSharedTableProof {
    /// `(roots+values, sumcheck rounds, openings)` — [`FTreeVirtualProof::census`]'s
    /// walk, restricted to the table half. Both instances, into the same
    /// buckets: the second α is not a new kind of object, it is the same
    /// argument again (`embed_scatter`'s census convention for its two folds).
    pub fn census(&self) -> (usize, usize, usize) {
        let ext = 16;
        let rounds = self
            .tab
            .iter()
            .flat_map(|s| s.layers.iter())
            .map(|l| l.sc.round_polys.len() * 4 + 4)
            .sum::<usize>()
            * ext;
        let opens: usize =
            self.m_at_proof.iter().map(|pf| ext + pf.proof_bytes()).sum();
        (SHARED_ALPHA_INSTANCES * (2 * ext + 32), rounds, opens)
    }
}

/// **ONE α for `sides.len()` witness-side trees and ONE table side — and
/// [`SHARED_ALPHA_INSTANCES`] independent α's of them.**
///
/// # The identity, and why sharing α is the SAME statement
///
/// LogUp is linear in the witness multiset. For blocks `b = 1..B` with witnesses
/// `W_b` and multiplicity vectors `m_b` over the SAME table `t`:
///
/// ```text
///   Σ_b Σ_{i ∈ W_b} 1/(α − w_i)  =  Σ_j (Σ_b m_b[j]) / (α − t_j)
/// ```
///
/// so the table side is paid ONCE over `M = Σ_b m_b` instead of once per block.
/// What that establishes is **every value in every block is a table entry** —
/// the union statement, which is exactly the per-block conjunction and not one
/// clause weaker. In particular a value can NOT be "paid for" out of another
/// block's multiplicity budget: `M` is a sum of per-block counts over a table
/// the verifier derives, so a witness value that is not a table entry has no
/// column position to be counted in, in any block, and the identity fails. The
/// gate is `a_witness_outside_the_table_in_one_block_is_refused`.
///
/// # Soundness — [`shared_alpha_soundness_bits`], and it is a GATE
///
/// The union Schwartz–Zippel bound is `(Σ_b N_b + |table|)/p²` per α, which at
/// the reference layer is `2^-97.5` — BELOW [`crate::hash_pcs::MIN_SOUNDNESS_BITS`],
/// the floor every other argument in this repo is held to. The arm shipped that
/// way at `wire::VERSION` 24 with the number in prose; `wire::VERSION` 25 runs
/// the whole identity [`SHARED_ALPHA_INSTANCES`] times at independent α's, ALL
/// required to accept, and the bound squares to `2^-195.0`. Read
/// [`shared_alpha_soundness_bits`] for the derivation, the three shapes and —
/// importantly — **the hypothesis the caller owes**: every instance's per-block
/// leaf claim must be discharged against the same committed columns, or the
/// second instance is about a multiset chosen after its own α.
///
/// # Fiat–Shamir
///
/// The first α is squeezed here, so the caller MUST have absorbed every block's
/// committed columns (the fold inputs of every `w_i`) before calling — that is
/// the prover-side retention this arm trades memory for, and since
/// `wire::VERSION` 25 it is a TYPE and not a promise
/// ([`crate::committed_wide_exp::verify_wexp_stage`]). `absorb_table` and the
/// aggregated `m_comm` root bind immediately before that squeeze, in that order,
/// exactly as [`verify_ftree_virtual_with`] does for one instance. Each later α
/// is squeezed after the WHOLE of the previous instance's transcript — its
/// witness sides, its table side and its `m` opening — which is what makes them
/// independent, and is `embed_scatter::fold_point`'s rule applied here.
///
/// Returns, per block and in the caller's order, each instance's
/// `(ζ_b, w_b(ζ_b))` — the same pair, in the same order, that
/// [`verify_ftree_virtual`] returns per block, so the caller's per-block
/// discharge is unchanged between the per-block and the shared arm except that
/// it now runs once per instance.
#[allow(clippy::too_many_arguments)]
pub fn verify_ftree_shared_with(
    n_t: usize,
    n_vars: &[usize],
    sides: &[SharedBlockSides<'_>],
    shared: &FTreeSharedTableProof,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    // **THE AGGREGATED COLUMN HIDES ON THE SAME BIT AS THE PER-BLOCK ONE.**
    // `M = Σ_b m_b` is a sum of the very vectors the per-block arm commits, so it
    // is a function of exactly the same data; summing does not launder it (it is
    // the layer's residual multiset instead of the block's). Derived and
    // constructed, not compared — see [`verify_ftree_virtual_with`]'s `hide_m`.
    hide_m: bool,
    // Version 4: the port site of the 2 multiplicity openings (slot claims).
    m_site: Option<crate::skel::v4port::Site>,
    absorb_table: impl FnOnce(&mut Transcript),
    // `Fn`, not `FnOnce`: one call per instance, at that instance's own `ζ_t`.
    table_at: impl Fn(&[E], E, &mut Transcript) -> bool,
) -> Option<Vec<[(Vec<E>, E); SHARED_ALPHA_INSTANCES]>> {
    if n_t < 1 || sides.is_empty() || sides.len() != n_vars.len() || n_vars.iter().any(|&v| v < 1) {
        return None;
    }
    // E-18 (b): version 4 needs a registered site and a zero, unabsorbed root.
    let v4 = crate::skel::v4port::active();
    if v4 && m_site.is_none() {
        return crate::skel::v4port::named(crate::skel::v4port::NAME_FT_FAMILY);
    }
    if m_site.is_some() && !crate::skel::v4port::root_ok("shared FT multiplicities", &shared.m_comm.root) {
        return None;
    }
    let m_comm = if v4 { crate::skel::v4port::stand_in(hide_m) } else { LigeroCommitment::with_hiding(shared.m_comm.root, hide_m) };

    // The table and `M` bind ONCE, before the FIRST α: they are the same objects
    // for every instance, and re-absorbing them would not make the α's any more
    // independent than the transcript already does.
    absorb_table(transcript);
    if !v4 {
        pcs.absorb_commitment_root(&m_comm, transcript);
    }

    let mut per_inst: Vec<Vec<(Vec<E>, E)>> = Vec::with_capacity(SHARED_ALPHA_INSTANCES);
    for k in 0..SHARED_ALPHA_INSTANCES {
        // INSTANCE `k`'s α, squeezed after the whole of instance `k-1`'s
        // transcript — `shared_alpha_soundness_bits`'s independence hypothesis.
        let alpha = challenge_goldilocks2(transcript);
        let tab_k = &shared.tab[k];

        // `Q = Π(α − ·)`, so this is "every leaf denominator is nonzero" — on
        // every side, the table one included.
        if tab_k.root_q.is_zero() || sides.iter().any(|s| s.0[k].root_q.is_zero()) {
            return None;
        }

        // The B witness sides, in the caller's order.
        let mut out = Vec::with_capacity(sides.len());
        // Σ_b P_b/Q_b as one fraction, folded in place: O(B), no inversions.
        let (mut sum_p, mut sum_q) = (E::zero(), E::one());
        for (side, &nv) in sides.iter().zip(n_vars) {
            let side = side.0[k];
            let (zeta_w, pw, qw) = verify_side(nv, side, transcript)?;
            if pw != E::one() {
                return None;
            }
            sum_p = sum_p * side.root_q + side.root_p * sum_q;
            sum_q *= side.root_q;
            out.push((zeta_w, alpha - qw));
        }

        let (zeta_t, pt, qt) = verify_side(n_t, tab_k, transcript)?;
        let (m, mp) = (shared.m_at[k], &shared.m_at_proof[k]);
        let opened = match m_site {
            Some(site) => crate::skel::v4port::open(pcs, site, &m_comm, &zeta_t, m, mp, n_t, transcript),
            None => pcs.verify_ext(&m_comm, &zeta_t, m, mp, n_t, transcript),
        };
        if !opened {
            return None;
        }
        if pt != shared.m_at[k] {
            return None;
        }
        if !table_at(&zeta_t, alpha - qt, transcript) {
            return None;
        }

        // THE IDENTITY, summed: `(Σ_b P_b/Q_b) == P_t/Q_t`.
        if sum_p * tab_k.root_q != tab_k.root_p * sum_q {
            return None;
        }
        per_inst.push(out);
    }

    // Transpose to per-block, which is how the caller discharges. Written out
    // for two instances (`const_assert` below), like
    // `embed_scatter::membership_soundness_bits`'s two-fold sum.
    const _: () = assert!(SHARED_ALPHA_INSTANCES == 2, "the transpose below is the two-α case");
    let second = per_inst.pop()?;
    let first = per_inst.pop()?;
    Some(first.into_iter().zip(second).map(|(a, b)| [a, b]).collect())
}

/// One block's witness sides — one per [`SHARED_ALPHA_INSTANCES`]. A borrow,
/// because the sides live on the blocks' own proofs.
pub struct SharedBlockSides<'a>(pub [&'a FTreeSideProof; SHARED_ALPHA_INSTANCES]);

/// [`verify_ftree_shared_with`] against a PUBLIC table — the wide-exp's arm.
pub fn verify_ftree_shared(
    table: &[E],
    n_vars: &[usize],
    sides: &[SharedBlockSides<'_>],
    shared: &FTreeSharedTableProof,
    pcs: &LigeroPcs,
    transcript: &mut Transcript,
    // See [`verify_ftree_virtual`]'s `hide_m`.
    hide_m: bool,
) -> Option<Vec<[(Vec<E>, E); SHARED_ALPHA_INSTANCES]>> {
    if table.is_empty() {
        return None;
    }
    let padded = table.len().next_power_of_two();
    let n_t = padded.trailing_zeros() as usize;
    // HOISTED out of `table_at`, which is now called once per instance.
    let mut t_pad = Vec::with_capacity(padded);
    t_pad.extend_from_slice(table);
    t_pad.resize(padded, table[0]);
    verify_ftree_shared_with(
        n_t,
        n_vars,
        sides,
        shared,
        pcs,
        transcript,
        hide_m,
        None,
        |t| absorb_e(t, table),
        |zeta_t, want, _| want == eval_ext_mle(&t_pad, zeta_t),
    )
}
