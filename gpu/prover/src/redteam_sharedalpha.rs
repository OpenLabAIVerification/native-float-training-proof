//! **RED TEAM on the SHARED-α wide-exp arm** (`ZKML_WEXP_SHARED_ALPHA`, wire
//! v24, `shared-alpha-0917`).
//!
//! The arm replaces `B` per-block fraction-tree instances with ONE identity:
//! `B` witness sides and one table side over one α, squeezed after every block's
//! committed columns are absorbed. What that buys is measured elsewhere. What it
//! costs is measured here.
//!
//! Three things this module established and the author's own suite did not.
//! **H1 and H2 are FIXED at `wire::VERSION` 25** (`shared-alpha-floor-0921`);
//! what is written here is the attack, and the gate that now holds it.
//!
//! 1. **The arm shipped BELOW this repo's `2^-100` soundness floor and nothing
//!    gated it.** `(Σ_b N_b + |table|)/p²` is `2^-97.5` at the reference layer
//!    against `hash_pcs::MIN_SOUNDNESS_BITS = 100`. The repo had met this exact
//!    situation before — `wire::VERSION` 20 called a `2^-95.5` union bound a
//!    DEFECT, fixed it with a second fold point and gated the result with
//!    `embed_scatter::membership_soundness_bits`. Here the number lived in a doc
//!    comment. **FIXED**: `logup_ftree_verify::SHARED_ALPHA_INSTANCES` = 2
//!    independent α's, both required to accept, and
//!    `logup_ftree_verify::shared_alpha_soundness_bits` COMPUTES the bound from
//!    public shape and `verify_wexp_shared_lookup` refuses below the floor. See
//!    [`the_shared_alpha_arm_clears_the_repo_soundness_floor`].
//! 2. **α's binding set is the whole argument, and it was a PROMISE the type
//!    could not make.** `verify_ftree_shared_with` absorbs the table and `M` and
//!    then squeezes α; the witness sides' leaf values are VIRTUAL and are never
//!    absorbed anywhere in that function. A side chosen after α cancels an
//!    illegal value in another block exactly — built and accepted below. The
//!    only thing standing between the shipped arm and that forgery was the
//!    caller's phase-1 loop. **FIXED**: phase 1 returns a
//!    `committed_wide_exp::StagedBlock` token, phase 2 takes `&[StagedBlock]`
//!    and screens its length against the PUBLIC block count, and phase 3
//!    CONSUMES the token — so "a block staged after α" is not a line to move,
//!    it is a value that cannot be produced.
//! 3. **`M` is an unconstrained field vector.** Nothing range-checks it, nothing
//!    ties it to a count, and a `M` fitted to a known α pays for any witness at
//!    all. Same conclusion: commit-before-α is load-bearing, on its own —
//!    VOIDED by the same ordering, and recorded on `StagedBlock`'s doc.

use crate::goldilocks::{challenge_goldilocks2, lift, Goldilocks as B, Ext as E};
use crate::hash_pcs::{
    LigeroPcs, LigeroProofExt, MultilinearPcs, MultilinearPcsExt, MultilinearPcsProve,
};
use crate::logup_ftree::{commit_col_hiding, pad_table_ext, prove_ftree_side_at, FTreeGpu};
use crate::transcript::Transcript;
use ark_ff::Field;
use zkml_reduction::logup_ftree_verify::{
    absorb_e, multiplicity_hides, verify_ftree_shared, FTreeSharedTableProof, FTreeSideProof,
    SharedBlockSides, SHARED_ALPHA_INSTANCES,
};
use zkml_verifier::sound_inference::MIN_PCS_QUERIES;

// ---------------------------------------------------------------------------
// 1. THE BOUND, AND THE FLOOR
// ---------------------------------------------------------------------------

/// **The union Schwartz–Zippel bound of a shared-α instance, in bits** — the
/// number `verify_ftree_shared_with`'s doc asserts in prose and nothing in the
/// tree computes.
///
/// The cleared identity `Σ_b P_b·Π_{b'≠b}Q_{b'}·Q_t = P_t·Π_b Q_b` is a
/// polynomial in α of degree `Σ_b N_b + |table|` over the leaves of every side,
/// and α is uniform over GF(p²). `n_leaves` is the sum of the WITNESS sides'
/// PADDED leaf counts and `n_table` the PADDED table length, because those are
/// the multisets the trees are actually built over.
///
/// The `B` GKR reductions contribute their own sum-check terms — about
/// `Σ_b n_vars_b · 3 / p²`, i.e. `2^-111` at the reference layer for all 129
/// sides together. They are two orders below the α term and are not the reason
/// this arm is under the floor.
fn shared_alpha_bits(n_leaves: f64, n_table: f64) -> f64 {
    // p = 2^64 − 2^32 + 1, so log2(p²) is 128 to within 2^-31 of a bit.
    let log2_p2 = 2.0 * (18446744069414584321f64).log2();
    log2_p2 - (n_leaves + n_table).log2()
}

/// The reference layer, from `DISCHARGE_FLOOR.md` §8.11.6 and
/// `resident::attn::sound::causal_blocks`: `n_s_vars = 12`, four causal blocks
/// `(9,9)`, `(9,10)`, `(10,11)`, `(11,12)`, 32 heads — and, since
/// `wire::VERSION` 31 (issue #100 lever A), TWO witness sides per block
/// (`committed_wide_exp::SplitSides`): `2·2^(r+c)` element leaves (the residual's
/// two slots) plus `2·2^r` row leaves (`s_max`'s two slots, ONCE PER ROW).
///
/// Before v31 it was `N_LK_SLOTS · 2^(r+c) = 4·2^(r+c)` per block — the `s_max`
/// slots BROADCAST over every column of their row. See
/// [`reference_layer_leaves_before_v31`].
fn reference_layer_leaves() -> f64 {
    let per_head: f64 = [(9, 9), (9, 10), (10, 11), (11, 12)]
        .iter()
        .map(|&(r, c): &(u32, u32)| 2.0 * (2f64).powi((r + c) as i32) + 2.0 * (2f64).powi(r as i32))
        .sum();
    32.0 * per_head
}

/// The pre-v31 broadcast layout: `N_LK_SLOTS = 4` slots per POSITION, 32 heads.
fn reference_layer_leaves_before_v31() -> f64 {
    let per_head: f64 = [(9, 9), (9, 10), (10, 11), (11, 12)]
        .iter()
        .map(|&(r, c): &(u32, u32)| (2f64).powi((r + c) as i32))
        .sum();
    4.0 * 32.0 * per_head
}

/// The two witness sides of one reference block, as `shared_alpha_soundness_bits`
/// takes them — `committed_wide_exp::split_side_vars`'s `[r + c + 1, r + 1]`.
fn reference_layer_sides() -> Vec<usize> {
    let mut v = Vec::new();
    for _ in 0..32 {
        for (r, c) in [(9, 9), (9, 10), (10, 11), (11, 12)] {
            v.extend([r + c + 1, r + 1]);
        }
    }
    v
}

/// The reference `|table|`: `2^25 + 2^19` merged entries, and the fraction tree
/// is built over the PADDED length, `2^26`.
const REF_TABLE: f64 = 67108864.0;

/// **THE DOC'S NUMBER IS RIGHT AND ITS DERIVATION IS NOT.**
///
/// `DISCHARGE_FLOOR.md` §8.11.6 and `verify_ftree_shared_with`'s doc both write
/// `Σ_b N_b = 4 × 32 × 11 272 192`, and gloss the leading `4` as the block
/// count. `11 272 192` is ALREADY `Σ over the four causal blocks` of
/// `2^(n_row_vars + n_col_vars)` (`262 144 + 524 288 + 2 097 152 + 8 388 608`),
/// so the leading factor is `N_LK_SLOTS`, not blocks. The product is right by
/// the coincidence that both are 4 — the same misread of a shape constant as a
/// block count that the SAME COMMIT (`71bcd55`) corrected three paragraphs
/// above, where "12 blocks per head" was `n_s_vars`.
///
/// It matters because the two factors move independently: `N_LK_SLOTS` is a
/// property of the merged lookup's form and `CAUSAL_BLOCK_DEPTH` of the cover.
///
/// **`wire::VERSION` 31 (issue #100 lever A) changed the leading factor.** The
/// shared arm no longer broadcasts `s_max`'s two slots over the columns, so a
/// head-layer is `2·11 272 192 + 2·4 096 = 22 552 576` leaves per α, not
/// `4·11 272 192 = 45 088 768`. Note `11 272 192` is the cover's POSITIONS per
/// head-layer, not leaves, and not per proof. Whole-proof witness leaves:
///
/// ```text
///   before:  N_LK_SLOTS · H_q · INST · L · (43/64)·S²            = 172·L·S²
///   after:   H_q · INST · L · (2·(43/64)·S² + 2·S)               = 86·L·S² + 128·L·S
///   L = 16, S = 4096:  46 170 898 432  ->  23 093 837 824   (1.99927× fewer)
/// ```
///
/// (`Σ_blocks 2^r = S` because the cover's row ranges partition `[0, S)`.)
#[test]
fn the_union_bound_is_slots_times_heads_times_the_block_sum_not_blocks() {
    let per_head: f64 = [(9, 9), (9, 10), (10, 11), (11, 12)]
        .iter()
        .map(|&(r, c): &(u32, u32)| (2f64).powi((r + c) as i32))
        .sum();
    assert_eq!(per_head, 11_272_192.0, "the doc's 11 272 192 is the FOUR-BLOCK sum, per head");
    assert_eq!(
        reference_layer_leaves_before_v31(),
        4.0 * 32.0 * per_head,
        "…so the doc's product is right, and its stated factoring (`4 blocks`) is not: the \
         leading 4 is N_LK_SLOTS"
    );
    let rows_per_head: f64 = [9, 9, 10, 11].iter().map(|&r: &i32| (2f64).powi(r)).sum();
    assert_eq!(rows_per_head, 4096.0, "the cover's row ranges partition [0, S)");
    assert_eq!(reference_layer_leaves(), 32.0 * (2.0 * per_head + 2.0 * rows_per_head));
    assert_eq!(reference_layer_leaves(), 32.0 * 22_552_576.0, "v31: 22 552 576 per head-layer");
    // The whole proof, both α's, 16 layers — `86·L·S² + 128·L·S`.
    let (l, s) = (16.0, 4096.0);
    let proof_leaves = 2.0 * l * reference_layer_leaves();
    assert_eq!(proof_leaves, 86.0 * l * s * s + 128.0 * l * s);
    assert_eq!(proof_leaves, 23_093_837_824.0);
    assert_eq!(2.0 * l * reference_layer_leaves_before_v31(), 172.0 * l * s * s);
    assert_eq!(2.0 * l * reference_layer_leaves_before_v31(), 46_170_898_432.0);

    let bits = shared_alpha_bits(reference_layer_leaves(), REF_TABLE);
    assert!(
        (bits - 98.445).abs() < 0.01,
        "the reference layer's one-α union bound is {bits:.3} bits; v31 says 98.445"
    );
    let before = shared_alpha_bits(reference_layer_leaves_before_v31(), REF_TABLE);
    assert!((before - 97.508).abs() < 0.01, "pre-v31 one α was {before:.3}; the doc says 97.508");
    // The control the doc quotes against: ONE block, the largest of the four,
    // pre-v31 layout (`4·2^23` leaves).
    let per_block = shared_alpha_bits(4.0 * (2f64).powi(23), REF_TABLE);
    assert!(
        (per_block - 101.4).abs() < 0.15,
        "the per-block arm is {per_block:.2} bits; the doc says 101.3"
    );
}

/// **THE ARM SHIPPED BELOW THE REPO'S SOUNDNESS FLOOR AND NOTHING GATED IT —
/// AND THAT IS NOW A COMPUTED GATE AT THREE SHAPES.**
///
/// Was `#[ignore]`d and LIVE as
/// `the_shared_alpha_arm_ships_below_the_repo_soundness_floor`.
/// `hash_pcs::MIN_SOUNDNESS_BITS` is 100. The shared-α arm's union bound at the
/// reference layer was `2^-97.5` on ONE α. Every Ligero opening in this repo is
/// held against that floor by `hiding_is_a_promise_here`; the membership
/// argument is held against it by `embed_scatter::membership_soundness_bits`,
/// which exists precisely because `wire::VERSION` 20 found a `2^-95.5` UNION
/// bound below it and called that a `Break::Soundness` defect — "a v19 verifier
/// accepts an argument below the floor". This arm reproduced that shape exactly,
/// in the same month, and shipped it as "a 3.9-bit loss, and it is the only
/// soundness price of the arm". 3.9 bits was not the price. The price was the
/// floor.
///
/// **THE FIXTURE COULD NOT SEE IT** — `layer_fixture`'s three tiny blocks are
/// `2^-110` on one α, which is why every green test in `committed_wide_exp::tests`
/// stayed green. Same blind spot v20 had, and the reason the ONE-α figure is
/// asserted below as a CONTROL: an instance count that silently went back to 1
/// would make this test go red at the reference layer and nowhere else.
///
/// **THE FIX, PRICED.** `Σ_b N_b` is the layer's whole witness multiset, so no
/// engineering inside the arm moves it; only the SCOPE of α or the number of α's
/// does.
///
/// | route | bound | table sides per reference proof | vs per-block |
/// |---|---:|---:|---:|
/// | per-block (v22) | `2^-101.4` | 2 048 | 1× |
/// | as shipped at v24, per layer | `2^-97.5` | 16 | 128× |
/// | α per 4 heads (16 blocks), broadcast `s_max` | `2^-100.117` | 128 | 16× |
/// | α per 4 heads (16 blocks), per-row `s_max` (v31 layout) | `2^-100.771` | 128 | 16× |
/// | per layer × 2 independent α (v25) | `2^-195.0` | 32 | 64× |
/// | **per layer × 2 α, per-row `s_max` (v31, BUILT)** | **`2^-196.9`** | **32** | **64×** |
///
/// The 4-head figure was written `2^-100.4` here, in `FLAGS.md` and in
/// `DISCHARGE_FLOOR.md` until 2026-10-01; the shipped
/// `shared_alpha_soundness_bits` at 16 blocks of `[20,21,23,25]` and `2^26`
/// gives **100.117**, and no input reproduces 100.4
/// (`docs/findings/leaf-count-scope-2026-10-01.md` §3.2). Asserted below.
///
/// The fourth route is `embed_scatter::MEMBERSHIP_FOLDS` applied here and is the
/// one built: two instances, both required to accept, the second α squeezed
/// after the whole of the first instance's transcript, and the bound squares. It
/// costs 2× the lookup (`B` witness sides and a table side, twice) plus one
/// extra set of per-block column openings — the LEAF TIE, without which the
/// second instance is about a multiset chosen after its own α and the bound does
/// not square. The third route keeps one instance and caps the scope; 4 heads is
/// the largest scope that clears the floor, computed below, and it is not what
/// is built because 0.117 bits of margin (0.771 under the v31 layout) is one
/// sequence-length doubling away from being negative again.
#[test]
fn the_shared_alpha_arm_clears_the_repo_soundness_floor() {
    use zkml_reduction::hash_pcs::MIN_SOUNDNESS_BITS;
    use zkml_reduction::logup_ftree_verify::{shared_alpha_soundness_bits, SHARED_ALPHA_INSTANCES};

    // THE REFERENCE LAYER: 4 causal blocks × 32 heads, TWO sides per block since
    // v31 (`[r + c + 1, r + 1]`, `split_side_vars`), table `2^26`.
    let ref_sides = reference_layer_sides();
    let bits = shared_alpha_soundness_bits(&ref_sides, 26);
    assert!(
        bits >= MIN_SOUNDNESS_BITS,
        "BREAK: the shared-α arm establishes its union statement at {bits:.2} bits at the \
         reference layer, below the {MIN_SOUNDNESS_BITS}-bit floor this repo holds every other \
         argument to"
    );
    assert!((bits - 196.889).abs() < 0.01, "the reference layer is {bits:.3} bits; v31 says 196.889");

    // THE CONTROL, and it is the whole point of the gate: ONE α is BELOW the
    // floor at this shape. An instance that silently did nothing — a second α
    // squeezed and then ignored, a codec that read one side twice — lands here.
    let one_alpha = bits / SHARED_ALPHA_INSTANCES as f64;
    assert!(
        one_alpha < MIN_SOUNDNESS_BITS,
        "the ONE-α control is {one_alpha:.2} bits and must be BELOW the floor, or this gate is \
         vacuous and the second α is buying nothing"
    );
    assert!((one_alpha - 98.445).abs() < 0.01, "one α is {one_alpha:.3}; v31 says 98.445");

    // THE PRE-v31 LAYOUT, pinned so the move is visible: `r + c + 2`, one side.
    let mut old_sides: Vec<usize> = Vec::new();
    for _ in 0..32 {
        for (r, c) in [(9, 9), (9, 10), (10, 11), (11, 12)] {
            old_sides.push(r + c + 2);
        }
    }
    let old = shared_alpha_soundness_bits(&old_sides, 26);
    assert!((old - 195.016).abs() < 0.01, "pre-v31 the layer was {old:.3}; the doc says 195.016");

    // THE 4-HEAD SCOPE, one α (route 3 of the table): 100.117 broadcast, 100.771
    // per-row. NOT 100.4.
    let g4_old = shared_alpha_soundness_bits(&old_sides[..16], 26) / SHARED_ALPHA_INSTANCES as f64;
    let g4_new = shared_alpha_soundness_bits(&ref_sides[..32], 26) / SHARED_ALPHA_INSTANCES as f64;
    assert!((g4_old - 100.117).abs() < 0.01, "4-head scope, broadcast: {g4_old:.3}");
    assert!((g4_new - 100.771).abs() < 0.01, "4-head scope, per-row: {g4_new:.3}");

    // THE PER-BLOCK CONTROL: one block, the largest of the four, four slots.
    let per_block = shared_alpha_soundness_bits(&[25], 26) / SHARED_ALPHA_INSTANCES as f64;
    assert!(
        (per_block - 101.4).abs() < 0.15,
        "the per-block arm is {per_block:.2} bits; the doc says 101.3"
    );

    // THE GATE FIXTURE: `layer_fixture`'s three blocks `(2,3)`, `(2,2)`, `(1,2)`,
    // two sides each since v31, merged table `2^18`.
    let fx = shared_alpha_soundness_bits(&[6, 3, 5, 3, 4, 2], 18);
    assert!(fx >= MIN_SOUNDNESS_BITS, "the fixture must clear the floor too: {fx:.2}");
    assert!((fx - 220.0).abs() < 0.5, "the fixture is {fx:.2} bits; the report says 220.0");
    assert!(
        fx / SHARED_ALPHA_INSTANCES as f64 >= MIN_SOUNDNESS_BITS,
        "…and the fixture CLEARED the floor on one α ({:.2}), which is exactly why a doc-only \
         bound could not catch this and a computed one does",
        fx / SHARED_ALPHA_INSTANCES as f64
    );
}

/// The red team's own arithmetic, independent of the shipped function, against
/// it. Two derivations of one number is what makes either of them evidence.
#[test]
fn the_shipped_bound_agrees_with_this_modules_own_arithmetic() {
    use zkml_reduction::logup_ftree_verify::{shared_alpha_soundness_bits, SHARED_ALPHA_INSTANCES};
    let shipped =
        shared_alpha_soundness_bits(&reference_layer_sides(), 26) / SHARED_ALPHA_INSTANCES as f64;
    let mine = shared_alpha_bits(reference_layer_leaves(), REF_TABLE);
    // The shipped one SUMS the GKR sum-check terms as well, which are `2^-111.5`
    // here — two orders below, so the two agree to well under a hundredth of a
    // bit, and the sign is the conservative one.
    assert!(
        shipped <= mine && (mine - shipped) < 0.01,
        "the shipped bound is {shipped:.4} and this module's own is {mine:.4}"
    );
}

// ---------------------------------------------------------------------------
// 2. α's BINDING SET — the forgery the caller's phase-1 loop is all that stops
// ---------------------------------------------------------------------------

fn pcs() -> LigeroPcs {
    LigeroPcs { queries: MIN_PCS_QUERIES }
}

/// A public table of 96 distinct entries — `merged`'s shape in
/// `logup_ftree::virtual_tests`, flattened. Padded to `2^7` by `pad_table_ext`.
fn table96() -> Vec<E> {
    (0..96u64).map(|i| lift(B::from(i))).collect()
}

/// Build a whole shared-α argument by hand — every instance — at α's the caller
/// supplies the transcript for. `sides_vals` are the witness sides' leaves, `m`
/// the multiplicity vector over the UNPADDED table.
///
/// `choose` is handed the instance index and its α, AFTER `M` and the table are
/// bound, and returns that instance's sides' leaves. THAT is the knob: the
/// shipped arm's caller has already absorbed every block's committed columns by
/// this point and ties every instance's leaf claim back to them, so an honest
/// prover's `choose` ignores both arguments.
fn hand_built_instance(
    table: &[E],
    m: &[u64],
    choose: impl Fn(usize, E) -> Vec<Vec<E>>,
    t: &mut Transcript,
) -> Option<(Vec<Vec<FTreeSideProof>>, FTreeSharedTableProof)> {
    let pcs = pcs();
    let gpu = FTreeGpu::from_env();
    let (t_pad, m_pad) = pad_table_ext(table, m);
    let n_t = t_pad.len().trailing_zeros() as usize;
    let (m_prover, m_comm) = commit_col_hiding(&pcs, &m_pad, n_t, false);

    // The verifier's order, exactly: table, then `M`'s root, then the α's.
    absorb_e(t, table);
    pcs.absorb_commitment_root(&m_comm, t);

    let mut per_inst: Vec<(Vec<FTreeSideProof>, FTreeSideProof, E, LigeroProofExt)> = Vec::new();
    for k in 0..SHARED_ALPHA_INSTANCES {
        let alpha = challenge_goldilocks2(t);
        let mut sides = Vec::new();
        for vals in &choose(k, alpha) {
            let (side, _z, _p, _q) = prove_ftree_side_at(vals, None, alpha, t, gpu)?;
            sides.push(side);
        }
        let (tab_side, zeta_t, _pt, _qt) =
            prove_ftree_side_at(&t_pad, Some(&m_pad), alpha, t, gpu)?;
        let (m_at, m_at_proof) = pcs.open_ext(&m_prover, &zeta_t, t);
        per_inst.push((sides, tab_side, m_at, m_at_proof));
    }
    let (s1, tab1, mat1, mpf1) = per_inst.pop()?;
    let (s0, tab0, mat0, mpf0) = per_inst.pop()?;
    Some((
        vec![s0, s1],
        FTreeSharedTableProof {
            m_comm,
            tab: [tab0, tab1],
            m_at: [mat0, mat1],
            m_at_proof: [mpf0, mpf1],
        },
    ))
}

/// `sides[instance][block]` -> the per-block view the verifier takes.
fn check(
    table: &[E],
    n_vars: &[usize],
    sides: &[Vec<FTreeSideProof>],
    shared: &FTreeSharedTableProof,
) -> bool {
    let per_block: Vec<SharedBlockSides<'_>> = (0..n_vars.len())
        .map(|b| SharedBlockSides(std::array::from_fn(|k| &sides[k][b])))
        .collect();
    let mut tv = Transcript::new(b"rt-shared-alpha");
    verify_ftree_shared(table, n_vars, &per_block, shared, &pcs(), &mut tv, false).is_some()
}

/// **A SIDE CHOSEN AFTER α CANCELS AN ILLEGAL VALUE IN ANOTHER SIDE, EXACTLY —
/// IN EVERY INSTANCE, BECAUSE THE PRIMITIVE BINDS NO LEAVES.**
///
/// The union identity is `Σ_b Σ_i 1/(α − w_{b,i}) = Σ_j M_j/(α − t_j)`. Put an
/// illegal `u ∉ table` in side 0 and `v = 2α − u` in side 1: `α − v = −(α − u)`,
/// so the two extra terms sum to ZERO and the identity closes over an `M` that
/// counts only the legal values. `verify_ftree_shared_with` ACCEPTS it, and a
/// SECOND independent α does not help at all — the forger simply answers each
/// α with its own `v`, because nothing in this primitive says the two instances
/// are about the same leaves.
///
/// That is not a bug in the primitive — its doc says so. It is the measurement
/// of what that sentence is worth, and it now has TWO answers above it:
///
/// * **the ordering is a type.** `committed_wide_exp::verify_wexp_stage` returns
///   a `StagedBlock` that nothing else in the workspace can construct, phase 2
///   takes `&[StagedBlock]` and screens the count against public shape, and
///   phase 3 consumes it. "Move one `verify_wexp_stage` call below the lookup"
///   is no longer one line: the token would have to exist before the function
///   that produces it runs, so **this forgery is UNCONSTRUCTIBLE at the wide-exp
///   layer at the type level**, not merely unbuilt.
/// * **the leaves are tied per instance.**
///   `committed_wide_exp::verify_wexp_block_finish` rebuilds the merged lookup
///   witness at EVERY instance's `ζ_k` out of openings of that block's committed
///   columns, which is what makes the two α's challenges on the SAME polynomial
///   and the bound square. `a_second_instance_side_that_is_not_the_blocks_own_
///   is_refused` is that gate.
///
/// The control here is the same forgery with `v` chosen BEFORE α: refused.
#[test]
fn a_side_chosen_after_alpha_cancels_an_illegal_value_in_another_side() {
    let table = table96();
    let u = lift(B::from(4242u64)); // not a table entry
    let legal = |k: u64| lift(B::from(k % 96));

    // `M` counts the 62 legal leaves — 31 per side — and nothing else.
    let mut m = vec![0u64; table.len()];
    for k in 0..31u64 {
        m[(k % 96) as usize] += 1;
        m[((k + 40) % 96) as usize] += 1;
    }

    // THE FORGERY: side 1's last leaf is picked once that instance's α is known.
    let mut tf = Transcript::new(b"rt-shared-alpha");
    let (sides, shared) = hand_built_instance(
        &table,
        &m,
        |_k, alpha| {
            let mut s0: Vec<E> = (0..31u64).map(legal).collect();
            s0.push(u);
            let mut s1: Vec<E> = (0..31u64).map(|k| legal(k + 40)).collect();
            s1.push(E::from(2u64) * alpha - u);
            vec![s0, s1]
        },
        &mut tf,
    )
    .expect("the fitted instance proves");
    assert!(
        check(&table, &[5, 5], &sides, &shared),
        "BREAK (by construction, and it is the point): a witness value in NO table position \
         verifies, because a SECOND side chosen after α cancels it — in every instance. α's \
         binding set is the whole argument and the CALLER is the only thing that binds it."
    );

    // THE CONTROL: the same two illegal leaves, chosen before any α.
    let mut tc = Transcript::new(b"rt-shared-alpha");
    let ctl = hand_built_instance(
        &table,
        &m,
        |_k, _alpha| {
            let mut s0: Vec<E> = (0..31u64).map(legal).collect();
            s0.push(u);
            let mut s1: Vec<E> = (0..31u64).map(|k| legal(k + 40)).collect();
            s1.push(lift(B::from(4243u64)));
            vec![s0, s1]
        },
        &mut tc,
    )
    .expect("it still PROVES — the prover's refusal is `multiplicities_ext`, which is not here");
    assert!(
        !check(&table, &[5, 5], &ctl.0, &ctl.1),
        "two illegal leaves chosen independently of α must be refused"
    );
}

/// **`M` IS AN UNCONSTRAINED FIELD VECTOR.** Nothing range-checks it, nothing
/// ties it to a count, and `commit_col_hiding` takes any `&[B]` at all. A `M`
/// fitted to a KNOWN α pays for any witness value whatsoever: adding
/// `δ = (α − t_0)/(α − u)` to `M_0` moves the table side by exactly `1/(α − u)`,
/// which is the illegal leaf's contribution.
///
/// The arithmetic is asserted directly, and then the shipped order is asserted
/// to refuse it — because `M`'s root is absorbed BEFORE α, so changing `M`
/// changes α and the fit evaporates. This is the second half of the same
/// finding: the arm is sound because of an ORDER, and for no other reason.
#[test]
fn a_multiplicity_fitted_to_a_known_alpha_pays_for_any_witness_at_all() {
    let table = table96();
    let u = lift(B::from(4242u64));
    let legal = |k: u64| lift(B::from(k % 96));
    let mut m = vec![0u64; table.len()];
    for k in 0..31u64 {
        m[(k % 96) as usize] += 1;
        m[((k + 40) % 96) as usize] += 1;
    }

    // α as the honest instance squeezes it.
    let mut t = Transcript::new(b"rt-shared-alpha");
    let pcs = pcs();
    let (t_pad, m_pad) = pad_table_ext(&table, &m);
    let n_t = t_pad.len().trailing_zeros() as usize;
    let (_pr, m_comm) = commit_col_hiding(&pcs, &m_pad, n_t, false);
    absorb_e(&mut t, &table);
    pcs.absorb_commitment_root(&m_comm, &mut t);
    let alpha = challenge_goldilocks2(&mut t);

    // THE FIT. `δ` is a field element, not a count — and `M_0 + δ` is what the
    // table side would be committed to.
    let delta = (alpha - table[0]) * (alpha - u).inverse().expect("α ≠ u");
    let witness_extra = (alpha - u).inverse().unwrap();
    let table_extra = delta * (alpha - table[0]).inverse().unwrap();
    assert_eq!(
        witness_extra, table_extra,
        "a multiplicity fitted to a known α pays for a leaf in NO table position, exactly"
    );
    // …and `δ` is not a count: it is a full-width field element.
    assert!(
        delta != E::from(0u64) && delta != E::from(1u64),
        "the fitted multiplicity is a field element, which the commitment accepts and no clause \
         in `verify_ftree_shared_with` narrows"
    );

    // THE SHIPPED ORDER REFUSES IT: `M`'s root is absorbed before α, so the
    // fitted column moves α and the fit is void.
    let mut m2 = m_pad.clone();
    m2[0] += B::from(7u64);
    let (_pr2, m_comm2) = commit_col_hiding(&pcs, &m2, n_t, false);
    let mut t2 = Transcript::new(b"rt-shared-alpha");
    absorb_e(&mut t2, &table);
    pcs.absorb_commitment_root(&m_comm2, &mut t2);
    let alpha2 = challenge_goldilocks2(&mut t2);
    assert_ne!(
        alpha, alpha2,
        "BREAK: changing the aggregated multiplicity column must move α — that absorb is the \
         only thing making `M` a commitment rather than a free parameter"
    );
}

// ---------------------------------------------------------------------------
// 3. THE LAYER VERIFIER
// ---------------------------------------------------------------------------

/// **EVERY WITNESS SIDE IS IN THE SUM, AND DROPPING ONE IS REFUSED.** The
/// identity is checked ONCE, over `Σ_b P_b/Q_b` — never per block — so a
/// verifier that walked `B − 1` sides would still reach a comparison and could
/// still accept. It does not: the summed fraction is short by that block's
/// contribution.
///
/// The live caller additionally pins `B` itself from PUBLIC shape
/// (`hp.wide_exp_c.len() != causal_blocks(ns, nd).len()`), so a prover cannot
/// choose how many sides it ships; this gate is the arithmetic half.
#[test]
fn the_layer_identity_sums_every_witness_side() {
    use crate::committed_wide_exp::tests::{layer_fixture, shared_on, shared_prove, shared_verify};
    use crate::committed_wide_exp::{TabExp, WexpParams};
    let _a = shared_on();
    let tab = TabExp::new(crate::committed_wide_exp::tests::CFG).unwrap();
    let (blocks, claims) = layer_fixture(&tab, 0x5A1D);
    let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();

    let mut tp = Transcript::new(b"cwexp-drop");
    let (proofs, shared) = shared_prove(&tab, &blocks, &claims, &mut tp).expect("proves");
    let mut tv = Transcript::new(b"cwexp-drop");
    assert!(
        shared_verify(&tab, &ps, &proofs, &shared, &claims, &mut tv).is_some(),
        "control: the honest three-block layer verifies"
    );

    // The same table side, two of the three witness sides.
    let mut tv2 = Transcript::new(b"cwexp-drop");
    assert!(
        shared_verify(&tab, &ps[..2], &proofs[..2], &shared, &claims[..2], &mut tv2).is_none(),
        "BREAK: a layer that omits a block's witness side must not verify against the table side \
         that paid for it"
    );
}

/// **THE SHARED ARM STILL PUBLISHES THE ROW DENOMINATORS IN PLAINTEXT.**
///
/// `CommittedWideExpProof::denom` is a `Vec<u64>`, one per row, absorbed into
/// the statement by `absorb_statement` and counted into `reveal_bytes` by the
/// prover. It is `Σ_c exp(score_c − s_max)` per row — a per-row scalar function
/// of that row's scores — and the committed wide-exp arm exists to keep exactly
/// that class of number off the wire. Sharing α changes nothing about it; the
/// aggregated `M` hiding (`9c8e6b8`) changes nothing about it either.
///
/// Recorded as a gate so the claim "the residual never crosses the wire" is
/// read with its exception attached.
#[test]
fn the_shared_arm_publishes_one_plaintext_denominator_per_row() {
    use crate::committed_wide_exp::tests::{layer_fixture, shared_on, shared_prove};
    use crate::committed_wide_exp::TabExp;
    let _a = shared_on();
    let tab = TabExp::new(crate::committed_wide_exp::tests::CFG).unwrap();
    let (blocks, claims) = layer_fixture(&tab, 0xD0D0);
    let mut tp = Transcript::new(b"cwexp-denom");
    let (proofs, _shared) = shared_prove(&tab, &blocks, &claims, &mut tp).expect("proves");
    for ((p, _), cp) in blocks.iter().zip(&proofs) {
        assert_eq!(cp.denom.len(), p.rows(), "one plaintext u64 per row, on every block");
        assert!(
            cp.denom.iter().any(|&d| d != 0),
            "…and they are the live row sums, not a placeholder"
        );
    }
}

/// **THE AGGREGATED COLUMN CAN HIDE AT THE WIDE EXP'S WIDTHS, AND THE CEILING
/// IS A WIDTH AND NOT A POLICY.** `9c8e6b8` wired `multiplicity_hides` into the
/// shared arm; the cast family shows the same seam can answer `false` at every
/// reachable shape. The wide exp runs at `MIN_PCS_QUERIES` and its merged table
/// is `2^18` at the unit fixture and `2^26` at reference, so the pad is
/// available at both — but the width is what decides, not the profile, and a
/// hand-built narrow instance (`n_t = 7`, this module's own) cannot pad at all.
/// Read a hiding claim with the width it was measured at attached.
#[test]
fn the_aggregated_multiplicity_column_hides_at_reference_but_not_at_every_fixture() {
    let q = MIN_PCS_QUERIES;
    assert!(multiplicity_hides(26, q, true), "reference: n_t = 26 pads");
    assert!(!multiplicity_hides(26, q, false), "…and an open run does not");
    // The hand-built fixture above is n_t = 7 and CANNOT pad — `pad_len` is 0
    // below the width where `K_MAX_OPENINGS·T` fits in half the codeword rows.
    assert!(
        !multiplicity_hides(7, q, true),
        "a narrow fixture cannot hide its multiplicity column whatever the policy says — the \
         same ceiling `the_cast_family_cannot_hide_its_multiplicities_at_t_40` names"
    );
}

/// **THE LEAF TIE IS WHAT MAKES THE SECOND α WORTH ANYTHING** — `wire::VERSION`
/// 25.
///
/// `shared_alpha_soundness_bits` squares the per-α probability, and that step
/// assumes both instances are challenges on the SAME polynomial — i.e. that
/// every instance's tree was built over THIS block's committed columns.
/// `a_side_chosen_after_alpha_cancels_an_illegal_value_in_another_side` shows
/// the primitive does not say so on its own. What says so is
/// `verify_wexp_block_finish`, which opens the block's columns at EVERY
/// instance's `ζ_k` and rebuilds the merged lookup witness there.
///
/// The forgery executed: substitute instance 0's witness side for instance 1's.
/// It is a perfectly well-formed `FTreeSideProof` — it just belongs to the other
/// α. Without the second set of openings the layer would have no way to notice.
#[test]
fn a_second_instance_side_that_is_not_the_blocks_own_is_refused() {
    use crate::committed_wide_exp::tests::{layer_fixture, shared_on, shared_prove, shared_verify};
    use crate::committed_wide_exp::{TabExp, WexpLookup, WexpParams};
    let _a = shared_on();
    let tab = TabExp::new(crate::committed_wide_exp::tests::CFG).unwrap();
    let (blocks, claims) = layer_fixture(&tab, 0x7E51);
    let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();

    let mut tp = Transcript::new(b"cwexp-tie");
    let (mut proofs, shared) = shared_prove(&tab, &blocks, &claims, &mut tp).expect("proves");
    let mut tv = Transcript::new(b"cwexp-tie");
    assert!(
        shared_verify(&tab, &ps, &proofs, &shared, &claims, &mut tv).is_some(),
        "control: the honest two-α layer verifies"
    );

    // THE FORGERY: block 0's second instance becomes a copy of its first.
    match &mut proofs[0].lookup {
        WexpLookup::FTreeShared(sides) => {
            assert_eq!(sides.len(), SHARED_ALPHA_INSTANCES, "two witness sides per block");
            sides[1] = sides[0].clone();
        }
        other => panic!("the shared arm must carry witness sides, got {:?}", other.arm()),
    }
    let mut tv2 = Transcript::new(b"cwexp-tie");
    assert!(
        shared_verify(&tab, &ps, &proofs, &shared, &claims, &mut tv2).is_none(),
        "BREAK: a second-instance witness side that is not this block's own at this α must be \
         refused — otherwise the second α is a challenge on a polynomial the prover chose after \
         seeing it, and `shared_alpha_soundness_bits` is not entitled to square anything"
    );
}

/// **THE LOOKUP CANNOT RUN WITHOUT EVERY BLOCK STAGED** — the runtime half of
/// H2, whose type half is that a `StagedBlock` has no constructor outside
/// `verify_wexp_stage`.
///
/// `B` is PUBLIC (`causal_blocks × n_q_heads`), so a layer that staged `B − 1`
/// blocks and then ran the lookup is refused before a challenge is squeezed —
/// not because the arithmetic later disagrees (it does; that is
/// `the_layer_identity_sums_every_witness_side`), but because the count is
/// screened at the phase boundary.
#[test]
fn the_shared_lookup_cannot_run_without_every_block_staged() {
    use crate::committed_wide_exp::tests::{
        layer_fixture, shared_on, shared_prove, shared_verify_at,
    };
    use crate::committed_wide_exp::{TabExp, WexpParams};
    let _a = shared_on();
    let tab = TabExp::new(crate::committed_wide_exp::tests::CFG).unwrap();
    let (blocks, claims) = layer_fixture(&tab, 0x51A6);
    let ps: Vec<WexpParams> = blocks.iter().map(|(p, _)| *p).collect();
    let mut tp = Transcript::new(b"cwexp-count");
    let (proofs, shared) = shared_prove(&tab, &blocks, &claims, &mut tp).expect("proves");

    let mut tv = Transcript::new(b"cwexp-count");
    assert!(
        shared_verify_at(&tab, &ps, &proofs, &shared, &claims, &mut tv, false, ps.len()).is_some(),
        "control: `B` tokens for a `B`-block layer verifies"
    );
    // TWO tokens where the public shape says THREE.
    let mut tv2 = Transcript::new(b"cwexp-count");
    assert!(
        shared_verify_at(&tab, &ps[..2], &proofs[..2], &shared, &claims[..2], &mut tv2, false, ps.len())
            .is_none(),
        "BREAK: phase 2 must refuse a `staged` shorter than the layer's public block count"
    );
}

/// **THE OPENING METER, RE-PRICED FOR TWO α's** — `K_MAX_OPENINGS` = 6.
///
/// `smax-pad-0917` made the three `s_max` limb columns HIDE under a private
/// profile, so `LigeroProverState::charge_open`'s ceiling is LIVE on that family
/// for the first time (`pad_cols == 0` short-circuits it on an open commitment,
/// which is why it never fired before). Doubling the lookup instances doubles
/// that family's lookup-point openings, so the count has to be re-derived rather
/// than assumed, and it has to be derived at BOTH privacy classes because they
/// are different commitments.
///
/// | column | at the lookup point | at `pt_s` | total | hiding? |
/// |---|---:|---:|---:|---|
/// | `SM_LO` | `SHARED_ALPHA_INSTANCES` = 2 | 1 | **3** | under a private profile |
/// | `SM_T0` | 2 | 0 | **2** | under a private profile |
/// | `SM_HI` | 2 | 1 | **3** | under a private profile |
/// | `C_E` (element arity) | 2 | 2 × `D1_OPENS` + `zlo` + `exp_claim` = 4 | **6** | NEVER |
///
/// **`C_E` sits EXACTLY on the ceiling and must not move.** It is unmetered only
/// because the element-arity columns are committed non-hiding — the open
/// activation-commitment hole `docs/findings/activation-commitment-hiding.md`
/// prices. The day that family hides, a third α or one more opening panics, and
/// this gate is where that is written down. The `s_max` family has 3 of 6 and
/// therefore one more instance of headroom.
#[test]
fn the_opening_meter_is_re_priced_for_two_alphas_at_both_privacy_classes() {
    use crate::committed_wide_exp::tests::{layer_fixture, shared_on, shared_prove_at};
    use crate::committed_wide_exp::{TabExp, C_E, D1_OPENS, N_COLS, N_SM_COLS, SM_HI, SM_LO};
    use zkml_reduction::hash_pcs::K_MAX_OPENINGS;
    let _a = shared_on();
    // The UNFUSED opening census, pinned: an ambient private profile sets
    // `ZKML_WEXP_FUSED=1` since 2026-09-23, and the fused arm has no per-column
    // openings for this gate to count.
    let _u = zkml_reduction::committed_wide_exp::WexpFusedOverride::on(false);
    let tab = TabExp::new(crate::committed_wide_exp::tests::CFG).unwrap();

    for private in [false, true] {
        let (blocks, claims) = layer_fixture(&tab, 0x3E7E);
        let mut tp = Transcript::new(b"cwexp-meter");
        // THE PROVE ITSELF IS HALF THE GATE: `charge_open` is a PANIC, not a
        // `Result`, so a family over its ceiling does not return here at all.
        let (proofs, _shared) = shared_prove_at(&tab, &blocks, &claims, &mut tp, private)
            .expect("the honest layer proves at both privacy classes");

        for cp in &proofs {
            // Derived from the proof's own opening vectors, not from a literal.
            let ni = cp.open_lk.len() / N_COLS;
            assert_eq!(ni, SHARED_ALPHA_INSTANCES, "one set of lookup openings per α");
            assert_eq!(cp.open_sm_lk.len(), N_SM_COLS * ni, "…and one s_max set per α");

            let mut sm = [0usize; N_SM_COLS];
            for c in 0..N_SM_COLS {
                sm[c] += ni; // the lookup point, once per instance
            }
            for &col in &[SM_LO, SM_HI] {
                sm[col] += 1; // `pt_s`, once for the emitted claim
            }
            assert_eq!(sm, [3, 2, 3], "private={private}: the s_max family's opening counts");
            assert!(
                *sm.iter().max().unwrap() <= K_MAX_OPENINGS,
                "private={private}: the s_max family is over the {K_MAX_OPENINGS}-opening \
                 ceiling the hiding pad is sized for"
            );
            // The `s_max` commitments hide exactly when the run is private —
            // which is what makes the count above a METERED one, not a free one.
            assert!(
                cp.sm_comms.iter().all(|cm| cm.hide == private),
                "private={private}: the s_max hiding class must be the run's"
            );

            // THE ELEMENT-ARITY FAMILY, which is the one at the ceiling.
            let c_e = ni                                                    // lookup points
                + D1_OPENS.iter().filter(|&&(col, _)| col == C_E).count()   // τ and the row point
                + 1                                                         // the zero-check point
                + 1; // `exp_claim.point`
            assert_eq!(
                c_e, K_MAX_OPENINGS,
                "private={private}: `C_E` sits EXACTLY on the ceiling at \
                 SHARED_ALPHA_INSTANCES = {SHARED_ALPHA_INSTANCES}. One more opening, or one \
                 more α, needs a larger K and its T — do not let this move"
            );
            assert!(
                cp.col_comms.iter().all(|cm| !cm.hide),
                "the element-arity columns are NOT hiding, which is the only reason `C_E` at \
                 the ceiling does not fire `charge_open` — and the open-activation hole \
                 `activation-commitment-hiding.md` prices"
            );
        }
    }
}
