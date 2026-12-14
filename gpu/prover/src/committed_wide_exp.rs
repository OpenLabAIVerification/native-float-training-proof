//! **The 2-position committed wide-exp, PROVER half.**
//!
//! The verifier half — and the whole design, the two derived bounds and the
//! reason the exp vector does not move — is
//! [`zkml_reduction::committed_wide_exp`], re-exported below so call sites spell
//! one path. What is here is only what needs `LigeroProverState`, a type
//! `zkml-reduction` may not name (`tcb_scan::banned_prover_names`); the split
//! follows `committed_cast_lean`'s precedent exactly.

pub use zkml_reduction::committed_wide_exp::*;

use crate::committed_cast::prove_logup_virtual_ext;
use crate::goldilocks::{challenge_goldilocks2, Goldilocks as B, Ext as E};
use crate::hash_pcs::{
    commit_owned_maybe_gpu, LigeroCommitment, LigeroPcs, LigeroProofExt, LigeroProverState,
    MultilinearPcs, MultilinearPcsExt, MultilinearPcsProve,
};
use crate::logup_ftree::{
    absorb_e, commit_col_hiding, folded_leaf, pad_table_ext, prove_ftree_side_at,
    prove_ftree_side_folded, FTreeGpu,
};
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::{eval_base_at_ext, prove3_ext_stacked};
use crate::transcript::Transcript;
use zkml_reduction::committed_cast_logup::ExtTableIndex;
use zkml_reduction::logup_ftree_verify::{
    FTreeSharedTableProof, FTreeSideProof, SHARED_ALPHA_INSTANCES,
};

/// Log2 of the rows per task of [`build_witness_rows`] on the prove path.
pub const WEXP_WITNESS_CHUNK_LOG: usize = 4;

/// `ZKML_WEXP_WITNESS_PAR`: cost only (`FLAGS.md`).
pub fn wexp_witness_par_on() -> bool {
    crate::runtime::flag("ZKML_WEXP_WITNESS_PAR")
}

/// [`build_witness`] per `2^k` rows, written back by position.
pub fn build_witness_rows(
    p: &WexpParams,
    tab: &TabExp,
    s_max: &[B],
    rho: &[i64],
    k: usize,
) -> Option<WexpWitness> {
    use rayon::prelude::*;
    use std::mem::MaybeUninit;
    let (rows, cols) = (p.rows(), p.cols());
    if k >= p.n_row_vars || s_max.len() != rows || rho.len() != rows * cols {
        return build_witness(p, tab, s_max, rho);
    }
    let width = 1usize << k;
    let mut cs: Vec<Vec<B>> = (0..N_COLS).map(|_| Vec::with_capacity(rows * cols)).collect();
    let mut mm: Vec<B> = Vec::with_capacity(rows * cols);
    let mut sm: Vec<Vec<B>> = (0..N_SM_COLS).map(|_| Vec::with_capacity(rows)).collect();
    let mut denom: Vec<u64> = Vec::with_capacity(rows);
    // Task `b` owns chunk `b` of every output, in the copy order below.
    let mut tasks: Vec<Vec<&mut [MaybeUninit<B>]>> = (0..rows >> k)
        .map(|_| Vec::with_capacity(N_COLS + 1 + N_SM_COLS))
        .collect();
    for col in cs.iter_mut().chain(std::iter::once(&mut mm)) {
        let spare = &mut col.spare_capacity_mut()[..rows * cols];
        for (b, ch) in spare.chunks_mut(width * cols).enumerate() {
            tasks[b].push(ch);
        }
    }
    for col in sm.iter_mut() {
        let spare = &mut col.spare_capacity_mut()[..rows];
        for (b, ch) in spare.chunks_mut(width).enumerate() {
            tasks[b].push(ch);
        }
    }
    let denoms = denom.spare_capacity_mut()[..rows].par_chunks_mut(width);
    tasks.into_par_iter().zip(denoms).enumerate().try_for_each(|(b, (dst, dn))| {
        let r0 = b << k;
        // Only the mask depends on the row index: the block at `row_lo + r0`.
        let q = WexpParams { n_row_vars: k, mask: p.mask.map(|lo| lo + r0), ..*p };
        let s = &s_max[r0..r0 + width];
        let w = build_witness(&q, tab, s, &rho[r0 * cols..(r0 + width) * cols])?;
        assert!(w.cols.len() == N_COLS && w.sm.len() == N_SM_COLS && w.denom.len() == width);
        let src = w.cols.iter().chain(std::iter::once(&w.mm)).chain(w.sm.iter());
        for (d, c) in dst.into_iter().zip(src) {
            assert_eq!(d.len(), c.len());
            for (x, &v) in d.iter_mut().zip(c) {
                x.write(v);
            }
        }
        for (x, &v) in dn.iter_mut().zip(&w.denom) {
            x.write(v);
        }
        Some(())
    })?;
    // SAFETY: every task returned and asserted a full write of its chunks.
    unsafe {
        cs.iter_mut().chain(std::iter::once(&mut mm)).for_each(|c| c.set_len(rows * cols));
        sm.iter_mut().for_each(|c| c.set_len(rows));
        denom.set_len(rows);
    }
    Some(WexpWitness { cols: cs, mm, sm, denom })
}

/// Prove one block. `s_max` / `rho` are exactly what
/// `stark::wide_exp_ext::witness_deltas` hands the reveal path, so the two arms
/// are fed from one witness and the exp vector cannot diverge between them.
pub fn prove_committed_wide_exp(
    p: &WexpParams,
    tab: &TabExp,
    s_max: &[B],
    rho: &[i64],
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    // **IS THIS RUN PRIVATE?** — the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides whether
    // this family's fraction-tree MULTIPLICITY COLUMN carries a hiding pad, via
    // `logup_ftree_verify::multiplicity_hides`, which is where the argument and
    // the `T`-ceiling live. Not a hiding bit itself.
    private: bool,
) -> Option<(EvalClaim<E>, Vec<u128>, CommittedWideExpProof)> {
    let wit = build_witness(p, tab, s_max, rho)?;
    prove_from_witness(p, tab, &wit, exp_claim, transcript, private)
}

/// **PHASE 1: commit every column and absorb the statement.** No challenge is
/// squeezed, which is the whole point — the SHARED-α arm runs this for EVERY
/// block of the layer before the layer's one α exists, and the per-block arms
/// run it as their own step 1, so there is one body.
///
/// Holds the Ligero prover states and BORROWS the witness: a staged layer is
/// `B` blocks' worth of columns resident at once, and copying them would double
/// the memory this arm is spending.
pub struct StagedWexpBlock<'a> {
    pub p: &'a WexpParams,
    pub wit: &'a WexpWitness,
    /// One state per column on the as-built arm; EMPTY on the fused one, where
    /// [`StagedWexpBlock::fused`] carries the two.
    provers: Vec<LigeroProverState<B>>,
    sm_provers: Vec<LigeroProverState<B>>,
    /// `(element-arity, row-arity)` — the fused arm's two prover states.
    fused: Option<(LigeroProverState<B>, LigeroProverState<B>)>,
    pub col_comms: Vec<LigeroCommitment>,
    pub sm_comms: Vec<LigeroCommitment>,
    /// **IS THIS RUN PRIVATE?** Carried rather than re-passed to
    /// [`prove_wexp_block_finish`]: the width the `s_max` limbs were COMMITTED at
    /// and the width their claim points are extended to are the same derivation
    /// ([`sm_n_vars`]), and a phase-3 caller that could pass a different bit
    /// could commit at one width and open at another.
    private: bool,
    /// `HidingPolicy::ACTIVATIONS`, carried for the same reason.
    acts: bool,
}

/// [`StagedWexpBlock`] — commit, then [`absorb_statement`].
pub fn stage_wexp_block<'a>(
    p: &'a WexpParams,
    wit: &'a WexpWitness,
    transcript: &mut Transcript,
    // **IS THIS RUN PRIVATE?** — the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides the
    // `s_max` limb columns' width and hiding class; see [`sm_n_vars`].
    private: bool,
    // `HidingPolicy::ACTIVATIONS` off the statement — `AttnPublic::
    // hide_activations`. See `fused_col_hides`.
    acts: bool,
) -> Option<StagedWexpBlock<'a>> {
    let _bkt = crate::profile::scope_cpu("bkt.cwexp");
    let n_vars = p.n_vars();
    let n = 1usize << n_vars;
    if wit.cols.len() != N_COLS || wit.cols.iter().any(|c| c.len() != n) || wit.mm.len() != n {
        return None;
    }
    if wit.sm.len() != N_SM_COLS || wit.sm.iter().any(|c| c.len() != p.rows()) {
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };
    let sm_nv = sm_n_vars(p.n_row_vars, private);
    // **READ UNCONDITIONALLY, AND BEFORE THE ARM BRANCH.** Two reasons, and the
    // first is the whole refusal: `fused_col_hides` panics by name when
    // the class is asked for WITHOUT the fusion, and a read that lived inside
    // the fused branch would make that configuration silently OPEN instead — the
    // `ZKML_LAZY_MIRROR` shape of FLAGS.md incident 1. The second is
    // `wexp_ftree_on`'s: this is one line above the commits' rayon regions and
    // the test override is a thread-local.
    let hide_col = fused_col_hides(private, acts);
    if wexp_fused_on() {
        // **THE FUSED ARM: ONE commitment per ARITY.** Slot-major, the
        // `committed_rowscale` idiom — `msg[slot·2^n + i]` makes every column a
        // SUB-CUBE, so a claim on slot `s` at `z` is a claim here at
        // `[z ‖ bin(s)]` (`fused_point`) and nothing else about the argument
        // moves. Two commitments and not one because the element-arity columns
        // hide only under `ZKML_HIDE=activations` while the `s_max` limbs HIDE
        // under any private profile, and one Ligero matrix has one pad; see
        // `wexp_fused_on` and `wexp_activations_hide_on`.
        let (col_pr, col_cm, sm_pr, sm_cm) = {
            let _g = crate::profile::scope("cwexp.data_commit");
            // **THE ACTIVATION HIDING CLASS** (`fused_col_hides`) — off by
            // default, in which case `cnv` is `fused_col_n_vars`, the `resize`
            // is a no-op and the pad is 0, so this commits byte-identically to
            // what it did before the class existed. On, the fusion is the
            // `with_hiding` one and its single batched opening carries the pad
            // and a fresh mask row.
            let cnv = fused_col_n_vars_at(p, hide_col);
            match crate::gpu1to1_hook!(
                A1c,
                "H20a:a1c.commit",
                crate::gpu1to1::a1c::hook_data_commit_fused(
                    p,
                    wit,
                    cnv,
                    hide_col,
                    sm_nv,
                    fused_sm_n_vars(p.n_row_vars, private),
                    private,
                )
            ) {
                Some(r) => r,
                None => {
                    let mut msg = fused_col_message(&wit.cols, cnv);
                    msg.resize(1usize << cnv, B::from(0u64));
                    let (col_pr, col_cm) =
                        commit_owned_maybe_gpu(&pcs, msg, cnv, hide_col, wexp_commit_gpu_on());
                    let snv = fused_sm_n_vars(p.n_row_vars, private);
                    let sm_msg = match crate::gpu1to1_hook!(
                        A1b,
                        "H17b:a1b.columns",
                        crate::gpu1to1::a1b::hook_sm_message(&wit.sm, sm_nv)
                    ) {
                        Some(m) => m,
                        None => fused_sm_message(&wit.sm, sm_nv),
                    };
                    let (sm_pr, sm_cm) = MultilinearPcs::<B>::commit_owned_with_pad(
                        &pcs,
                        sm_msg,
                        snv,
                        Some(zkml_reduction::hash_pcs::pad_len(snv, QUERIES, private)),
                    );
                    (col_pr, col_cm, sm_pr, sm_cm)
                }
            }
        };
        let (col_comms, sm_comms) = (vec![col_cm], vec![sm_cm]);
        absorb_statement(transcript, p, &col_comms, &sm_comms, &wit.denom, &pcs);
        return Some(StagedWexpBlock {
            p,
            wit,
            provers: Vec::new(),
            sm_provers: Vec::new(),
            fused: Some((col_pr, sm_pr)),
            col_comms,
            sm_comms,
            private,
            acts,
        });
    }
    let mut provers = Vec::with_capacity(N_COLS);
    let mut col_comms = Vec::with_capacity(N_COLS);
    let mut sm_provers = Vec::with_capacity(N_SM_COLS);
    let mut sm_comms = Vec::with_capacity(N_SM_COLS);
    {
        let _g = crate::profile::scope("cwexp.data_commit");
        if let Some((a, b, c, d)) = crate::gpu1to1_hook!(
            A1c,
            "H20b:a1c.commit",
            crate::gpu1to1::a1c::hook_data_commit_cols(p, wit, sm_nv, private)
        ) {
            (provers, col_comms, sm_provers, sm_comms) = (a, b, c, d);
        } else {
        for c in &wit.cols {
            let (pr, cm) = MultilinearPcs::<B>::commit(&pcs, c, n_vars);
            provers.push(pr);
            col_comms.push(cm);
        }
        // The three `s_max` limb columns are ROW-ARITY, hence a separate list —
        // and ZERO-EXTENDED to a width the hiding pad is legal at when the run is
        // private ([`sm_n_vars`]; `sm_nv == p.n_row_vars` and the `resize` is a
        // no-op otherwise, so an `open` run commits byte-identically).
        for c in &wit.sm {
            let mut msg = c.clone();
            msg.resize(1usize << sm_nv, B::from(0u64));
            // NOT `commit_col_hiding`: these are `2^9`–`2^13`-element columns and
            // that helper routes a CUDA build through `commit_gpu`, which is a
            // behaviour change on the open arm for nothing. `pad_len` is 0 when
            // `private` is false, and `commit_with_pad(.., 0)` is bit-identical
            // to the `commit` this line used to be (`pad_override` resolves
            // `Some(0)` and `None` to the same `pad_cols`).
            let (pr, cm) = MultilinearPcs::<B>::commit_with_pad(
                &pcs,
                &msg,
                sm_nv,
                zkml_reduction::hash_pcs::pad_len(sm_nv, QUERIES, private),
            );
            sm_provers.push(pr);
            sm_comms.push(cm);
        }
        }
    }
    absorb_statement(transcript, p, &col_comms, &sm_comms, &wit.denom, &pcs);
    Some(StagedWexpBlock { p, wit, provers, sm_provers, fused: None, col_comms, sm_comms, private, acts })
}

/// `ZKML_WEXP_COMMIT_GPU`: the fused element column commits on the device.
fn wexp_commit_gpu_on() -> bool {
    zkml_reduction::runtime::flag("ZKML_WEXP_COMMIT_GPU")
}

/// The fused ELEMENT-ARITY message: the [`N_COLS`] columns concatenated
/// slot-major, allocated at the committed width `2^cnv` so the caller's
/// zero-fill of the filler slot (and any hiding extension) does not reallocate.
/// Built once per block, to commit; P2's batch reads the columns themselves.
pub(crate) fn fused_col_message(cols: &[Vec<B>], cnv: usize) -> Vec<B> {
    if let Some(m) =
        crate::gpu1to1_hook!(A1b, "H17a:a1b.columns", crate::gpu1to1::a1b::hook_col_message(cols, cnv))
    {
        return m;
    }
    let mut msg = Vec::with_capacity(1usize << cnv);
    for c in cols {
        msg.extend_from_slice(c);
    }
    msg
}

/// The fused ROW-ARITY message: the three `s_max` limbs, each zero-extended to
/// [`sm_n_vars`] first ([`sm_point`]'s cube), concatenated slot-major into FOUR
/// slots. The fourth is zero filler and no claim point selects it.
pub(crate) fn fused_sm_message(sm: &[Vec<B>], sm_nv: usize) -> Vec<B> {
    let rows = 1usize << sm_nv;
    let mut msg = vec![B::from(0u64); rows << N_SM_SLOT_VARS];
    for (slot, c) in sm.iter().enumerate() {
        msg[slot * rows..slot * rows + c.len()].copy_from_slice(c);
    }
    msg
}

/// What [`prove_wexp_shared_lookup`] hands back: the layer's table sides (one
/// per [`SHARED_ALPHA_INSTANCES`]), and per block its [`SplitSides`] plus the
/// `(ζ_elem, ζ_row)` each instance's openings go at.
pub struct WexpSharedLookup {
    pub shared: FTreeSharedTableProof,
    pub sides: Vec<([SplitSides; SHARED_ALPHA_INSTANCES], [LkPoint<Vec<E>>; SHARED_ALPHA_INSTANCES])>,
    pub lambda: E,
    pub mu: E,
}

/// **PHASE 2, SHARED-α: ONE λ, μ and α for a whole layer.** The prover twin of
/// [`verify_wexp_shared_lookup`]; read
/// [`zkml_reduction::logup_ftree_verify::verify_ftree_shared_with`] for the
/// identity, the soundness bound and the Fiat–Shamir obligation this discharges.
///
/// **Two passes over the blocks, and the second one recomputes.** The witness
/// values `w_b` are needed twice — once to count multiplicities (before `M` is
/// committed and therefore before α) and once as the tree's leaves (after α).
/// Retaining all `B` of them would be `4·Σ N_b` extension elements, 23 GB at the
/// reference layer, on top of the columns that are already resident; recomputing
/// is a fold of those same columns and is `O(4N_b)` of arithmetic against the
/// tree's `O(N_b log N_b)`. The retention this arm cannot avoid is the COLUMNS,
/// and that is the memory Q1 is about.
///
/// Two costs TAKEN 2026-09-25 (issue #68). The per-block table-length `Vec` —
/// allocation, zero-fill and serial add — is gone, accumulated into the layer's
/// one `m` instead; and the `n_blocks × |table|` term proper is gone with it,
/// because [`ExtTableIndex`] indexes the TABLE once per layer and each block
/// then scans only its own `|w|` entries.
pub fn prove_wexp_shared_lookup(
    tab: &TabExp,
    hib: u32,
    staged: &[StagedWexpBlock<'_>],
    // The layer's PUBLIC block count (`causal_blocks × n_q_heads`), screened
    // here so the two sides refuse the same shape — `verify_wexp_shared_lookup`.
    n_blocks: usize,
    transcript: &mut Transcript,
    // **IS THIS RUN PRIVATE?** — the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides whether
    // this family's fraction-tree MULTIPLICITY COLUMN carries a hiding pad, via
    // `logup_ftree_verify::multiplicity_hides`, which is where the argument and
    // the `T`-ceiling live. Not a hiding bit itself.
    private: bool,
) -> Option<WexpSharedLookup> {
    let _bkt = crate::profile::scope_cpu("bkt.cwexp");
    if staged.is_empty() || staged.len() != n_blocks {
        return None;
    }
    // HOISTED for `wexp_ftree_on`'s reason — `merged_table` enters a rayon
    // region two lines down.
    let gpu = FTreeGpu::from_env();
    let pcs = LigeroPcs { queries: QUERIES };
    let lambda = challenge_goldilocks2(transcript);
    let mu = challenge_goldilocks2(transcript);
    let table = {
        let _g = crate::profile::scope("cwexp.table_build");
        merged_table(tab, hib, lambda, mu)
    };
    // TWO witness vectors per block, by arity — [`SplitSides`]. The row one is
    // `2·rows` long: `s_max` is looked up once per row, not once per column.
    //
    // #109 P5: NEITHER IS MATERIALISED. `lookup_witness_elem` / `_row` (kept, the
    // oracle) used to be rebuilt 3× per block — the multiplicity pass and each
    // α's side — as `2n × 16 B` vectors the tree then streamed as its leaf layer.
    // The leaves are now read off the committed columns where they are used:
    // same values, same order, same count, same transcript
    // (`the_virtual_leaf_layer_is_the_materialised_leaves_position_for_position`).
    fn elem<'b>(st: &'b StagedWexpBlock<'_>) -> (&'b [B], &'b [B], &'b [B]) {
        let c = &st.wit.cols;
        (&c[C_LO], &c[C_T0], &c[C_HI])
    }
    fn row<'b>(st: &'b StagedWexpBlock<'_>) -> (&'b [B], &'b [B], &'b [B]) {
        let s = &st.wit.sm;
        (&s[SM_LO], &s[SM_T0], &s[SM_HI])
    }

    // Pass 1: `M = Σ_b m_b`, the aggregated multiplicity column.
    let mut m = vec![0u64; table.len()];
    // KEYED because it is untimed and it is inside the fattest call in the
    // prover. This loop runs `n_blocks` (128 at the reference layer) times per
    // LAYER, and it is charged to `arg.wide_exp`, whose 16 per-layer calls are
    // ~18 s each — ~700x a per-block call and ~58 % of the whole PROVE phase,
    // with no leaf key of its own
    // (`docs/findings/prove-leaf-profile-l16-2026-09-24.md` §3, §5).
    //
    // THE KEY ANSWERED (issue #68): at seq 2048 this was 24.1 s against a 5.6 s
    // table tree — the flat `n_blocks × |table|` term, not the tree. Each block
    // used to take a FRESH table-length vector back and add it in SERIALLY (one
    // 537 MB allocation, one table-length zero-fill, one table-length serial
    // add), and inside the count it used to stream the WHOLE TABLE past an index
    // built from that block's witness. Both were `n_blocks × |table|` against a
    // table identical for all 128 blocks. `O(n_blocks · |table|)` is now
    // `O(|table| + Σ|w|)`: MEASURED 28.8-29.9 s -> 4.63-4.70 s, **6.2x**, three
    // runs at the reference shape in process (`|table| = 2^26`, 128 blocks,
    // `|w| = 2^18`, 22 vCPU laptop,
    // `multagg-step2-pricing-0925.log`, off-repo). ~2.9 s of what is
    // left is the ONE index build; the rest is the SERIAL `m[j] += 1` over
    // `Σ|w| = 2^25` random positions, which is `Σ|w|`, not `n_blocks·|table|`.
    //
    // THE BILL IS 537 MB, TRANSIENT, ONCE PER LAYER — `ExtTableIndex`'s slots,
    // measured as a 0.524 GB `VmRSS` delta, dropped before `pad_table_ext`
    // allocates. That is the number to watch: the pair-slot form of the same
    // index would have been 4.29 GB, which is why `LimbIndex` stores bare `u32`
    // positions. It is also FASTER that way; see that type's comment.
    //
    // The counts are unchanged, entry for entry
    // (`the_accumulating_form_is_bit_identical_to_summing_the_returned_vectors`
    // walks all three forms against the same fixture), and they have to be: `m`
    // is absorbed into the transcript.
    {
        let _g = crate::profile::scope("cwexp.mult_agg");
        // STEP 2: the index is over the TABLE and is built ONCE, not once per
        // block. `drop` before `pad_table_ext`, which allocates a table-length
        // `Vec<E>` — the index's 537 MB should not be resident for that.
        match crate::gpu1to1_hook!(
            A1b,
            "H18:a1b.mult",
            crate::gpu1to1::a1b::hook_mult_agg(&table, staged, lambda, mu)
        ) {
            Some(Some(dm)) => m = dm,
            Some(None) => return None,
            None => {
        let idx = ExtTableIndex::new(&table);
        for st in staged {
            for (lo, t0, hi) in [elem(st), row(st)] {
                idx.multiplicities_into_at(2 * lo.len(), folded_leaf(lo, t0, hi, lambda, mu), &mut m)?;
            }
        }
            }
        }
    }
    let (t_pad, m_pad) = pad_table_ext(&table, &m);
    drop(m);
    let n_t = t_pad.len().trailing_zeros() as usize;
    // THE FLOOR, SCREENED ON THIS SIDE TOO (`fix-one-grep-for-siblings`): the
    // verifier refuses a shape whose `SHARED_ALPHA_INSTANCES`-α bound is under
    // `MIN_SOUNDNESS_BITS`, so proving one would be producing an unverifiable
    // `.zkp`. Public-shape arithmetic, identical on both sides.
    {
        let n_vars: Vec<usize> = staged.iter().flat_map(|st| split_side_vars(st.p)).collect();
        if zkml_reduction::logup_ftree_verify::shared_alpha_soundness_bits(&n_vars, n_t)
            < zkml_reduction::hash_pcs::MIN_SOUNDNESS_BITS
        {
            return None;
        }
    }
    // THE AGGREGATED COLUMN IS THE LAYER'S RESIDUAL MULTISET. Summing the
    // blocks' vectors does not launder them — see
    // `logup_ftree_verify::verify_ftree_shared_with`'s `hide_m`.
    let hide_m =
        zkml_reduction::logup_ftree_verify::multiplicity_hides(n_t, pcs.queries, private);
    let (m_prover, m_comm) =
        crate::profile::timed("arg.ftree.mcommit", || commit_col_hiding(&pcs, &m_pad, n_t, hide_m));

    // FS: the public table and the AGGREGATED multiplicity commitment bind
    // before the FIRST α — and every block's columns were bound in phase 1,
    // which is what makes one α legitimate for all of them. Both bind once: they
    // are the same objects for every instance.
    absorb_e(transcript, &table);
    pcs.absorb_commitment_root(&m_comm, transcript);

    // Pass 2, ONCE PER INSTANCE: the `B` witness sides and the one table side,
    // each at that instance's own α — squeezed after the whole of the previous
    // instance's transcript, which is what makes them independent
    // (`logup_ftree_verify::shared_alpha_soundness_bits`).
    let mut per_inst: Vec<(Vec<(SplitSides, LkPoint<Vec<E>>)>, FTreeSideProof, E, LigeroProofExt)> =
        Vec::with_capacity(SHARED_ALPHA_INSTANCES);
    for _ in 0..SHARED_ALPHA_INSTANCES {
        let alpha = challenge_goldilocks2(transcript);
        let mut sides = Vec::with_capacity(staged.len());
        // ELEMENT side then ROW side per block — the verifier's flat side order
        // in `verify_wexp_shared_lookup`.
        for st in staged {
            let side = |(lo, t0, hi): (&[B], &[B], &[B]), t: &mut Transcript| {
                prove_ftree_side_folded(lo, t0, hi, lambda, mu, alpha, t, gpu)
            };
            let (elem, z_elem, _pw, _qw) = side(elem(st), transcript)?;
            let (row, z_row, _pw, _qw) = side(row(st), transcript)?;
            sides.push((SplitSides { elem, row }, LkPoint::Split { elem: z_elem, row: z_row }));
        }
        // …and the ONE table side. THIS is what the arm exists to pay once per
        // LAYER (times `SHARED_ALPHA_INSTANCES`) instead of once per block.
        // KEYED SEPARATELY FROM THE WITNESS SIDES ABOVE. At the reference shape
        // (`1×4096×16`) the `SHARED_ALPHA_INSTANCES × 16` table sides total
        // `2·16·2^26 = 2.15e9` leaves and the witness sides `86.03·L·S² =
        // 2.31e10` (`172·L·S² = 4.62e10` before issue #100 lever A) — the
        // WITNESS sides are ~10.8× the larger, ~91.5 % of this argument's
        // fraction-tree leaves. The "11.3 M witness leaves, 190×, 99.5 % on this
        // line" that used to stand here was inverted: 11 272 192 is the cover's
        // POSITIONS per head-layer, not the proof's leaves
        // (`docs/findings/leaf-count-scope-2026-10-01.md` §1). Both nest
        // inside `arg.wide_exp` and inside `arg.ftree.gkr`, and `ALL_LEAF_PREFIXES`
        // makes nested leaves DOUBLE-COUNT (`profile.rs:225-227`) — do not add
        // this key to either parent.
        let (tab_side, zeta_t, _pt, _qt) = crate::profile::timed("cwexp.table_side", || {
            prove_ftree_side_at(&t_pad, Some(&m_pad), alpha, transcript, gpu)
        })?;
        // The SAME `m_prover`, re-opened: `M` is α-independent, so there is one
        // commitment and `SHARED_ALPHA_INSTANCES` openings against
        // `hash_pcs::K_MAX_OPENINGS` = 6.
        let (m_at, m_at_proof) = crate::profile::timed("arg.ftree.open", || {
            pcs.open_ext(&m_prover, &zeta_t, transcript)
        });
        per_inst.push((sides, tab_side, m_at, m_at_proof));
    }

    // Written out for two instances, like `verify_ftree_shared_with`'s transpose.
    const _: () = assert!(SHARED_ALPHA_INSTANCES == 2, "the zip below is the two-α case");
    let (s1, tab1, mat1, mpf1) = per_inst.pop()?;
    let (s0, tab0, mat0, mpf0) = per_inst.pop()?;
    let sides = s0
        .into_iter()
        .zip(s1)
        .map(|((a, za), (b, zb))| ([a, b], [za, zb]))
        .collect();

    Some(WexpSharedLookup {
        shared: FTreeSharedTableProof {
            m_comm,
            tab: [tab0, tab1],
            m_at: [mat0, mat1],
            m_at_proof: [mpf0, mpf1],
        },
        sides,
        lambda,
        mu,
    })
}

pub fn prove_from_witness(
    p: &WexpParams,
    tab: &TabExp,
    wit: &WexpWitness,
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
    // **IS THIS RUN PRIVATE?** — the statement's `hiding.weights() ||
    // hiding.x0()`, threaded from `AttnPublic::private_run`. It decides whether
    // this family's fraction-tree MULTIPLICITY COLUMN carries a hiding pad, via
    // `logup_ftree_verify::multiplicity_hides`, which is where the argument and
    // the `T`-ceiling live. Not a hiding bit itself.
    private: bool,
) -> Option<(EvalClaim<E>, Vec<u128>, CommittedWideExpProof)> {
    let _bkt = crate::profile::scope_cpu("bkt.cwexp");
    // HOISTED: `wexp_ftree_on` is a thread-local under test and rayon does not
    // propagate thread-locals. `TabExp::pair_table` — two rayon regions below —
    // is where a lazy read would land, and it would silently produce the LogUp
    // arm on a run that asked for the tree. See the flag's doc.
    let ftree = wexp_ftree_on();
    assert!(
        !wexp_shared_alpha_on(),
        "the SHARED-α arm is a LAYER object and does not come through the per-block entry point: \
         `resident::attn::sound` stages every block, runs one `prove_wexp_shared_lookup`, then \
         finishes each block. Reaching here with the flag on is a wiring defect, not a fallback."
    );
    let n_vars = p.n_vars();
    let span = rho_span_bits(p.n_dim_vars, p.cfg.frac_bits);
    let hib = hi_bits(tab.live_bits, span)?;
    if exp_claim.point.len() != n_vars {
        return None;
    }
    let pcs = LigeroPcs { queries: QUERIES };

    // 1. Commit every column, then absorb the whole public statement.
    let st = stage_wexp_block(p, wit, transcript, private, wexp_activations_hide_on())?;

    // 2. The merged lookup: FOUR slots, one instance, a VIRTUAL witness.
    // GF(p²)-valued, and that is a soundness requirement — `merged_table`.
    let lambda = challenge_goldilocks2(transcript);
    let mu = challenge_goldilocks2(transcript);
    let table = {
        let _g = crate::profile::scope("cwexp.table_build");
        merged_table(tab, hib, lambda, mu)
    };
    let wvals = lookup_witness(p, &wit.cols, &wit.sm, lambda, mu);
    // NO LIFT — `WexpLookup`'s doc. Both vectors are already GF(p²)-valued here,
    // because λ and μ have to be (`merged_table`'s 2^-103 vs 2^-39).
    let (lookup, pt_b) = if ftree {
        let n_t = table.len().next_power_of_two().trailing_zeros() as usize;
        let hide_m =
            zkml_reduction::logup_ftree_verify::multiplicity_hides(n_t, pcs.queries, private);
        let (f, zeta) =
            crate::logup_ftree::prove_ftree_virtual(&wvals, &table, &pcs, transcript, hide_m)?;
        (WexpLookup::FTree(f), zeta)
    } else {
        let (inst, pt) = prove_logup_virtual_ext(&wvals, &table, &pcs, transcript)?;
        (WexpLookup::Logup(inst), pt)
    };
    drop(table);
    prove_wexp_block_finish(&st, tab, lookup, &[LkPoint::Broadcast(pt_b)], exp_claim, transcript)
}

/// **THE PROVER TWIN OF `WexpSink`.** Same two arms, same order, same claim
/// list — see [`zkml_reduction::committed_wide_exp::FusedWexpArm`].
///
/// On the as-built arm a site OPENS and pushes the `(value, proof)` pair. On the
/// fused arm an element-arity site only RECORDS `(column, point)` and returns a
/// placeholder; [`ProverSink::resolve`] takes every value at once, one pass per
/// column (#109 P4), and the openings happen once, in [`ProverSink::discharge`].
/// The `s_max` (row-arity) sites still evaluate eagerly — they are `2^n_row`.
enum ProverSink {
    Direct,
    Fused { col: Vec<(usize, Vec<E>)>, sm: Vec<EvalClaim<E>> },
}

impl ProverSink {
    fn col(
        &mut self,
        st: &StagedWexpBlock<'_>,
        slot: usize,
        z: &[E],
        out: &mut Vec<LigeroProofExt>,
        t: &mut Transcript,
    ) -> E {
        let pcs = LigeroPcs { queries: QUERIES };
        match self {
            ProverSink::Direct => {
                let (v, pf) = pcs.open_ext(&st.provers[slot], z, t);
                out.push(pf);
                v
            }
            ProverSink::Fused { col, .. } => {
                // DEFERRED (#109 P4): the value is written back by `resolve`.
                // Sound to defer because nothing on this arm absorbs it before
                // the discharge — the verifier's `WexpSink::col` only records it.
                col.push((slot, z.to_vec()));
                E::from(0u64)
            }
        }
    }

    fn sm(
        &mut self,
        st: &StagedWexpBlock<'_>,
        slot: usize,
        z: &[E],
        out: &mut Vec<LigeroProofExt>,
        t: &mut Transcript,
    ) -> E {
        let pcs = LigeroPcs { queries: QUERIES };
        match self {
            ProverSink::Direct => {
                let (v, pf) = pcs.open_ext(&st.sm_provers[slot], z, t);
                out.push(pf);
                v
            }
            ProverSink::Fused { sm, .. } => {
                // The limb is zero-extended in the MESSAGE, and every point this
                // arm builds carries ZEROS in the extension coordinates
                // (`sm_point`), so the extension's value there IS the raw limb's
                // at the row half. Evaluating the short vector is the same
                // number, without materialising the padding.
                let v = eval_base_at_ext(&st.wit.sm[slot], &z[..st.p.n_row_vars]);
                sm.push(EvalClaim { point: fused_point(z, slot, N_SM_SLOT_VARS), value: v });
                v
            }
        }
    }

    /// **#109 P4: every deferred element-arity value, ONE pass per column.**
    /// `None` on the as-built arm, whose values are already real. Returned in
    /// RAISE order — the order the claims reach the discharge and the order
    /// `prove_wexp_block_finish` writes them back into the proof.
    ///
    /// Was one `eval_base_at_ext` fold per (column, point): 32 full passes per
    /// fused block, 7 distinct points (28 since #109 P6 dropped the public `mm`,
    /// wire v33). Now one pass per committed column — 7 since v33 — of
    /// [`crate::sumcheck_ext::eval_base_at_ext_points`], whose gate pins it to
    /// that fold position for position.
    fn resolve(&self, st: &StagedWexpBlock<'_>) -> Option<Vec<E>> {
        let ProverSink::Fused { col, .. } = self else { return None };
        if let Some(v) =
            crate::gpu1to1_hook!(A1b, "H19:a1b.resolve", crate::gpu1to1::a1b::hook_resolve(st, col))
        {
            return Some(v);
        }
        let mut vals = vec![E::from(0u64); col.len()];
        for (c, evals) in st.wit.cols.iter().enumerate() {
            let idx: Vec<usize> = (0..col.len()).filter(|&i| col[i].0 == c).collect();
            let pts: Vec<&[E]> = idx.iter().map(|&i| col[i].1.as_slice()).collect();
            for (i, v) in idx.into_iter().zip(crate::sumcheck_ext::eval_base_at_ext_points(evals, &pts)) {
                vals[i] = v;
            }
        }
        Some(vals)
    }

    /// The two batches and the two openings, in the verifier's order. `vals` is
    /// [`Self::resolve`]'s output on the fused arm.
    fn discharge(
        self,
        st: &StagedWexpBlock<'_>,
        vals: Option<Vec<E>>,
        t: &mut Transcript,
    ) -> Option<Option<FusedWexpArm>> {
        let (col, sm) = match self {
            ProverSink::Direct => return Some(None),
            ProverSink::Fused { col, sm } => (col, sm),
        };
        let col: Vec<EvalClaim<E>> = col
            .into_iter()
            .zip(vals?)
            .map(|((slot, z), value)| EvalClaim { point: fused_point(&z, slot, N_COL_SLOT_VARS), value })
            .collect();
        let (col_pr, sm_pr) = st.fused.as_ref()?;
        let pcs = LigeroPcs { queries: QUERIES };
        let (p, wit) = (st.p, st.wit);
        // THE SAME DERIVATION AS THE COMMIT, and it has to be: the width the
        // message was committed at and the width its claim points are extended
        // to are one function of one bit (`fused_col_n_vars_at`), so a caller
        // cannot commit at one and open at another. `cnv − p.n_vars()` is
        // `N_COL_SLOT_VARS` plus the pad coordinates, and every one of those is
        // BOOLEAN in every claim point — which is what `prove_batch_slots_ext`
        // reads the slot index out of.
        let hide_col = fused_col_hides(st.private, st.acts);
        let cnv = fused_col_n_vars_at(p, hide_col);
        //
        // SLOT-COLLAPSED (#109 P2, wire v32): the batch runs over the 7 columns
        // themselves at `n_vars`, so the fused message is not rebuilt here at
        // all. The pad coordinates stay ZERO in the emitted point.
        let col = fused_col_claims(col, cnv);
        let cols: Vec<&[B]> = wit.cols.iter().map(|c| c.as_slice()).collect();
        let (c, col_batch, col_extra) = crate::stark::attn::ext::prove_batch_slots_collapsed_ext(
            &cols,
            p.n_vars(),
            N_COL_SLOT_VARS,
            cnv,
            &col,
            t,
        );
        let (_v, col_open) = pcs.open_ext(col_pr, &c.point, t);
        let snv = fused_sm_n_vars(p.n_row_vars, st.private);
        let (c, sm_batch) = crate::stark::attn::ext::prove_batch_slots_ext(
            &fused_sm_message(&wit.sm, sm_n_vars(p.n_row_vars, st.private)),
            snv,
            N_SM_SLOT_VARS,
            &sm,
            t,
        );
        let (_v, sm_open) = pcs.open_ext(sm_pr, &c.point, t);
        // `BatchTwoProofExt` IS `BatchClaimsProof`'s shape — the alias
        // `BatchClaimsProof::into_host` records — and `verify_batch_claims`
        // takes the latter.
        let cvt = |b: crate::stark::attn::ext::BatchTwoProofExt| {
            zkml_reduction::resident::reduce::BatchClaimsProof {
                sumcheck: b.sumcheck,
                f_final: b.f_final,
                masked: None,
            }
        };
        Some(Some(FusedWexpArm {
            col_batch: cvt(col_batch),
            col_extra,
            col_open,
            sm_batch: cvt(sm_batch),
            sm_open,
        }))
    }
}

/// **PHASE 3: everything after the lookup** — the openings at the lookup point,
/// the two degree-1 openings, the stacked zero-check, the exp claim and the
/// emitted scaled claim. One body for all three arms, so a clause cannot hold on
/// one arm only. The verifier twin is
/// [`zkml_reduction::committed_wide_exp::verify_wexp_block_finish`].
pub fn prove_wexp_block_finish(
    st: &StagedWexpBlock<'_>,
    tab: &TabExp,
    lookup: WexpLookup,
    // ONE point for the per-block arms, `SHARED_ALPHA_INSTANCES` for the shared
    // one — the verifier twin's `pts`, and its doc says why each instance needs
    // its own set of column openings.
    pts: &[LkPoint<Vec<E>>],
    exp_claim: &EvalClaim<E>,
    transcript: &mut Transcript,
) -> Option<(EvalClaim<E>, Vec<u128>, CommittedWideExpProof)> {
    let _bkt = crate::profile::scope_cpu("bkt.cwexp");
    let (p, wit) = (st.p, st.wit);
    let n_vars = p.n_vars();
    let elem_pt = |pt: &LkPoint<Vec<E>>| match pt {
        LkPoint::Broadcast(z) | LkPoint::Split { elem: z, .. } => z.len(),
    };
    if pts.is_empty() || exp_claim.point.len() != n_vars || pts.iter().any(|pt| elem_pt(pt) < n_vars) {
        return None;
    }
    let mut sink = if st.fused.is_some() {
        ProverSink::Fused { col: Vec::with_capacity(COL_CLAIMS), sm: Vec::with_capacity(SM_CLAIMS) }
    } else {
        ProverSink::Direct
    };
    let (mut open_lk, mut open_lk_proof) = (Vec::new(), Vec::new());
    let (mut open_sm_lk, mut open_sm_lk_proof) = (Vec::new(), Vec::new());
    // **THE OPENING METER UNDER TWO α's.** `s_max` HIDES under a private profile
    // since `smax-pad-0917`, so `LigeroProverState::charge_open` is LIVE on that
    // family: `SM_LO`/`SM_HI` are opened `SHARED_ALPHA_INSTANCES + 1` = 3 times
    // and `SM_T0` twice, against `K_MAX_OPENINGS` = 6 — one more instance of
    // headroom. Gated by
    // `redteam_sharedalpha::the_opening_meter_is_re_priced_for_two_alphas_at_both_privacy_classes`.
    //
    // `ponytail:` THE `C_E` COLUMN SITS EXACTLY ON THE CEILING. Under the shared
    // arm it is opened six times — twice here, twice by `D1_OPENS`, once at
    // `zlo`, once at `exp_claim.point`. It does not fire only because the
    // ELEMENT-arity columns are committed NON-HIDING (`pad_cols == 0`, the
    // charge is skipped), which is the open-activation-commitment hole
    // `docs/findings/activation-commitment-hiding.md` prices. The day that
    // family hides, a third α or one more opening panics here. Upgrade path:
    // batch the two lookup-point openings, or raise `K` with its `T`.
    {
        let _g = crate::profile::scope("cwexp.col_open");
        for lk in pts {
            // SPLIT form: the row slots were their own side, so the `s_max` row
            // point is `ζ_row` minus its slot bit — the verifier's twin.
            let (pt_b, row_pt) = match lk {
                LkPoint::Broadcast(z) => (z, &z[p.n_col_vars..n_vars]),
                LkPoint::Split { elem, row } => (elem, &row[..p.n_row_vars]),
            };
            let lk_lo = pt_b[..n_vars].to_vec();
            for c in 0..N_COLS {
                open_lk.push(sink.col(st, c, &lk_lo, &mut open_lk_proof, transcript));
            }
            // The pad coordinates of every `s_max` claim point are ZERO — the
            // lower sub-cube IS the message. See `sm_n_vars`. PER INSTANCE:
            // each α has its own `ζ_k`, so each gets its own row opening — and
            // on the FUSED arm each is a CLAIM raised into the sink, never an
            // opening hoisted out of the loop.
            let lk_row = sm_point(row_pt, p.n_row_vars, st.private);
            for c in 0..N_SM_COLS {
                open_sm_lk.push(sink.sm(st, c, &lk_row, &mut open_sm_lk_proof, transcript));
            }
        }
    }

    // 3. The two DEGREE-1 slots, discharged by opening — see `D1_OPENS`. These
    // go BEFORE the sum-check because the verifier needs them to build its
    // target, and because an opening that lands after the rounds it feeds would
    // be exactly the ordering defect this repo keeps re-finding.
    let (nu, tau, theta) = prover_challenges(transcript, p);
    let d1_pts = d1_points(p, &tau, &theta);
    let (mut open_d1, mut open_d1_proof) = (Vec::new(), Vec::new());
    {
        let _g = crate::profile::scope("cwexp.col_open");
        for &(col, at_row) in D1_OPENS.iter() {
            let z = &d1_pts[usize::from(at_row)];
            open_d1.push(sink.col(st, col, z, &mut open_d1_proof, transcript));
        }
    }

    // 4. The stacked zero-check, FUSED (#109 P3): round 0 reads `(w, f, g)`
    // element by element through `zc_rows` and never stores the `3·4n` E that
    // `zc_columns_materialized` wrote. Same message, folds and transcript bytes
    // (`the_stacked_round0_is_the_materialised_round0_element_for_element`).
    // `cwexp.zc_build` is now only `eq(τ,·)`; the column values moved into
    // `cwexp.zerocheck`.
    let zc_dev = crate::gpu1to1_hook_t!(
        A1c,
        "H21:a1c.zc0",
        transcript,
        crate::gpu1to1::a1c::hook_zerocheck(tab, &wit.cols, &wit.mm, &nu, &tau, p.rows() * p.cols(), transcript)
    );
    let (_sum, zc, zpt, _, zc_f, zc_g) = match zc_dev {
        Some(r) => r,
        None => {
    let at = {
        let _g = crate::profile::scope("cwexp.zc_build");
        zc_rows(tab, &wit.cols, &wit.mm, &nu, &tau)
    };
    let (live, at) = at;
    let r = {
        let _g = crate::profile::scope("cwexp.zerocheck");
        prove3_ext_stacked(p.rows() * p.cols(), live, &at, transcript)
    };
    drop(at);
    r
        }
    };
    // NO `debug_assert_eq!(_sum, prover_zc_target(..))` here, DELIBERATELY. It
    // reads as a free honest-prover check and is not one: handed a witness that
    // does not satisfy the constraints — which is exactly what a red-team test
    // hands this function — it PANICS in debug and returns a refusable proof in
    // release, so the two profiles disagree about an adversarial input. That is
    // the `--lib`-is-not-the-suite defect class, and
    // `a_forged_mask_column_is_refused` caught it doing precisely that: green in
    // release, panic in debug. The honest case is covered strictly better by the
    // round-trip gates, which check the VERIFIER's verdict rather than the
    // prover's opinion of it.
    let zlo = zpt[..n_vars].to_vec();
    let (mut open_zc, mut open_zc_proof) = (Vec::new(), Vec::new());
    {
        let _g = crate::profile::scope("cwexp.col_open");
        for c in 0..N_COLS {
            open_zc.push(sink.col(st, c, &zlo, &mut open_zc_proof, transcript));
        }
    }

    // 5. The exp claim, then the emitted scaled claim.
    let mut e_at_proof = Vec::new();
    let mut e_at = sink.col(st, C_E, &exp_claim.point, &mut e_at_proof, transcript);
    let pt_s = crate::stark::wide_exp_ext::post_reveal_point(transcript, n_vars);
    let mut out_at = [E::from(0u64); 2];
    let mut out_at_proof = Vec::with_capacity(2);
    for (k, &col) in [C_LO, C_HI].iter().enumerate() {
        out_at[k] = sink.col(st, col, &pt_s, &mut out_at_proof, transcript);
    }

    let out_row = sm_point(&pt_s[p.n_col_vars..], p.n_row_vars, st.private);
    let mut sm_at = Vec::with_capacity(2);
    let mut sm_at_proof = Vec::with_capacity(2);
    for &col in &[SM_LO, SM_HI] {
        sm_at.push(sink.sm(st, col, &out_row, &mut sm_at_proof, transcript));
    }

    // **#109 P4: THE FUSED ARM'S ELEMENT-ARITY VALUES, NOW.** Every site above
    // raised its claim with the value deferred; `resolve` takes them all, one
    // pass per column, and they are written back in raise order — lookup
    // points, D1, zero-check, `e_at`, `out_at`. Nothing between a site and here
    // absorbed a value on this arm, so the record is the pre-P4 one byte for
    // byte (`fs_transcript_fingerprint_golden_fused_wexp`).
    let vals = {
        let _g = crate::profile::scope("cwexp.col_open");
        sink.resolve(st)
    };
    if let Some(v) = &vals {
        let dst = open_lk
            .iter_mut()
            .chain(&mut open_d1)
            .chain(&mut open_zc)
            .chain(std::iter::once(&mut e_at))
            .chain(out_at.iter_mut());
        let mut n = 0;
        for (d, &x) in dst.zip(v) {
            *d = x;
            n += 1;
        }
        assert_eq!(n, v.len(), "every deferred value lands in exactly one proof slot");
        assert_eq!(n, open_lk.len() + open_d1.len() + open_zc.len() + 1 + out_at.len());
    }

    // **AND THE FUSED ARM'S ONE DISCHARGE** — after every claim is raised, at
    // the verifier's own place in the stream. `None` on the as-built arm, where
    // nothing above it moved.
    let claim = scaled_claim(p, tab, &sm_at, &out_at, pt_s);
    let fused = sink.discharge(st, vals, transcript)?;
    let d_int: Vec<u128> = wit.denom.iter().map(|&d| d as u128).collect();
    Some((
        claim,
        d_int,
        CommittedWideExpProof {
            col_comms: st.col_comms.clone(),
            sm_comms: st.sm_comms.clone(),
            open_sm_lk,
            open_sm_lk_proof,
            sm_at,
            sm_at_proof,
            denom: wit.denom.clone(),
            lookup,
            open_lk,
            open_lk_proof,
            open_d1,
            open_d1_proof,
            zc,
            zc_f,
            zc_g,
            open_zc,
            open_zc_proof,
            e_at,
            e_at_proof,
            out_at,
            out_at_proof,
            fused,
        },
    ))
}

#[cfg(test)]
pub(crate) mod tests;
