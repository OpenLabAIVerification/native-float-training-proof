//! **RED TEAM — the committed wide-exp's MULTIPLICITY VECTOR, i.e. the exp
//! HISTOGRAM. Does it leak?**
//!
//! `zkml_reduction::committed_wide_exp` exists to stop the softmax residual
//! `rho = s_max − score` from crossing the wire: the reveal arm
//! (`stark::wide_exp_ext::WideExpMatrixProofExt`) ships one `i64` per covered
//! position, `172·S²` bytes per layer, and
//! `docs/findings/privacy-residue-extraction.md` solves the score matrix — and
//! hence the operands — straight out of it. The committed arm commits those
//! columns instead.
//!
//! **It does not commit the LOOKUP's multiplicities.** The merged lookup runs
//! in one of two arms and NEITHER hides the multiplicity vector:
//!
//! * `WexpLookup::Logup(LogupInstVirtual)` — `multiplicities: Vec<u64>` is a
//!   PLAINTEXT proof field (`zkml-reduction/src/committed_cast_logup.rs:507`),
//!   written to the `.zkp` one `u64` per table entry
//!   (`proof_wire.rs:694-712`) and absorbed as the nonzero `(index, count)`
//!   pairs (`absorb_logup_shape`, `:434-444`).
//! * `WexpLookup::FTree(FTreeVirtualProof)` — `m_comm` is a Ligero commitment
//!   built by `prove_ftree_virtual`, which passes `hide_m = false`
//!   (`src/logup_ftree.rs:1666`). See [`the_wexp_fraction_tree_multiplicity_column_does_not_hide`].
//!
//! # What that vector actually is — and it is NOT a histogram of exp VALUES
//!
//! The merged table is indexed by the residual, not by the exp
//! (`committed_wide_exp::merged_table`): rows `[0, 2^live_bits)` are the PAIR
//! sub-table `lo + λ·t[lo]`, so multiplicity `m[j]` counts the positions whose
//! low limb `lo = u & (2^25 − 1)` is `j`, and `u = rho + mm·2^43` with
//! `2^43 = 2^25 · 2^18`, so `lo ≡ rho (mod 2^25)` at EVERY position, masked or
//! not. At a LIVE position (`hi = 0`) that congruence is an equality.
//!
//! **So the multiplicity vector is the reveal arm's own payload, at the reveal
//! arm's own 25-bit resolution, with the POSITION LABELS REMOVED — a multiset,
//! not a histogram of a coarser quantity.** The committed arm eliminates the
//! ORDER of `rho`; it does not eliminate the VALUES. That is the finding, and
//! [`the_multiplicity_vector_is_the_residual_multiset`] asserts it as a
//! bit-exact multiset equality against the prover's own witness.
//!
//! The rest of the module asks what the order is worth: the per-row
//! reconstruction ([`the_first_block_is_reconstructed_from_the_histogram_and_denom`]),
//! linkability ([`one_token_moves_the_histogram_a_prefix_fingerprint`]) and the
//! weights ([`the_weight_system_is_over_determined_by_count_and_unordered_by_construction`]).
//!
//! Verdicts per profile: `docs/findings/exp-histogram-channel.md`.
//! Nothing here is production code and nothing here moves a transcript byte.

use crate::committed_wide_exp::{
    prove_committed_wide_exp, rho_span_bits, TabExp, WexpLookup, WexpParams,
};
use ark_ff::BigInteger as _;
use ark_ff::PrimeField as _;
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;
use crate::goldilocks::{Goldilocks as B, Ext as E};
use crate::wide::pow2;
use crate::matmul::EvalClaim;
use crate::sumcheck_ext::eval_base_at_ext;
use crate::transcript::Transcript;
use zkml_reduction::stark::layer_ext::attn_exp_cfg;

// ---------------------------------------------------------------------------
// The fixture: ONE attention head at the PRODUCTION exp config and the
// PRODUCTION causal cover.
// ---------------------------------------------------------------------------

/// `S = 64` — the profile fixture's sequence length (`activation_leak::prompt_dims`).
const N_S_VARS: usize = 6;
/// `d_head = 64` — the REFERENCE head width, which is what fixes
/// `attn_exp_cfg(6)`: `frac_bits 21`, `live_delta_bits 25`, `rho_span_bits 43`,
/// `hi_bits 19`, merged table `2^25 + 2^19 = 34 078 720` rows.
const N_DIM_VARS: usize = 6;
const D_MODEL: usize = 128;
const VOCAB: usize = 128;

fn xs(seed: u64) -> impl FnMut() -> u64 {
    let mut st = seed | 1;
    move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    }
}

/// One head's MASKED, `√d`-scaled score matrix and the prompt behind it.
struct Head {
    /// `S × S`, field, `= (Q·Kᵀ)·2^-(d_head_log/2) + mask` — exactly
    /// `resident/model/faithful_inference.rs:945`'s `affine_resident` output, which is
    /// what `block_witness` consumes.
    scaled: Vec<B>,
    ids: Vec<usize>,
}

/// A one-head forward at the production exp config: a public embedding table,
/// a prompt, two fp8 projections, an fp8 score GEMM, `c_scale` and the causal
/// mask. RMSNorm and RoPE are omitted — both are per-row public maps and
/// neither changes what the residual multiset is a function of.
///
/// `gain` is the fp8 cast's per-tensor scale, the one knob that decides how much
/// of the residual range is LIVE; [`the_multiplicity_vector_is_the_residual_multiset`]
/// prints the live fraction it produces.
fn toy_head(seed: u64, swap: Option<(usize, usize)>) -> Head {
    let s = 1usize << N_S_VARS;
    let dh = 1usize << N_DIM_VARS;
    let mut r = xs(seed);
    let ulp = f64::exp2(-5.0);
    let mut grid = |lo: i64, hi: i64| ((r() % (hi - lo) as u64) as i64 + lo) as f64 * ulp;

    // The public embedding table and the prompt drawn from it.
    let emb: Vec<f64> = (0..VOCAB * D_MODEL).map(|_| grid(0, 16)).collect();
    // Wq, Wk — the CLOSED half in the `private-weights` profile.
    let wq: Vec<f64> = (0..D_MODEL * dh).map(|_| grid(-8, 8)).collect();
    let wk: Vec<f64> = (0..D_MODEL * dh).map(|_| grid(-8, 8)).collect();
    let mut ids: Vec<usize> = (0..s).map(|_| (grid(0, VOCAB as i64) / ulp) as usize).collect();
    if let Some((i, tok)) = swap {
        ids[i] = tok;
    }

    // `gain` puts the fp8 operands in the range a real per-tensor cast targets;
    // 3.0 leaves ~2/3 of the covered positions live at this fixture.
    let gain = 3.0;
    let proj = |w: &[f64]| -> Vec<B> {
        (0..s)
            .flat_map(|i| {
                let row: Vec<f64> = (0..dh)
                    .map(|j| {
                        let acc: f64 =
                            (0..D_MODEL).map(|m| emb[ids[i] * D_MODEL + m] * w[m * dh + j]).sum();
                        acc * gain
                    })
                    .collect();
                row.into_iter().map(|v| Fp8::quantize(v).to_field::<B>()).collect::<Vec<_>>()
            })
            .collect()
    };
    let q = proj(&wq);
    let k = proj(&wk);

    let c_scale = pow2::<B>(-((N_DIM_VARS as i32) / 2));
    let mask_term = pow2::<B>(crate::attention::CAUSAL_MASK_MAGNITUDE_LOG2 as i32);
    let mut scaled = vec![B::from(0u64); s * s];
    for i in 0..s {
        for c in 0..s {
            let acc: B = (0..dh).map(|d| q[i * dh + d] * k[c * dh + d]).sum();
            scaled[i * s + c] = acc * c_scale - if c > i { mask_term } else { B::from(0u64) };
        }
    }
    Head { scaled, ids }
}

/// The production causal cover, and the sub-matrix each block covers.
fn blocks() -> Vec<(usize, usize, usize)> {
    crate::resident::attn::sound::causal_blocks(N_S_VARS, N_DIM_VARS)
}

/// What the ATTACKER reads off one `CommittedWideExpProof`: the LogUp arm's
/// plaintext multiplicity vector and the plaintext per-row `denom`. Nothing
/// else — no opening, no column, no `s_max`.
struct Wire {
    mult: Vec<u64>,
    denom: Vec<u64>,
}

/// Prove one block on the LOGUP arm and hand back only what is plaintext.
/// Returns the honest witness beside it, for SCORING the attack only.
fn prove_block(
    head: &Head,
    blk: (usize, usize, usize),
    tab: &TabExp,
) -> (WexpParams, Wire, Vec<B>, Vec<i64>) {
    use ark_ff::Zero;
    let _ftree = zkml_reduction::committed_wide_exp::WexpFtreeOverride::on(false);
    let (nrv, ncv, row_lo) = blk;
    let s = 1usize << N_S_VARS;
    let (rows, cols) = (1usize << nrv, 1usize << ncv);
    let sub: Vec<B> = (0..rows)
        .flat_map(|r| {
            let o = (row_lo + r) * s;
            head.scaled[o..o + cols].iter().copied()
        })
        .collect();
    let mask = crate::resident::attn::sound::block_mask(N_DIM_VARS, row_lo);
    let (s_max, rho) =
        crate::stark::wide_exp_ext::block_witness(&sub, nrv, ncv, mask, &attn_exp_cfg(N_DIM_VARS));
    let p = WexpParams { n_row_vars: nrv, n_col_vars: ncv, mask, n_dim_vars: N_DIM_VARS, cfg: attn_exp_cfg(N_DIM_VARS) };

    // The incoming exp claim — any point; the attack never reads it.
    let pt: Vec<E> =
        (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
    let e_ref: Vec<B> = (0..rho.len())
        .map(|i| {
            B::from(tab.exp_at(rho[i], crate::stark::wide_exp_ext::is_masked(mask, i / cols, i % cols)))
        })
        .collect();
    let claim = EvalClaim { point: pt.clone(), value: eval_base_at_ext(&e_ref, &pt) };
    let mut t = Transcript::new(b"redteam-exphist");
    let (_, _, proof) = prove_committed_wide_exp(&p, tab, &s_max, &rho, &claim, &mut t, false)
        .expect("the honest block must prove");
    let WexpLookup::Logup(inst) = &proof.lookup else {
        panic!("`ZKML_WEXP_FTREE=0` must select the LogUp arm")
    };
    assert!(!inst.multiplicities.is_empty() && !proof.denom.is_empty());
    assert!(proof.denom.iter().all(|d| !B::from(*d).is_zero()), "honest denominators");
    (p, Wire { mult: inst.multiplicities.clone(), denom: proof.denom.clone() }, s_max, rho)
}

// ---------------------------------------------------------------------------
// The attack
// ---------------------------------------------------------------------------

/// **STEP 1 — undo the merge.** The pair sub-table occupies rows
/// `[0, 2^live_bits)`; everything above is the `μ`-tagged `hi` range
/// (`committed_wide_exp::merged_table`). Nothing is guessed here: the split is
/// a public constant of the config.
///
/// The `s_max` limbs ride the SAME two sub-tables, broadcast across each row's
/// columns (`lookup_witness`), so the pair histogram is the residual multiset
/// PLUS `rows` values at multiplicity `cols`. That surplus is left IN — it only
/// widens the attacker's candidate pool, so every number downstream is a lower
/// bound on the leak.
fn pair_histogram(tab: &TabExp, m: &[u64]) -> Vec<(u64, u64)> {
    m[..1usize << tab.live_bits]
        .iter()
        .enumerate()
        .filter(|&(_, &c)| c != 0)
        .map(|(j, &c)| (j as u64, c))
        .collect()
}

/// Subsets of the live pool summing (through `t`) to `target`, of size at most
/// `max_len`. Returns how many DISTINCT solutions exist, capped at 2, the first
/// one, and whether the node budget was exhausted.
///
/// The pool is `(residual, weight, multiplicity)` sorted DESCENDING by weight,
/// and each index picks a COUNT — canonical, so equal weights are never
/// explored twice. Suffix sums prune; on an exponentially-decaying exp table
/// that makes the search near-greedy.
fn subsets_summing(
    pool: &[(u64, u64, u64)],
    target: u128,
    max_len: usize,
    node_cap: u64,
) -> (usize, Vec<u64>, bool) {
    let n = pool.len();
    let mut suffix = vec![0u128; n + 1];
    for i in (0..n).rev() {
        suffix[i] = suffix[i + 1] + pool[i].1 as u128 * pool[i].2 as u128;
    }
    #[allow(clippy::too_many_arguments)]
    fn go(
        i: usize,
        left: u128,
        room: usize,
        pool: &[(u64, u64, u64)],
        suffix: &[u128],
        cur: &mut Vec<u64>,
        found: &mut usize,
        first: &mut Vec<u64>,
        nodes: &mut u64,
        cap: u64,
    ) {
        if *found >= 2 || *nodes > cap {
            return;
        }
        *nodes += 1;
        if left == 0 {
            *found += 1;
            if *found == 1 {
                *first = cur.clone();
            }
            return;
        }
        if i >= pool.len() || room == 0 || suffix[i] < left {
            return;
        }
        let (v, w, mult) = pool[i];
        let kmax = (mult as usize).min(room).min((left / w.max(1) as u128) as usize);
        for k in (0..=kmax).rev() {
            for _ in 0..k {
                cur.push(v);
            }
            go(i + 1, left - k as u128 * w as u128, room - k, pool, suffix, cur, found, first, nodes, cap);
            cur.truncate(cur.len() - k);
            if *found >= 2 || *nodes > cap {
                return;
            }
        }
    }
    let (mut found, mut first, mut nodes) = (0usize, Vec::new(), 0u64);
    let mut cur: Vec<u64> = Vec::new();
    go(0, target, max_len, pool, &suffix, &mut cur, &mut found, &mut first, &mut nodes, node_cap);
    (found, first, nodes > node_cap)
}

// ---------------------------------------------------------------------------
// Gates
// ---------------------------------------------------------------------------

/// **THE CHANNEL, AS A MULTISET EQUALITY.** The plaintext multiplicity vector,
/// de-merged and with the `s_max` spikes stripped, IS the multiset of
/// `rho mod 2^25` over every position of the block — the reveal arm's own
/// payload with the labels removed. Bit-exact, not statistical.
#[test]
fn the_multiplicity_vector_is_the_residual_multiset() {
    let head = toy_head(0xE1F0, None);
    let cfg = attn_exp_cfg(N_DIM_VARS);
    let tab = TabExp::new(cfg).expect("the production table");
    let live = 1u64 << tab.live_bits;
    let span = rho_span_bits(N_DIM_VARS, cfg.frac_bits);
    let blks = blocks();
    eprintln!(
        "[M] production `attn_exp_cfg({N_DIM_VARS})`: frac_bits {} live_delta_bits {} \
         rho_span_bits {span} merged table {} rows; causal cover of S={} is {} blocks",
        cfg.frac_bits,
        tab.live_bits,
        live + (1u64 << zkml_reduction::committed_wide_exp::hi_bits(tab.live_bits, span).unwrap()),
        1usize << N_S_VARS,
        blks.len()
    );

    for (bi, &blk) in blks.iter().enumerate() {
        let (p, w, s_max, rho) = prove_block(&head, blk, &tab);
        let got: std::collections::BTreeMap<u64, u64> =
            pair_histogram(&tab, &w.mult).into_iter().collect();

        // THE TRUTH. `u = rho + mm·2^43` and `2^43 = 2^25·2^18`, so
        // `lo = u mod 2^25 = rho mod 2^25` at EVERY position, masked or not.
        let mut truth = std::collections::BTreeMap::<u64, u64>::new();
        for &r in &rho {
            *truth.entry((r as i128).rem_euclid(1i128 << tab.live_bits) as u64).or_default() += 1;
        }
        // …plus the `s_max` limbs, broadcast `cols` times each.
        let sm = zkml_reduction::committed_wide_exp::smax_columns(&p, &tab, &s_max)
            .expect("the honest `s_max` decomposes");
        for &lo in &sm[zkml_reduction::committed_wide_exp::SM_LO] {
            *truth.entry(lo.into_bigint().0[0]).or_default() += p.cols() as u64;
        }
        assert_eq!(
            got, truth,
            "block {bi}: the plaintext multiplicity vector IS the residual multiset (plus the \
             `s_max` broadcast) — the reveal arm's payload with the labels removed"
        );

        let n = p.rows() * p.cols();
        let live_pos =
            rho.iter().filter(|&&r| r >= 0 && (r as u64) < live && tab.t[r as usize] != 0).count();
        let nnz = w.mult.iter().filter(|&&c| c != 0).count();
        eprintln!(
            "[M] block {bi} {blk:?}: N = {n} positions, {} distinct residuals, {live_pos}/{n} LIVE \
             (nonzero exp); multiplicity nnz = {nnz} of {} table rows — DENSE on the wire {} B \
             (`proof_wire.rs:696-699`), sparse `(u32,u64)` codec {} B, {:.0}x",
            got.len(),
            w.mult.len(),
            8 * w.mult.len(),
            12 * nnz,
            8.0 * w.mult.len() as f64 / (12.0 * nnz as f64)
        );
    }
}

/// **ATTACK (i)+(ii) — THE FIRST BLOCK, ROW BY ROW.** Only the plaintext
/// `multiplicities` and the plaintext `denom` are read. The public causal mask
/// gives each row its causal width `u_r = row_lo + r + 1`; the exp table `t` is
/// public; so each row is an exact subset-sum over the recovered multiset.
///
/// What it measures: how many rows have a UNIQUE solution (the row's residual
/// multiset is then determined, because the truth is one of the solutions), and
/// how many rows have their ARGMAX key determined — which is the question the
/// histogram cannot answer, because a multiset has no positions.
#[test]
fn the_first_block_is_reconstructed_from_the_histogram_and_denom() {
    let head = toy_head(0xE1F0, None);
    let cfg = attn_exp_cfg(N_DIM_VARS);
    let tab = TabExp::new(cfg).expect("the production table");
    let blk = blocks()[0];
    let (p, w, _s_max, rho) = prove_block(&head, blk, &tab);
    let (rows, cols, row_lo) = (p.rows(), p.cols(), blk.2);

    // The pool: the recovered multiset, restricted to values with a NONZERO exp
    // — the only ones that can enter a `denom`. The `s_max` surplus is left in.
    let mut pool: Vec<(u64, u64, u64)> = pair_histogram(&tab, &w.mult)
        .into_iter()
        .filter(|&(v, _)| tab.t[v as usize] != 0)
        .map(|(v, c)| (v, tab.t[v as usize], c))
        .collect();
    pool.sort_by(|a, b| b.1.cmp(&a.1));

    let (mut determined, mut capped_rows, mut argmax_known) = (0usize, 0usize, 0usize);
    for r in 0..rows {
        let u_r = (row_lo + r + 1).min(cols);
        let (n_sol, first, capped) = subsets_summing(&pool, w.denom[r] as u128, u_r, 2_000_000);
        // The TRUTH for this row, for SCORING only — never read by the attack.
        let mut truth: Vec<u64> = (0..cols)
            .filter(|&c| {
                c <= row_lo + r
                    && rho[r * cols + c] >= 0
                    && tab.t[rho[r * cols + c] as usize] != 0
            })
            .map(|c| rho[r * cols + c] as u64)
            .collect();
        truth.sort_unstable();
        let mut got = first.clone();
        got.sort_unstable();
        if capped {
            capped_rows += 1;
        } else if n_sol == 1 {
            determined += 1;
            assert_eq!(got, truth, "row {r}: the UNIQUE solution must BE the truth");
        }
        // The argmax key is the column attaining `rho = 0`. A multiset has no
        // columns, so it is known only where the mask leaves one candidate.
        if u_r == 1 {
            argmax_known += 1;
        }
    }
    let positional_bits: f64 = (0..rows)
        .map(|r| {
            let u = (row_lo + r + 1).min(cols) as u64;
            (1..=u).map(|k| (k as f64).log2()).sum::<f64>()
        })
        .sum();
    eprintln!(
        "[M] block 0 ({rows}x{cols}), LogUp arm, from `multiplicities` + `denom` ONLY:\n\
         [M]   {determined}/{rows} rows have a UNIQUE subset-sum solution and it is the TRUE row \
         residual multiset, bit-exact ({capped_rows}/{rows} exhausted the 2e6-node budget)\n\
         [M]   {argmax_known}/{rows} rows have their ARGMAX key determined — the multiset \
         destroys {positional_bits:.1} bits of within-row position on this block"
    );
    // WHAT THE HISTOGRAM ADDS OVER `denom` ALONE. `denom` is already plaintext on
    // this arm (§A row 10). Row 1 has two causal keys, so `denom[1] − t[0]` pins
    // the exp VALUE of the second — but `t` maps 2^25 residuals onto 2^20 outputs,
    // so the value alone leaves a whole preimage band. The histogram collapses it.
    let want = w.denom[1] - tab.t[0];
    let band = tab.t.iter().filter(|&&v| v == want).count();
    eprintln!(
        "[M]   MARGINAL VALUE OF THE HISTOGRAM over the already-plaintext `denom`: row 1's second \
         residual is pinned by `denom` only to the {band} table indices with `t[j] = {want}` \
         (out of 2^{}); the histogram names WHICH ONE, so the residual is exact rather than \
         {:.1} bits coarse",
        tab.live_bits,
        (band as f64).log2()
    );
    assert!(band > 1, "the exp table is many-to-one, so `denom` alone cannot be exact");
    assert!(
        determined > 0,
        "the attack must recover at least one row's residual multiset ({determined}/{rows})"
    );
    assert!(
        argmax_known < rows,
        "position is NOT recoverable from a multiset — this gate would be wrong if it were"
    );
}

/// **ATTACK (iii) — LINKABILITY.** Two prompts differing in ONE token, one
/// honest proof each. The multiplicity vectors of the same block are compared.
/// A per-prompt fingerprint is exactly the attack `docs/findings/private-prompt.md`
/// §A row 8 records against the statement's gate table: recompute under a
/// guessed prompt, compare bit-for-bit, zero false positives.
#[test]
fn one_token_moves_the_histogram_a_prefix_fingerprint() {
    let cfg = attn_exp_cfg(N_DIM_VARS);
    let tab = TabExp::new(cfg).expect("the production table");
    let blk = blocks()[0];
    let a = toy_head(0xE1F0, None);
    let pos = 3usize;
    let alt = (a.ids[pos] + 1) % VOCAB;
    let b = toy_head(0xE1F0, Some((pos, alt)));
    assert_ne!(a.ids[pos], b.ids[pos]);
    assert_eq!(a.ids[..pos], b.ids[..pos], "one token, and only one");

    let (_p, wa, _, _) = prove_block(&a, blk, &tab);
    let (_, wb, _, _) = prove_block(&b, blk, &tab);
    let (ma, mb) = (pair_histogram(&tab, &wa.mult), pair_histogram(&tab, &wb.mult));
    let sa: std::collections::BTreeSet<u64> = ma.iter().map(|x| x.0).collect();
    let sb: std::collections::BTreeSet<u64> = mb.iter().map(|x| x.0).collect();
    let shared = sa.intersection(&sb).count();
    let moved: Vec<usize> =
        wa.denom.iter().zip(&wb.denom).enumerate().filter(|(_, (x, y))| x != y).map(|(i, _)| i).collect();
    eprintln!(
        "[M] ONE token flipped at position {pos} ({} -> {alt}), block 0 (8x8):\n\
         [M]   the multiplicity vector MOVES — {}/{} residual values survive the edit, \
         {} appear only under the original prompt\n\
         [M]   the plaintext `denom` rows that move are {moved:?} — exactly the causal suffix \
         from the edited position, so the EDITED POSITION is read off directly",
        a.ids[pos],
        shared,
        sa.len(),
        sa.len() - shared
    );
    assert_ne!(ma, mb, "one token must move the histogram — else there is no channel");
    assert_eq!(
        moved.first().copied(),
        Some(pos),
        "the first moved `denom` row must BE the edited position: an exact positional fingerprint"
    );
    assert_eq!(
        moved,
        (pos..wa.denom.len()).collect::<Vec<_>>(),
        "and every later row moves, because the edited key is causal for all of them"
    );
}

/// **ATTACK (iv) — THE WEIGHTS, BY COUNT.** With the prompt public and the
/// weights closed (`private-weights`), one proof publishes, per head per layer,
/// the residual multiset over the causal cover: `⌈cover⌉ ≈ 0.672·S²` unordered
/// scalars at 25-bit resolution (`CAUSAL_BLOCK_DEPTH = 3`).
///
/// The unknowns per LAYER are `Wq·Wkᵀ` (`d_model²` per q-head, the only form the
/// scores see) plus, at layer 0 under `ZKML_HIDE=weights`, the embedding table
/// `vocab·d_model`. The count is printed for the gate fixture and for the
/// reference shape, and the gate asserts the verdict the count supports:
/// **over-determined already at `P = 1`, and NOT solvable by linear algebra,
/// because the equations arrive as a multiset per row rather than as indexed
/// entries.** Re-labelling is an unlabelled-sensing problem; the discriminator
/// that exists is the rank certificate (`scaled` has rank ≤ `d_head`), which is
/// VACUOUS at this fixture (`d_head = 64 ≥` every block's row count) and sharp
/// at the reference shape (`64` of `4096`). Not executed — stated, with the
/// reason it cannot be executed here.
#[test]
fn the_weight_system_is_over_determined_by_count_and_unordered_by_construction() {
    // Cover fraction at CAUSAL_BLOCK_DEPTH = 3 (`causal_blocks`' own formula).
    let d = 3i32;
    let cover = 4f64.powi(-d) + (1..=d).map(|k| 2f64.powi(2 * k - 2 * d - 1)).sum::<f64>();
    let row = |name: &str, s: f64, dm: f64, vocab: f64, nq: f64, l: f64| {
        let eqs = cover * s * s * nq * l;
        let unk = dm * dm * nq * l + vocab * dm;
        let pos_bits = l * nq * cover * s * s * (s / 2.0).log2(); // ~log2 of the per-row permutations
        eprintln!(
            "[M]   {name}: {eqs:.3e} unordered scalars/proof vs {unk:.3e} unknowns \
             (Wq·Wkᵀ per head + the embedding table) = {:.1}x over-determined at P = 1; \
             the labelling costs ~{pos_bits:.2e} bits to guess",
            eqs / unk
        );
        eqs / unk
    };
    eprintln!("[M] histogram constraints vs weight unknowns, cover = {cover:.6}·S²:");
    let fx = row("gate fixture S=64 d_model=128 vocab=128 2 heads L=1", 64., 128., 128., 2., 1.);
    let rf = row("reference    S=4096 d_model=2048 vocab=128256 32 heads L=16", 4096., 2048., 128256., 32., 16.);
    assert!(rf > 1.0, "the count is over-determined at the REFERENCE shape at P = 1");
    assert!(
        fx < 1.0,
        "…and UNDER-determined at the toy fixture, where a 64-token prompt cannot pin a \
         128-row embedding table — the count is a shape property, not a protocol property"
    );
    eprintln!(
        "[M] VERDICT (c): the COUNT never blocks extraction — but the histogram supplies a \
         MULTISET per row, not indexed equations, so no linear solve applies. The reduction is \
         to re-labelling, whose only free discriminator is rank(scaled) <= d_head: VACUOUS at \
         the fixture (64 >= 64 rows/block), sharp at the reference (64 of 4096). Compare \
         `docs/findings/activation-reveal-extracts-weights` (79% of the checkpoint from TWO \
         proofs, bit-exact, by linear algebra on INDEXED reveals): the histogram is a strictly \
         WEAKER channel than an activation reveal, and a strictly STRONGER one than nothing."
    );
}

/// **[FIXED 2026-09-17] THE FRACTION-TREE ARM HIDES THE MULTIPLICITY COLUMN
/// UNDER A PRIVATE PROFILE.** This was the module's one `#[ignore = "LIVE"]`
/// finding and it is now the gate that keeps the fix.
///
/// `private-weights` and `private-prompt` both default to `ZKML_WEXP_FTREE=1`
/// (`zkml-verifier/src/profile.rs`), which replaces the plaintext vector with
/// `FTreeVirtualProof::m_comm`. That commitment used to be built through
/// `prove_ftree_virtual`, which hard-coded `hide_m = false` on the stated ground
/// that "their multiplicities say nothing the reveal does not". **That ground
/// did not hold for this family**: the committed wide-exp exists precisely
/// BECAUSE its reveal was eliminated, so there is no reveal for the
/// multiplicities to say nothing beyond — and by
/// [`the_multiplicity_vector_is_the_residual_multiset`] the column IS the
/// eliminated reveal, as a multiset.
///
/// A non-hiding Ligero column is recoverable through channel C —
/// `LIGERO_HIDING_STATUS.md` Q1, `MEMORY: ligero-column-extraction-attack`:
/// `open_ext` ships `v = eq_rowᵀ·M` in the clear and `⌈m_rows/2⌉` honest
/// openings solve the message. The tree arm did not close that channel; it
/// priced it at K openings instead of zero.
///
/// The fix is `embed_scatter::multiplicity_hides` ported to the ACTIVATION
/// families as `logup_ftree_verify::multiplicity_hides`: the bit is derived from
/// the statement's `HidingPolicy` (weights OR x0 — the residual is a function of
/// both) on the prover, re-derived from the same statement on the auditor, and
/// the auditor REBUILDS the commitment at that width before `verify_ext`, so a
/// disagreement is a refusal in both directions.
#[test]
fn the_wexp_fraction_tree_multiplicity_column_hides_under_a_private_profile() {
    use zkml_verifier::profile::Profile;
    // The private profiles select the tree arm.
    assert_eq!(Profile::PrivateWeights.default_for("ZKML_WEXP_FTREE"), "1");
    assert_eq!(Profile::PrivatePrompt.default_for("ZKML_WEXP_FTREE"), "1");
    assert_eq!(Profile::PrivateWeights.default_for("ZKML_COMMITTED_WIDE_EXP"), "1");
    // …and both declare a hiding class, which is the bit the fix reads.
    let (w, x) = Profile::PrivateWeights.hiding();
    assert!(w || x, "`private-weights` must set a class for the disjunction to fire");

    let _ftree = zkml_reduction::committed_wide_exp::WexpFtreeOverride::on(true);

    // THE CONTROL IS THE OPEN CONFIGURATION, and it is the whole reason the
    // parameter is a policy bit and not "always hide": under `open` the residual
    // is a deterministic function of two PUBLIC objects, anyone can recompute it,
    // and paying a pad for it would break
    // `the_open_profile_is_byte_identical_to_a_flag_off_run`.
    let open = ftree_m_comm_hides(false);
    assert!(!open, "CONTROL: an `open` run must NOT pay a hiding pad on the multiplicity column");

    let private = ftree_m_comm_hides(true);
    assert!(
        private,
        "`FTreeVirtualProof::m_comm` must carry a hiding pad under `private-weights`. The column \
         is the residual multiset (see `the_multiplicity_vector_is_the_residual_multiset`) and a \
         non-hiding Ligero column is recoverable through channel C."
    );
}

/// Prove block 0 on the tree arm at the stated policy and report the
/// multiplicity commitment's hiding bit. Shared by the gate above and by
/// [`the_wexp_verifier_refuses_a_multiplicity_column_of_the_wrong_class`].
fn ftree_m_comm_hides(private: bool) -> bool {
    let (p, tab, s_max, rho, claim) = wexp_block0_fixture();
    let mut t = Transcript::new(b"redteam-exphist-ftree");
    let (_, _, proof) = prove_committed_wide_exp(&p, &tab, &s_max, &rho, &claim, &mut t, private)
        .expect("the honest block must prove on the tree arm");
    let WexpLookup::FTree(f) = &proof.lookup else { panic!("the tree arm must be selected") };
    f.m_comm.hide
}

/// **THE VERIFIER SCREEN, BOTH DIRECTIONS.** A prover that pads when the
/// statement says `open`, or does not pad when it says private, is REFUSED —
/// and it is refused by the shape, not by a declared bit, because the wire
/// carries no declared bit (`proof_wire`'s `LigeroCommitment::get`).
///
/// This is what makes the fix a protocol change and not a prover courtesy: the
/// pad is not something an auditor can be talked out of checking.
#[test]
fn the_wexp_verifier_refuses_a_multiplicity_column_of_the_wrong_class() {
    let _ftree = zkml_reduction::committed_wide_exp::WexpFtreeOverride::on(true);
    let (p, tab, s_max, rho, claim) = wexp_block0_fixture();

    // Honest at each policy, verified at the SAME policy: both must pass.
    for private in [false, true] {
        let mut tp = Transcript::new(b"redteam-exphist-screen");
        let (_, _, proof) =
            prove_committed_wide_exp(&p, &tab, &s_max, &rho, &claim, &mut tp, private)
                .expect("honest prover");
        let mut tv = Transcript::new(b"redteam-exphist-screen");
        assert!(
            zkml_reduction::committed_wide_exp::verify_committed_wide_exp(
                &p, &tab, &claim, &mut tv, &proof, private,
            )
            .is_some(),
            "an honest proof at policy private={private} must VERIFY at that policy"
        );
        // …and REFUSED at the other one. `private = true` against an `open`
        // statement is the prover paying a pad nobody asked for (the mask row on
        // an open commitment); `private = false` against a private statement is
        // the LIVE finding itself — an unpadded histogram of `rho`.
        let mut tx = Transcript::new(b"redteam-exphist-screen");
        assert!(
            zkml_reduction::committed_wide_exp::verify_committed_wide_exp(
                &p, &tab, &claim, &mut tx, &proof, !private,
            )
            .is_none(),
            "a proof whose multiplicity class is not the statement's must be REFUSED \
             (prover private={private}, statement private={})",
            !private
        );
    }
}

/// Block 0 of the gate fixture, at the production wide-exp config — the shape
/// every `[M]` in this module is taken at.
fn wexp_block0_fixture() -> (WexpParams, TabExp, Vec<B>, Vec<i64>, EvalClaim<E>) {
    let head = toy_head(0xE1F0, None);
    let cfg = attn_exp_cfg(N_DIM_VARS);
    let tab = TabExp::new(cfg).expect("the production table");
    let (nrv, ncv, row_lo) = blocks()[0];
    let s = 1usize << N_S_VARS;
    let (rows, cols) = (1usize << nrv, 1usize << ncv);
    let sub: Vec<B> = (0..rows)
        .flat_map(|r| {
            let o = (row_lo + r) * s;
            head.scaled[o..o + cols].iter().copied()
        })
        .collect();
    let mask = crate::resident::attn::sound::block_mask(N_DIM_VARS, row_lo);
    let (s_max, rho) = crate::stark::wide_exp_ext::block_witness(&sub, nrv, ncv, mask, &cfg);
    let p = WexpParams { n_row_vars: nrv, n_col_vars: ncv, mask, n_dim_vars: N_DIM_VARS, cfg };
    let pt: Vec<E> =
        (0..p.n_vars()).map(|k| crate::test_ext::ext(B::from(k as u64 + 9), B::from(k as u64 + 4))).collect();
    let e_ref: Vec<B> = (0..rho.len())
        .map(|i| {
            B::from(tab.exp_at(rho[i], crate::stark::wide_exp_ext::is_masked(mask, i / cols, i % cols)))
        })
        .collect();
    let claim = EvalClaim { point: pt.clone(), value: eval_base_at_ext(&e_ref, &pt) };
    (p, tab, s_max, rho, claim)
}
