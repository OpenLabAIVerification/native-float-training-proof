//! **Ligero ASPECT-RATIO probe — proof SIZE per opening, and what it costs.**
//!
//! The split used to be `lc = n_vars/2` (square-ish), but an opening pays
//! `T·8` B per ROW index and `16` B per COLUMN index — so the size-optimal split
//! is column-heavy, not 1:1. [`zkml_reduction::hash_pcs::lc_split`] now derives
//! it from `(n_vars, T)`; this probe is the instrument that measured it, and it
//! reproduces the `MIN_PCS_QUERIES` size/soundness table by sweeping `T`.
//!
//! It measures the real commit / open / verify path (`MultilinearPcs`,
//! `MultilinearPcsProve`, `MultilinearPcsExt`) and reports BOTH size oracles
//! (`LigeroProofExt::proof_bytes` and the real `proof_wire` encoding).
//!
//!   ZKML_LIGERO_T=241 cargo run --release --example ligero_aspect_probe -- <n_vars>
//!
//! # The `layer` mode — the batching probe (`full_zkp_training@8ce4b36f:cpu/docs/findings/polylog-pcs.md` §9)
//!
//!   cargo run --release --example ligero_aspect_probe -- layer
//!
//! Prints the committed wide-exp opening bill for ONE reference layer under
//! three commitment structures, at the real `lc_split` and the real per-site
//! opening counts read off `verify_committed_wide_exp`:
//!
//! * **(a) as built** — 11 Ligero commitments per causal block (8 element-arity
//!   [`N_COLS`], 3 row-arity [`N_SM_COLS`]), each opened `k` times;
//! * **(b) fused, unbatched** — ONE commitment per fusion group, one opening per
//!   CLAIM. A claim on slot `s` at `z` is a claim on the fused column at
//!   `[z ‖ bin(off >> n_s)]`, so two slots claimed at the same `z` are two
//!   DISTINCT fused points and cannot share an opening: fusing alone does NOT
//!   reduce the opening COUNT, only pays each one at the fused width.
//! * **(c) fused + batched** — the same commitment, every claim reduced to one
//!   point by a `verify_batch_claims` sum-check, so ONE `LigeroProofExt` per
//!   group.
//!
//! Widths at or below `ZKML_PROBE_MAX_NV` (default 27) are MEASURED end to end;
//! wider ones use the closed form, whose error against every measured width is
//! printed so the extrapolation is auditable rather than asserted.

use ark_ff::UniformRand;
use ark_std::test_rng;
use std::time::Instant;
use zkml_proto::goldilocks::{Goldilocks, Goldilocks2};
use zkml_proto::hash_pcs::{LigeroPcs, MultilinearPcs, MultilinearPcsProve};
use zkml_proto::transcript::Transcript;
use zkml_reduction::committed_wide_exp::{sm_n_vars, N_COLS, N_SM_COLS};
use zkml_reduction::hash_pcs::{hiding_pad_len, lc_split, MultilinearPcsExt};
use zkml_reduction::resident::attn::sound::causal_blocks;

/// One real commit / open / verify at `(n_vars, T, hide)`; returns
/// `proof_bytes` and the three walls.
fn measure(n_vars: usize, t_queries: usize, hide: bool) -> (usize, f64, f64, f64) {
    let mut rng = test_rng();
    let n = 1usize << n_vars;
    let evals: Vec<Goldilocks> =
        (0..n).map(|i| Goldilocks::from((i as u64).wrapping_mul(2654435761) | 1)).collect();
    let point: Vec<Goldilocks2> = (0..n_vars).map(|_| Goldilocks2::rand(&mut rng)).collect();
    let pcs = LigeroPcs { queries: t_queries };
    let pad = if hide { hiding_pad_len(n_vars, t_queries) } else { 0 };

    let t = Instant::now();
    let (st, com) = <LigeroPcs as MultilinearPcs<Goldilocks>>::commit_owned_with_pad(
        &pcs, evals, n_vars, Some(pad),
    );
    let commit_s = t.elapsed().as_secs_f64();

    let mut tp = Transcript::new(b"aspect");
    let t = Instant::now();
    let (val, proof) = pcs.open_ext(&st, &point, &mut tp);
    let open_s = t.elapsed().as_secs_f64();

    let mut tv = Transcript::new(b"aspect");
    let t = Instant::now();
    let ok = pcs.verify_ext(&com, &point, val, &proof, n_vars, &mut tv);
    let verify_s = t.elapsed().as_secs_f64();
    assert!(ok, "the opening must verify — a size number off a rejected proof is worthless");
    (proof.proof_bytes(), commit_s, open_s, verify_s)
}

/// `proof_bytes` in closed form — the extrapolation used above the measured cap.
///
/// `16·(m_cols + pad)` for the row combination, then per query `8·m_rows` for the
/// base column, its varint index and its deduplicated Merkle path. The distinct
/// node count is the coverage of a `depth`-level tree by `T` queries
/// (`min(T, 2^l)` per level) — exact once `2^l ≤ T`, an upper bound above it. The
/// whole Merkle term is under 1 % of an opening, which is why `lc_split` itself
/// omits it.
fn model_bytes(n_vars: usize, t: usize, hide: bool) -> usize {
    fn varint(v: usize) -> usize {
        (usize::BITS - v.leading_zeros()).max(1).div_ceil(7) as usize
    }
    let lc = lc_split(n_vars, t);
    let (m_cols, m_rows) = (1usize << lc, 1usize << (n_vars - lc));
    let pad = if hide { hiding_pad_len(n_vars, t) } else { 0 };
    let depth = lc + 1; // n_enc = 2·m_cols leaves
    let one_tree: usize = (1..=depth).map(|l| t.min(1usize << l)).sum();
    // A hiding opening carries the mask row's OWN tree, whose nodes land in the
    // same deduplicated table — so the node count nearly doubles, and that (not
    // the pad's `16·pad`) is the larger half of the hiding bill.
    let distinct = if pad > 0 { 2 * one_tree } else { one_tree };
    let iw = varint(distinct.saturating_sub(1));
    let row = 16 * (m_cols + pad);
    let cols = t * (varint(2 * m_cols) + 8 * m_rows + depth * iw);
    let mask = if pad > 0 { 32 + t * (16 + varint(depth) + depth * iw) } else { 0 };
    row + distinct * 32 + cols + mask
}

/// Per-block opening census, read off `verify_committed_wide_exp`:
/// `open_lk` (8 cols at `lk_lo`), `open_d1` (4 at 2 points), `open_zc` (8 at
/// `zlo`), `e_at` (1), `out_at` (3 at `pt_s`) — and row-arity `open_sm_lk` (3 at
/// `lk_row`) + `sm_at` (2 at `out_row`).
const COL_OPENS: usize = N_COLS + 4 + N_COLS + 1 + 3;
const COL_POINTS: usize = 6;
const SM_OPENS: usize = N_SM_COLS + 2;
const SM_POINTS: usize = 2;

fn ceil_log2(n: usize) -> usize {
    (usize::BITS - (n - 1).leading_zeros()) as usize
}

fn layer_probe(t_queries: usize) {
    // The reference shape: seq 4096 (`n_s_vars` 12), `d_head` 64 (`n_dim_vars` 6),
    // 32 q heads, L = 16, private profile (so the `s_max` limbs zero-extend).
    let (n_s_vars, n_dim_vars, heads, layers, private) = (12usize, 6usize, 32usize, 16usize, true);
    let blocks = causal_blocks(n_s_vars, n_dim_vars);
    let max_nv: usize =
        std::env::var("ZKML_PROBE_MAX_NV").ok().and_then(|s| s.parse().ok()).unwrap_or(27);

    // The layer's blocks, in prove order, with the element count of each block's
    // own fusion group: slots laid out largest first so every slot's offset is a
    // multiple of its own length — that alignment is what makes the slot a
    // SUB-CUBE of the fused column, hence a point `[z ‖ bin(off >> n_s)]`.
    //
    // TWO groups, not one: the element-arity columns are OPEN and the `s_max`
    // limbs are HIDING under a private profile (`verify_committed_wide_exp`
    // rebuilds only the latter `with_hiding`), and one Ligero matrix has one
    // pad. So the buildable arm fuses each ARITY/CLASS separately — `(c2)`.
    let per_block: Vec<(usize, usize)> = blocks
        .iter()
        .map(|&(nrv, ncv, _)| (N_COLS << (nrv + ncv), N_SM_COLS << sm_n_vars(nrv, private)))
        .collect();
    let col_elems: Vec<usize> =
        std::iter::repeat_n(per_block.iter().map(|x| x.0).collect::<Vec<_>>(), heads)
            .flatten()
            .collect();
    let sm_elems: Vec<usize> =
        std::iter::repeat_n(per_block.iter().map(|x| x.1).collect::<Vec<_>>(), heads)
            .flatten()
            .collect();
    let block_elems: Vec<usize> =
        col_elems.iter().zip(&sm_elems).map(|(a, b)| a + b).collect();
    let opens_per_block = COL_OPENS + SM_OPENS;
    let points_per_block = COL_POINTS + SM_POINTS;

    let groups: [(&str, usize); 4] = [
        ("block", 1),
        ("head (4 blocks)", blocks.len()),
        ("quarter-layer (8 heads)", blocks.len() * 8),
        ("layer (32 heads)", blocks.len() * heads),
    ];
    // The fused width of every group, at every granularity.
    let widths_of = |src: &[usize], g: usize| -> Vec<usize> {
        src.chunks(g).map(|c| ceil_log2(c.iter().sum::<usize>().max(2))).collect()
    };
    let fused: Vec<(Vec<usize>, Vec<usize>, Vec<usize>)> = groups
        .iter()
        .map(|&(_, g)| {
            (widths_of(&block_elems, g), widths_of(&col_elems, g), widths_of(&sm_elems, g))
        })
        .collect();

    let mut widths: Vec<usize> = Vec::new();
    for &(nrv, ncv, _) in &blocks {
        widths.push(nrv + ncv);
        widths.push(sm_n_vars(nrv, private));
    }
    for (w1, w2, w3) in &fused {
        widths.extend(w1.iter().chain(w2).chain(w3).copied());
    }
    widths.sort_unstable();
    widths.dedup();

    println!("== calibration: measured `proof_bytes` vs the closed form, T={t_queries} ==");
    println!("  n_vars | class  |     measured |        model |    err | commit_s | open_s | verify_s");
    let mut bytes_of = std::collections::HashMap::<(usize, bool), usize>::new();
    for &nv in &widths {
        for hide in [false, true] {
            let m = model_bytes(nv, t_queries, hide);
            let cls = if hide { "hiding" } else { "open  " };
            if nv <= max_nv {
                let (b, c, o, v) = measure(nv, t_queries, hide);
                bytes_of.insert((nv, hide), b);
                let err = (m as f64 - b as f64) / b as f64 * 100.0;
                println!(
                    "  {nv:>6} | {cls} | {b:>12} | {m:>12} | {err:>+5.2}% | {c:>8.3} | {o:>6.3} | {v:>8.3}"
                );
            } else {
                bytes_of.insert((nv, hide), m);
                println!(
                    "  {nv:>6} | {cls} | {:>12} | {m:>12} |      — |        — |      — |        —  MODELLED",
                    "—"
                );
            }
        }
    }

    for hide in [false, true] {
        let cls = if hide { "private (hiding pads + mask rows)" } else { "open (no pad)" };
        println!("\n== wide-exp committed openings, ONE reference layer, {cls} ==");
        // (a) as built.
        let per_head: usize = blocks
            .iter()
            .map(|&(nrv, ncv, _)| {
                COL_OPENS * bytes_of[&(nrv + ncv, hide)]
                    + SM_OPENS * bytes_of[&(sm_n_vars(nrv, private), hide)]
            })
            .sum();
        let a = per_head * heads;
        let a_opens = opens_per_block * blocks.len() * heads;
        println!("  (a) as built: 11 commitments/block, {a_opens} openings/layer -> {a} B");

        // One batched opening: the `LigeroProofExt` plus the batch sum-check's
        // round polynomials (degree 2 → 3 GF(p²) evaluations per round) and
        // `f_final`.
        let batched = |ws: &[usize]| -> usize {
            ws.iter().map(|&nv| bytes_of[&(nv, hide)] + nv * 3 * 16 + 16).sum()
        };
        for (&(name, grp_blocks), (w1, wc, wsm)) in groups.iter().zip(&fused) {
            let opens = opens_per_block * grp_blocks;
            // (b): one opening per CLAIM, each now paid at the fused width.
            let b: usize = w1.iter().map(|&nv| opens * bytes_of[&(nv, hide)]).sum();
            let c = batched(w1);
            let c2 = batched(wc) + batched(wsm);
            let (lo, hi) = (w1.iter().min().unwrap(), w1.iter().max().unwrap());
            println!(
                "  (b)  fused    per {name:<24} {:>3} comm n_vars {lo:>2}..{hi:<2}, {opens:>4} openings each -> {b:>15} B ({:>8.2}x vs (a))",
                w1.len(),
                a as f64 / b as f64
            );
            println!(
                "  (c)  + batched   {name:<24} {:>3} comm n_vars {lo:>2}..{hi:<2}, ONE opening each  -> {c:>15} B ({:>8.2}x vs (a))",
                w1.len(),
                a as f64 / c as f64
            );
            println!(
                "  (c2) as designed {name:<24} {:>3} col n_vars {:>2}..{:<2} + {:>3} s_max n_vars {:>2}..{:<2}   -> {c2:>15} B ({:>8.2}x vs (a))",
                wc.len(),
                wc.iter().min().unwrap(),
                wc.iter().max().unwrap(),
                wsm.len(),
                wsm.iter().min().unwrap(),
                wsm.iter().max().unwrap(),
                a as f64 / c2 as f64
            );
        }
        let a_ref = a * layers;
        println!("  REFERENCE (L={layers}): (a) {:.2} GB", a_ref as f64 / 1e9);
        for (&(name, _), (_, wc, wsm)) in groups.iter().zip(&fused) {
            let c2 = (batched(wc) + batched(wsm)) * layers;
            println!(
                "               (c2) fused+batched per {name:<24} {:>8.3} GB = {:>6.1}x SMALLER",
                c2 as f64 / 1e9,
                a_ref as f64 / c2 as f64
            );
        }
    }
    let layer_elems: usize = block_elems.iter().sum();
    println!(
        "\n  fused message per layer = {layer_elems} elements ({:.1}% of 2^{}); \
         per-block groups = {:?} elements (element-arity) + {:?} (s_max)",
        layer_elems as f64 / (1usize << ceil_log2(layer_elems)) as f64 * 100.0,
        ceil_log2(layer_elems),
        &col_elems[..blocks.len()],
        &sm_elems[..blocks.len()],
    );
    println!(
        "  per-block claim census: {COL_OPENS} element-arity openings at {COL_POINTS} distinct points, \
         {SM_OPENS} row-arity at {SM_POINTS}; {opens_per_block} openings and {points_per_block} points per block"
    );
}

fn main() {
    zkml_proto::runtime::init_rayon_pool();
    let arg = std::env::args().nth(1).unwrap_or_default();
    let t_queries: usize = std::env::var("ZKML_LIGERO_T")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(zkml_verifier::model_statement::MIN_PCS_QUERIES);
    if arg == "layer" {
        layer_probe(t_queries);
        return;
    }
    let n_vars: usize = arg.parse().unwrap_or(23);
    let mut rng = test_rng();

    let n = 1usize << n_vars;
    let evals: Vec<Goldilocks> =
        (0..n).map(|i| Goldilocks::from((i as u64).wrapping_mul(2654435761) | 1)).collect();
    let point: Vec<Goldilocks2> = (0..n_vars).map(|_| Goldilocks2::rand(&mut rng)).collect();
    let pcs = LigeroPcs { queries: t_queries };

    let t = Instant::now();
    let (st, com) = <LigeroPcs as MultilinearPcs<Goldilocks>>::commit_owned(&pcs, evals, n_vars);
    let commit_s = t.elapsed().as_secs_f64();

    let mut tp = Transcript::new(b"aspect");
    let t = Instant::now();
    let (val, proof) = pcs.open_ext(&st, &point, &mut tp);
    let open_s = t.elapsed().as_secs_f64();

    let mut tv = Transcript::new(b"aspect");
    let t = Instant::now();
    let ok = pcs.verify_ext(&com, &point, val, &proof, n_vars, &mut tv);
    let verify_s = t.elapsed().as_secs_f64();
    assert!(ok, "the opening must verify — a size number off a rejected proof is worthless");

    let structural = proof.proof_bytes();
    let (v, cols) = proof.wire_parts();
    let distinct: std::collections::HashSet<[u8; 32]> =
        cols.iter().flat_map(|(_, _, p)| p.iter().copied()).collect();
    let col_bytes: usize = cols.iter().map(|(_, c, _)| c.len() * 8).sum();
    let lc = lc_split(n_vars, pcs.queries);
    println!(
        "n_vars={n_vars} lc={lc} m_cols={} m_rows={} T={t_queries} \
         | structural={structural} B (row_v={} col={} merkle_nodes={} distinct={}) \
         | wire={} B | commit={commit_s:.3}s open={open_s:.3}s verify={verify_s:.3}s",
        1usize << lc,
        1usize << (n_vars - lc),
        v.len() * 16,
        col_bytes,
        distinct.len() * 32,
        distinct.len(),
        structural + 24 + 9 * cols.len(),
    );
}
