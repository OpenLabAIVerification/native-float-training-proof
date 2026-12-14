//! **A/B: issue #100 lever A — `s_max` looked up once per ROW, not broadcast.**
//!
//! In-process, ALTERNATING, min-of-`reps`, on ONE staged layer. Two arms of two
//! quantities:
//!
//! * `lookup`: the whole shared-α lookup (`prove_wexp_shared_lookup`) — the
//!   SHIPPED body (v31, [`SplitSides`]) against the v30 body copied VERBATIM
//!   below (`b79c617`, one broadcast side per block per α).
//! * `wit`: the witness sides ALONE at one fixed α — `prove_ftree_side_at` over
//!   the v30 `4n`-leaf broadcast witness against the v31 `2n` element side plus
//!   the `2·rows` row side. This is the term the lever moves; the table sides and
//!   the `M` commit are identical in both arms and dilute the `lookup` row.
//!
//! ```text
//! cargo run --release --example leafa_ab -- <n_s_vars> <n_dim_vars> <heads> <reps>
//! #   demo shape, one layer of 1×64×16:   6 6 32 5
//! #   reference blocks, ONE head-layer:  12 6 1 5
//! ```

use std::time::Instant;
use zkml_proto::committed_wide_exp::{
    hi_bits, lookup_witness, lookup_witness_elem, lookup_witness_row, merged_table,
    prove_wexp_shared_lookup, rho_span_bits, stage_wexp_block, StagedWexpBlock, TabExp,
    WexpParams, WexpWitness, N_LK_SLOTS, QUERIES,
};
use zkml_proto::goldilocks::{challenge_goldilocks2, Goldilocks as B, Goldilocks2 as E};
use zkml_proto::hash_pcs::{LigeroPcs, LigeroProofExt, MultilinearPcsExt, MultilinearPcsProve};
use zkml_proto::logup_ftree::{absorb_e, commit_col_hiding, pad_table_ext, prove_ftree_side_at, FTreeGpu};
use zkml_proto::resident::attn::sound::{block_mask, causal_blocks};
use zkml_proto::transcript::Transcript;
use zkml_reduction::committed_cast_logup::ExtTableIndex;
use zkml_reduction::logup_ftree_verify::{FTreeSharedTableProof, FTreeSideProof, SHARED_ALPHA_INSTANCES};
use zkml_reduction::proof_codec::part_bytes;
use zkml_reduction::stark::layer_ext::attn_exp_cfg;

/// A masked scaled-score block in the real residual band — `cwexp_ab`'s
/// generator, so the witness statistics match that bench's.
fn scaled_block(cfg: &zkml_proto::wide_exp::WideExpConfig, p: &WexpParams, seed: u64) -> Vec<B> {
    let (rows, cols) = (p.rows(), p.cols());
    let mut st = seed | 1;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let term = (1i64 << zkml_proto::attention::CAUSAL_MASK_MAGNITUDE_LOG2) << cfg.frac_bits;
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let base = (next() % (1u64 << (cfg.frac_bits + 2))) as i64;
        for c in 0..cols {
            let spread = if next() % 8 == 0 { 1u64 << 24 } else { 1u64 << 16 };
            let mut v = base - (next() % spread) as i64;
            if zkml_proto::stark::wide_exp_ext::is_masked(p.mask, r, c) {
                v -= term;
            }
            out.push(zkml_proto::wide::fixed_point_to_field::<B>(v < 0, v.unsigned_abs(), cfg.frac_bits));
        }
    }
    out
}

/// **THE v30 BODY, VERBATIM** (`b79c617:src/committed_wide_exp.rs:245-409`),
/// comments and profile keys included; only crate paths are made external and
/// the return is the two objects the A/B reads instead of `WexpSharedLookup`
/// (whose v31 field type no longer fits a broadcast side).
fn prove_wexp_shared_lookup_v30(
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
) -> Option<(FTreeSharedTableProof, Vec<[FTreeSideProof; SHARED_ALPHA_INSTANCES]>)> {
    let _bkt = zkml_proto::profile::scope_cpu("bkt.cwexp");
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
        let _g = zkml_proto::profile::scope("cwexp.table_build");
        merged_table(tab, hib, lambda, mu)
    };
    let wvals = |st: &StagedWexpBlock<'_>| lookup_witness(st.p, &st.wit.cols, &st.wit.sm, lambda, mu);

    // Pass 1: `M = Σ_b m_b`, the aggregated multiplicity column.
    let mut m = vec![0u64; table.len()];
    // KEYED because it is untimed and it is inside the fattest call in the
    // prover. This loop runs `n_blocks` (128 at the reference layer) times per
    // LAYER, and it is charged to `arg.wide_exp`, whose 16 per-layer calls are
    // ~18 s each — ~700x a per-block call and ~58 % of the whole PROVE phase,
    // with no leaf key of its own
    // (`full_zkp_training@8ce4b36f:cpu/docs/findings/prove-leaf-profile-l16-2026-09-24.md` §3, §5).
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
        let _g = zkml_proto::profile::scope("cwexp.mult_agg");
        // STEP 2: the index is over the TABLE and is built ONCE, not once per
        // block. `drop` before `pad_table_ext`, which allocates a table-length
        // `Vec<E>` — the index's 537 MB should not be resident for that.
        let idx = ExtTableIndex::new(&table);
        for st in staged {
            idx.multiplicities_into(&wvals(st), &mut m)?;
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
        let n_vars: Vec<usize> = staged
            .iter()
            .map(|st| st.p.n_vars() + N_LK_SLOTS.trailing_zeros() as usize)
            .collect();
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
        zkml_proto::profile::timed("arg.ftree.mcommit", || commit_col_hiding(&pcs, &m_pad, n_t, hide_m));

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
    let mut per_inst: Vec<(Vec<(FTreeSideProof, Vec<E>)>, FTreeSideProof, E, LigeroProofExt)> =
        Vec::with_capacity(SHARED_ALPHA_INSTANCES);
    for _ in 0..SHARED_ALPHA_INSTANCES {
        let alpha = challenge_goldilocks2(transcript);
        let mut sides = Vec::with_capacity(staged.len());
        for st in staged {
            let (side, zeta_w, _pw, _qw) =
                prove_ftree_side_at(&wvals(st), None, alpha, transcript, gpu)?;
            sides.push((side, zeta_w));
        }
        // …and the ONE table side. THIS is what the arm exists to pay once per
        // LAYER (times `SHARED_ALPHA_INSTANCES`) instead of once per block.
        // KEYED SEPARATELY FROM THE 128 WITNESS SIDES ABOVE. The witness sides
        // total ~11.3 M leaves across the whole proof; the `SHARED_ALPHA_INSTANCES
        // x 16` table sides total ~2.15 G — a 190x ratio, so 99.5 % of this
        // argument's fraction-tree leaves are on THIS line
        // (`full_zkp_training@8ce4b36f:cpu/docs/findings/prove-leaf-profile-l16-2026-09-24.md` §5). Both nest
        // inside `arg.wide_exp` and inside `arg.ftree.gkr`, and `ALL_LEAF_PREFIXES`
        // makes nested leaves DOUBLE-COUNT (`profile.rs:225-227`) — do not add
        // this key to either parent.
        let (tab_side, zeta_t, _pt, _qt) = zkml_proto::profile::timed("cwexp.table_side", || {
            prove_ftree_side_at(&t_pad, Some(&m_pad), alpha, transcript, gpu)
        })?;
        // The SAME `m_prover`, re-opened: `M` is α-independent, so there is one
        // commitment and `SHARED_ALPHA_INSTANCES` openings against
        // `hash_pcs::K_MAX_OPENINGS` = 6.
        let (m_at, m_at_proof) = zkml_proto::profile::timed("arg.ftree.open", || {
            pcs.open_ext(&m_prover, &zeta_t, transcript)
        });
        per_inst.push((sides, tab_side, m_at, m_at_proof));
    }

    // Written out for two instances, like `verify_ftree_shared_with`'s transpose.
    let (s1, tab1, mat1, mpf1) = per_inst.pop()?;
    let (s0, tab0, mat0, mpf0) = per_inst.pop()?;
    // BENCH: the v30 `(side, ζ)` pairs, kept as sides only — the ζ's feed phase 3,
    // which this A/B does not run.
    let sides: Vec<[FTreeSideProof; SHARED_ALPHA_INSTANCES]> =
        s0.into_iter().zip(s1).map(|((a, _za), (b, _zb))| [a, b]).collect();
    Some((
        FTreeSharedTableProof { m_comm, tab: [tab0, tab1], m_at: [mat0, mat1], m_at_proof: [mpf0, mpf1] },
        sides,
    ))
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ns: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(6);
    let nd: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(6);
    let heads: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(32);
    let reps: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(5);
    let private = true; // the bundles' profile: the s_max limbs hide, M hides.

    let cfg = attn_exp_cfg(nd);
    let tab = TabExp::new(cfg).expect("tabulable");
    let hib = hi_bits(tab.live_bits, rho_span_bits(nd, cfg.frac_bits)).expect("two positions");
    let blocks = causal_blocks(ns, nd);
    println!("n_s_vars {ns} n_dim_vars {nd} heads {heads} reps {reps}  cover {blocks:?}");

    let mut layer: Vec<(WexpParams, WexpWitness)> = Vec::new();
    for h in 0..heads {
        for (bi, &(nrv, ncv, row_lo)) in blocks.iter().enumerate() {
            let p = WexpParams { n_row_vars: nrv, n_col_vars: ncv, mask: block_mask(nd, row_lo), n_dim_vars: nd, cfg };
            let sc = scaled_block(&cfg, &p, 0x1EAF_0000 + (h * 16 + bi) as u64);
            let (s_max, rho) = zkml_proto::stark::wide_exp_ext::block_witness(&sc, nrv, ncv, p.mask, &cfg);
            let wit = zkml_proto::committed_wide_exp::build_witness(&p, &tab, &s_max, &rho).expect("honest");
            layer.push((p, wit));
        }
    }
    let mut ts = Transcript::new(b"leafa-ab-stage");
    let staged: Vec<StagedWexpBlock<'_>> =
        layer.iter().map(|(p, w)| stage_wexp_block(p, w, &mut ts, private, false).expect("stages")).collect();

    let pos: usize = layer.iter().map(|(p, _)| 1usize << p.n_vars()).sum();
    let rows: usize = layer.iter().map(|(p, _)| p.rows()).sum();
    let (leaves_old, leaves_new) = (2 * 4 * pos, 2 * (2 * pos + 2 * rows));
    println!(
        "witness leaves per layer, both α: v30 {leaves_old}  v31 {leaves_new}  ({:.5}x fewer)",
        leaves_old as f64 / leaves_new as f64
    );

    // ---- lookup: the whole shared lookup, alternating ----------------------
    let (mut best_old, mut best_new) = (f64::MAX, f64::MAX);
    let (mut bytes_old, mut bytes_new) = (0usize, 0usize);
    for rep in 0..reps {
        for arm in if rep % 2 == 0 { [0, 1] } else { [1, 0] } {
            let mut t = Transcript::new(b"leafa-ab");
            let t0 = Instant::now();
            if arm == 0 {
                let (_sh, sides) = prove_wexp_shared_lookup_v30(&tab, hib, &staged, staged.len(), &mut t, private).expect("v30");
                let s = t0.elapsed().as_secs_f64();
                best_old = best_old.min(s);
                bytes_old = sides.iter().flat_map(|x| x.iter()).map(part_bytes).sum();
                println!("rep {rep} v30 lookup {s:.4} s");
            } else {
                let sl = prove_wexp_shared_lookup(&tab, hib, &staged, staged.len(), &mut t, private).expect("v31");
                let s = t0.elapsed().as_secs_f64();
                best_new = best_new.min(s);
                bytes_new = sl.sides.iter().flat_map(|(x, _)| x.iter()).map(part_bytes).sum();
                println!("rep {rep} v31 lookup {s:.4} s");
            }
        }
    }
    println!(
        "LOOKUP min-of-{reps}: v30 {best_old:.4} s -> v31 {best_new:.4} s  ({:.3}x {})",
        if best_new < best_old { best_old / best_new } else { best_new / best_old },
        if best_new < best_old { "faster" } else { "slower" }
    );
    println!(
        "witness-side WIRE per layer: v30 {bytes_old} B -> v31 {bytes_new} B  ({:+} B)",
        bytes_new as i64 - bytes_old as i64
    );

    // ---- wit: the witness sides alone at one fixed α, alternating ----------
    let gpu = FTreeGpu::from_env();
    let lambda = E::new(B::from(0x51u64), B::from(0x77u64));
    let mu = E::new(B::from(0x13u64), B::from(0x99u64));
    let alpha = E::new(B::from(0xA1u64), B::from(0xF3u64));
    let (mut wo, mut wn) = (f64::MAX, f64::MAX);
    for rep in 0..reps {
        for arm in if rep % 2 == 0 { [0, 1] } else { [1, 0] } {
            let mut t = Transcript::new(b"leafa-wit");
            let t0 = Instant::now();
            for (p, wit) in &layer {
                if arm == 0 {
                    prove_ftree_side_at(&lookup_witness(p, &wit.cols, &wit.sm, lambda, mu), None, alpha, &mut t, gpu)
                        .expect("side");
                } else {
                    prove_ftree_side_at(&lookup_witness_elem(&wit.cols, lambda, mu), None, alpha, &mut t, gpu)
                        .expect("side");
                    prove_ftree_side_at(&lookup_witness_row(&wit.sm, lambda, mu), None, alpha, &mut t, gpu)
                        .expect("side");
                }
            }
            let s = t0.elapsed().as_secs_f64();
            if arm == 0 { wo = wo.min(s) } else { wn = wn.min(s) }
            println!("rep {rep} {} wit {s:.4} s", if arm == 0 { "v30" } else { "v31" });
        }
    }
    println!(
        "WITNESS SIDES (one α) min-of-{reps}: v30 {wo:.4} s -> v31 {wn:.4} s  ({:.3}x {}), \
         {:.2} -> {:.2} ns/leaf",
        if wn < wo { wo / wn } else { wn / wo },
        if wn < wo { "faster" } else { "slower" },
        wo * 1e9 / (leaves_old / 2) as f64,
        wn * 1e9 / (leaves_new / 2) as f64,
    );
}
