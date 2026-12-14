//! **Does a HYBRID digit-chain reproduce `exp_fixed_from_delta` bit-exactly?**
//!
//! Scoping probe for `full_zkp_training@8ce4b36f:cpu/docs/findings/exp-chain-lookup.md`. The committed wide-exp
//! arm tabulates the whole rescale chain over its live range — ONE lookup into a
//! `2^25 + 2^19` merged table per causal block (`committed_wide_exp.rs:16-26`).
//! The alternative scoped there is to UN-merge it: tabulate only a PREFIX of the
//! chain and prove the remaining truncating steps as constraints
//! `acc_{j-1}·T_j[d_j] = acc_j·2^F + r_j`, `0 <= r_j < 2^F`.
//!
//! This probe settles the only claim in that document that could have been
//! wrong — **that the split is an identity, not a model-arithmetic change** —
//! by EXHAUSTION over the whole live domain, plus the three magnitude facts the
//! constraint form needs (no Goldilocks wrap, `acc` bounded, `d_3` boolean).
//!
//! It deliberately does NOT time a prover: the column/slot counts that decide
//! the design are already MEASURED at this shape
//! (`full_zkp_training@8ce4b36f:cpu/docs/archive/WIDE_EXP_COSTING.md:370-377`), and the document's verdict turns on
//! those, not on a new timing.
//!
//! ```text
//! cargo run --release --example exp_chain_probe
//! ```

use zkml_proto::wide_exp::WideExpTables;
use zkml_proto::goldilocks::Goldilocks as B;
use zkml_reduction::stark::layer_ext::attn_exp_cfg;

/// Split point: digits `0..SPLIT` are tabulated, `SPLIT..` stay as chain steps.
/// 2 at `digit_bits = 8` is the `2^16` prefix table the document costs.
const SPLIT: usize = 2;

fn main() {
    // d_head = 64 — the production Llama-3.2-1B attention shape.
    let cfg = attn_exp_cfg(6);
    let spec = WideExpTables::<B>::new(cfg);
    let f = cfg.out_frac_bits; // 20
    let one = 1u64 << f;
    let db = cfg.digit_bits as usize; // 8
    assert_eq!((db, cfg.num_digits, f, cfg.frac_bits), (8, 8, 20, 21));

    // `live_delta_bits` re-derived here rather than imported, so the probe fails
    // loudly if the config ever stops being the one the document costs.
    let live: u32 = {
        let mut m: u128 = 0;
        for (j, t) in spec.int_tables.iter().enumerate() {
            let c = t.iter().take_while(|&&e| e != 0).count();
            assert!(t[c..].iter().all(|&e| e == 0), "table {j} nonzeros are not a prefix");
            m += ((c as u128) - 1) << (j * db);
        }
        128 - m.leading_zeros()
    };
    assert_eq!(live, 25, "the document is written at live_delta_bits = 25");

    // Every digit above SPLIT that is DEAD contributes exactly 1.0, so it needs
    // no column at all — only the zero-test the `hi` position already runs.
    for (j, t) in spec.int_tables.iter().enumerate() {
        assert_eq!(t[0], one, "T_{j}[0] must be exactly 1.0 for the identity step");
    }
    let live_digits = live.div_ceil(db as u32) as usize; // 4
    assert_eq!(live_digits, 4);
    // Digit 3 carries only bit 24 of a live delta, so it is BOOLEAN — a
    // degree-2 constraint and a public 2-entry select, not a lookup.
    for d in 2..(1usize << db) {
        assert_eq!(spec.int_tables[3][d], 0, "digit 3 is not boolean over the live range");
    }

    // The prefix table: `T01[i] = exp_fixed_from_delta(i)` for `i < 2^16`, which
    // is just the first `2^16` entries of the deployed `TabExp` — the chain's
    // digits 2.. are zero there and therefore identity steps.
    let prefix_bits = (SPLIT * db) as u32; // 16
    let t_prefix: Vec<u64> =
        (0..1u64 << prefix_bits).map(|i| spec.exp_fixed_from_delta(i)).collect();

    // EXHAUSTION over the live domain.
    let (mut max_prod, mut max_acc, mut max_r, mut bad) = (0u128, 0u64, 0u64, 0u64);
    for delta in 0..1u64 << live {
        let mut acc = t_prefix[(delta & ((1 << prefix_bits) - 1)) as usize];
        max_acc = max_acc.max(acc);
        for j in SPLIT..live_digits {
            let d = (delta >> (j * db)) & ((1 << db) - 1);
            // The constraint the verifier would check, in integers:
            //   acc_{j-1} * T_j[d_j] == acc_j * 2^F + r_j,  0 <= r_j < 2^F
            let p = acc as u128 * spec.int_tables[j][d as usize] as u128;
            let (q, r) = ((p >> f) as u64, (p & (one as u128 - 1)) as u64);
            max_prod = max_prod.max(p);
            max_r = max_r.max(r);
            acc = q;
            max_acc = max_acc.max(acc);
        }
        if acc != spec.exp_fixed_from_delta(delta) {
            bad += 1;
        }
    }

    let p_gold = (1u128 << 64) - (1u128 << 32) + 1;
    println!("live_delta_bits      = {live}  (live digits {live_digits}, split at {SPLIT})");
    println!("prefix table entries = {} (2^{prefix_bits})", t_prefix.len());
    println!("chain steps proven   = {}", live_digits - SPLIT);
    println!("max acc              = {max_acc}  (bound 2^{f} = {one})");
    println!("max remainder        = {max_r}  (bound 2^{f})");
    println!("max product          = {max_prod} = 2^{:.1}  (Goldilocks p = 2^63.9998)", (max_prod as f64).log2());
    println!("product < p          = {}", max_prod < p_gold);
    println!("MISMATCHES over all {} live deltas = {bad}", 1u64 << live);
    assert_eq!(bad, 0, "the hybrid chain is NOT bit-identical to the deployed exp");
    assert!(max_acc <= one && max_r < one && max_prod < p_gold);
    println!("VERDICT: hybrid split at {SPLIT} is BIT-IDENTICAL over the live domain.");
}
