//! **A/B: the reveal softmax requant against the COMMITTED one**, on ONE
//! witness, in one process.
//!
//! The reveal arm always runs — it is the denominator. The committed arm runs
//! only at `ZKML_COMMITTED_REQUANT=1`, so an A/B is two invocations of the same
//! binary ONE FLAG APART, which is the protocol `logs/runB/` used for the
//! wide-exp family. Every row is the min of `reps` passes; the box is shared and
//! stored wall clock in this repo has drifted 2.3× at one nominal shape.
//!
//! ```text
//! cargo run --release --example creq_ab -- <n_row_vars> <n_col_vars> <reps>
//! ZKML_COMMITTED_REQUANT=1 cargo run --release --example creq_ab -- 6 6 2
//! ```
//!
//! **The committed arm is not on the wire.** Its byte figures below are computed
//! from the in-memory proof object and are marked `[D]` for that reason; the
//! reveal arm's is the exact wire field (`SoftmaxRequantProofExt::z`, one
//! `FE_BYTES` element per element), so only that one is `[M]`.

use std::time::Instant;
use zkml_proto::committed_requant::{
    arg_layout, build_witness, committed_requant_on, merged_table, prove_from_witness, ReqParams,
    DEPLOYED,
};
use zkml_proto::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use zkml_proto::matmul::EvalClaim;
use zkml_proto::stark::requant_ext::{
    prove_softmax_requant_matrix_ext, round_div_i128, verify_softmax_requant_matrix_ext, FE_BYTES,
};
use zkml_proto::sumcheck_ext::eval_base_at_ext;
use zkml_proto::transcript::Transcript;
use zkml_reduction::committed_requant as cr;
use zkml_reduction::committed_requant_skeleton as sk;

/// The deployed attention shape, narrowed only in `d_max_bits`: `D ≤ cols·2^20`
/// (`stark::wide_exp_ext::denominator_ceiling`), so at `cols = 2^n_col_vars` the
/// ceiling is `n_col_vars + 20` bits, not the reference shape's 32.
fn params(n_col_vars: usize) -> ReqParams {
    ReqParams { d_max_bits: n_col_vars as u32 + 20, ..DEPLOYED }
}

fn witness(p: &ReqParams, rows: usize, cols: usize, seed: u64) -> (Vec<i128>, Vec<u128>) {
    let mut st = seed | 1;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let dmax = 1u128 << p.d_max_bits;
    let d: Vec<u128> = (0..rows).map(|_| 1 + (next() as u128 % (dmax - 1))).collect();
    let mut z = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let dd = d[r] as i128;
        for _ in 0..cols {
            // A softmax numerator is at most the denominator times the output
            // scale, so the honest quotient sits inside a few `out_frac` bits.
            let k = (next() % (1 << 18)) as i128 - (1 << 17);
            let off = (next() % (2 * dd as u64 + 1)) as i128 - dd;
            z.push(k * dd + off / 2);
        }
    }
    (z, d)
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let n_row_vars: usize = a.first().map_or(6, |s| s.parse().unwrap());
    let n_col_vars: usize = a.get(1).map_or(6, |s| s.parse().unwrap());
    let reps: usize = a.get(2).map_or(2, |s| s.parse().unwrap());
    let (rows, cols) = (1usize << n_row_vars, 1usize << n_col_vars);
    let n = rows * cols;
    let n_vars = n_row_vars + n_col_vars;
    let p = params(n_col_vars);
    zkml_reduction::runtime::print_zkml_env();
    println!(
        "[CREQ] shape rows=2^{n_row_vars} cols=2^{n_col_vars} n={n} out_frac={} d_max_bits={} \
         range_bits={} q_bits={} slots={} zc_slots={} cols_committed={}",
        p.out_frac,
        p.d_max_bits,
        p.range_bits,
        p.q_bits(),
        sk::slot_counts(&p).1,
        cr::N_ZC_SLOTS,
        arg_layout(&p).n_cols,
    );

    let (z, d) = witness(&p, rows, cols, 0xC0FFEE);
    let d_field: Vec<B> = d.iter().map(|&x| B::from(x as u64)).collect();
    let q: Vec<i128> =
        z.iter().enumerate().map(|(i, &zi)| round_div_i128(zi, d[i / cols] as i128)).collect();
    let qf: Vec<B> = q.iter().map(|&v| zkml_proto::stark::requant_ext::embed_i128(v)).collect();
    let point: Vec<E> = (0..n_vars)
        .map(|i| zkml_proto::goldilocks::lift(B::from(7 + 31 * i as u64)))
        .collect();
    let inv = zkml_proto::goldilocks::lift(zkml_proto::wide::pow2::<B>(-(p.out_frac as i32)));
    let attn = EvalClaim { point: point.clone(), value: eval_base_at_ext(&qf, &point) * inv };

    // ---- THREE ARMS, INTERLEAVED, min-of-reps ------------------------------
    // Interleaved rather than three windows because this box is shared and its
    // stored wall clock has drifted 2.3x at one nominal shape: a loadavg ramp
    // across a run is charged to whichever arm ran last, and three separate
    // loops would hand the whole drift to the tree.
    let committed = committed_requant_on();
    let t0 = Instant::now();
    let w = committed.then(|| build_witness(&p, &z, &d, cols).expect("honest witness"));
    let wit_ms = t0.elapsed().as_secs_f64() * 1e3;

    let mut reveal_ms = f64::MAX;
    let mut reveal_bytes = 0usize;
    let mut arm_ms = [f64::MAX; 2];
    let mut arm_bytes = [(0usize, 0usize); 2];
    for _ in 0..reps {
        // the REVEAL arm — the denominator every ratio below names
        let mut t = Transcript::new(b"creq-ab");
        let t0 = Instant::now();
        let (_claim, proof) = prove_softmax_requant_matrix_ext(
            &z, &d, &d_field, p.out_frac, p.out_frac, n_row_vars, n_col_vars, &attn, &mut t,
        );
        reveal_ms = reveal_ms.min(t0.elapsed().as_secs_f64() * 1e3);
        reveal_bytes = proof.z.len() * FE_BYTES;
        let mut tv = Transcript::new(b"creq-ab");
        let ok = verify_softmax_requant_matrix_ext(
            &d,
            &d_field,
            1u128 << p.d_max_bits,
            p.out_frac,
            n_row_vars,
            n_col_vars,
            &attn,
            &mut tv,
            &proof,
        )
        .is_some();
        assert!(ok, "the reveal arm must verify");

        let Some(w) = w.as_ref() else { continue };
        for (k, ftree) in [false, true].into_iter().enumerate() {
            // The override is RAII and thread-local, so the two arms run one
            // flag apart in ONE process with no `set_var` race against the rest
            // of the binary.
            let _arm = cr::RequantFtreeOverride::on(ftree);
            let mut t = Transcript::new(b"creq-ab");
            let t0 = Instant::now();
            let (_claim, proof) =
                prove_from_witness(&p, n_row_vars, n_col_vars, w, &d, &d_field, &attn, &mut t, false, false)
                    .expect("committed prover");
            arm_ms[k] = arm_ms[k].min(t0.elapsed().as_secs_f64() * 1e3);
            assert_eq!(proof.lookup.is_ftree(), ftree, "the flag must pick the arm");
            arm_bytes[k] = core_bytes(&proof);
            let mut tv = Transcript::new(b"creq-ab");
            let ok = cr::verify_committed_requant(
                &p, n_row_vars, n_col_vars, &d, &d_field, &attn, &mut tv, &proof, false, false,
            )
            .is_some();
            assert!(ok, "VERIFIED=false — the committed arm did not verify (ftree={ftree})");
        }
    }
    let per = |ms: f64| ms * 1e6 / n as f64;
    println!(
        "[CREQ] reveal    prove {reveal_ms:9.2} ms   reveal bytes {reveal_bytes:12} [M]  \
         ({:.2} ns/elem)",
        per(reveal_ms)
    );
    if !committed {
        println!("[CREQ] committed arms SKIPPED (ZKML_COMMITTED_REQUANT is not 1)");
        return;
    }
    for (k, name) in ["logup", "ftree"].into_iter().enumerate() {
        let (lk_b, cs_b) = arm_bytes[k];
        println!(
            "[CREQ] {name:<8} prove {:9.2} ms  ({:9.2} ns/elem)  \
             {:.2}x the reveal per element  ({:.2}x with its own witness build)",
            arm_ms[k],
            per(arm_ms[k]),
            arm_ms[k] / reveal_ms,
            (arm_ms[k] + wit_ms) / reveal_ms,
        );
        println!(
            "[CREQ] {name:<8} bytes [D]  LOOKUP {lk_b:10}  CONSTRAINT-SYSTEM {cs_b:12}  \
             total {:12}  ({:.1}% of the total is the lookup)",
            lk_b + cs_b,
            100.0 * lk_b as f64 / (lk_b + cs_b) as f64,
        );
    }
    let tot = |k: usize| (arm_bytes[k].0 + arm_bytes[k].1) as f64;
    println!(
        "[CREQ] WIRE  lookup sub-term ftree/logup {:.4}x   whole-argument ftree/logup {:.3}x   \
         ftree/reveal {:.3}x   logup/reveal {:.3}x  (denominator = the arm after the slash)",
        arm_bytes[1].0 as f64 / arm_bytes[0].0 as f64,
        tot(1) / tot(0),
        tot(1) / reveal_bytes as f64,
        tot(0) / reveal_bytes as f64,
    );
    println!(
        "[CREQ] witness build {wit_ms:8.2} ms (both committed arms share it)   \
         plaintext activation bytes removed {reveal_bytes} -> 0 (100%)",
    );
    // ---- THE SUB-TERM SPLIT ------------------------------------------------
    // A single blended family ratio is the apples-to-oranges `DISCHARGE_FLOOR`
    // §9.1 is about: the fraction tree substitutes for the LOOKUP only. It
    // commits no data column, imposes no constraint and runs no zero-check, and
    // route B needs every one of those too. So the lookup's share of the
    // committed wall is the CEILING on what this route can ever buy the family,
    // and it is reported here rather than left to be divided out of a total.
    //
    // One extra profiled pass per arm, NOT the timed ones: `ZKML_PROFILE=1`
    // instruments every leaf and the timing loop above must not carry it. The
    // shares below are therefore of THIS pass's wall, which is quoted with them.
    // `profile::enabled()`, not `var(..).is_ok()`: a presence-only read makes
    // `ZKML_PROFILE=0` turn profiling ON, and the leaves below would then be
    // instrumented in a run that asked for them not to be.
    if zkml_proto::profile::enabled() {
        // Min over `reps`, per component, arms INTERLEAVED — a single profiled
        // sample per arm put 12 % of run-to-run drift into the constraint half,
        // which is the half that must not move between arms.
        let mut split = [[f64::MAX; 3]; 2];
        let mut leaves: Vec<(usize, &'static str, f64, u64)> = Vec::new();
        for _ in 0..reps {
        for (k, _name) in ["logup", "ftree"].into_iter().enumerate() {
            let _arm = cr::RequantFtreeOverride::on(k == 1);
            zkml_proto::profile::reset();
            let mut t = Transcript::new(b"creq-ab");
            let t0 = Instant::now();
            let _ = prove_from_witness(
                &p,
                n_row_vars,
                n_col_vars,
                w.as_ref().unwrap(),
                &d,
                &d_field,
                &attn,
                &mut t, false, false,
            )
            .expect("committed prover");
            let wall = t0.elapsed().as_secs_f64() * 1e3;
            let (mut lookup, mut constraint) = (0.0f64, 0.0f64);
            for (stage, dt, calls) in zkml_proto::profile::report() {
                let ms = dt.as_secs_f64() * 1e3;
                // The lookup: the arm's own leaves plus the two lookup-shaped
                // costs neither arm avoids (building the merged table, folding
                // the virtual witness).
                // `ccl.logup.mult` is `multiplicities_ext`'s own scope and the
                // tree NESTS inside it (`arg.ftree.mult` wraps the same call), so
                // counting both under the tree would double-charge ~5 ms of a
                // 150 ms sub-term. The arm's own prefix is the partition.
                let mine = if k == 1 { "arg.ftree." } else { "ccl.logup." };
                if stage.starts_with(mine)
                    || stage == "creq.table_build"
                    || stage == "creq.lookup_witness"
                {
                    lookup += ms;
                }
                // The CONSTRAINT SYSTEM — what makes this a proof of the requant
                // rather than a proof that some column is in some table. Route B
                // needs all of it.
                if matches!(
                    stage,
                    "creq.data_commit" | "creq.zc_build" | "creq.zerocheck" | "creq.col_open"
                ) {
                    constraint += ms;
                }
                if stage.starts_with("creq")
                    || stage.starts_with("ccl.")
                    || stage.starts_with("bkt.")
                    || stage.starts_with("arg.ftree.")
                {
                    match leaves.iter_mut().find(|r| r.0 == k && r.1 == stage) {
                        Some(r) => {
                            r.2 = r.2.min(ms);
                            r.3 = calls;
                        }
                        None => leaves.push((k, stage, ms, calls)),
                    }
                }
            }
            let cur = [lookup, constraint, wall];
            for j in 0..3 {
                split[k][j] = split[k][j].min(cur[j]);
            }
        }
        }
        for (k, name) in ["logup", "ftree"].into_iter().enumerate() {
            let mut rows: Vec<_> = leaves.iter().filter(|r| r.0 == k).collect();
            rows.sort_by(|a, b| b.2.total_cmp(&a.2));
            for r in rows {
                println!("[CREQ] {name} LEAF {:<24} {:>10.3} ms  x{}", r.1, r.2, r.3);
            }
            let [lookup, constraint, wall] = split[k];
            println!(
                "[CREQ] {name} SPLIT  lookup {lookup:9.2} ms ({:5.1}% of the wall)   \
                 constraint-system {constraint:9.2} ms ({:5.1}%)   \
                 unattributed {:8.2} ms   profiled wall {wall:9.2} ms  (min of {reps})",
                100.0 * lookup / wall,
                100.0 * constraint / wall,
                wall - lookup - constraint,
            );
        }
        println!(
            "[CREQ] SUB-TERM  lookup ftree/logup {:.3}x   constraint-system ftree/logup {:.3}x \
             (must be ~1.000 — the tree substitutes for the LOOKUP only)   \
             CEILING on the family from a FREE lookup {:.2}x, tree achieves {:.2}x",
            split[1][0] / split[0][0],
            split[1][1] / split[0][1],
            split[0][2] / (split[0][2] - split[0][0]),
            split[0][2] / split[1][2],
        );
    }
    println!(
        "[CREQ] table rows {} (2^{:.2}) -> ext-fold soundness 2^{:.1}",
        merged_table(&p, zkml_proto::goldilocks::lift(B::from(1u64))).len(),
        (merged_table(&p, zkml_proto::goldilocks::lift(B::from(1u64))).len() as f64).log2(),
        (merged_table(&p, zkml_proto::goldilocks::lift(B::from(1u64))).len() as f64).log2() - 128.0
    );
}

/// The proof object's payload, split the way `PROOF_SIZE` insists: name the
/// quantity or it is not a number. A STRUCTURAL walk: since `wire::VERSION` 16
/// the proof has a codec and `proof_wire::part_bytes` is the exact wire length;
/// this walk is kept because it SPLITS the bytes the way the encoder does not.
/// `(lookup, constraint system)`. Split the way `DISCHARGE_FLOOR` §9.1 insists
/// the PROVE side be split: the fraction tree substitutes for the lookup only,
/// so a whole-argument byte ratio hides which half moved.
///
/// LOOKUP is the arm's own shipped payload — the LogUp arm's REVEALED
/// multiplicity vector, its helper openings and its two sum-checks, against the
/// tree's two root fractions, one Merkle root, its layer sum-checks and one
/// multiplicity opening. CONSTRAINT SYSTEM is the 14 columns at three points,
/// the stacked zero-check and the two chain openings — identical between arms by
/// construction, which is the point.
fn core_bytes(p: &zkml_proto::committed_requant::CommittedRequantProof) -> (usize, usize) {
    let ext = 16;
    let lookup = match &p.lookup {
        cr::RequantLookup::Logup(i) => {
            i.multiplicities.len() * 8
                + i.sc_b.round_polys.len() * 4 * ext
                + i.sc_a.round_polys.len() * 3 * ext
                + 4 * ext
                + 4 * i.h0_a_proof.proof_bytes()
        }
        cr::RequantLookup::FTree(f) => {
            let (a, b, c) = f.census();
            a + b + c
        }
    };
    let constraint = p.zc.round_polys.len() * 4 * ext
        + (p.open_lk.len() + p.open_tau.len() + p.open_zc.len() + 2) * ext
        + (p.open_lk_proof.len() + p.open_tau_proof.len() + p.open_zc_proof.len() + 2)
            * p.z_at_proof[0].proof_bytes();
    (lookup, constraint)
}
