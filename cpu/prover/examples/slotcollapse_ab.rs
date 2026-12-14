//! Issue #109 P2 — A/B for the slot-collapsed fused claim batch. Bench only.
//! In-process, alternating (order flips every rep), min-of-N, one witness.
//!
//! One fused wide-exp block's ELEMENT-ARITY discharge: 8 columns of `2^n`, the
//! real shared-arm claim list (32 claims, 7 points; `softmax_floor_probe`).
//!
//! * OLD — what `ProverSink::discharge` ran at `80c6016` (P1 in): build the
//!   fused message (`fused_col_message` + resize), then the shipped
//!   `prove_batch_slots_ext` over `2^(n+3)`. Reported as msg + batch.
//! * NEW — `prove_batch_slots_collapsed_ext` over the columns themselves.
//!
//! Rep 0 verifies both with their own verifier and checks both emitted claims
//! against the fused multilinear. Then the verifier-side cost, min-of-N.
//!
//!   cargo run --release --example slotcollapse_ab -- <n_vars> <reps>
use ark_ff::{One, UniformRand, Zero};
use ark_std::test_rng;
use std::time::Instant;
use zkml_proto::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use zkml_proto::matmul::EvalClaim;
use zkml_proto::stark::attn::ext::{
    prove_batch_slots_collapsed_ext, prove_batch_slots_ext, verify_batch_n_core_ext,
    verify_batch_slots_collapsed_ext,
};
use zkml_proto::sumcheck_ext::eval_base_at_ext;
use zkml_proto::transcript::Transcript;

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let n = *a.first().unwrap_or(&21);
    let reps = *a.get(1).unwrap_or(&5);
    let nsv = 3;
    let nv = n + nsv;
    let rng = &mut test_rng();
    let cols: Vec<Vec<B>> =
        (0..8).map(|_| (0..1usize << n).map(|_| B::from(u64::rand(rng) >> 40)).collect()).collect();
    let pts: Vec<Vec<E>> = (0..7).map(|_| (0..n).map(|_| E::rand(rng)).collect()).collect();
    let slots: [&[usize]; 7] = [
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[5, 3],
        &[6, 5],
        &[0, 1, 2, 3, 4, 5, 6, 7],
        &[5],
        &[0, 1, 7],
    ];
    let mut claims = Vec::new();
    for (p, ss) in pts.iter().zip(slots) {
        for &s in ss {
            let mut pt = p.clone();
            pt.extend((0..nsv).map(|j| if (s >> j) & 1 == 1 { E::one() } else { E::zero() }));
            claims.push(EvalClaim { point: pt, value: eval_base_at_ext(&cols[s], p) });
        }
    }
    let refs: Vec<&[B]> = cols.iter().map(|c| c.as_slice()).collect();
    let fused = || {
        let mut m = Vec::with_capacity(8 << n);
        for c in &cols {
            m.extend_from_slice(c);
        }
        m.resize(1usize << nv, B::zero());
        m
    };
    println!("slotcollapse_ab n_vars={n} (fused 2^{nv}) rayon={} reps={reps}", rayon::current_num_threads());
    let (mut bm, mut bo, mut bn) = (f64::MAX, f64::MAX, f64::MAX);
    let (mut old_pf, mut new_pf) = (None, None);
    for rep in 0..reps {
        let mut run_old = || {
            let t = Instant::now();
            let msg = fused();
            let em = ms(t);
            let mut tr = Transcript::new(b"p2ab");
            let t = Instant::now();
            let (c, pf) = prove_batch_slots_ext(&msg, nv, nsv, &claims, &mut tr);
            let eb = ms(t);
            if rep == 0 {
                assert_eq!(c.value, eval_base_at_ext(&msg, &c.point), "old claim is f̃(point)");
            }
            (em, eb, pf)
        };
        let mut run_new = || {
            let mut tr = Transcript::new(b"p2ab");
            let t = Instant::now();
            let (c, pf, extra) = prove_batch_slots_collapsed_ext(&refs, n, nsv, nv, &claims, &mut tr);
            let e = ms(t);
            if rep == 0 {
                assert_eq!(c.value, eval_base_at_ext(&fused(), &c.point), "new claim is f̃(point)");
                assert_eq!(extra.len(), 8 * 7 - claims.len(), "every unnamed live slot is a hole");
            }
            (e, pf, extra)
        };
        let ((em, eo, po), (en, pn)) = if rep % 2 == 0 {
            let o = run_old();
            let n_ = run_new();
            ((o.0, o.1, o.2), (n_.0, (n_.1, n_.2)))
        } else {
            let n_ = run_new();
            let o = run_old();
            ((o.0, o.1, o.2), (n_.0, (n_.1, n_.2)))
        };
        bm = bm.min(em);
        bo = bo.min(eo);
        bn = bn.min(en);
        println!("  rep {rep}: OLD msg {em:.1} + batch {eo:.1} = {:.1} ms | NEW {en:.1} ms", em + eo);
        old_pf = Some(po);
        new_pf = Some(pn);
    }
    let (po, (pn, extra)) = (old_pf.unwrap(), new_pf.unwrap());
    // Verifier side, min-of-N (and acceptance).
    let (mut vo, mut vn) = (f64::MAX, f64::MAX);
    for _ in 0..reps.max(5) {
        let mut tr = Transcript::new(b"p2ab");
        let t = Instant::now();
        verify_batch_n_core_ext(nv, &claims, &po.sumcheck, po.f_final, &mut tr).expect("old verifies");
        vo = vo.min(ms(t));
        let mut tr = Transcript::new(b"p2ab");
        let t = Instant::now();
        verify_batch_slots_collapsed_ext(n, nsv, refs.len(), nv, &claims, &extra, &pn.sumcheck, pn.f_final, &mut tr)
            .expect("new verifies");
        vn = vn.min(ms(t));
    }
    // Bytes this batch puts on the wire (E = 16 B): round polys + f_final (+ holes).
    let eb = |p: &zkml_proto::stark::attn::ext::BatchTwoProofExt| {
        16 * (p.sumcheck.round_polys.iter().map(|r| r.len()).sum::<usize>() + 1)
    };
    let (wo, wn) = (eb(&po), eb(&pn) + 16 * extra.len());
    println!(
        "MIN n={n}: OLD msg {bm:.1} + batch {bo:.1} = {:.1} ms | NEW {bn:.1} ms | batch-only {:.2}x faster, \
         with msg {:.2}x faster (OLD/NEW)",
        bm + bo,
        bo / bn,
        (bm + bo) / bn
    );
    println!(
        "VERIFY n={n}: OLD {:.3} ms | NEW {:.3} ms | WIRE OLD {wo} B NEW {wn} B ({:+} B/block)",
        vo,
        vn,
        wn as i64 - wo as i64
    );
}
