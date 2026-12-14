//! Issue #109 P6 — A/B for dropping the committed `mm` column. Bench only.
//! In-process, alternating (order flips every rep), min-of-N, one witness.
//!
//! One fused, shared-α wide-exp block at `2^n`, the four prover stages `mm` touched:
//!
//! * COMMIT — `cwexp.data_commit`'s element half: OLD commits the 8-slot message
//!   (8 live columns), NEW 7 live columns + the zero filler slot. Open class (pad 0).
//! * EVALS  — `cwexp.col_open`: OLD 32 `eval_base_at_ext` (2 lk × 8, 4 degree-1,
//!   8 at `zlo`, 1 exp, 3 emitted), NEW 28 (`mm` at both lk points, `zlo`, `pt_s` gone).
//! * BATCH  — P2's `prove_batch_slots_collapsed_ext`: OLD 8 columns / 32 claims /
//!   24 holes, NEW 7 columns / 28 claims / 21 holes, filler known zero.
//! * ZC     — P3's fused zero-check (`prove3_ext_stacked`): OLD the v32 `slot_fg`
//!   (verbatim below) over 8 columns, 4 live slots; NEW the shipped `zc_rows` over
//!   7 columns + the prover's `mm`, 3 live slots.
//!
//! Ratios are OLD ÷ NEW, so > 1 means NEW (7-column) is faster.
//!
//!   cargo run --release --example p6_dropmm_ab -- <n_vars> <reps>
use ark_ff::{One, UniformRand, Zero};
use ark_std::test_rng;
use std::time::Instant;
use zkml_proto::committed_wide_exp::{
    block_mask_column, zc_rows, TabExp, WexpParams, C_ATT, C_E, C_HI, C_HINV, C_LO, C_T0, C_ZM, N_COLS,
    QUERIES,
};
use zkml_proto::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use zkml_proto::hash_pcs::{LigeroPcs, MultilinearPcs};
use zkml_proto::matmul::EvalClaim;
use zkml_proto::stark::attn::ext::prove_batch_slots_collapsed_ext;
use zkml_proto::sumcheck_ext::{eval_base_at_ext, prove3_ext_stacked};
use zkml_proto::transcript::Transcript;
use zkml_reduction::committed_cast_lean::{eq_weights_ext, lift};

fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1e3
}

/// The v32 `slot_fg`, verbatim: 8 columns, `mm` = column 7, slot 3 = `mm·(mm−1)`.
fn slot_fg_v32(c: &[E; 8], nu: &[E; 8], live_shift: E) -> [(E, E); 4] {
    const C_MM: usize = 7;
    let u = c[C_LO] + live_shift * c[C_HI];
    let hm = c[C_HI] + c[C_MM];
    [
        (c[C_ZM] + nu[1] * c[C_HINV], hm),
        (c[C_ATT], (c[C_ATT] - E::one()) + nu[2] * c[C_MM] + nu[3] * u),
        (-nu[4] * c[C_ZM], c[C_T0]),
        (nu[5] * c[C_MM], c[C_MM] - E::one()),
    ]
}

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).filter_map(|s| s.parse().ok()).collect();
    let n = *a.first().unwrap_or(&21);
    let reps = *a.get(1).unwrap_or(&5);
    let (nsv, len) = (3usize, 1usize << n);
    let nv = n + nsv;
    let rng = &mut test_rng();
    // A real causal block shape: `causal_blocks`' top block is (n/2, n/2+1)@2^(n/2).
    let nrv = n / 2;
    let cfg = zkml_reduction::stark::layer_ext::attn_exp_cfg(6);
    let p = WexpParams { n_row_vars: nrv, n_col_vars: n - nrv, mask: Some(1 << nrv), n_dim_vars: 6, cfg };
    let tab = TabExp::new(cfg).expect("tabulable");
    let mm = block_mask_column(&p);
    // Seven random committed columns; OLD's eighth is the mask.
    let cols7: Vec<Vec<B>> =
        (0..N_COLS).map(|_| (0..len).map(|_| B::from(u64::rand(rng) >> 40)).collect()).collect();
    let cols8: Vec<Vec<B>> = cols7.iter().cloned().chain(std::iter::once(mm.clone())).collect();
    let pts: Vec<Vec<E>> = (0..7).map(|_| (0..n).map(|_| E::rand(rng)).collect()).collect();
    // The shared-arm slot map (lk0, lk1, τ, row, zlo, exp, pt_s) — v32 then v33.
    let all8: &[usize] = &[0, 1, 2, 3, 4, 5, 6, 7];
    let all7: &[usize] = &[0, 1, 2, 3, 4, 5, 6];
    let old_slots: [&[usize]; 7] = [all8, all8, &[C_E, C_ZM], &[C_ATT, C_E], all8, &[C_E], &[C_LO, C_HI, 7]];
    let new_slots: [&[usize]; 7] = [all7, all7, &[C_E, C_ZM], &[C_ATT, C_E], all7, &[C_E], &[C_LO, C_HI]];
    let claims_of = |cols: &[Vec<B>], slots: &[&[usize]; 7]| {
        let mut cl = Vec::new();
        for (pt, ss) in pts.iter().zip(slots) {
            for &s in *ss {
                let mut z = pt.clone();
                z.extend((0..nsv).map(|j| if (s >> j) & 1 == 1 { E::one() } else { E::zero() }));
                cl.push(EvalClaim { point: z, value: eval_base_at_ext(&cols[s], pt) });
            }
        }
        cl
    };
    let (old_claims, new_claims) = (claims_of(&cols8, &old_slots), claims_of(&cols7, &new_slots));
    assert_eq!((old_claims.len(), new_claims.len()), (32, 28));
    let nu: [E; 8] = std::array::from_fn(|_| E::rand(rng));
    let tau: Vec<E> = (0..n).map(|_| E::rand(rng)).collect();
    let pcs = LigeroPcs { queries: QUERIES };
    let live_shift = lift(B::from(1u64 << tab.live_bits));

    // Each stage: (OLD, NEW) closures returning ms.
    let commit = |cols: &[Vec<B>]| {
        let t = Instant::now();
        let mut msg = Vec::with_capacity(1usize << nv);
        for c in cols {
            msg.extend_from_slice(c);
        }
        msg.resize(1usize << nv, B::zero());
        let (_pr, cm) = MultilinearPcs::<B>::commit_owned_with_pad(&pcs, msg, nv, Some(0));
        std::hint::black_box(cm);
        ms(t)
    };
    let evals = |cols: &[Vec<B>], slots: &[&[usize]; 7]| {
        let t = Instant::now();
        let mut acc = E::zero();
        for (pt, ss) in pts.iter().zip(slots) {
            for &s in *ss {
                acc += eval_base_at_ext(&cols[s], pt);
            }
        }
        std::hint::black_box(acc);
        ms(t)
    };
    let batch = |cols: &[Vec<B>], claims: &[EvalClaim<E>], holes: usize| {
        let refs: Vec<&[B]> = cols.iter().map(|c| c.as_slice()).collect();
        let mut tr = Transcript::new(b"p6ab");
        let t = Instant::now();
        let (_c, _pf, extra) = prove_batch_slots_collapsed_ext(&refs, n, nsv, nv, claims, &mut tr);
        let e = ms(t);
        assert_eq!(extra.len(), holes);
        e
    };
    let zc_old = || {
        let t = Instant::now();
        let eq_tau = eq_weights_ext(&tau);
        let at = |i: usize| {
            let cv: [E; 8] = std::array::from_fn(|k| lift(cols8[k][i]));
            (eq_tau[i], slot_fg_v32(&cv, &nu, live_shift).map(|(f, g)| [f, g]))
        };
        let mut tr = Transcript::new(b"p6ab");
        let r = prove3_ext_stacked(len, [true; 4], &at, &mut tr);
        let e = ms(t);
        std::hint::black_box(r.0);
        e
    };
    let zc_new = || {
        let t = Instant::now();
        let (live, at) = zc_rows(&tab, &cols7, &mm, &nu, &tau);
        let mut tr = Transcript::new(b"p6ab");
        let r = prove3_ext_stacked(len, live, &at, &mut tr);
        let e = ms(t);
        std::hint::black_box(r.0);
        e
    };

    println!("p6_dropmm_ab n_vars={n} (fused 2^{nv}) rayon={} reps={reps}", rayon::current_num_threads());
    let names = ["commit", "evals", "batch", "zc"];
    let mut best = [[f64::MAX; 2]; 4];
    for rep in 0..reps {
        let run = |k: usize, old: bool| -> f64 {
            match (k, old) {
                (0, true) => commit(&cols8),
                (0, false) => commit(&cols7),
                (1, true) => evals(&cols8, &old_slots),
                (1, false) => evals(&cols7, &new_slots),
                (2, true) => batch(&cols8, &old_claims, 24),
                (2, false) => batch(&cols7, &new_claims, 21),
                (3, true) => zc_old(),
                _ => zc_new(),
            }
        };
        let mut line = format!("  rep {rep}:");
        for k in 0..4 {
            let (o, nn) = if rep % 2 == 0 {
                let o = run(k, true);
                (o, run(k, false))
            } else {
                let nn = run(k, false);
                (run(k, true), nn)
            };
            best[k][0] = best[k][0].min(o);
            best[k][1] = best[k][1].min(nn);
            line += &format!(" {} {o:.1}/{nn:.1}", names[k]);
        }
        println!("{line}");
    }
    let (mut so, mut sn) = (0.0, 0.0);
    for k in 0..4 {
        let [o, nn] = best[k];
        so += o;
        sn += nn;
        println!("MIN n={n} {:<6} OLD {o:9.1} ms  NEW {nn:9.1} ms  OLD/NEW {:.3}x", names[k], o / nn);
    }
    println!("MIN n={n} TOTAL  OLD {so:9.1} ms  NEW {sn:9.1} ms  OLD/NEW {:.3}x  (saved {:.1} ms)", so / sn, so - sn);
}
