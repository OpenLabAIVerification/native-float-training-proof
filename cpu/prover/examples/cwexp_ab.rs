//! **A/B: the reveal wide-exp against the 2-position COMMITTED wide-exp**, on
//! ONE witness, ALTERNATING in one process.
//!
//! Alternating because this box is shared and stored wall clock in this repo has
//! drifted 2.3× at one nominal shape. Every row is the min of `reps` alternating
//! passes, and the phase breakdown comes from the process's own profile leaves.
//!
//! Shapes are the REAL causal cover of `n_s_vars = 9` (seq 512) at
//! `n_dim_vars = 6` (`d_head = 64`) — i.e. exactly the blocks
//! `resident::attn::sound` proves per head at the L=2 / L=4 measurement shape.
//!
//! ```text
//! cargo run --release --example cwexp_ab -- 9 6 2
//! ```

use std::time::Instant;
use zkml_proto::committed_wide_exp::{
    hi_bits, live_delta_bits, prove_committed_wide_exp, rho_span_bits, verify_committed_wide_exp,
    wexp_ftree_on, TabExp, WexpParams,
};
use zkml_proto::goldilocks::{Goldilocks as B, Goldilocks2 as E};
use zkml_proto::matmul::EvalClaim;
use zkml_proto::resident::attn::sound::{block_mask, causal_blocks};
use zkml_proto::attention::CAUSAL_MASK_MAGNITUDE_LOG2;
use zkml_reduction::stark::layer_ext::attn_exp_cfg;
use zkml_proto::stark::wide_exp_ext::{is_masked, prove_wide_exp_block_ext};
use zkml_proto::sumcheck_ext::eval_base_at_ext;
use zkml_proto::transcript::Transcript;
use zkml_proto::wide;
use zkml_proto::wide_exp::{score_deltas, WideExpConfig, WideExpTables};

/// A MASKED scaled-score block, shaped like the real thing: causal scores in a
/// few-thousand-ULP band around a per-row base (the measured residual is ~16
/// bits at `frac = 21`), the strict upper triangle offset by the public
/// `−2^CAUSAL_MASK_MAGNITUDE_LOG2`.
fn scaled_block(cfg: &WideExpConfig, p: &WexpParams, seed: u64) -> Vec<B> {
    let (rows, cols) = (p.rows(), p.cols());
    let mut st = seed | 1;
    let mut next = move || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    let term = (1i64 << CAUSAL_MASK_MAGNITUDE_LOG2) << cfg.frac_bits;
    let mut out = Vec::with_capacity(rows * cols);
    for r in 0..rows {
        let base = (next() % (1u64 << (cfg.frac_bits + 2))) as i64;
        for c in 0..cols {
            // ~16-bit residual band, with a long tail that underflows the exp.
            let spread = if next() % 8 == 0 { 1u64 << 24 } else { 1u64 << 16 };
            let mut v = base - (next() % spread) as i64;
            if is_masked(p.mask, r, c) {
                v -= term;
            }
            out.push(wide::fixed_point_to_field::<B>(v < 0, v.unsigned_abs(), cfg.frac_bits));
        }
    }
    out
}

/// The reveal path's own `(s_max, rho)` for a masked block — the shared witness.
fn reveal_witness(cfg: &WideExpConfig, p: &WexpParams, scaled: &[B]) -> (Vec<B>, Vec<i64>) {
    let cols = p.cols();
    let term = (1i64 << CAUSAL_MASK_MAGNITUDE_LOG2) << cfg.frac_bits;
    let mut s_max = Vec::with_capacity(p.rows());
    let mut rho = Vec::with_capacity(p.rows() * cols);
    for r in 0..p.rows() {
        let (m, d) = score_deltas(&scaled[r * cols..(r + 1) * cols], cfg);
        s_max.push(m);
        rho.extend(
            d.iter()
                .enumerate()
                .map(|(c, &v)| v as i64 - if is_masked(p.mask, r, c) { term } else { 0 }),
        );
    }
    (s_max, rho)
}

/// The `wide_exp` census bucket for one block — `proof_wire::cen_wide_exp`'s
/// arithmetic, transcribed: a byte-sign run plus a varint magnitude run for
/// `s_max`, then the same for `rho`. This IS the wire quantity the L=2/L=4
/// `[PROOFCSV]` row reports.
fn reveal_wire_bytes(s_max: &[B], rho: &[i64]) -> usize {
    let vint = |v: u64| -> usize {
        let mut n = 1;
        let mut x = v >> 7;
        while x > 0 {
            n += 1;
            x >>= 7;
        }
        n
    };
    let smax_mags: Vec<u64> = s_max
        .iter()
        .map(|&m| {
            wide::decompose_exact_dyadic::<B>(m, 0, 63).map_or(0, |(_, mag)| mag)
        })
        .collect();
    let smax = 8 + s_max.len().div_ceil(8) + smax_mags.iter().map(|&m| vint(m)).sum::<usize>();
    let rho_b =
        8 + rho.len().div_ceil(8) + rho.iter().map(|&x| vint(x.unsigned_abs())).sum::<usize>();
    smax + rho_b
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let n_s_vars: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(9);
    let n_dim_vars: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(6);
    let reps: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(2);

    let cfg = attn_exp_cfg(n_dim_vars);
    let live = live_delta_bits(&cfg).expect("tabulable");
    let span = rho_span_bits(n_dim_vars, cfg.frac_bits);
    let hib = hi_bits(live, span).expect("two positions");
    println!(
        "cfg {cfg:?}\nDERIVED: live_delta_bits {live}  rho_span_bits {span}  hi_bits {hib}  \
         => LogUp table {} + {} = {} entries, 2 slots",
        1u64 << live,
        1u64 << hib,
        (1u64 << live) + (1u64 << hib)
    );

    let t0 = Instant::now();
    let tab = TabExp::new(cfg).expect("the production config is tabulable");
    println!("TabExp build (SHARED, once per model): {:.3} s", t0.elapsed().as_secs_f64());
    let tables = WideExpTables::<B>::new(cfg);

    let blocks = causal_blocks(n_s_vars, n_dim_vars);
    println!(
        "cover {blocks:?}  covered positions {}",
        blocks.iter().map(|&(r, c, _)| 1usize << (r + c)).sum::<usize>()
    );
    // WHICH ARM — read ONCE, and printed, because a run that believes it
    // measured the tree and measured the helper is the whole point of the
    // hoisted read (`wexp_ftree_on`'s doc).
    let arm = if wexp_ftree_on() { "ftree" } else { "logup" };
    println!("ZKML_WEXP_FTREE arm: {arm}");
    println!(
        "arm,nrv,ncv,row_lo,N,reveal_prove_ms,committed_prove_ms,prove_ratio,\
         committed_verify_ms,reveal_wire_B,cwexp_wire_B,cwexp_lookup_B,cwexp_rest_B"
    );

    let mut tot = (0f64, 0f64, 0usize, 0usize, 0usize, 0f64);
    for &(nrv, ncv, row_lo) in &blocks {
        let p = WexpParams {
            n_row_vars: nrv,
            n_col_vars: ncv,
            mask: block_mask(n_dim_vars, row_lo),
            n_dim_vars,
            cfg,
        };
        let n = p.rows() * p.cols();
        let scaled = scaled_block(&cfg, &p, 0x5eed + row_lo as u64 + 1);
        let (s_max, rho) = reveal_witness(&cfg, &p, &scaled);
        let e_ref: Vec<B> = (0..n)
            .map(|i| {
                let m = is_masked(p.mask, i / p.cols(), i % p.cols());
                B::from(tab.exp_at(rho[i], m))
            })
            .collect();
        // BIT-IDENTITY, on the measured witness itself.
        for i in 0..n {
            let m = is_masked(p.mask, i / p.cols(), i % p.cols());
            let want = if m { 0 } else { tables.exp_fixed_from_delta(rho[i] as u64) };
            assert_eq!(tab.exp_at(rho[i], m), want, "tabulated exp moved at {i}");
        }
        let pt: Vec<E> = (0..nrv + ncv)
            .map(|k| E::new(B::from(k as u64 + 7), B::from(k as u64 + 11)))
            .collect();
        let exp_claim = EvalClaim { value: eval_base_at_ext(&e_ref, &pt), point: pt };

        let (mut rbest, mut cbest, mut vbest) = (f64::MAX, f64::MAX, f64::MAX);
        let mut wire_b = 0usize;
        let mut lookup_b = 0usize;
        for _ in 0..reps {
            let mut t = Transcript::new(b"cwexp-ab-reveal");
            let s = Instant::now();
            let (_c, pr) = prove_wide_exp_block_ext(&scaled, nrv, ncv, p.mask, &tables, &mut t);
            rbest = rbest.min(s.elapsed().as_secs_f64() * 1e3);
            std::hint::black_box(&pr);

            let mut t = Transcript::new(b"cwexp-ab-committed");
            let s = Instant::now();
            let (_c, _d, cp) = prove_committed_wide_exp(&p, &tab, &s_max, &rho, &exp_claim, &mut t, false)
                .expect("the honest block proves");
            cbest = cbest.min(s.elapsed().as_secs_f64() * 1e3);

            // VERIFY, on the same transcript seed the prover used.
            let mut t = Transcript::new(b"cwexp-ab-committed");
            let s = Instant::now();
            verify_committed_wide_exp(&p, &tab, &exp_claim, &mut t, &cp, false)
                .expect("the honest block verifies");
            vbest = vbest.min(s.elapsed().as_secs_f64() * 1e3);

            // BYTES, named — the EXACT wire length through the codec, not a
            // hand-written structural walk. The hand walk was arm-specific (it
            // indexed `LogupInstVirtual`'s fields) and `part_bytes` is what the
            // `[PROOFCSV]` row and `proof_wire::part_bytes` already measure, so
            // this is one quantity instead of three approximations of it.
            //
            // **§9.1 DISCIPLINE: the LOOKUP sub-term is reported SEPARATELY.**
            // The tree replaces the lookup and NOTHING else; `rest` is the
            // control and it must not move between arms.
            wire_b = zkml_reduction::proof_codec::part_bytes(&cp);
            lookup_b = zkml_reduction::proof_codec::part_bytes(&cp.lookup);
            std::hint::black_box(&cp);
        }
        let rb = reveal_wire_bytes(&s_max, &rho);
        println!(
            "{arm},{nrv},{ncv},{row_lo},{n},{rbest:.3},{cbest:.3},{:.1},{vbest:.3},{rb},\
             {wire_b},{lookup_b},{}",
            cbest / rbest,
            wire_b - lookup_b
        );
        tot.0 += rbest;
        tot.1 += cbest;
        tot.2 += rb;
        tot.3 += wire_b;
        tot.4 += lookup_b;
        tot.5 += vbest;
    }
    println!(
        "TOTAL per head [{arm}]: reveal {:.1} ms / {} B wire   committed prove {:.1} ms \
         verify {:.1} ms / {} B wire = {} B lookup + {} B rest",
        tot.0, tot.2, tot.1, tot.5, tot.3, tot.4, tot.3 - tot.4
    );
    for (stage, d, calls) in zkml_proto::profile::report() {
        println!("PROFILE {stage:<28} {:>10.3} ms  x{calls}", d.as_secs_f64() * 1e3);
    }
}
