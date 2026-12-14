//! Gates on the two DERIVED bounds and on the tabulation.
//!
//! Nothing here builds a production-width table: the derivation is what is
//! gated, and it reads only the 8×8 digit spec (2 048 entries). The exhaustive
//! `2^25` comparison is `the_production_tabulation_is_exhaustively_the_chain`,
//! `#[ignore]`d because it allocates 256 MiB.

use super::*;
use crate::stark::layer_ext::attn_exp_cfg;

/// A small config with the same STRUCTURE as production (a live prefix, a dead
/// tail) and a table you can enumerate: `live_delta_bits` = 9.
pub(crate) const SMALL: WideExpConfig =
    WideExpConfig { digit_bits: 4, num_digits: 4, frac_bits: 6, out_frac_bits: 8 };

/// **BOTH DERIVED BOUNDS, AT THE PRODUCTION ATTENTION SHAPE.**
///
/// This is the table in the module doc, as an assertion. If either number moves,
/// the form is no longer two slots and the cost verdict is void.
#[test]
fn the_derived_bounds_at_the_production_attention_shape() {
    let cfg = attn_exp_cfg(6); // d_head = 64, Llama-3.2-1B
    assert_eq!(cfg.frac_bits, 21, "fixture: the production frac");
    let live = live_delta_bits(&cfg).expect("the production config is tabulable");
    assert_eq!(live, 25, "DERIVED BOUND 1: the chain's live width");
    let span = rho_span_bits(6, cfg.frac_bits);
    assert_eq!(span, 43, "reachable 21 + frac 21 + 1");
    assert_eq!(hi_bits(live, span), Some(19), "DERIVED BOUND 2: the high position");
    // …and the form is two slots: live 1, dead 1, muls 0.
    assert_eq!(live + 19, span + 1, "the split must cover the offset residual exactly");
}

/// **THE DERIVATION'S ONE LOAD-BEARING CLAIM**, at the production shape and
/// without allocating the table: above `2^live_delta_bits` the deployed chain is
/// identically zero, so a table of that width plus a public zero IS the chain.
#[test]
fn the_chain_underflows_above_the_derived_live_width() {
    let cfg = attn_exp_cfg(6);
    let spec = WideExpTables::<B>::new(cfg);
    let live = live_delta_bits(&cfg).unwrap();
    // Below: the exp is alive somewhere under the bound, or the bound is vacuous.
    assert!(spec.exp_fixed_from_delta((1u64 << (live - 1)) - 1) != 0, "the bound must be tight-ish");
    // At and above: zero, for every witness a `u64` can carry.
    let mut probes: Vec<u64> = vec![1u64 << live, (1u64 << live) + 1, u64::MAX, (1u64 << 62) - 1];
    let mut st = 0x9E37_79B9_7F4A_7C15u64;
    for _ in 0..2000 {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        probes.push((1u64 << live) + (st >> 4));
    }
    for d in probes {
        assert_eq!(spec.exp_fixed_from_delta(d), 0, "the chain is not zero at delta = {d}");
    }
}

/// **THE TABULATION IS THE DEPLOYED CHAIN — EXHAUSTIVELY, at [`SMALL`].**
///
/// The primary gate. `TabExp` entry `d` is `exp_fixed_from_delta(d)` by
/// construction; this walks every `d` the table covers plus a margin above it,
/// and the multiplexer at every masked/negative input.
#[test]
fn the_tabulated_table_is_the_deployed_chain() {
    let cfg = SMALL;
    let live = live_delta_bits(&cfg).unwrap();
    assert_eq!(live, 9, "fixture: a table you can enumerate");
    let tab = TabExp::new(cfg).unwrap();
    let spec = WideExpTables::<B>::new(cfg);
    for d in 0..(1u64 << (live + 3)) {
        assert_eq!(
            tab.exp_at(d as i64, false),
            spec.exp_fixed_from_delta(d),
            "tabulated exp differs from the deployed chain at delta = {d}"
        );
        assert_eq!(tab.exp_at(d as i64, true), 0, "a masked position must be a public zero");
    }
    assert_eq!(tab.exp_at(-1, false), 0, "a negative residual only occurs masked");
}

/// The correctly-rounded exp is NOT the deployed chain, and the difference is
/// what sizing the table from `exp(-x)` would have shipped as a silent model
/// change. Recorded so nobody "simplifies" `TabExp::new` into a `round(exp(…))`.
#[test]
fn the_correctly_rounded_exp_would_have_moved_the_model() {
    let cfg = SMALL;
    let tab = TabExp::new(cfg).unwrap();
    let scale = crate::dyadic::pow2f(cfg.out_frac_bits as i32);
    let differ = (0..tab.t.len())
        .filter(|&d| {
            let direct = (crate::dyadic::exp_neg(d as f64 * crate::dyadic::pow2f(-(cfg.frac_bits as i32)))
                * scale)
                .round() as u64;
            direct != tab.t[d]
        })
        .count();
    assert!(
        differ > tab.t.len() / 100,
        "the chain and the correctly-rounded exp must actually differ ({differ} of {})",
        tab.t.len()
    );
}

/// **ONE PAD, AND ONLY THE ROUNDING ONE.** [`N_ZC_SLOTS`] is a power of two
/// that active slots pad UP to, and the stacked sum-check pays `log2` of it in
/// rounds over vectors that long — so a pad beyond the rounding is a round paid
/// for nothing. Four constraints filled four slots until #109 P6 (wire v33)
/// made `mm` public and its booleanity slot vacuous: three constraints round up
/// to the same four slots, so the round count did not move and round 0 skips
/// the pad. A fourth pad-free reshuffle would need two slots, i.e. one less
/// constraint. The end-to-end round count is
/// `committed_wide_exp::tests::the_zero_check_is_four_slots_three_live`.
#[test]
fn the_zero_check_pads_only_to_the_next_power_of_two() {
    assert_eq!(N_ZC_SLOTS, 4);
    assert!(N_ZC_SLOTS.is_power_of_two(), "the stack indexes slots by bits");
    let live = super::SLOT_ACTIVE.iter().filter(|&&a| a).count();
    assert_eq!(live, 3, "slot 3 (`mm·(mm−1)`) is the pad since v33");
    assert_eq!(
        live.next_power_of_two(),
        N_ZC_SLOTS,
        "a pad past the power-of-two rounding is a round paid for nothing"
    );
}

/// A hostile config cannot make an auditor allocate: the bound is arithmetic and
/// is consulted before anything is built.
#[test]
fn a_hostile_config_cannot_make_the_auditor_allocate() {
    // `frac_bits = 62` puts the underflow point past 2^62.
    let huge = WideExpConfig { digit_bits: 8, num_digits: 8, frac_bits: 62, out_frac_bits: 20 };
    assert!(huge.is_admissible(), "fixture: the digit-table bound admits it");
    assert_eq!(live_delta_bits(&huge), None, "the tabulation bound must refuse it");
    assert!(TabExp::new(huge).is_none());
    // And the production shape is admitted, exactly at the ceiling.
    let cfg = attn_exp_cfg(6);
    assert_eq!(1u64 << live_delta_bits(&cfg).unwrap(), MAX_TABULATED_ENTRIES);
}

/// The closed-form block mask MLE is the multilinear extension of
/// `stark::wide_exp_ext::is_masked` — the SAME predicate the reveal path's
/// multiplexer reads, so the committed `mm` column is pinned to it.
#[test]
fn the_block_mask_mle_is_the_public_indicator() {
    for (nrv, ncv, row_lo) in [(2usize, 3usize, 4usize), (2, 2, 0), (3, 4, 8), (1, 2, 2)] {
        let p = WexpParams {
            n_row_vars: nrv,
            n_col_vars: ncv,
            mask: Some(row_lo),
            n_dim_vars: 6,
            cfg: SMALL,
        };
        let n = p.rows() * p.cols();
        let m: Vec<B> = (0..n)
            .map(|i| B::from(u64::from(is_masked(p.mask, i / p.cols(), i % p.cols()))))
            .collect();
        // At every BINARY point the MLE is the value itself.
        for i in 0..n {
            let pt = crate::committed_cast_lean::index_point_for_test(i, p.n_vars());
            assert_eq!(block_mask_mle(&p, &pt), lift(m[i]), "binary point {i}");
        }
        // …and at a random point it is the MLE of the same vector.
        let pt: Vec<E> = (0..p.n_vars()).map(|k| crate::goldilocks::ext_from_coords(core::array::from_fn(|c| [B::from(k as u64 + 3), B::from(k as u64 + 5), B::from(91u64)][c]))).collect();
        assert_eq!(
            block_mask_mle(&p, &pt),
            crate::sumcheck_ext::eval_base_at_ext(&m, &pt),
            "random point, block {nrv}x{ncv}@{row_lo}"
        );
    }
    // No mask: the indicator is identically zero.
    let p = WexpParams { n_row_vars: 2, n_col_vars: 2, mask: None, n_dim_vars: 6, cfg: SMALL };
    let pt: Vec<E> = (0..4).map(|k| crate::goldilocks::ext_from_coords(core::array::from_fn(|c| [B::from(k as u64 + 3), B::from(7u64), B::from(91u64)][c]))).collect();
    assert_eq!(block_mask_mle(&p, &pt), E::zero());
}

/// The serial `zc_columns` body as it stood before the `par_iter_mut` rewrite,
/// kept ONLY so the parallel one can be compared against it element by element.
/// Not a second implementation in the product: nothing outside this file calls
/// it, and `slot_fg` is still the one body both sides fold through.
fn zc_columns_serial_reference(
    p: &WexpParams,
    tab: &TabExp,
    cols: &[Vec<B>],
    mm: &[B],
    nu: &[E; 8],
    tau: &[E],
) -> (Vec<E>, Vec<E>, Vec<E>) {
    let n = p.rows() * p.cols();
    let eq_tau = crate::committed_cast_lean::eq_weights_ext(tau);
    let live_shift = lift(B::from(1u64 << tab.live_bits));
    let (mut w, mut f, mut g) = (Vec::new(), Vec::new(), Vec::new());
    for j in 0..N_ZC_SLOTS {
        for i in 0..n {
            if !super::SLOT_ACTIVE[j] {
                w.push(E::zero());
                f.push(E::zero());
                g.push(E::zero());
                continue;
            }
            let mut cv = [E::zero(); N_COLS];
            for (k, item) in cv.iter_mut().enumerate() {
                *item = lift(cols[k][i]);
            }
            let fg = super::slot_fg(&cv, lift(mm[i]), nu, live_shift);
            w.push(eq_tau[i]);
            f.push(fg[j].0);
            g.push(fg[j].1);
        }
    }
    (w, f, g)
}

/// **THE PARALLELISATION GATE — ELEMENT BY ELEMENT, not a hash or a sum.**
///
/// The risk in `zc_columns` is ORDER, not arithmetic: every element is an
/// independent function of its own `(j, i)` and nothing is contracted across
/// either axis, so a hash or a sum would pass on a permuted output. This walks
/// all `3 · N_ZC_SLOTS · n` positions at two shapes.
#[test]
fn zc_columns_is_the_serial_body_element_for_element() {
    let tab = TabExp::new(SMALL).expect("SMALL is tabulable");
    let mut st = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    for (nrv, ncv) in [(2usize, 3usize), (4, 5)] {
        let p = WexpParams { n_row_vars: nrv, n_col_vars: ncv, mask: Some(1 << nrv), n_dim_vars: 6, cfg: SMALL };
        let n = p.rows() * p.cols();
        let cols: Vec<Vec<B>> = (0..N_COLS).map(|_| (0..n).map(|_| B::from(next())).collect()).collect();
        let mm = block_mask_column(&p);
        let mut nu = [E::zero(); 8];
        for v in nu.iter_mut() {
            *v = crate::goldilocks::ext_from_coords(core::array::from_fn(|_| B::from(next())));
        }
        let tau: Vec<E> = (0..p.n_vars()).map(|_| crate::goldilocks::ext_from_coords(core::array::from_fn(|_| B::from(next())))).collect();
        let (w, f, g) = zc_columns_materialized(&p, &tab, &cols, &mm, &nu, &tau);
        let (ws, fs, gs) = zc_columns_serial_reference(&p, &tab, &cols, &mm, &nu, &tau);
        assert_eq!((w.len(), f.len(), g.len()), (N_ZC_SLOTS * n, N_ZC_SLOTS * n, N_ZC_SLOTS * n));
        assert_eq!((ws.len(), fs.len(), gs.len()), (w.len(), f.len(), g.len()));
        for t in 0..N_ZC_SLOTS * n {
            let (j, i) = (t / n, t % n);
            assert_eq!(w[t], ws[t], "w differs at slot {j} element {i} ({nrv}x{ncv})");
            assert_eq!(f[t], fs[t], "f differs at slot {j} element {i} ({nrv}x{ncv})");
            assert_eq!(g[t], gs[t], "g differs at slot {j} element {i} ({nrv}x{ncv})");
        }
    }
}

/// **#109 P3 GATE.** The per-element view the fused zero-check reads must be
/// the materialised columns, POSITION BY POSITION: every `(slot, element)` of
/// `w`, `f`, `g`, at two shapes, random `τ` and `ν`.
#[test]
fn zc_rows_is_zc_columns_element_for_element() {
    let tab = TabExp::new(SMALL).expect("SMALL is tabulable");
    let mut st = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    for (nrv, ncv) in [(2usize, 3usize), (4, 5)] {
        let p = WexpParams { n_row_vars: nrv, n_col_vars: ncv, mask: Some(1 << nrv), n_dim_vars: 6, cfg: SMALL };
        let n = p.rows() * p.cols();
        let cols: Vec<Vec<B>> = (0..N_COLS).map(|_| (0..n).map(|_| B::from(next())).collect()).collect();
        let mm = block_mask_column(&p);
        let nu: [E; 8] = std::array::from_fn(|_| crate::goldilocks::ext_from_coords(core::array::from_fn(|_| B::from(next()))));
        let tau: Vec<E> = (0..p.n_vars()).map(|_| crate::goldilocks::ext_from_coords(core::array::from_fn(|_| B::from(next())))).collect();
        let m = zc_columns_materialized(&p, &tab, &cols, &mm, &nu, &tau);
        let (live, at) = zc_rows(&tab, &cols, &mm, &nu, &tau);
        for i in 0..n {
            let (w, fg) = at(i);
            for j in 0..N_ZC_SLOTS {
                let t = j * n + i;
                let row = if live[j] { [w, fg[j][0], fg[j][1]] } else { [E::zero(); 3] };
                assert_eq!(row, [m.0[t], m.1[t], m.2[t]], "slot {j} element {i} ({nrv}x{ncv})");
            }
        }
    }
}

/// The exhaustive production-width comparison — 2^25 entries, 256 MiB. Run once
/// and recorded in the branch report; `#[ignore]`d so the suite does not carry
/// the allocation.
#[test]
#[ignore = "allocates 256 MiB and walks 2^25 chain evaluations"]
fn the_production_tabulation_is_exhaustively_the_chain() {
    let cfg = attn_exp_cfg(6);
    let tab = TabExp::new(cfg).unwrap();
    let spec = WideExpTables::<B>::new(cfg);
    for d in 0..tab.t.len() as u64 {
        assert_eq!(tab.exp_at(d as i64, false), spec.exp_fixed_from_delta(d), "delta {d}");
    }
}
