//! Encoding-level gates for the committed requant. The ROUND TRIP and the three
//! forgeries live with the prover (`zkml_proto::committed_requant::tests`),
//! because a verifier that never sees a proof cannot refuse one.

use super::*;
use crate::committed_cast_lean::Slot;
use crate::committed_requant_skeleton as sk;

fn nus() -> [E; 10] {
    // A concrete RLC, so the constraint sum below is a NUMBER and not a
    // polynomial identity checked by eye. Any invertible power ladder does.
    let base = lift(B::from(0x9E37_79B9_7F4A_7C15u64));
    let mut nu = [E::one(); 10];
    for k in 1..10 {
        nu[k] = nu[k - 1] * base;
    }
    nu
}

/// The nine constraints, at ONE element, from the two halves the argument
/// actually runs: `Σ_j f_j·g_j + A`. Zero exactly when the element satisfies
/// every constraint.
fn residual_at(lay: &ArgLayout, cv: &[E], nu: &[E; 10], d: u128) -> E {
    let d_at = lift(B::from(d as u64));
    let fg = slot_fg(lay, cv, nu, d_at);
    let mut acc = affine_at(lay, cv, nu, d_at);
    for (j, (f, g)) in fg.iter().enumerate() {
        if SLOT_ACTIVE[j] {
            acc += *f * *g;
        }
    }
    acc
}

fn honest(p: &ReqParams, z: &[i128], d: &[u128], cpr: usize) -> ReqArgWitness {
    build_witness(p, z, d, cpr).expect("honest witness")
}

fn col_at(w: &ReqArgWitness, i: usize) -> Vec<E> {
    w.cols.iter().map(|c| lift(c[i])).collect()
}

// ---------------------------------------------------------------------------
// THE SLOT COUNT — the number `DISCHARGE_FLOOR.md` §8.4 calls its largest
// uncertainty.
// ---------------------------------------------------------------------------

/// **8, and the built argument is what says so.**
///
/// Not a restatement of the skeleton's table: the list asserted here is the one
/// [`lookup_witness`] iterates and [`merged_table`] tags, i.e. the LogUp instance
/// the prover runs. If the argument ever stops consuming
/// [`crate::committed_requant_skeleton::slots`], this gate stops passing rather
/// than quietly measuring a different encoding.
#[test]
fn the_built_argument_runs_the_skeletons_slot_count() {
    let p = DEPLOYED;
    assert!(argument_supported(&p));
    let (sl, widths) = active_slots(&p);
    assert_eq!(sl, sk::slots(&p).0, "the argument's slot list IS the skeleton's");
    assert_eq!(sl.len(), 8, "eight LogUp slots at the deployed shape");
    assert_eq!(sk::slot_counts(&p), (7, 8), "seven raw, padded to eight");
    assert_eq!(widths, vec![1, 15, 16]);

    // And the seven are the limbs the table above names, in order.
    let lay = arg_layout(&p);
    let ranges: Vec<(usize, u32)> = sl
        .iter()
        .filter_map(|s| match *s {
            Slot::Range(c, b) => Some((c, b)),
            _ => None,
        })
        .collect();
    assert_eq!(ranges.len(), 7);
    assert_eq!(
        ranges.iter().map(|&(_, b)| b).collect::<Vec<_>>(),
        vec![16, 15, 16, 16, 16, 16, 1],
        "|q| = 16+15, m = 16+16, t = 16+16+1"
    );
    assert_eq!(lay.base.n_cols, 11, "one z, seven limbs, sgn_q, sgn_r, t_inv");
    assert_eq!(lay.n_cols, 14, "plus q, pt, wt — the three the ARGUMENT adds");
    assert_eq!(p.q_bits(), 31);
}

/// The width sweep behind the 8: `d_max_bits = 32` and `range_bits = 16` are
/// what make it 8, and neither is a free choice at the deployed shape. Recorded
/// as a table so a shape change shows up as a number and not as a surprise.
#[test]
fn the_slot_count_across_the_design_table() {
    for (dmb, rb, want) in [(32u32, 16u32, 8usize), (32, 20, 8), (24, 16, 8), (40, 16, 8)] {
        let p = ReqParams { d_max_bits: dmb, range_bits: rb, ..DEPLOYED };
        assert!(p.supported(), "d_max_bits={dmb} range_bits={rb}");
        assert_eq!(sk::slot_counts(&p).1, want, "d_max_bits={dmb} range_bits={rb}");
    }
    // It is not 8 everywhere: a narrow table pushes it to 16, which is exactly
    // the doubling §8.4 warned about — it just is not where the deployment sits.
    let narrow = ReqParams { range_bits: 10, ..DEPLOYED };
    assert_eq!(sk::slot_counts(&narrow).1, 16);
}

/// `|table| = 2^16 + 2^15 + 2` — the number the GF(p²) fold's `2^-111.4` is
/// derived from, and the reason a base-field `μ` would have been `2^-47.4`.
#[test]
fn the_merged_table_is_98306_rows() {
    let mu = lift(B::from(7u64));
    let tbl = merged_table(&DEPLOYED, mu);
    assert_eq!(tbl.len(), (1 << 16) + (1 << 15) + 2);
    assert_eq!(tbl.len(), 98_306);
    let err_base = (tbl.len() as f64).log2() - 64.0;
    let err_ext = (tbl.len() as f64).log2() - 128.0;
    assert!((-48.0..-47.0).contains(&err_base), "base-field μ would be 2^{err_base}");
    assert!(err_ext < -100.0, "the shipped ext μ is 2^{err_ext}, under the 2^-100 floor");
}

// ---------------------------------------------------------------------------
// THE CONSTRAINT SYSTEM SAYS WHAT THE DOC SAYS
// ---------------------------------------------------------------------------

/// The honest witness satisfies all nine, and the two halves compose: the
/// degree-2 stars the sum-check runs plus the affine half the `τ` openings
/// discharge is the whole system, with nothing left over.
#[test]
fn the_honest_witness_has_zero_residual() {
    let p = DEPLOYED;
    let d: Vec<u128> = vec![7, 1_000_003, 1 << 32, 2];
    let cpr = 8;
    let mut z: Vec<i128> = Vec::new();
    for (r, &dd) in d.iter().enumerate() {
        for c in 0..cpr {
            // A spread that includes exact ties (2|r| = D), zero quotients and
            // both signs.
            let k = (c as i128) - 4;
            z.push(k * dd as i128 + if c % 2 == 0 { dd as i128 / 2 } else { -3 });
        }
    }
    let w = honest(&p, &z, &d, cpr);
    let lay = arg_layout(&p);
    let nu = nus();
    for i in 0..z.len() {
        let cv = col_at(&w, i);
        assert_eq!(residual_at(&lay, &cv, &nu, d[i / cpr]), E::zero(), "element {i}");
    }
}

/// One corruption per constraint, each refused by the residual. This is what
/// makes the nine a SYSTEM rather than a list: a column moved on its own leaves
/// a non-zero residual, so no constraint is decorative.
#[test]
fn every_column_is_load_bearing() {
    let p = DEPLOYED;
    let d: Vec<u128> = vec![1_000_003];
    let cpr = 8;
    let z: Vec<i128> = (0..cpr).map(|c| (c as i128 - 3) * 1_000_003 + 17).collect();
    let w = honest(&p, &z, &d, cpr);
    let lay = arg_layout(&p);
    let nu = nus();
    let i = 5usize;
    let base = col_at(&w, i);
    assert_eq!(residual_at(&lay, &base, &nu, d[0]), E::zero());
    for c in 0..lay.n_cols {
        let mut cv = base.clone();
        cv[c] += E::one();
        assert_ne!(
            residual_at(&lay, &cv, &nu, d[0]),
            E::zero(),
            "column {c} can move by one with no residual — it constrains nothing"
        );
    }
}

/// **THE TIE PIN, at the encoding level.** At an exact tie the field identity and
/// `2|r| ≤ D` admit BOTH representatives; C9 is what picks
/// `round_div_i128`'s. The alternative is a legal witness in every other respect
/// and its residual is non-zero only because of C9.
#[test]
fn the_alternative_representative_at_a_tie_has_a_residual_only_from_c9() {
    let p = DEPLOYED;
    let dd: u128 = 1 << 20;
    let d = vec![dd];
    let cpr = 2;
    // 2r = D exactly: z = 3·D + D/2, honest q = 3 (ties toward zero), the
    // alternative is q = 4 with r = −D/2.
    let z: Vec<i128> = vec![3 * dd as i128 + dd as i128 / 2, 0];
    assert_eq!(sk::round_div(z[0], dd as i128), 3);
    let w = honest(&p, &z, &d, cpr);
    let lay = arg_layout(&p);
    let nu = nus();
    assert_eq!(residual_at(&lay, &col_at(&w, 0), &nu, dd), E::zero());

    // The alternative, built as an honest witness for the SAME z would be if
    // `round_div` rounded away from zero: q = 4, r = −D/2.
    let alt = forge_alt_tie(&p, &lay, &w, 0, dd, 4);
    // Every clause except C9 holds of it: strip ν9 and the residual vanishes.
    let mut nu9 = nu;
    nu9[9] = E::zero();
    assert_eq!(
        residual_at(&lay, &alt, &nu9, dd),
        E::zero(),
        "the alternative satisfies C1..C8 — the tie is genuinely free without C9"
    );
    assert_ne!(residual_at(&lay, &alt, &nu, dd), E::zero(), "C9 is what refuses it");
}

/// Rebuild element `i`'s column vector for a DIFFERENT admissible quotient at an
/// exact tie. Test-only, and deliberately not in the library: it is a forgery.
fn forge_alt_tie(
    p: &ReqParams,
    lay: &ArgLayout,
    w: &ReqArgWitness,
    i: usize,
    dd: u128,
    q: i128,
) -> Vec<E> {
    let z = sk::fp(0) as i128; // placeholder, overwritten below
    let _ = z;
    let mut cv = col_at(w, i);
    let zi = {
        // recover z from the honest columns: it is the committed column itself
        let v = w.cols[lay.base.z_col][i];
        crate::stark::requant_ext::centred_i128(v).expect("centred")
    };
    let r = zi - q * dd as i128;
    let m = r.unsigned_abs();
    let t = dd - 2 * m;
    let put = |cv: &mut Vec<E>, base: usize, ws: &[u32], v: u128| {
        let (mut rest, mut j) = (v, 0usize);
        for &b in ws {
            cv[base + j] = lift(B::from((rest & ((1u128 << b) - 1)) as u64));
            rest >>= b;
            j += 1;
        }
        assert_eq!(rest, 0, "the forged value must fit the same limbs");
    };
    let grp = |label: &str| -> (usize, Vec<u32>) {
        let (_, b, ws) = lay.base.groups.iter().find(|(l, _, _)| *l == label).unwrap();
        (*b, ws.clone())
    };
    let (qb, qws) = grp(G_Q);
    let (mb, mws) = grp(G_M);
    let (tb, tws) = grp(G_T);
    put(&mut cv, qb, &qws, q.unsigned_abs());
    put(&mut cv, mb, &mws, m);
    put(&mut cv, tb, &tws, t);
    cv[lay.base.sgn_q_col] = lift(B::from(u64::from(q < 0)));
    cv[lay.base.sgn_col.unwrap()] = lift(B::from(u64::from(r < 0)));
    cv[lay.base.tie_inv_col.unwrap()] = lift(B::from(sk::finv(t) as u64));
    cv[lay.q_col] = lift(crate::stark::requant_ext::embed_i128(q));
    let pt = t % sk::P_U128 * (sk::finv(t) % sk::P_U128) % sk::P_U128;
    let iz = (sk::P_U128 + 1 - pt) % sk::P_U128;
    cv[lay.pt_col] = lift(B::from(pt as u64));
    cv[lay.wt_col] = lift(B::from((iz * q.unsigned_abs() % sk::P_U128) as u64));
    let _ = p;
    cv
}

// ---------------------------------------------------------------------------
// PARAMETER SCREENS
// ---------------------------------------------------------------------------

/// `QCap::Loose` and `RemForm::TwoSided` are REFUSED, not silently hosted.
///
/// `Loose` carries a `uniq_slack` column this argument ties with no constraint —
/// a column that is paid for and proves nothing — and its 42-bit `q` does not
/// close the wrap at `d_max_bits = 32` (`2^74 ≫ p`), which is the `k·p` alias
/// back. `TwoSided` has no `sgn_r` and so cannot host the deployed tie rule; the
/// skeleton's own doc leaves it UNPINNED.
#[test]
fn the_argument_refuses_the_forms_it_cannot_host() {
    assert!(argument_supported(&DEPLOYED));
    assert!(!argument_supported(&ReqParams { qcap: QCap::Loose, ..DEPLOYED }));
    assert!(!argument_supported(&ReqParams { rem: RemForm::TwoSided, ..DEPLOYED }));
    // And the wrap clause is checked, not assumed from `Tight`.
    assert!(ReqParams { qcap: QCap::Loose, ..DEPLOYED }.wrap_closed_by_cap() == false);
    assert!(DEPLOYED.wrap_closed_by_cap());
}

/// **THE `k·p` ALIAS IS CLOSED BY THE CAP, AND THE CAP IS THE DEPLOYED PROVER'S
/// OWN ASSERT.** At every admissible `D` the enforced `|q| < 2^31` is no tighter
/// than `2|q|D + D < p`, so no shape the reveal prover can run is refused here —
/// and the skeleton's enumeration of every quotient the constraint set admits
/// returns exactly one.
#[test]
fn the_tight_cap_admits_exactly_the_honest_quotient() {
    let p = DEPLOYED;
    let im = sk::Imposed::of(&p);
    assert_eq!(im.q_bits, 31);
    for &dd in &[1u128, 3, 1 << 10, 1_000_003, (1 << 32) - 1, 1 << 32] {
        for k in [-5i128, -1, 0, 1, 7, 1 << 20] {
            for off in [0i128, 1, -1, dd as i128 / 2, -(dd as i128 / 2)] {
                let z = k * dd as i128 + off;
                if z.unsigned_abs() > (sk::P_U128 - 1) / 2 {
                    continue;
                }
                let adm = sk::admissible_quotients(&im, z, dd);
                let want = sk::round_div(z, dd as i128);
                if want.abs() >= 1i128 << im.q_bits {
                    continue;
                }
                assert_eq!(adm, vec![want], "D={dd} z={z}: the constraint set is not a function");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// THE PARALLELISATION GATE (#95, the sibling of #86)
// ---------------------------------------------------------------------------

/// The serial `zc_columns` body as it stood before the `par_iter_mut` rewrite,
/// kept ONLY so the parallel one can be compared against it element by element —
/// allocation strategy included, so it is the body that was measured. Not a
/// second implementation in the product: nothing outside this file calls it, and
/// `slot_fg` is still the one body both sides fold through.
fn zc_columns_serial_reference(
    p: &ReqParams,
    lay: &ArgLayout,
    cols: &[Vec<B>],
    n_col_vars: usize,
    d_int: &[u128],
    nu: &[E; 10],
    tau: &[E],
) -> (Vec<E>, Vec<E>, Vec<E>) {
    let _ = p;
    let n = cols[0].len();
    let per_row = 1usize << n_col_vars;
    let eq_tau = eq_weights_ext(tau);
    let mut w = Vec::with_capacity(N_ZC_SLOTS * n);
    let mut f = Vec::with_capacity(N_ZC_SLOTS * n);
    let mut g = Vec::with_capacity(N_ZC_SLOTS * n);
    for j in 0..N_ZC_SLOTS {
        for i in 0..n {
            if !super::SLOT_ACTIVE[j] || (j == 5 && mutf(2)) {
                w.push(E::zero());
                f.push(E::zero());
                g.push(E::zero());
                continue;
            }
            let cv: Vec<E> = cols.iter().map(|c| lift(c[i])).collect();
            let d_at = lift(B::from(d_int[i / per_row] as u64));
            let fg = slot_fg(lay, &cv, nu, d_at);
            w.push(eq_tau[i]);
            f.push(fg[j].0);
            g.push(fg[j].1);
        }
    }
    (w, f, g)
}

/// **ELEMENT BY ELEMENT, not a hash and not a sum.**
///
/// The risk in the parallel `zc_columns` is ORDER, not arithmetic: every element
/// is an independent function of its own `(j, i)` and nothing is contracted
/// across either axis, so a hash or a sum would pass on a permuted output. This
/// walks all `3 · N_ZC_SLOTS · n` positions at two shapes, **with the C9
/// mutation hook both off and on** — the second pass is what says the hoisted
/// `mutf(2)` read still reaches the parallel body.
#[test]
fn zc_columns_is_the_serial_body_element_for_element() {
    let p = ReqParams { d_max_bits: 20, ..DEPLOYED };
    let lay = arg_layout(&p);
    let mut st = 0x2545_F491_4F6C_DD1Du64;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    for (n_row_vars, n_col_vars) in [(2usize, 3usize), (3, 4)] {
        let n = 1usize << (n_row_vars + n_col_vars);
        let per_row = 1usize << n_col_vars;
        let cols: Vec<Vec<B>> =
            (0..lay.n_cols).map(|_| (0..n).map(|_| B::from(next())).collect()).collect();
        let d_int: Vec<u128> = (0..n / per_row).map(|_| (next() % (1 << 20)) as u128 + 1).collect();
        let mut nu = [E::zero(); 10];
        for v in nu.iter_mut() {
            *v = crate::goldilocks::ext_from_coords(core::array::from_fn(|_| B::from(next())));
        }
        let tau: Vec<E> = (0..n_row_vars + n_col_vars)
            .map(|_| crate::goldilocks::ext_from_coords(core::array::from_fn(|_| B::from(next()))))
            .collect();
        for drop_tie in [false, true] {
            MUT_DROP_TIE_PIN.with(|c| c.set(drop_tie));
            let (w, f, g) = zc_columns_materialized(&p, &lay, &cols, n_col_vars, &d_int, &nu, &tau);
            let (ws, fs, gs) =
                zc_columns_serial_reference(&p, &lay, &cols, n_col_vars, &d_int, &nu, &tau);
            MUT_DROP_TIE_PIN.with(|c| c.set(false));
            assert_eq!((w.len(), f.len(), g.len()), (N_ZC_SLOTS * n, N_ZC_SLOTS * n, N_ZC_SLOTS * n));
            assert_eq!((ws.len(), fs.len(), gs.len()), (w.len(), f.len(), g.len()));
            for t in 0..N_ZC_SLOTS * n {
                let (j, i) = (t / n, t % n);
                assert_eq!(w[t], ws[t], "w differs at slot {j} element {i} (drop_tie={drop_tie})");
                assert_eq!(f[t], fs[t], "f differs at slot {j} element {i} (drop_tie={drop_tie})");
                assert_eq!(g[t], gs[t], "g differs at slot {j} element {i} (drop_tie={drop_tie})");
            }
            // Slot 5 is the C9 pin. With the hook ON every one of its `n` entries
            // must be zero, and with it OFF at least one must not be: that is the
            // hook FIRING inside the parallel body, not merely compiling.
            let s5 = &f[5 * n..6 * n];
            assert_eq!(
                s5.iter().all(|v| *v == E::zero()),
                drop_tie,
                "the C9 slot must be dropped exactly when MUT_DROP_TIE_PIN is set"
            );
        }
    }
}

/// **#109 P3 GATE.** The per-element view the fused zero-check reads must be the
/// materialised columns, POSITION BY POSITION, at two shapes, with the C9 hook
/// off and on (the hoisted `mutf(2)` must still reach the row closure).
#[test]
fn zc_rows_is_zc_columns_element_for_element() {
    let p = ReqParams { d_max_bits: 20, ..DEPLOYED };
    let lay = arg_layout(&p);
    let mut st = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = || {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        st
    };
    for (n_row_vars, n_col_vars) in [(2usize, 3usize), (3, 4)] {
        let n = 1usize << (n_row_vars + n_col_vars);
        let per_row = 1usize << n_col_vars;
        let cols: Vec<Vec<B>> =
            (0..lay.n_cols).map(|_| (0..n).map(|_| B::from(next())).collect()).collect();
        let d_int: Vec<u128> = (0..n / per_row).map(|_| (next() % (1 << 20)) as u128 + 1).collect();
        let nu: [E; 10] = std::array::from_fn(|_| crate::goldilocks::ext_from_coords(core::array::from_fn(|_| B::from(next()))));
        let tau: Vec<E> =
            (0..n_row_vars + n_col_vars).map(|_| crate::goldilocks::ext_from_coords(core::array::from_fn(|_| B::from(next())))).collect();
        for drop_tie in [false, true] {
            MUT_DROP_TIE_PIN.with(|c| c.set(drop_tie));
            let m = zc_columns_materialized(&p, &lay, &cols, n_col_vars, &d_int, &nu, &tau);
            let (live, at) = zc_rows(&lay, &cols, n_col_vars, &d_int, &nu, &tau);
            MUT_DROP_TIE_PIN.with(|c| c.set(false));
            assert_eq!(live[5], !drop_tie, "the hoisted C9 hook reaches the live mask");
            for i in 0..n {
                let (w, fg) = at(i);
                for j in 0..N_ZC_SLOTS {
                    let t = j * n + i;
                    let row = if live[j] { [w, fg[j][0], fg[j][1]] } else { [E::zero(); 3] };
                    assert_eq!(row, [m.0[t], m.1[t], m.2[t]], "slot {j} element {i} (drop_tie={drop_tie})");
                }
            }
        }
    }
}
