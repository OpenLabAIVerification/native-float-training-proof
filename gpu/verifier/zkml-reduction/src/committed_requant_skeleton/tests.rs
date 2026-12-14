//! Run with `--nocapture` to get the tables `DISCHARGE_FLOOR.md` §8.4 quotes.

use super::*;
use crate::committed_cast_lean::Slot;

fn render(sl: &[Slot], lay: &ReqLayout) -> String {
    let name = |c: usize| -> String {
        for (l, base, ws) in &lay.groups {
            if c >= *base && c < base + ws.len() {
                return format!("{l}[{}]", c - base);
            }
        }
        "?".into()
    };
    sl.iter()
        .map(|s| match s {
            Slot::Fold => "Fold".to_string(),
            Slot::Range(c, b) => format!("{}:{}b", name(*c), b),
            Slot::Pad(b) => format!("PAD:{b}b"),
        })
        .collect::<Vec<_>>()
        .join("  ")
}

/// **The number.** Deployed attention softmax requant, reference shape.
#[test]
fn deployed_slot_count_is_eight() {
    let p = DEPLOYED;
    assert!(p.supported());
    let lay = layout(&p);
    let (sl, widths) = slots(&p);
    let (raw, padded) = slot_counts(&p);
    println!("\n=== DEPLOYED committed requant ===");
    println!("params      : {p:?}");
    println!("q_bits      : {} (cap |q| < 2^{})", p.q_bits(), p.q_bits());
    println!("wrap closed : {}", p.wrap_closed_by_cap());
    println!("data columns: {} ({} range limbs + z + sgn + tie_inv)", lay.n_cols, raw);
    println!("slots       : {raw} raw -> {padded} padded");
    println!("widths      : {widths:?}");
    println!("slot list   : {}", render(&sl, &lay));
    assert!(p.wrap_closed_by_cap());
    assert_eq!((raw, padded), (7, 8));
    assert_eq!(sl.len(), 8);
}

/// Every design choice that moves the count, priced. This table IS the answer to
/// "which choices move it".
#[test]
fn slot_table_over_every_design_choice() {
    println!("\n=== slots(committed requant) over the design space ===");
    println!(
        "{:<10} {:>3} {:>3} {:>3} | {:>6} {:>5} {:>4} {:>4} {:>6} {:>5}",
        "rem", "R", "DB", "of", "qcap", "qbits", "raw", "pad", "wrap?", "cols"
    );
    let mut deployed_seen = false;
    for rem in [RemForm::SignMag, RemForm::TwoSided] {
        for qcap in [QCap::Tight, QCap::Loose] {
            for range_bits in [16u32, 20] {
                for d_max_bits in [32u32, 33, 40, 43] {
                    for out_frac in [18u32, 30] {
                        let p = ReqParams { out_frac, d_max_bits, range_bits, rem, qcap };
                        if !p.supported() {
                            continue;
                        }
                        let (raw, pad) = slot_counts(&p);
                        let lay = layout(&p);
                        println!(
                            "{:<10} {:>3} {:>3} {:>3} | {:>6} {:>5} {:>4} {:>4} {:>6} {:>5}",
                            format!("{rem:?}"),
                            range_bits,
                            d_max_bits,
                            out_frac,
                            format!("{qcap:?}"),
                            p.q_bits(),
                            raw,
                            pad,
                            p.wrap_closed_by_cap(),
                            lay.n_cols
                        );
                        if p == DEPLOYED {
                            deployed_seen = true;
                            assert_eq!(pad, 8);
                        }
                        // The consequential claim, machine-checked: the LOOSE cap
                        // never lands at 8.
                        if qcap == QCap::Loose {
                            assert!(pad >= 16, "loose cap unexpectedly cheap: {p:?} -> {pad}");
                        }
                    }
                }
            }
        }
    }
    assert!(deployed_seen);
}

/// The deployed `out_frac + Q_INT_BITS` cap does NOT make the committed field
/// identity the integer one — `DISCHARGE_FLOOR.md` §8.4's row 4 is false as
/// written, and this is the reason the `Loose` arm needs a 63-bit slack.
#[test]
fn the_loose_cap_leaves_the_field_identity_wrapping() {
    let loose = ReqParams { qcap: QCap::Loose, ..DEPLOYED };
    assert_eq!(loose.q_bits(), 42);
    assert!(
        !loose.wrap_closed_by_cap(),
        "|q|·D reaches 2^74 at |q|<2^42, D<=2^32 — it cannot be under p/2"
    );
    assert!(DEPLOYED.wrap_closed_by_cap());
}

/// `QCap::Tight` is sound at every `d_max_bits`, is MAXIMAL (one bit wider wraps),
/// and is never looser than the bound the deployed reveal prover already asserts
/// at worst-case `D` (`q_ok`'s `2|q|D + D < p`). At the DEPLOYED `d_max_bits = 32`
/// the two coincide exactly — the committed arm refuses nothing the reveal arm
/// proves there.
///
/// The closed form `63 − d_max_bits` fails this: `(p−1)/2 = 2^63 − 2^31`, not
/// `2^63`, so below `d_max_bits = 32` it is one bit too wide and the identity
/// wraps. It happens to be right at 32, which is why the hand derivation in
/// `DISCHARGE_FLOOR.md` §8.4 would not have caught it.
#[test]
fn the_tight_cap_is_maximal_sound_and_no_looser_than_the_deployed_assert() {
    let mut exact = 0usize;
    for d_max_bits in 1u32..=61 {
        let p = ReqParams { d_max_bits, ..DEPLOYED };
        if !p.supported() {
            continue;
        }
        let d = 1u128 << d_max_bits;
        let qmax_deployed = (P_U128 - d) / (2 * d); // largest |q| the deployed assert allows
        let qmax_tight = (1u128 << p.q_bits()) - 1;
        assert!(p.wrap_closed_by_cap(), "tight cap at DB={d_max_bits} still wraps");
        assert!(
            qmax_tight <= qmax_deployed,
            "DB={d_max_bits}: tight cap {qmax_tight} exceeds the deployed assert {qmax_deployed}"
        );
        // Maximal: one bit wider and the field identity wraps.
        let qb = p.q_bits() + 1;
        let worst = ((1u128 << qb) - 1) * d + (d >> 1);
        assert!(worst > (P_U128 - 1) / 2, "DB={d_max_bits}: cap is not maximal");
        if qmax_tight == qmax_deployed {
            exact += 1;
        }
        // The naive closed form, and where it is wrong.
        let naive = 63 - d_max_bits;
        if d_max_bits < 32 {
            assert!(naive > p.q_bits(), "DB={d_max_bits}: `63-DB` should be too wide");
        } else {
            assert_eq!(naive, p.q_bits(), "DB={d_max_bits}: `63-DB` should be right");
        }
    }
    assert_eq!(DEPLOYED.q_bits(), 31);
    let d = 1u128 << DEPLOYED.d_max_bits;
    assert_eq!(
        (1u128 << DEPLOYED.q_bits()) - 1,
        (P_U128 - d) / (2 * d),
        "at the deployed shape the tight cap must EQUAL the deployed assert"
    );
    assert!(exact > 0);
    // And the honest quotient has room: |q| <= 2^(out_frac + 5) for an attention
    // output (a convex combination of fp8 `V` entries, |V| < 2^6), against 2^31.
    assert!(DEPLOYED.out_frac + 5 < DEPLOYED.q_bits());
}

#[test]
fn q_int_bits_matches_the_deployed_constant() {
    assert_eq!(Q_INT_BITS, crate::stark::requant_ext::Q_INT_BITS);
    assert_eq!(P_U128, crate::stark::requant_ext::P_U128);
    assert_eq!(
        DEPLOYED.out_frac + Q_INT_BITS,
        crate::stark::requant_ext::q_mag_bits(DEPLOYED.out_frac)
    );
}

#[test]
fn tie_rule_matches_deployed() {
    for d in [1i128, 2, 3, 7, 1024, (1i128 << 32) - 1] {
        for n in -4000i128..4000 {
            assert_eq!(round_div(n, d), crate::stark::requant_ext::round_div_i128(n, d));
        }
        // Exact ties, both signs.
        if d % 2 == 0 {
            for k in -3i128..3 {
                let z = k * d + d / 2;
                assert_eq!(round_div(z, d), crate::stark::requant_ext::round_div_i128(z, d));
            }
        }
    }
}

/// An honest instance at the deployed encoding, ties included, round-trips: every
/// range slot fits, every identity holds as INTEGERS, and the committed `q`
/// reproduces `round_div`'s tie direction.
fn honest_instance(p: &ReqParams) -> (Vec<i128>, Vec<u128>, usize) {
    let cols = 8usize;
    let d: Vec<u128> = vec![
        1u128 << p.d_max_bits,            // the ceiling itself — the widest t
        (1u128 << p.d_max_bits) - 1,      // odd, so no exact tie exists
        1 << (p.d_max_bits - 3),
        2,                                // the smallest even D: every r is a tie
    ];
    let qhi = 1i128 << (p.out_frac + 5).min(p.q_bits() - 1); // |V| <= fp8 max ~2^5
    let mut z = Vec::with_capacity(d.len() * cols);
    for &dd in &d {
        let di = dd as i128;
        for c in 0..cols {
            // Sweep the quotient, and walk the remainder across both exact ties.
            let q = (c as i128 - 4) * (qhi / 5);
            let r = match c % 4 {
                0 => di / 2,        // +tie (when D even)
                1 => -(di / 2),     // -tie
                2 => 0,
                _ => (di / 2) - 1,
            };
            z.push(q * di + r);
        }
    }
    (z, d, cols)
}

#[test]
fn honest_witness_round_trips_at_the_deployed_encoding() {
    for p in [
        DEPLOYED,
        ReqParams { rem: RemForm::TwoSided, ..DEPLOYED },
        ReqParams { range_bits: 20, ..DEPLOYED },
        ReqParams { d_max_bits: 43, ..DEPLOYED },
        ReqParams { qcap: QCap::Loose, ..DEPLOYED },
    ] {
        let (z, d, cols) = honest_instance(&p);
        let w = build_witness(&p, &z, &d, cols)
            .unwrap_or_else(|| panic!("honest witness refused at {p:?}"));
        check_witness(&p, &w, &z, &d, cols)
            .unwrap_or_else(|e| panic!("{p:?}: {e}"));
    }
}

/// Sign–magnitude `q` is limb-neutral: `q_bits` bits instead of `q_bits + 1`, so
/// it never costs a limb and sometimes saves one. It is what the tie pin and the
/// `Loose` slack tie both need, and this is the whole price of getting them.
#[test]
fn the_sign_magnitude_q_is_limb_neutral() {
    let mut saved = 0usize;
    for qcap in [QCap::Tight, QCap::Loose] {
        for range_bits in [10u32, 16, 20] {
            for d_max_bits in 1u32..=61 {
                for out_frac in [18u32, 30, 37] {
                    let p = ReqParams { out_frac, d_max_bits, range_bits, rem: RemForm::SignMag, qcap };
                    if !p.supported() {
                        continue;
                    }
                    let mag = p.q_limb_bits().len();
                    let offset = (p.q_bits() as usize + 1).div_ceil(range_bits as usize);
                    assert!(mag <= offset, "{p:?}: sign-magnitude q costs a limb");
                    saved += offset - mag;
                }
            }
        }
    }
    println!("\nsign-magnitude q: never costs a limb, saves one at {saved} shapes in the sweep");
    // And at DEPLOYED it is exactly neutral: 31 bits and 32 bits are both 2 limbs.
    assert_eq!(DEPLOYED.q_limb_bits(), vec![16, 15]);
    assert_eq!(slot_counts(&DEPLOYED), (7, 8));
}

/// **THE WRAP HOLE, EXECUTED.** With the deployed reveal cap `|q| < 2^42` carried
/// naively onto a committed `z`, the field identity `z ≡ q·D + r (mod p)` has
/// **thousands** of solutions per element — every one of them a different output
/// the prover may choose for free. The count is ENUMERATED, not estimated.
///
/// Two things close it and this measures both: the tight cap (2 limbs, 8 slots)
/// and the `Loose` arm's uniqueness slack (4 more limbs, 16 slots). The tight cap
/// is strictly cheaper and refuses no shape the reveal prover can run.
#[test]
fn the_deployed_reveal_cap_admits_thousands_of_quotients_once_z_is_committed() {
    let d = 1u128 << DEPLOYED.d_max_bits; // the worst case, and the reference shape
    let loose = ReqParams { qcap: QCap::Loose, ..DEPLOYED };
    assert_eq!(loose.q_bits(), 42, "the deployed reveal cap");

    println!("\n=== admissible (q,r) per element, D = 2^32 ===");
    println!("{:<46} {:>10}  {}", "imposed", "solutions", "log2");
    let mut worst = 0usize;
    for &z in &[1i128, 12_345_678, -98_765_432_109, (P_U128 as i128 - 1) / 2, -((P_U128 as i128 - 1) / 4)] {
        let naive = Imposed { q_bits: 42, uniq_slack: false, tie_pin: true };
        let qs = admissible_quotients(&naive, z, d);
        worst = worst.max(qs.len());
        assert!(qs.contains(&round_div(z, d as i128)), "the honest quotient must be among them");
        assert!(qs.len() > 1000, "z={z}: expected thousands of aliases, got {}", qs.len());
        println!(
            "{:<46} {:>10}  2^{:.1}",
            format!("cap 2^42 alone (z = {z})"),
            qs.len(),
            (qs.len() as f64).log2()
        );
    }
    println!("worst case: {worst} = 2^{:.1} outputs of the prover's choosing", (worst as f64).log2());

    // Both repairs, on the same worst-case element.
    let z = 12_345_678i128;
    let honest = round_div(z, d as i128);
    for (label, im, p) in [
        ("tight cap 2^31 (DEPLOYED, 8 slots)", Imposed::of(&DEPLOYED), DEPLOYED),
        ("loose cap 2^42 + uniqueness slack (16 slots)", Imposed::of(&loose), loose),
    ] {
        let qs = admissible_quotients(&im, z, d);
        println!("{label:<46} {:>10}", qs.len());
        assert_eq!(qs, vec![honest], "{label}: the solution must be unique and honest");
        assert!(p.wrap_closed_by_cap() || p.qcap == QCap::Loose);
    }

    // And the executed forgery: hand-build the alias's columns and offer them to
    // the checker. It is a perfectly legal witness for every constraint EXCEPT
    // the cap — the ranges hold, the remainder bound holds, and the identity holds
    // mod p, which is the whole point.
    let naive = Imposed { q_bits: 42, uniq_slack: false, tie_pin: true };
    let alias = *admissible_quotients(&naive, z, d).iter().find(|&&q| q != honest).unwrap();
    let r = z + P_U128 as i128 * ((alias * d as i128 - z) / P_U128 as i128 + 1) - alias * d as i128;
    let r = {
        // the balanced remainder for this alias, whichever k it came from
        let mut best = 0i128;
        for k in -2048i128..=2048 {
            let n = z + k * P_U128 as i128;
            let cand = n - alias * d as i128;
            if 2 * cand.abs() <= d as i128 {
                best = cand;
            }
        }
        assert!(2 * best.abs() <= d as i128, "no balanced remainder for the alias (r={r})");
        best
    };
    assert_eq!(fp(z), fp(alias * d as i128 + r), "the alias must satisfy the FIELD identity");
    assert!(2 * r.abs() <= d as i128, "…and the remainder bound");
    assert_ne!(alias, honest, "and it must be a different output");

    // Every alias is ~p/D = 2^32 away from the honest quotient, so under the
    // TIGHT cap it cannot even be WRITTEN DOWN: `|q|`'s limbs are 31 bits wide.
    // That is what "the cap is the fix" means concretely.
    assert!(
        alias.unsigned_abs() >= 1u128 << DEPLOYED.q_bits(),
        "an alias inside the tight cap would be a much worse problem"
    );
    let forged = forge(&DEPLOYED, z, d, alias, r);
    let err = check_witness(&DEPLOYED, &forged, &[z], &[d], 1)
        .expect_err("the tight cap must refuse the alias");
    println!("forged alias q = {alias} (honest {honest})");
    println!("  tight  -> {err}");

    // Under the LOOSE cap the alias IS representable — 42-bit `q` limbs — and it
    // is the UNIQUENESS SLACK, tied to |q| for the first time here, that refuses
    // it. Untied (as it was) that column proves nothing and the alias walks in.
    let forged_l = forge(&loose, z, d, alias, r);
    let err_l = check_witness(&loose, &forged_l, &[z], &[d], 1)
        .expect_err("the loose arm must refuse the alias through its slack");
    assert!(err_l.contains("uniqueness slack"), "refused for the wrong reason: {err_l}");
    println!("  loose  -> {err_l}");
}

/// **THE TIE HOLE, EXECUTED.** At `2|r| = D` both representatives satisfy every
/// range and the field identity. Without the pin the prover picks either — a free
/// 1-ulp output. With it, one.
#[test]
fn an_exact_tie_admits_both_representatives_until_the_pin_is_imposed() {
    let d = 1u128 << 20; // even, so exact ties exist
    let di = d as i128;
    println!("\n=== exact ties, D = 2^20 ===");
    let mut checked = 0;
    for q0 in [-5i128, -1, 0, 3, 1_000_000] {
        let z = q0 * di + di / 2; // 2|r| = D exactly
        let unpinned = Imposed { q_bits: DEPLOYED.q_bits(), uniq_slack: false, tie_pin: false };
        let pinned = Imposed { tie_pin: true, ..unpinned };
        let both = admissible_quotients(&unpinned, z, d);
        let one = admissible_quotients(&pinned, z, d);
        let honest = round_div(z, di);
        assert_eq!(both.len(), 2, "z={z}: a tie must have exactly two representatives");
        assert_eq!(one, vec![honest], "z={z}: the pin must leave exactly the honest one");
        let rogue = *both.iter().find(|&&q| q != honest).unwrap();
        println!("z = {z:>16}   unpinned {both:?}   pinned [{honest}]   rogue {rogue}");

        // Executed: build the rogue representative's columns and offer them.
        let r = z - rogue * di;
        assert_eq!(2 * r.abs(), di, "the rogue must sit exactly on the tie");
        let forged = forge(&DEPLOYED, z, d, rogue, r);
        let err = check_witness(&DEPLOYED, &forged, &[z], &[d], 1)
            .expect_err("the tie pin must refuse the rogue representative");
        assert!(err.contains("tie resolved away from zero"), "wrong reason: {err}");

        // …and the honest one, built the same way, passes. Without that this
        // gate would be satisfied by a checker that refuses everything.
        let hon = forge(&DEPLOYED, z, d, honest, z - honest * di);
        check_witness(&DEPLOYED, &hon, &[z], &[d], 1).expect("the honest representative must pass");
        checked += 1;
    }
    assert_eq!(checked, 5);
}

/// The is-zero gadget is not a formality: a prover who supplies a `t_inv` that is
/// not `t^-1` must be refused, or `iz` is a number of its choosing and the pin
/// evaporates.
#[test]
fn a_forged_is_zero_witness_is_refused() {
    let d = 1u128 << 20;
    let di = d as i128;
    let z = 3 * di + di / 2; // a tie
    let honest = round_div(z, di);
    let rogue = honest + 1;
    let r = z - rogue * di;
    let mut forged = forge(&DEPLOYED, z, d, rogue, r);
    let lay = layout(&DEPLOYED);
    // The rogue's only obstacle is `iz = 1`. Claim `t^-1 = 1` so that
    // `iz = 1 − t·1 = 1 − 0 = 1` … which does not help; claim something that
    // makes `iz = 0` instead, and the gadget's own constraint must catch it.
    for bogus in [1i128, 7, (P_U128 - 1) as i128] {
        forged.cols[lay.tie_inv_col.unwrap()][0] = bogus;
        let err = check_witness(&DEPLOYED, &forged, &[z], &[d], 1)
            .expect_err("a bogus t_inv must not buy the rogue representative");
        assert!(
            err.contains("is-zero gadget") || err.contains("tie resolved"),
            "wrong reason for t_inv={bogus}: {err}"
        );
    }
    // The other direction: OFF a tie, `t ≠ 0`, and a `t_inv` that is not the
    // inverse breaks `t·(1 − t·t_inv) = 0`.
    let z2 = 3 * di + 7;
    let q2 = round_div(z2, di);
    let mut w2 = forge(&DEPLOYED, z2, d, q2, z2 - q2 * di);
    check_witness(&DEPLOYED, &w2, &[z2], &[d], 1).expect("honest off-tie must pass");
    w2.cols[lay.tie_inv_col.unwrap()][0] += 1;
    assert!(
        check_witness(&DEPLOYED, &w2, &[z2], &[d], 1)
            .is_err_and(|e| e.contains("is-zero gadget")),
        "a wrong t_inv off a tie must break the gadget identity"
    );
}

/// Hand-build the committed columns for an ARBITRARY `(q, r)` — the adversary's
/// pen. `build_witness` would refuse most of these, which is exactly why the
/// forgery tests bypass it.
fn forge(p: &ReqParams, z: i128, d: u128, q: i128, r: i128) -> ReqWitness {
    let lay = layout(p);
    let di = d as i128;
    let mut cols = vec![vec![0i128]; lay.n_cols];
    cols[lay.z_col][0] = z;
    cols[lay.sgn_q_col][0] = i128::from(q < 0);
    let m = r.abs();
    let t = di - 2 * m;
    if let Some(c) = lay.tie_inv_col {
        cols[c][0] = finv(fp(t)) as i128;
    }
    if let Some(c) = lay.sgn_col {
        cols[c][0] = i128::from(r < 0);
    }
    for (label, base, ws) in &lay.groups {
        let v: u128 = match *label {
            "q" => q.unsigned_abs(),
            "uniq_slack" => ((P_U128 - d) / (2 * d)).saturating_sub(q.unsigned_abs()),
            "m=|r|" => m as u128,
            "t=D-2|r|" => t.max(0) as u128,
            "u=2r+D" => (2 * r + di).max(0) as u128,
            "v=D-2r" => (di - 2 * r).max(0) as u128,
            _ => unreachable!(),
        };
        let mut rest = v;
        for (j, &w) in ws.iter().enumerate() {
            cols[base + j][0] = (rest & ((1u128 << w) - 1)) as i128;
            rest >>= w;
        }
    }
    ReqWitness { cols }
}

/// The check that makes the widths a measurement rather than arithmetic: shave a
/// bit off any range-decomposed quantity and the honest witness stops fitting.
#[test]
fn a_width_one_bit_short_refuses_the_honest_witness() {
    let p = DEPLOYED;
    let (z, d, cols) = honest_instance(&p);
    assert!(build_witness(&p, &z, &d, cols).is_some());
    // Same instance, but the params understate the denominator by one bit: `t`
    // and `m` then have one limb-bit too few and `build_witness` refuses.
    let short = ReqParams { d_max_bits: p.d_max_bits - 1, ..p };
    assert!(
        build_witness(&short, &z, &d, cols).is_none(),
        "a one-bit-short decomposition must refuse, not truncate"
    );
}
