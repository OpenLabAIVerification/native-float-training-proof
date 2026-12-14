use super::bf16::*;
use super::fs::*;
use super::logup::*;
use super::witness::*;
use super::*;
use crate::bf16::Bf16;
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;
use std::fmt::Write as _;

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn bt(f: u32) -> Bf16Table {
    Bf16Table::build(f, false).unwrap()
}

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 11
}

fn pierre_bf16(w: i128, f: u32) -> u16 {
    Bf16::quantize_dyadic(w < 0, w.unsigned_abs() as u64, -(f as i32)).to_bits() as u16
}

fn pierre_fp8(w: i128, f: u32) -> u8 {
    Fp8::quantize_dyadic(w < 0, w.unsigned_abs() as u64, -(f as i32)).to_bits() as u8
}

/// Codes whose row takes w (0 or 1 of them on a tiled table).
fn bf16_accepted(t: &Bf16Table, w: i128) -> Vec<u16> {
    (0..BF16_ROWS).filter(|&c| t.rows[c].holds(w, WB)).map(|c| c as u16).collect()
}

/// Live rows sorted by LO; asserts they tile [-CLIP, CLIP] with no gap.
fn bf16_tiles(t: &Bf16Table) -> Vec<u16> {
    let mut v: Vec<(i64, u16)> =
        (0..BF16_ROWS).filter(|&c| !t.rows[c].is_empty()).map(|c| (t.rows[c].lo, c as u16)).collect();
    v.sort();
    for p in v.windows(2) {
        let (a, b) = (t.row(p[0].1), t.row(p[1].1));
        assert_eq!(a.hi as i128 + 1, b.lo as i128, "gap {:#06x} {:#06x} f={}", p[0].1, p[1].1, t.f);
    }
    assert_eq!(t.row(v[0].1).lo as i128, -CLIP);
    assert_eq!(t.row(v.last().unwrap().1).hi as i128, CLIP);
    v.into_iter().map(|(_, c)| c).collect()
}

// --- bf16 table (9.6) --------------------------------------------------------

#[test]
fn bf16_worked_rows_f22() {
    let t = bt(22);
    assert_eq!(hex(&t.header()), "4641535243540102030101001600000000000100");
    let want = [
        (0x0000u16, "000000000000000001ffffffffffffffff000000000000000000"),
        (0x8000, "0000000000000000010000000000000000000000000000000000"),
        (0x387F, "0000000000000000010000000000000000000000000000000000"),
        (0x3880, "0001000000000000000100000000000000010000000000000000"),
        (0x3881, "0201000000000000010100000000000002010000000000000000"),
        (0xB880, "00ffffffffffffff00ffffffffffffff00ffffffffffffff0000"),
        (0x537F, "000000000000c03f000000000000a03fffffffffffffdf3f0000"),
        (0x5380, "0000000000000040000000000000e03fffffffffffffff3f0000"),
        (0x5381, "0000000000000000010000000000000000000000000000000000"),
        (0xD380, "00000000000000c001000000000000c000000000000020c00000"),
    ];
    for (c, h) in want {
        assert_eq!(hex(&t.row(c).bytes()), h, "{c:#06x}");
    }
    assert_eq!(t.canonical_bytes().len(), 20 + 65_536 * 26);
    assert_eq!(t.limb_trees(), 6);
}

#[test]
fn bf16_ftz_kat_f30() {
    let t = bt(30);
    let r = |c: u16| (t.row(c).val, t.row(c).lo, t.row(c).hi);
    assert_eq!(r(0x0000), (0, -65535, 65535));
    assert_eq!(r(0x3880), (65536, 65536, 65791));
    let look = Lookup::new(&t);
    for w in 65408..=65535i128 {
        // Flush before rounding: these w round to 2^-14 but give +0.
        assert_eq!(pierre_bf16(w, 30), 0x0000, "w={w}");
        assert_eq!(quantize_bf16_ref(w, 30), 0x0000);
        assert_eq!(look.code(w), Some(0x0000));
        assert_eq!(look.code(-w), Some(0x0000));
    }
    assert_eq!(pierre_bf16(65536, 30), 0x3880);
    assert_eq!(look.code(65536), Some(0x3880));
    assert_eq!(look.code(-65536), Some(0xB880));
}

#[test]
fn bf16_val_never_clipped_and_widths() {
    let (mut at_2_62, mut widest) = (0u32, 0i128);
    for f in F_MIN..=F_MAX {
        let t = bt(f);
        for r in &t.rows {
            assert!((r.val as i128).abs() <= 1i128 << 62);
            at_2_62 += ((r.val as i128).abs() == 1i128 << 62) as u32;
            if !r.is_empty() {
                widest = widest.max(r.hi as i128 - r.lo as i128);
            }
            assert_eq!((r.sp, r.sn), (0, 0));
        }
        // VAL of the clip row is one more than its HI.
        let c = (((62 - f as i32) + 127) as u16) << 7;
        assert_eq!(t.row(c).val as i128, 1i128 << 62, "f={f}");
        assert_eq!(t.row(c).hi as i128, CLIP);
        assert_eq!(t.row(c | 0x8000).lo as i128, -CLIP);
    }
    assert_eq!(at_2_62, 88);
    assert_eq!(widest, (1i128 << 54) - 1);
    assert!(widest < 1 << BF16_R);
}

#[test]
fn bf16_refusals() {
    assert_eq!(Bf16Table::build(9, false), Err(Refuse::FracOutOfDomain));
    assert_eq!(Bf16Table::build(54, false), Err(Refuse::FracOutOfDomain));
    assert_eq!(Bf16Table::build(22, true), Err(Refuse::Bf16Saturable));
}

#[test]
fn bf16_tiles_and_ends_match_both_quantizers_every_frac() {
    let mut probes = 0u64;
    for f in F_MIN..=F_MAX {
        let t = bt(f);
        let look = Lookup::new(&t);
        for c in bf16_tiles(&t) {
            let r = t.row(c);
            let (lo, hi) = (r.lo as i128, r.hi as i128);
            for w in [lo - 1, lo, hi, hi + 1] {
                let want: Vec<u16> = if w.abs() > CLIP { vec![] } else { vec![pierre_bf16(w, f)] };
                let got: Vec<u16> = look.code(w).map(|c| c as u16).into_iter().collect();
                if w == lo || w == hi {
                    assert_eq!(got, vec![c], "f={f} w={w}");
                }
                assert_eq!(got, want, "Pierre f={f} w={w}");
                if w.abs() <= CLIP {
                    assert_eq!(quantize_bf16_ref(w, f), want[0], "own ref f={f} w={w}");
                }
                probes += 1;
            }
        }
    }
    assert!(probes > 1_000_000, "{probes}");
}

#[test]
fn bf16_brute_force_against_pierre() {
    for (f, span) in [(10u32, 1i128 << 17), (14, 1 << 17), (22, 1 << 17), (30, 1 << 18)] {
        let t = bt(f);
        let look = Lookup::new(&t);
        for w in -span..=span {
            let c = look.code(w).expect("tiled") as u16;
            assert_eq!(c, pierre_bf16(w, f), "f={f} w={w}");
        }
    }
    // Exactly one row takes each probe (the scan over all 65,536 rows).
    let t = bt(22);
    for w in [-5000i128, -256, -255, 0, 255, 256, 257, 5000, CLIP, -CLIP] {
        assert_eq!(bf16_accepted(&t, w).len(), 1, "w={w}");
    }
    assert!(bf16_accepted(&t, CLIP + 1).is_empty());
}

#[test]
fn bf16_random_wide_range_against_pierre() {
    let mut s = 7u64;
    for f in [10u32, 18, 22, 30, 41, 53] {
        let look = Lookup::new(&bt(f));
        for _ in 0..40_000 {
            let bits = (lcg(&mut s) % 62) as u32 + 1;
            let mag = (lcg(&mut s) as i128) & ((1i128 << bits) - 1);
            let w = if lcg(&mut s) & 1 == 1 { -mag } else { mag };
            let p = pierre_bf16(w, f);
            assert_eq!(look.code(w), Some(p as u32), "f={f} w={w}");
            assert_eq!(quantize_bf16_ref(w, f), p, "f={f} w={w}");
        }
    }
}

// --- fp8 OCP448 T-5 ----------------------------------------------------------

#[test]
fn ocp448_t5_uses_its_own_max() {
    for f in F_MIN..=F_MAX {
        let t = FracTable::build(CastSpec::OCP448, f, false).unwrap();
        let t448 = 448i128 << f;
        assert_eq!(t.row(0x7E).hi as i128, t448, "f={f}");
        assert_eq!(t.row(0xFE).lo as i128, -t448);
        assert_eq!(t448 - t.row(0x7E).lo as i128, 16i128 << f);
        assert!(t.row(0x7F).is_empty() && t.row(0xFF).is_empty());
        let p = FracTable::build(CastSpec::PIERRE, f, false).unwrap();
        assert_eq!(p.row(0x7F).hi as i128, 480i128 << f);
    }
}

// --- LogUp* rows -------------------------------------------------------------

#[test]
fn alphabet_rows_follow_the_table() {
    let ns = FracTable::build(CastSpec::PIERRE, 22, false).unwrap();
    let a = alphabet_rows(&ns);
    assert_eq!(a.len(), 256);
    assert_eq!(a[0xFF].l, P - 2_013_265_920);
    assert_eq!(a[0xFF].val, P - 2_013_265_920);
    assert_eq!(a[0x80], AlphabetRow { code: 0x80, l: P - 4095, h: P - 1, sp: 0, sn: 0, val: 0 });
    let s = FracTable::build(CastSpec::PIERRE, 22, true).unwrap();
    let a = alphabet_rows(&s);
    assert_eq!((a[0x7F].sp, a[0x7F].sn, a[0x7F].h), (1, 0, 0));
    assert_eq!((a[0xFF].sp, a[0xFF].sn, a[0xFF].l), (0, 1, 0));
    let b = alphabet_rows(&bt(22));
    assert_eq!(b.len(), 65_536);
    assert_eq!(b[0x5380].val, 1u64 << 62);
    assert_eq!(b[0xD380].l, P - ((1u64 << 62) - 1));
    // Empty rows: LO = 1, HI = 0, VAL = 0.
    assert_eq!((b[0x8000].l, b[0x8000].h, b[0x8000].val), (1, 0, 0));
    let cols = alphabet_columns(&b);
    assert_eq!(cols[4][0x3881], 258);
}

#[test]
fn pushforward_inner_products_and_identity() {
    let t = FracTable::build(CastSpec::PIERRE, 22, true).unwrap();
    let mut s = 11u64;
    let n = 10u32;
    let w: Vec<i128> = (0..1 << n).map(|_| (lcg(&mut s) as i128 % (1 << 32)) - (1 << 31)).collect();
    let wit = CastWitness::build(&t, &w, false).unwrap();
    let r: Vec<u64> = (0..n).map(|_| lcg(&mut s) % P).collect();
    let eq = eq_weights(&r);
    assert_eq!(eq.iter().fold(0, |a, &x| add_mod(a, x)), 1);
    let y = pushforward(&wit.codes, &eq, 256).unwrap();
    let cols = alphabet_columns(&alphabet_rows(&t));
    let ls = [&wit.ls[0], &wit.ls[1], &wit.ls[2], &wit.ls[3]];
    for (i, col) in cols.iter().enumerate() {
        // <T, Y> = sum_x eq(r, x) T[c(x)].
        let direct = (0..w.len()).fold(0, |a, x| add_mod(a, mul_mod(eq[x], col[wit.codes[x] as usize])));
        assert_eq!(inner(col, &y), direct, "column {i}");
        if i < 4 {
            let via_ls = (0..w.len()).fold(0, |a, x| add_mod(a, mul_mod(eq[x], ls[i][x])));
            assert_eq!(direct, via_ls);
        }
    }
    let gamma = lcg(&mut s) % P;
    assert_eq!(ls_identity(&wit.codes, &eq, &y, gamma), Ok(true));
    let ones = vec![1u64; w.len()];
    assert_eq!(ls_identity(&wit.codes, &ones, &wit.mult, gamma), Ok(true));
    assert_eq!(wit.mult.iter().sum::<u64>(), 1 << n);
    // One moved unit of Y breaks the identity.
    let mut bad = y.clone();
    let j = wit.codes[0] as usize;
    bad[j] = add_mod(bad[j], 1);
    bad[(j + 1) % 256] = sub_mod(bad[(j + 1) % 256], 1);
    assert_eq!(ls_identity(&wit.codes, &eq, &bad, gamma), Ok(false));
    // Refusals: index past the table, a zero denominator.
    assert_eq!(pushforward(&[256], &[1], 256), Err(LsRefuse::IndexOutOfTable));
    assert_eq!(ls_identity(&wit.codes, &eq, &y, wit.codes[0] as u64), Err(LsRefuse::ZeroDenominator));
    let (p, q) = fraction_sum(&[(1, 2), (1, 2)]).unwrap();
    assert_eq!(fraction_value((p, q)), 1);
}

#[test]
fn range_table_layout() {
    let lay = RangeLayout::new(&[4, 14, 7, 8, 24, 7]);
    assert_eq!(lay.widths, vec![14, 8, 7, 4]);
    let base = 1u64 << RT;
    let want = [base, base + (1 << 14), base + (1 << 14) + (1 << 8), base + (1 << 14) + (1 << 8) + (1 << 7)];
    assert_eq!(lay.offsets, want);
    for (&b, &o) in lay.widths.iter().zip(&lay.offsets) {
        assert_eq!(o % (1 << b), 0);
        assert_eq!(lay.entry(o), (0, b));
        assert_eq!(lay.entry(o + (1 << b) - 1), ((1 << b) - 1, b));
        assert_eq!(lay.slot((1 << b) - 1, b), Some(o + (1 << b) - 1));
        assert_eq!(lay.slot(1 << b, b), None);
    }
    assert_eq!(lay.entry(0), (0, RT));
    assert_eq!(lay.entry(base - 1), (base - 1, RT));
    assert_eq!(lay.slot(base - 1, RT), Some(base - 1));
    assert_eq!(lay.slot(base, RT), None);
    assert_eq!(lay.slot(0, 5), None, "tag outside W'");
    // Region 1 scan: tag counts, and every other entry is (0, RT).
    let used: u64 = lay.widths.iter().map(|&b| 1u64 << b).sum();
    let (mut tagged, mut filler) = (0u64, 0u64);
    for j in base..RANGE_ENTRIES {
        match lay.entry(j) {
            (0, t) if t == RT => filler += 1,
            (_, t) => {
                assert!(lay.widths.contains(&t));
                tagged += 1;
            }
        }
    }
    assert_eq!((tagged, filler), (used, base - used));
    let m = lay.multiplicities(&[(0, RT), (0, RT), (3, 4), (3, 7)]).unwrap();
    assert_eq!(m.get(&0), Some(&2));
    assert_eq!(m.get(&(want[3] + 3)), Some(&1));
    assert_eq!(m.get(&(want[2] + 3)), Some(&1));
    assert!(lay.multiplicities(&[(16, 4)]).is_none());
}

// --- honest cast witness -----------------------------------------------------

fn atom_count(t: &dyn CodeTable) -> usize {
    let k = |b: u32| limbs(b).0 as usize;
    let sat = t.is_saturable() as usize;
    3 + 2 * sat + 2 * (k(t.leg_r()) - 1) + sat * (k(WB) - 1)
}

#[test]
fn cast_witness_fp8_matches_pierre() {
    let mut s = 5u64;
    for (f, sat) in [(22u32, true), (22, false), (18, true), (12, false), (53, true)] {
        let t = FracTable::build(CastSpec::PIERRE, f, sat).unwrap();
        let top = if sat { (1i128 << 61) - 1 } else { fp8_t(f) };
        let mut w: Vec<i128> = (0..1024)
            .map(|_| {
                let bits = (lcg(&mut s) % 61) as u32 + 1;
                let m = (lcg(&mut s) as i128 & ((1i128 << bits) - 1)).min(top);
                if lcg(&mut s) & 1 == 1 { -m } else { m }
            })
            .collect();
        w[0] = 0;
        w[1] = -1;
        w[2] = top;
        w[3] = -top;
        let wit = CastWitness::build(&t, &w, true).unwrap();
        for (x, &wi) in w.iter().enumerate() {
            assert_eq!(wit.codes[x], pierre_fp8(wi, f) as u32, "f={f} sat={sat} w={wi}");
            assert!(check_field(&t, wit.codes[x] as u8, wit.w[x], LegWidths::v1(f)).is_ok());
            let g = wit.legs[x];
            if t.row(wit.codes[x] as u8).sp + t.row(wit.codes[x] as u8).sn == 0 {
                let r = t.row(wit.codes[x] as u8);
                assert_eq!(g[0] + g[1], (r.hi - r.lo) as u64);
            }
            assert_eq!(wit.atoms(x).len(), atom_count(&t));
        }
        assert_eq!(wit.check_rows(&t), Ok(()));
        assert_eq!(wit.trees.len() as u32, t.limb_trees());
        let (sigma, slots) = wit.stack().unwrap();
        let n_slots = 1 + wit.trees.iter().filter(|x| x.committed).count();
        assert_eq!(slots.len(), 1 << sigma);
        assert_eq!(1usize << sigma, n_slots.next_power_of_two());
        assert_eq!(slots[0], wit.w);
        assert!(slots[n_slots..].iter().all(|v| v.iter().all(|&x| x == 0)));
    }
}

#[test]
fn cast_witness_layouts() {
    let s22 = FracTable::build(CastSpec::PIERRE, 22, true).unwrap();
    let w = vec![5i128 << 22; 4];
    let wit = CastWitness::build(&s22, &w, true).unwrap();
    let tags: Vec<(u8, u32, u32, bool)> = wit.trees.iter().map(|t| (t.leg, t.limb, t.tag, t.committed)).collect();
    let want = vec![
        (1, 0, 24, true),
        (1, 1, 4, false),
        (2, 0, 24, true),
        (2, 1, 4, false),
        (3, 0, 24, true),
        (3, 1, 24, true),
        (3, 2, 14, false),
    ];
    assert_eq!(tags, want);
    // w, g1 limb 0, g2 limb 0, g3 limbs 0 and 1: 5 slots, sigma 3.
    assert_eq!(wit.stack().map(|(s, v)| (s, v.len())), Some((3, 8)));
    let v = CastWitness::build(&s22, &w, false).unwrap();
    assert_eq!(v.stack().map(|(s, v)| (s, v.len())), Some((2, 4)));
    let n18 = FracTable::build(CastSpec::PIERRE, 18, false).unwrap();
    assert_eq!(CastWitness::build(&n18, &w, false).unwrap().stack(), None);
    assert_eq!(CastWitness::build(&n18, &w, true).unwrap().stack().map(|(s, _)| s), Some(0));
    let b = bt(22);
    let wb = CastWitness::build(&b, &w, true).unwrap();
    assert_eq!(wb.trees.len(), 6);
    assert_eq!(wb.stack().map(|(s, v)| (s, v.len())), Some((3, 8)));
    assert_eq!(wb.atoms(0).len(), 3 + 4);
    let leaves = wb.range_leaves();
    assert_eq!(leaves.len(), 6 * 4);
    let lay = RangeLayout::new(&wb.trees.iter().map(|t| t.tag).collect::<Vec<_>>());
    assert_eq!(lay.widths, vec![7]);
    let m = lay.multiplicities(&leaves).unwrap();
    assert_eq!(m.values().sum::<u64>(), 24);
}

#[test]
fn cast_witness_bf16_matches_pierre() {
    let mut s = 9u64;
    for f in [10u32, 22, 30, 53] {
        let t = bt(f);
        let w: Vec<i128> = (0..2048)
            .map(|_| {
                let bits = (lcg(&mut s) % 62) as u32 + 1;
                let m = lcg(&mut s) as i128 & ((1i128 << bits) - 1);
                if lcg(&mut s) & 1 == 1 { -m } else { m }
            })
            .collect();
        let wit = CastWitness::build(&t, &w, false).unwrap();
        for (x, &wi) in w.iter().enumerate() {
            assert_eq!(wit.codes[x], pierre_bf16(wi, f) as u32, "f={f} w={wi}");
        }
        assert_eq!(wit.check_rows(&t), Ok(()));
    }
}

#[test]
fn cast_witness_refusals() {
    let ns = FracTable::build(CastSpec::PIERRE, 22, false).unwrap();
    let t = fp8_t(22);
    assert_eq!(CastWitness::build(&ns, &[0, 0, 0], false), Err(WitnessRefuse::NotPowerOfTwo));
    assert_eq!(CastWitness::build(&ns, &[0, t + 1], false), Err(WitnessRefuse::OutsideTable { x: 1 }));
    assert_eq!(CastWitness::build(&ns, &[-t - 1, 0], false), Err(WitnessRefuse::OutsideTable { x: 0 }));
    assert!(CastWitness::build(&ns, &[t, -t], false).is_ok());
    let b = bt(22);
    assert_eq!(CastWitness::build(&b, &[CLIP + 1, 0], false), Err(WitnessRefuse::OutsideTable { x: 0 }));
    assert!(CastWitness::build(&b, &[CLIP, -CLIP], false).is_ok());
}

#[test]
fn cast_witness_tamper_refused() {
    let t = FracTable::build(CastSpec::PIERRE, 22, true).unwrap();
    let w = vec![123_456_789i128, -(5i128 << 22), 3, (1i128 << 40) + 7];
    let honest = CastWitness::build(&t, &w, true).unwrap();
    // A committed limb + 1: the virtual top limb leaves its range.
    for i in (0..honest.trees.len()).filter(|&i| honest.trees[i].committed) {
        let mut bad = honest.clone();
        bad.trees[i].values[0] += 1;
        assert!(matches!(bad.check_rows(&t), Err(RowReject::Top { x: 0, .. })), "tree {i}");
    }
    // An adjacent code with consistent LS values: some leg leaves its range.
    for x in 0..w.len() {
        let mut bad = honest.clone();
        let c = (bad.codes[x] as u8 ^ 1) as u32;
        let r = t.row(c as u8);
        bad.codes[x] = c;
        bad.ls = [0, 1, 2, 3].map(|i| {
            let mut v = bad.ls[i].clone();
            v[x] = to_field([r.lo as i128, r.hi as i128, r.sp as i128, r.sn as i128][i]);
            v
        });
        assert!(bad.check_rows(&t).is_err(), "x={x}");
    }
    // An LS value that is not the table's.
    let mut bad = honest.clone();
    bad.ls[1][2] = add_mod(bad.ls[1][2], 1);
    assert_eq!(bad.check_rows(&t), Err(RowReject::LsValue { x: 2 }));
    // A committed limb at 2^RT.
    let mut bad = honest.clone();
    bad.trees[0].values[1] = 1 << RT;
    assert_eq!(bad.check_rows(&t), Err(RowReject::Limb { x: 1, leg: 1, limb: 0 }));
}

// --- req/params --------------------------------------------------------------

#[test]
fn req_params_bytes_and_refusals() {
    let p = req_params_payload(3, 20, 40, 12, REQ_ORDER_AVN_SOME, ReqParams::V1).unwrap();
    assert_eq!(p.len(), 24);
    let want = "0300140000002800000020000000".to_string() + "1f0000000c0000000102";
    assert_eq!(hex(&p), want);
    let none = req_params_payload(3, 20, 40, 12, REQ_ORDER_AVN_NONE, ReqParams::V1).unwrap();
    assert_eq!(none[22], 0x02);
    for bad in [0u8, 3] {
        assert_eq!(req_params_payload(0, 0, 0, 0, bad, ReqParams::V1), Err(ReqReject::Params));
    }
    for rp in [ReqParams { dmb: 32, qb: 32 }, ReqParams { dmb: 33, qb: 25 }, ReqParams { dmb: 32, qb: 24 }] {
        assert_eq!(req_params_payload(0, 0, 0, 0, REQ_ORDER_AVN_SOME, rp), Err(ReqReject::Params));
    }
}

// --- transcript, PD, digests -------------------------------------------------

#[test]
fn label_is_the_verifier_constant() {
    assert_eq!(KAT_LABEL, zkml_verifier::sound_inference::SOUND_INFERENCE_LABEL);
}

#[test]
fn le256_mod_and_pow_bits() {
    let mut d = [0u8; 32];
    d[0] = 5;
    assert_eq!(le256_mod(&d, P), 5);
    d[8] = 1;
    // 2^64 = 2^32 - 1 (mod p).
    assert_eq!(le256_mod(&d, P), 5 + 0xFFFF_FFFF);
    let all = [0xFFu8; 32];
    // 2^256 - 1 mod p, from 2^64 = eps = 2^32 - 1: eps^4 - 1.
    let eps = 0xFFFF_FFFFu64;
    let e4 = mul_mod(mul_mod(eps, eps), mul_mod(eps, eps));
    assert_eq!(le256_mod(&all, P), sub_mod(e4, 1));
    assert_eq!(le256_mod(&all, 10), 5);
    let mut z = [0xFFu8; 32];
    z[31] = 0;
    assert!(pow_ok(&z, 8) && !pow_ok(&z, 9));
    z[30] = 0x7F;
    assert!(pow_ok(&z, 9) && !pow_ok(&z, 10));
    assert!(!pow_ok(&all, 1) && pow_ok(&all, 0));
}

#[test]
fn chain_rules() {
    let pd = [7u8; 32];
    let a = Chain::init(KAT_LABEL, 0x03, FIELD_ID_GL2, &pd);
    assert_ne!(a, Chain::init(KAT_LABEL, 0x02, FIELD_ID_GL2, &pd));
    assert_ne!(a, Chain::init(KAT_LABEL, 0x03, FIELD_ID_GL3, &pd));
    assert_ne!(a, Chain::init(b"zkml/sound-inference/v2", 0x03, FIELD_ID_GL2, &pd));
    // I5: one frame of 16 bytes differs from 2 frames of 8.
    let (mut one, mut two) = (a.clone(), a.clone());
    one.absorb("sc/finals", &[1u8; 16]).unwrap();
    two.absorb("sc/finals", &[1u8; 8]).unwrap();
    two.absorb("sc/finals", &[1u8; 8]).unwrap();
    assert_ne!(one.digest(), two.digest());
    // Same bytes under another tag differ.
    let mut other = a.clone();
    other.absorb("sc/round", &[1u8; 16]).unwrap();
    assert_ne!(one.digest(), other.digest());
    // A squeeze of k coordinates is ONE event: idx + 1, and its
    // coordinate 0 is what index(tag, p) gives at the same state.
    let mut c = one.clone();
    let mut i = one.clone();
    let xs = c.squeeze_coords("rg/mu", 3).unwrap();
    assert_eq!(c.idx(), 1);
    assert_eq!(i.index("rg/mu", P).unwrap(), xs[0]);
    assert_eq!(c, i, "same ratchet");
    let mut c2 = one.clone();
    let ys = c2.squeeze_coords("rg/mu", 2).unwrap();
    assert_eq!(&xs[..2], &ys[..]);
    assert!(xs.iter().all(|&x| x < P));
    // Raw limbs: a limb >= p is refused, never reduced.
    let mut r = a.clone();
    assert_eq!(r.absorb_limbs("ligero/value", &[P]), Err(FsError::NonCanonical));
    assert_eq!(r, a);
    assert_eq!(r.index("ligero/query", 0), Err(FsError::ZeroModulus));
    assert_eq!(r.absorb(&"x".repeat(256), &[]), Err(FsError::BadTag));
    // digest() does not move the state.
    assert_eq!(r.digest(), r.digest());
    assert_eq!(r, a);
}

#[test]
fn pd_layout() {
    let x = kat_pd_inputs();
    let b = pd_bytes(&x);
    assert_eq!(b.len(), 205);
    assert_eq!(&b[0..6], b"FASRPD");
    let u32_at = |o: usize| u32::from_le_bytes(b[o..o + 4].try_into().unwrap());
    assert_eq!((u32_at(6), u32_at(10)), (1, 2));
    assert_eq!(u32_at(14), x.dims[0]);
    assert_eq!(u32_at(42), 342);
    assert_eq!(&b[66..70], &[0x01, 0x01, 0x01, 0x01]);
    assert_eq!((u32_at(70), u32_at(74) as i32, u32_at(78) as i32), (15, 5, i32::MIN));
    assert_eq!(&b[95..99], &[0x02, 0x03, 0x01, 0x01]);
    assert_eq!((u32_at(99), u32_at(103) as i32, u32_at(107) as i32), (255, 120, -14));
    assert_eq!((b[119], u32_at(120)), (0x02, 55));
    assert_eq!(u32_at(124), 62);
    assert_eq!((u32_at(128), u32_at(132), b[136]), (32, 31, 0x02));
    assert_eq!(u32_at(137), x.exp[0]);
    assert_eq!(&b[161..193], &x.tabexp_digest);
    assert_eq!((u32_at(193), u32_at(197), u32_at(201)), (3, 0, 0x3F));
    // Every byte of PD moves the digest.
    let d = param_digest(&x);
    for i in 0..205 {
        let mut y = b.clone();
        y[i] ^= 1;
        assert_ne!(derive_key(CTX_PARAMS, &y), d, "byte {i}");
    }
}

#[test]
fn code_tables_payload_order_and_bytes() {
    let s22 = FracTable::build(CastSpec::PIERRE, 22, true).unwrap();
    let n22 = FracTable::build(CastSpec::PIERRE, 22, false).unwrap();
    let n10 = FracTable::build(CastSpec::PIERRE, 10, false).unwrap();
    let b22 = bt(22);
    let a = code_tables_payload(&[&b22, &s22, &n10, &n22, &s22]);
    let b = code_tables_payload(&[&n22, &n10, &s22, &b22]);
    assert_eq!(a, b, "sorted, one entry per key");
    assert_eq!(a.len(), 4 + 4 * 38);
    assert_eq!(&a[0..4], &4u32.to_le_bytes());
    let key = |i: usize| (a[4 + 38 * i], u32::from_le_bytes(a[5 + 38 * i..9 + 38 * i].try_into().unwrap()), a[9 + 38 * i]);
    assert_eq!([key(0), key(1), key(2), key(3)], [(1, 10, 0), (1, 22, 0), (1, 22, 1), (2, 22, 0)]);
    assert_eq!(&a[10 + 38 * 3..42 + 38 * 3], &code_table_digest(&b22));
    // Every header field moves the digest.
    let d = code_table_digest(&s22);
    assert_ne!(code_table_digest(&n22), d);
    let mut t = s22.clone();
    t.rows[0x10].hi += 1;
    assert_ne!(code_table_digest(&t), d);
}

// --- KAT file (9.6, Q9) ------------------------------------------------------

pub const KAT_LABEL: &[u8] = b"zkml/sound-inference/v1";
pub const KAT_POLICY: u8 = 0x03;

fn kat_tabexp() -> (u32, Vec<u64>) {
    (4, (0..16u64).map(|i| (1u64 << 40) >> i).collect())
}

fn kat_pd_inputs() -> PdInputs {
    let (lb, tab) = kat_tabexp();
    PdInputs {
        dims: [16, 4096, 2048, 32, 8, 64, 8192],
        row4: [342, 6, 24, 2, 3, 20],
        wb: 62,
        dmb: 32,
        qb: 31,
        form: 0x02,
        exp: [lb, 4, 8, 4, 16, 40],
        tabexp_digest: tabexp_digest(lb, &tab).unwrap(),
        causal_block_depth: 3,
        pow_bits: 0,
        flags: 0x3F,
    }
}

/// The whole KAT text; `D1_KAT_OUT=<path>` also writes it to a file.
fn kat_text() -> String {
    let mut o = String::new();
    let line = |o: &mut String, k: &str, v: String| writeln!(o, "{k}: {v}").unwrap();
    writeln!(o, "# D1 KATs for spec v1.2.1 9.6 (Q9). BLAKE3 crate blake3 =1.8.5.").unwrap();
    writeln!(o, "# Generated by cast_exact_ref::tests_b2::kat_file. All hex is bytes in order.").unwrap();
    writeln!(o, "\n## Code-table digests: derive_key(code table, header ++ rows) (9.3)").unwrap();
    writeln!(o, "# fp8 = PIERRE480 AWAY Z1; bf16 = PIERRE_BF16 AWAY Z1 (saturable 0 only).").unwrap();
    for f in F_MIN..=F_MAX {
        for sat in [false, true] {
            let t = FracTable::build(CastSpec::PIERRE, f, sat).unwrap();
            line(&mut o, &format!("CT_DIGEST fp8 f={f} sat={}", sat as u8), hex(&code_table_digest(&t)));
        }
    }
    for f in F_MIN..=F_MAX {
        line(&mut o, &format!("CT_DIGEST bf16 f={f} sat=0"), hex(&code_table_digest(&bt(f))));
    }
    let ocp = FracTable::build(CastSpec::OCP448, 22, false).unwrap();
    line(&mut o, "CT_DIGEST tests-only OCP448 EVEN f=22 sat=0", hex(&code_table_digest(&ocp)));

    writeln!(o, "\n## TabExp digest (9.2 row 10), synthetic KAT table").unwrap();
    let (lb, tab) = kat_tabexp();
    line(&mut o, "TABEXP input", format!("LB = {lb}, TabExp[i] = 2^40 >> i for i = 0 .. 15"));
    line(&mut o, "TABEXP digest", hex(&tabexp_digest(lb, &tab).unwrap()));

    writeln!(o, "\n## PD (9.2), KAT inputs (dims as Llama-3.2-1B; exp row synthetic)").unwrap();
    let x = kat_pd_inputs();
    line(&mut o, "PD dims L,S,d,H,KV,d_h,d_ff", format!("{:?}", x.dims));
    line(&mut o, "PD T,K,RT,reps,cast_version,NMIN", format!("{:?}", x.row4));
    line(&mut o, "PD Wb,dmb,qb,form", format!("{}, {}, {}, {:#04x}", x.wb, x.dmb, x.qb, x.form));
    line(&mut o, "PD LB,HB,digit_bits,num_digits,frac_bits,out_frac_bits", format!("{:?}", x.exp));
    line(&mut o, "PD CBD,w,flags", format!("{}, {}, {:#010x}", x.causal_block_depth, x.pow_bits, x.flags));
    let pd = pd_bytes(&x);
    line(&mut o, "PD len", pd.len().to_string());
    line(&mut o, "PD bytes", hex(&pd));
    let pdd = param_digest(&x);
    line(&mut o, "PD digest", hex(&pdd));

    writeln!(o, "\n## global/code_tables payload, keys fp8 22/0, fp8 22/1, bf16 22/0").unwrap();
    let (s22, n22, b22) = (
        FracTable::build(CastSpec::PIERRE, 22, true).unwrap(),
        FracTable::build(CastSpec::PIERRE, 22, false).unwrap(),
        bt(22),
    );
    let ctp = code_tables_payload(&[&s22, &n22, &b22]);
    line(&mut o, "CODE_TABLES payload", hex(&ctp));

    writeln!(o, "\n## Transcript KAT: init + 3 absorbs + 2 squeezes (2.2)").unwrap();
    line(&mut o, "INIT label", format!("{:?}", std::str::from_utf8(KAT_LABEL).unwrap()));
    line(&mut o, "INIT hiding_policy", format!("{KAT_POLICY:#04x}"));
    line(&mut o, "INIT field_id", format!("{FIELD_ID_GL2:#010x}"));
    line(&mut o, "INIT param_digest", "PD digest above".into());
    let mut ch = Chain::init(KAT_LABEL, KAT_POLICY, FIELD_ID_GL2, &pdd);
    line(&mut o, "S0", hex(&ch.digest()));
    let cp = cast_params_payload(0x01, 0, CAST_TYPE_FP8, 22, 24, true, WMODE_COMMITTED);
    ch.absorb("cast/params", &cp).unwrap();
    line(&mut o, "ABSORB1 cast/params payload", hex(&cp));
    line(&mut o, "S1", hex(&ch.digest()));
    ch.absorb("global/code_tables", &ctp).unwrap();
    line(&mut o, "ABSORB2 global/code_tables payload", "CODE_TABLES payload above".into());
    line(&mut o, "S2", hex(&ch.digest()));
    let rq = req_params_payload(3, 20, 40, 12, REQ_ORDER_AVN_SOME, ReqParams::V1).unwrap();
    ch.absorb("req/params", &rq).unwrap();
    line(&mut o, "ABSORB3 req/params payload", hex(&rq));
    line(&mut o, "S3", hex(&ch.digest()));
    let mu = ch.squeeze_coords("rg/mu", 2).unwrap();
    line(&mut o, "SQUEEZE1 rg/mu k=2 c0,c1", format!("{}, {}", mu[0], mu[1]));
    line(&mut o, "S4 idx=1", hex(&ch.digest()));
    let j = ch.index("ligero/query", 1 << 20).unwrap();
    line(&mut o, "SQUEEZE2 index ligero/query n=2^20", j.to_string());
    line(&mut o, "S5 idx=2", hex(&ch.digest()));

    writeln!(o, "\n## PoW at S5, w = 8 (v1 uses w = 0; this tests the rule)").unwrap();
    let nonce = pow_search(&ch, 8);
    line(&mut o, "POW nonce", nonce.to_string());
    line(&mut o, "POW digest", hex(&ch.pow_digest(8, nonce)));
    ch.absorb("ligero/pow_nonce", &nonce.to_le_bytes()).unwrap();
    line(&mut o, "S6 after ligero/pow_nonce", hex(&ch.digest()));
    o
}

#[test]
fn kat_file() {
    let k = kat_text();
    assert_eq!(k.lines().filter(|l| l.starts_with("CT_DIGEST")).count(), 88 + 44 + 1);
    if let Ok(path) = std::env::var("D1_KAT_OUT") {
        std::fs::write(path, &k).unwrap();
    }
    eprintln!("KAT text BLAKE3: {}", blake3::hash(k.as_bytes()).to_hex());
    assert_eq!(blake3::hash(k.as_bytes()).to_hex().as_str(), KAT_TEXT_HASH);
}

/// Pins the KAT text; a change to any byte above moves it.
const KAT_TEXT_HASH: &str = "c737f3cc264cf42e2f202609fc604f55fa91b8f202b0932026283f65957505ba";
