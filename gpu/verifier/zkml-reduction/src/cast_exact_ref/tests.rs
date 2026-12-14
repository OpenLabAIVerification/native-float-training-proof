use super::*;
use crate::dyadic::Dyadic;
use crate::fp8::Fp8;

const SPECS: [CastSpec; 2] = [CastSpec::PIERRE, CastSpec::OCP448];

fn tab(spec: CastSpec, f: u32, sat: bool) -> FracTable {
    FracTable::build(spec, f, sat).unwrap()
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn accepted(t: &FracTable, w: i128) -> Vec<u8> {
    (0u16..256).map(|c| c as u8).filter(|&c| check_int(t, c, w)).collect()
}

fn pierre_q(w: i128, f: u32) -> u8 {
    Fp8::quantize_dyadic(w < 0, w.unsigned_abs() as u64, -(f as i32)).to_bits() as u8
}

fn pierre_accepts(c: u8, w: i128, f: u32) -> bool {
    crate::cast::rounding_ok(w < 0, w.unsigned_abs() as u64, f, Fp8::from_bits(c as u32))
}

/// What the table accepts for w: the quantizer's code, or none past T.
fn expected(t: &FracTable, q: u8, w: i128) -> Vec<u8> {
    if !t.saturable && w.abs() > t.spec.t(t.f) { vec![] } else { vec![q] }
}

/// Non-empty rows in value order; asserts they tile their span with no gap.
fn tiles(t: &FracTable) -> Vec<u8> {
    let mut v: Vec<(i128, u8)> = (0u16..256)
        .map(|c| c as u8)
        .filter(|&c| !t.row(c).is_empty())
        .map(|c| {
            let r = t.row(c);
            (if r.sn == 1 { i128::MIN } else { r.lo as i128 }, c)
        })
        .collect();
    v.sort();
    let order: Vec<u8> = v.into_iter().map(|(_, c)| c).collect();
    for p in order.windows(2) {
        let (a, b) = (t.row(p[0]), t.row(p[1]));
        assert!(a.sp == 0 && b.sn == 0, "saturation row inside the order at f={}", t.f);
        assert_eq!(a.hi as i128 + 1, b.lo as i128, "gap or overlap {:#x} {:#x} f={}", p[0], p[1], t.f);
    }
    let (first, last) = (t.row(order[0]), t.row(*order.last().unwrap()));
    if t.saturable {
        assert_eq!((first.sn, last.sp), (1, 1));
    } else {
        let top = t.spec.t(t.f);
        assert_eq!((first.lo as i128, last.hi as i128), (-top, top));
    }
    order
}

/// Points to probe on every row: both ends and one step outside each.
fn probes(t: &FracTable, c: u8) -> Vec<i128> {
    let r = t.row(c);
    let (lo, hi) = (r.lo as i128, r.hi as i128);
    match (r.sp, r.sn) {
        (1, 0) => vec![lo - 1, lo, lo + 1, CLIP],
        (0, 1) => vec![-CLIP, hi - 1, hi, hi + 1],
        _ => vec![lo - 1, lo, hi, hi + 1],
    }
}

// --- 9.6 worked examples -------------------------------------------------

#[test]
fn base_columns_match_spec_9_6() {
    let b = BaseTable::build(CastSpec::PIERRE);
    let e = |m, t| Some(End { m, t });
    let rows: [(u8, i64, Option<End>, Option<End>); 10] = [
        (0x00, 0, e(0, 0), e(1, 1)),
        (0x80, 0, e(-1, 1), e(0, 1)),
        (0x01, 2, e(1, 0), e(3, 1)),
        (0x07, 14, e(13, 0), e(15, 1)),
        (0x08, 16, e(15, 0), e(17, 1)),
        (0x0F, 30, e(29, 0), e(31, 1)),
        (0x10, 32, e(31, 0), e(34, 1)),
        (0x77, 245_760, e(237_568, 0), e(253_952, 1)),
        (0x78, 262_144, e(253_952, 0), e(278_528, 1)),
        (0x7E, 458_752, e(442_368, 0), e(475_136, 1)),
    ];
    for (c, a, lo, hi) in rows {
        let r = b.rows[c as usize];
        assert_eq!((r.a, r.lo, r.hi, r.empty), (a, lo, hi, false), "{c:#x}");
    }
    let top = b.rows[0x7F];
    assert_eq!((top.a, top.lo, top.hi), (491_520, e(475_136, 0), None));
    // AWAY: every positive non-zero code has tl = 0, th = 1; negatives mirror.
    for c in 1u8..0x7F {
        let (p, n) = (b.rows[c as usize], b.rows[(c | 0x80) as usize]);
        assert_eq!((p.lo.unwrap().t, p.hi.unwrap().t), (0, 1));
        assert_eq!(n.lo.unwrap(), End { m: -p.hi.unwrap().m, t: 1 });
        assert_eq!(n.hi.unwrap(), End { m: -p.lo.unwrap().m, t: 0 });
    }
}

#[test]
fn worked_rows_f10() {
    let ns = tab(CastSpec::PIERRE, 10, false);
    assert_eq!(hex(&ns.header()), "4641535243540101010101000a00000000010000");
    let want = [
        (0x00u8, "0000000000000000000000000000000000000000000000000000"),
        (0x80, "0000000000000000010000000000000000000000000000000000"),
        (0x01, "0200000000000000010000000000000002000000000000000000"),
        (0x07, "0e000000000000000d000000000000000e000000000000000000"),
        (0x08, "10000000000000000f0000000000000010000000000000000000"),
        (0x0F, "1e000000000000001d000000000000001e000000000000000000"),
        (0x10, "20000000000000001f0000000000000021000000000000000000"),
        (0x90, "e0ffffffffffffffdfffffffffffffffe1ffffffffffffff0000"),
        (0x77, "00c003000000000000a0030000000000ffdf0300000000000000"),
        (0x78, "000004000000000000e0030000000000ff3f0400000000000000"),
        (0x7E, "000007000000000000c0060000000000ff3f0700000000000000"),
        (0x7F, "0080070000000000004007000000000000800700000000000000"),
        (0xFF, "0080f8ffffffffff0080f8ffffffffff00c0f8ffffffffff0000"),
    ];
    for (c, h) in want {
        assert_eq!(hex(&ns.row(c).bytes()), h, "non-saturable {c:#x}");
    }
    assert_eq!(ns.row(0x7F).hi as i128, fp8_t(10));
    assert_eq!(ns.row(0xFF).lo as i128, -fp8_t(10));
    let s = tab(CastSpec::PIERRE, 10, true);
    assert_eq!(hex(&s.header()), "4641535243540101010101010a00000000010000");
    for (c, h) in want {
        let h = match c {
            0x7F => "0080070000000000004007000000000000000000000000000100",
            0xFF => "0080f8ffffffffff000000000000000000c0f8ffffffffff0001",
            _ => h,
        };
        assert_eq!(hex(&s.row(c).bytes()), h, "saturable {c:#x}");
    }
    // Only the two top rows differ between the variants.
    let diff: Vec<usize> = (0..256).filter(|&c| s.rows[c] != ns.rows[c]).collect();
    assert_eq!(diff, vec![0x7F, 0xFF]);
}

#[test]
fn worked_rows_f22() {
    let (s, ns) = (tab(CastSpec::PIERRE, 22, true), tab(CastSpec::PIERRE, 22, false));
    assert_eq!(hex(&s.header()), "4641535243540101010101011600000000010000");
    assert_eq!(hex(&ns.header()), "4641535243540101010101001600000000010000");
    let both = [
        (0x00u8, "00000000000000000000000000000000ff0f0000000000000000"),
        (0x80, "000000000000000001f0ffffffffffffffffffffffffffff0000"),
        (0x0F, "00e001000000000000d0010000000000ffef0100000000000000"),
        (0x10, "000002000000000000f0010000000000ff1f0200000000000000"),
        (0x90, "0000feffffffffff01e0fdffffffffff0010feffffffffff0000"),
        (0x7E, "00000070000000000000006c00000000ffffff73000000000000"),
    ];
    for (c, h) in both {
        assert_eq!(hex(&s.row(c).bytes()), h, "saturable {c:#x}");
        assert_eq!(hex(&ns.row(c).bytes()), h, "non-saturable {c:#x}");
    }
    assert_eq!(hex(&s.row(0x7F).bytes()), "0000007800000000000000740000000000000000000000000100");
    assert_eq!(hex(&s.row(0xFF).bytes()), "00000088ffffffff00000000000000000000008cffffffff0001");
    assert_eq!(hex(&ns.row(0x7F).bytes()), "0000007800000000000000740000000000000078000000000000");
    assert_eq!(hex(&ns.row(0xFF).bytes()), "00000088ffffffff00000088ffffffff0000008cffffffff0000");
    assert_eq!(ns.row(0x7F).hi, 2_013_265_920);
}

#[test]
fn t5_top_row_f22() {
    let f = 22;
    let (ns, s) = (tab(CastSpec::PIERRE, f, false), tab(CastSpec::PIERRE, f, true));
    let t = fp8_t(f);
    let top = ns.row(0x7F);
    assert_eq!(top.hi as i128 - top.lo as i128, 67_108_864);
    assert_eq!(67_108_864i128, 16 << f);
    assert!(67_108_864i128 < 1 << fp8_r(f));
    let lw = LegWidths::v1(f);
    for (w, ok) in [(t, true), (t + 1, false), (464 << f, true), ((464 << f) - 1, false)] {
        assert_eq!(check_field(&ns, 0x7F, to_field(w), lw).is_ok(), ok, "w={w}");
        assert_eq!(check_field(&ns, 0xFF, to_field(-w), lw).is_ok(), ok, "w=-{w}");
    }
    // w = T + 1: g2 = HI - w = -1, which no range leaf takes.
    assert_eq!(legs(&ns, 0x7F, to_field(t + 1)).1, P - 1);
    assert_eq!(check_field(&ns, 0x7F, to_field(t + 1), lw), Err(Reject::G2));
    assert_eq!(ns.row(0x7E).hi, 1_946_157_055);
    assert_eq!(accepted(&ns, (464 << f) - 1), vec![0x7E]);
    // Non-saturable: no code at all for |w| > T. Saturable: +-max only.
    assert_eq!(accepted(&ns, t + 1), Vec::<u8>::new());
    assert_eq!(accepted(&ns, -t - 1), Vec::<u8>::new());
    assert_eq!(accepted(&s, t + 1), vec![0x7F]);
    assert_eq!(accepted(&s, -t - 1), vec![0xFF]);
    // Mutant: the v1.0 top row HI = 496 x 2^f - 1 accepts w above T.
    let mut v10 = ns.clone();
    v10.rows[0x7F].hi = ((496i128 << f) - 1) as i64;
    assert!(check_field(&v10, 0x7F, to_field(t + 1), lw).is_ok());
}

#[test]
fn frames_and_cast_params_bytes() {
    assert_eq!(hex(&frame_header(FRAME_ABSORB, "cast/params", 14)), "a50b636173742f706172616d730e00000000000000");
    assert_eq!(hex(&frame_header(FRAME_SQUEEZE, "rg/mu", 0)), "5a0572672f6d750000000000000000");
    assert_eq!(hex(&frame_header(FRAME_ABSORB, "sc/slot_vals", 64)), "a50c73632f736c6f745f76616c734000000000000000");
    let p = cast_params_payload(0x01, 0, CAST_TYPE_FP8, 22, 24, true, WMODE_COMMITTED);
    assert_eq!(p.len(), 14);
    assert_eq!(hex(&p), "0100000116000000180000000102");
}

#[test]
fn limb_layout_and_batch_counts() {
    assert_eq!(limbs(fp8_r(22)), (2, 1, 4));
    for f in 10..=18 {
        assert_eq!(limbs(fp8_r(f)), (1, 0, f + 6));
    }
    assert_eq!(limbs(WB), (3, 2, 14));
    assert_eq!(limbs(55), (3, 2, 7));
    assert_eq!(tab(CastSpec::PIERRE, 22, true).limb_trees(), 7);
    assert_eq!(tab(CastSpec::PIERRE, 18, false).limb_trees(), 2);
    assert_eq!(tab(CastSpec::PIERRE, 22, false).limb_trees(), 4);
    assert_eq!(2 * limbs(55).0, 6);
    for (v, b) in [(0u64, 28u32), ((1 << 28) - 1, 28), (0x2_3456_789A_BCDE, 62), ((1 << 62) - 1, 62), (5, 16)] {
        let l = limb_split(v, b);
        let (k, _, top) = limbs(b);
        assert_eq!(l.len() as u32, k);
        assert!(l[..l.len() - 1].iter().all(|&x| x < 1 << RT));
        assert!(*l.last().unwrap() < 1 << top);
        let back = l.iter().enumerate().fold(0u64, |acc, (i, &x)| acc | (x << (RT * i as u32)));
        assert_eq!(back, v);
    }
}

#[test]
fn frac_domain_and_width_assert() {
    for spec in SPECS {
        for sat in [false, true] {
            assert_eq!(FracTable::build(spec, 9, sat), Err(Refuse::FracOutOfDomain));
            assert_eq!(FracTable::build(spec, 54, sat), Err(Refuse::FracOutOfDomain));
            // build() asserts HI - LO < 2^R on every tight row at every f.
            for f in F_MIN..=F_MAX {
                let t = tab(spec, f, sat);
                assert_eq!(t.rows.len(), 256);
                assert!(t.rows.iter().all(|r| (r.lo as i128).abs() <= CLIP && (r.hi as i128).abs() <= CLIP));
            }
        }
    }
}

#[test]
fn widest_tight_fiber_per_rule() {
    for f in [10u32, 18, 22, 53] {
        for (spec, want) in [(CastSpec::PIERRE, (1i128 << (f + 5)) - 1), (CastSpec::OCP448, 1i128 << (f + 5))] {
            let t = tab(spec, f, true);
            let w = t.rows.iter().filter(|r| r.sp + r.sn == 0 && !r.is_empty()).map(|r| r.hi as i128 - r.lo as i128).max();
            assert_eq!(w, Some(want), "{spec:?} f={f}");
            assert!(want < 1 << fp8_r(f));
        }
    }
}

#[test]
fn table_bytes_bind_every_header_field() {
    let a = tab(CastSpec::PIERRE, 22, true).canonical_bytes();
    assert_eq!(a.len(), 20 + 256 * 26);
    let others = [
        tab(CastSpec::PIERRE, 22, false),
        tab(CastSpec::PIERRE, 21, true),
        tab(CastSpec::OCP448, 22, true),
        tab(CastSpec { grid: Grid::Pierre480, tie: TieRule::Even }, 22, true),
    ];
    for o in others {
        assert_ne!(o.canonical_bytes(), a);
    }
}

// --- the table is the quantizer ------------------------------------------

#[test]
fn table_tiles_and_ends_match_quantize_ref_every_frac() {
    for spec in SPECS {
        for sat in [false, true] {
            for f in F_MIN..=F_MAX {
                let t = tab(spec, f, sat);
                for c in tiles(&t) {
                    for w in probes(&t, c) {
                        let q = quantize_ref(spec, w, f);
                        assert_eq!(accepted(&t, w), expected(&t, q, w), "{spec:?} sat={sat} f={f} w={w}");
                    }
                }
            }
        }
    }
}

/// Walks every w of [-482, 482] x 2^f against a quantizer.
fn brute(t: &FracTable, q: impl Fn(i128) -> u8) {
    let order = tiles(t);
    let span = 482i128 << t.f;
    let mut i = 0;
    for w in -span..=span {
        while i < order.len() && !check_int(t, order[i], w) {
            i += 1;
        }
        let got: Vec<u8> = order.get(i).copied().into_iter().collect();
        let want = expected(t, q(w), w);
        assert_eq!(got, want, "{:?} sat={} f={} w={w}", t.spec, t.saturable, t.f);
        if got.is_empty() {
            i = 0;
        }
    }
}

#[test]
fn table_equals_quantize_ref_brute_force() {
    for spec in SPECS {
        for sat in [false, true] {
            for f in [10u32, 11, 12] {
                brute(&tab(spec, f, sat), |w| quantize_ref(spec, w, f));
            }
        }
    }
}

/// Outside oracle: Pierre's own integer quantizer (`Fp8::quantize_dyadic`).
#[test]
fn pierre_table_equals_pierres_quantizer() {
    let spec = CastSpec::PIERRE;
    for sat in [false, true] {
        for f in [10u32, 11, 12] {
            brute(&tab(spec, f, sat), |w| pierre_q(w, f));
        }
        for f in F_MIN..=F_MAX {
            let t = tab(spec, f, sat);
            for c in tiles(&t) {
                for w in probes(&t, c) {
                    assert_eq!(accepted(&t, w), expected(&t, pierre_q(w, f), w), "sat={sat} f={f} w={w}");
                }
            }
        }
        for f in [18u32, 22, 30, 53] {
            let t = tab(spec, f, sat);
            let span = 600i128 << f;
            let step = span / 200_003 + 1;
            let mut w = -span;
            while w <= span {
                assert_eq!(accepted(&t, w), expected(&t, pierre_q(w, f), w), "sat={sat} f={f} w={w}");
                w += step;
            }
        }
    }
}

/// Pierre's quantizer gives -0 for a negative w that rounds to 0.
#[test]
fn signed_zero_against_pierre() {
    let mut n = 0u64;
    for f in 11u32..=22 {
        let t = tab(CastSpec::PIERRE, f, true);
        let half = 1i128 << (f - 10);
        for w in -(half - 1)..=-1 {
            assert_eq!(pierre_q(w, f), 0x80, "f={f} w={w}");
            assert_eq!(accepted(&t, w), vec![0x80]);
            n += 1;
        }
        // The tie at -2^-10 goes away from zero; w = 0 is +0.
        assert_eq!(pierre_q(-half, f), 0x81);
        assert_eq!(accepted(&t, -half), vec![0x81]);
        assert_eq!(pierre_q(0, f), 0x00);
        assert_eq!(accepted(&t, 0), vec![0x00]);
        // Today's relation also takes +0 there (a value-neutral gap).
        assert!(pierre_accepts(0x00, -1, f));
    }
    eprintln!("signed zero: {n} negative w that round to zero, f = 11..22: Pierre gives 0x80 for all");
    assert_eq!(n, (1..=12).map(|k| (1u64 << k) - 1).sum::<u64>());
}

// --- forgeries -------------------------------------------------------------

#[test]
fn forgery_binade_boundary_codes_both_signs() {
    for spec in SPECS {
        for f in [10u32, 18, 22] {
            let t = tab(spec, f, true);
            for e in 2u8..=15 {
                let c = e << 3;
                // The lower neighbour's own value: exactly representable.
                let w = t.row(c - 1).val as i128;
                for s in [0x00u8, 0x80] {
                    let ws = if s == 0 { w } else { -w };
                    assert!(!check_int(&t, c | s, ws));
                    assert!(check_int(&t, (c - 1) | s, ws));
                    if spec == CastSpec::PIERRE {
                        // rounding_ok now takes only the quantizer's value.
                        assert!(!pierre_accepts(c | s, ws, f), "half-ulp gap open again? e={e}");
                    }
                }
            }
        }
    }
}

#[test]
fn forgery_ties_both_rules() {
    let f = 10u32;
    for spec in SPECS {
        let t = tab(spec, f, true);
        for a in 0u8..spec.max_code() {
            let mid = (mag10(a) + mag10(a + 1)) / 2;
            let want = match spec.tie {
                TieRule::Away => a + 1,
                TieRule::Even => if a & 1 == 0 { a } else { a + 1 },
            };
            let lose = if want == a { a + 1 } else { a };
            for s in [0x00u8, 0x80] {
                let w = if s == 0 { mid as i128 } else { -(mid as i128) };
                assert_eq!(accepted(&t, w), vec![want | s], "{spec:?} a={a:#x}");
                if spec == CastSpec::PIERRE && lose != 0 {
                    assert!(!pierre_accepts(lose | s, w, f), "tie tolerance back? a={a:#x}");
                }
            }
        }
    }
}

#[test]
fn forgery_signed_zero_and_subnormals() {
    for spec in SPECS {
        for sat in [false, true] {
            for f in [10u32, 11, 18] {
                let t = tab(spec, f, sat);
                assert_eq!(accepted(&t, 0), vec![0x00]);
                // 7 x 2^-9 is the top subnormal; 7.5 x 2^-9 crosses into 2^-6.
                assert_eq!(accepted(&t, 14 << (f - 10)), vec![0x07]);
                assert_eq!(accepted(&t, 15 << (f - 10)), vec![0x08]);
            }
            let t = tab(spec, 11, sat);
            assert_eq!(accepted(&t, -1), vec![0x80]);
        }
    }
    let (p, e) = (tab(CastSpec::PIERRE, 10, true), tab(CastSpec::OCP448, 10, true));
    // 2^-10 is the tie between 0 and the least subnormal.
    assert_eq!(accepted(&p, 1), vec![0x01]);
    assert_eq!(accepted(&e, 1), vec![0x00]);
    assert_eq!(accepted(&p, -1), vec![0x81]);
    assert_eq!(accepted(&e, -1), vec![0x80]);
    assert!(p.row(0x80).is_empty());
    assert_eq!(*p.row(0x80), TableRow::EMPTY);
}

#[test]
fn forgery_saturation_and_nan() {
    for f in [10u32, 18, 22] {
        let (p, e) = (tab(CastSpec::PIERRE, f, true), tab(CastSpec::OCP448, f, true));
        for x in [480i128 << f, 1_000_000i128 << f, CLIP] {
            assert_eq!(accepted(&p, x), vec![0x7F]);
            assert_eq!(accepted(&p, -x), vec![0xFF]);
            assert_eq!(accepted(&e, x), vec![0x7E]);
            assert_eq!(accepted(&e, -x), vec![0xFE]);
        }
        assert_eq!(accepted(&p, 464 << f), vec![0x7F]);
        assert_eq!(accepted(&p, (464 << f) - 1), vec![0x7E]);
        assert_eq!(accepted(&e, 432 << f), vec![0x7E]);
        for sat in [false, true] {
            let e = tab(CastSpec::OCP448, f, sat);
            assert_eq!(*e.row(0x7F), TableRow::EMPTY);
            assert_eq!(*e.row(0xFF), TableRow::EMPTY);
        }
    }
}

#[test]
fn forgery_field_wrap() {
    for spec in SPECS {
        let maxc = spec.max_code();
        for f in [10u32, 18, 22] {
            let t = tab(spec, f, true);
            let lw = LegWidths::v1(f);
            // Centred -(p-1)/2: a huge negative value, not a saturated +max.
            let w = (P + 1) / 2;
            assert!(centered(w) < 0);
            assert_eq!(check_field(&t, maxc, w, lw), Err(Reject::G3));
            assert!(check_field(&t, maxc, P - 1, lw).is_err());
            // Mutant: a 63-bit wide leg takes it, so Wb = 62 is load-bearing.
            assert!(check_field(&t, maxc, w, LegWidths { wb: 63, ..lw }).is_ok());
            // Mutant: a full-width tight leg lets any w through.
            assert!(check_field(&t, 0x08, to_field(-5), LegWidths { r: 64, ..lw }).is_ok());
            assert!(check_field(&t, 0x08, to_field(-5), lw).is_err());
            // Non-saturable: the wrap value fails a tight leg too.
            assert!(check_field(&tab(spec, f, false), maxc, w, lw).is_err());
        }
    }
}

#[test]
fn forgery_adjacent_codes() {
    for spec in SPECS {
        for sat in [false, true] {
            for f in [10u32, 18] {
                let t = tab(spec, f, sat);
                let order = tiles(&t);
                for (i, &c) in order.iter().enumerate() {
                    let r = t.row(c);
                    let w = match (r.sp, r.sn) {
                        (1, 0) => r.lo as i128 + 7,
                        (0, 1) => r.hi as i128 - 7,
                        _ => (r.lo as i128 + r.hi as i128).div_euclid(2),
                    };
                    assert!(check_int(&t, c, w));
                    for j in [i.wrapping_sub(1), i + 1] {
                        if let Some(&d) = order.get(j) {
                            assert!(!check_int(&t, d, w), "{spec:?} c={c:#x} d={d:#x}");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn field_form_equals_integer_form() {
    for spec in SPECS {
        for sat in [false, true] {
            for f in [10u32, 18, 22, 53] {
                let t = tab(spec, f, sat);
                let lw = LegWidths::v1(f);
                let span = 520i128 << f;
                let step = span / 40_009 + 1;
                let mut w = -span;
                let mut pts = vec![-CLIP, CLIP, CLIP + 1, -CLIP - 1];
                while w <= span {
                    pts.push(w);
                    w += step;
                }
                for w in pts {
                    let q = quantize_ref(spec, w, f);
                    for c in [q, q ^ 0x80, q.wrapping_add(1), q.wrapping_sub(1), spec.max_code(), spec.max_code() | 0x80] {
                        let int_ok = check_int(&t, c, w);
                        let fld_ok = check_field(&t, c, to_field(w), lw).is_ok();
                        assert_eq!(fld_ok, int_ok, "{spec:?} sat={sat} f={f} w={w} c={c:#x}");
                    }
                }
            }
        }
    }
}

// --- requant, form H -------------------------------------------------------

const DS: [u64; 16] = [1, 2, 3, 4, 5, 6, 7, 8, 255, 256, 1000, 65_537, (1 << 31) - 1, 1 << 31, (1 << 32) - 1, 1 << 32];

#[test]
fn requant_ref_matches_pierres_round_div() {
    use crate::stark::requant_ext::round_div_i128;
    for d in 1i128..=64 {
        for z in -3000i128..=3000 {
            assert_eq!(requant_ref(z, d), round_div_i128(z, d), "z={z} d={d}");
        }
    }
    for &d in &DS {
        for k in [0i128, 1, 12_345, (1 << 31) - 1] {
            let d = d as i128;
            for z in [k * d + d / 2, k * d + d / 2 + 1, k * d - (d - 1) / 2, k * d - (d - 1) / 2 - 1] {
                for z in [z, -z] {
                    assert_eq!(requant_ref(z, d), round_div_i128(z, d), "z={z} d={d}");
                }
            }
        }
    }
}

#[test]
fn requant_no_wrap_rule() {
    assert!(ReqParams::V1.no_wrap_ok());
    assert!(!ReqParams { dmb: 32, qb: 32 }.no_wrap_ok());
    assert!(ReqParams { dmb: 30, qb: 32 }.no_wrap_ok());
    assert!(!ReqParams { dmb: 31, qb: 32 }.no_wrap_ok());
    // 9.1 bounds: 24 < qb, 24 < dmb <= 32, whatever the no-wrap sum says.
    assert!(!ReqParams { dmb: 33, qb: 25 }.no_wrap_ok());
    assert!(!ReqParams { dmb: 32, qb: 24 }.no_wrap_ok());
    assert!(!ReqParams { dmb: 24, qb: 31 }.no_wrap_ok());
    assert!(ReqParams { dmb: 25, qb: 25 }.no_wrap_ok());
    let w = ReqWitness { sigma: 0, m_lo: 0, m_hi: 0, a_lo: 0, b_lo: 0 };
    assert_eq!(check_requant(0, 1, &w, ReqParams { dmb: 32, qb: 32 }), Err(ReqReject::Params));
    assert_eq!(check_requant(0, 0, &w, ReqParams::V1), Err(ReqReject::Denominator));
    assert_eq!(check_requant(0, (1 << 32) + 1, &w, ReqParams::V1), Err(ReqReject::Denominator));
}

#[test]
fn requant_honest_completeness() {
    let rp = ReqParams::V1;
    let mut n = 0u32;
    for &d in &DS {
        let di = d as i128;
        let (h1, h2) = ((di - 1) / 2, di / 2);
        let top = (1i128 << rp.qb) - 1;
        for k in [0i128, 1, 2, 1000, top - 1, top] {
            for z in [k * di, k * di + h2, k * di - h1, k * di + 1, k * di - 1] {
                for z in [z, -z] {
                    let q = requant_ref(z, di);
                    if q.abs() > top {
                        assert!(requant_witness(z, d, rp).is_none());
                        continue;
                    }
                    let w = requant_witness(z, d, rp).expect("in range");
                    assert_eq!(check_requant(to_field(z), d, &w, rp), Ok(q), "z={z} d={d}");
                    n += 1;
                }
            }
        }
        // Just past the top: no witness exists, and the honest builder says so.
        let z = top * di + h2 + 1;
        assert!(requant_witness(z, d, rp).is_none());
        assert!(requant_witness(-z, d, rp).is_none());
    }
    assert!(n > 900, "{n}");
}

/// At q = 0 and z = -D/2 (D even) only sigma = 1 passes form H.
#[test]
fn sigma_follows_z_at_zero() {
    let rp = ReqParams::V1;
    for d in [2u64, 4, 256, 1 << 32] {
        let z = -(d as i128 / 2);
        assert_eq!(requant_ref(z, d as i128), 0);
        let honest = requant_witness(z, d, rp).unwrap();
        assert_eq!(honest.sigma, 1);
        assert_eq!(check_requant(to_field(z), d, &honest, rp), Ok(0));
        // sigma = sign bit of q = 0: A' = -1, refused.
        let (a, b) = req_legs(to_field(z), d, 0, 0);
        assert_eq!(a, P - 1);
        let w0 = ReqWitness { sigma: 0, m_lo: 0, m_hi: 0, a_lo: a & 0xFF_FFFF, b_lo: b & 0xFF_FFFF };
        assert_eq!(check_requant(to_field(z), d, &w0, rp), Err(ReqReject::AHi));
    }
}

#[test]
fn requant_tampered_witness_refused() {
    let rp = ReqParams::V1;
    let mut n = 0u32;
    for &d in &DS {
        for z in [12_345_678_901i128, -987_654_321, 77, -77, (d as i128) * 3 + 1, -(d as i128) * 1_000_003] {
            let Some(w) = requant_witness(z, d, rp) else {
                assert!(requant_ref(z, d as i128).abs() >= 1 << rp.qb);
                continue;
            };
            let zf = to_field(z);
            let bump = |x: u64| [add_mod(x, 1), sub_mod(x, 1), add_mod(x, 1 << RT)];
            let mut bad = vec![];
            for v in bump(w.m_lo) {
                bad.push(ReqWitness { m_lo: v, ..w });
            }
            for v in bump(w.m_hi) {
                bad.push(ReqWitness { m_hi: v, ..w });
            }
            for v in bump(w.a_lo) {
                bad.push(ReqWitness { a_lo: v, ..w });
            }
            for v in bump(w.b_lo) {
                bad.push(ReqWitness { b_lo: v, ..w });
            }
            bad.push(ReqWitness { sigma: 2, ..w });
            if w.m_lo + w.m_hi > 0 {
                bad.push(ReqWitness { sigma: 1 - w.sigma, ..w });
            }
            let q = check_requant(zf, d, &w, rp).unwrap();
            assert_eq!(q, requant_ref(z, d as i128));
            for b in bad {
                assert!(check_requant(zf, d, &b, rp).is_err(), "z={z} d={d} {b:?}");
                n += 1;
            }
        }
    }
    assert!(n > 800, "{n}");
}

/// Intervals of x in [0, p) with (t - x) mod p < W.
fn x_sub(t: u64, w: u128) -> Vec<(u128, u128)> {
    let (t, p) = (t as u128, P as u128);
    if t + 1 >= w { vec![(t + 1 - w, t)] } else { vec![(0, t), (p - (w - 1 - t), p - 1)] }
}

/// Intervals of x in [0, p) with (u + x) mod p < W.
fn x_add(u: u64, w: u128) -> Vec<(u128, u128)> {
    let p = P as u128;
    let s = (p - u as u128) % p;
    let e = s + w - 1;
    if e < p { vec![(s, e)] } else { vec![(s, p - 1), (0, e - p)] }
}

/// Every (sigma, m), m < 2^qb, that passes form H for field z (solved).
fn solve_requant(z: u64, d: u64, rp: ReqParams) -> Vec<(u64, u64)> {
    let (h1, h2) = halves(d);
    let wdt = 1u128 << rp.dmb;
    let mut out = vec![];
    for sigma in [0u64, 1] {
        let sz = if sigma == 0 { z } else { sub_mod(0, z) };
        let ta = add_mod(sz, h1);
        let ub = sub_mod(h2, sz);
        for (a0, a1) in x_sub(ta, wdt) {
            for (b0, b1) in x_add(ub, wdt) {
                let (lo, hi) = (a0.max(b0), a1.min(b1));
                if lo > hi {
                    continue;
                }
                let m0 = lo.div_ceil(d as u128);
                let m1 = (hi / d as u128).min((1u128 << rp.qb) - 1);
                assert!(m1 < m0 + 64, "too many m for z={z} d={d}");
                for m in m0..=m1 {
                    out.push((sigma, m as u64));
                }
            }
        }
    }
    out
}

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (*s >> 1) % P
}

#[test]
fn requant_soundness_every_field_z() {
    let rp = ReqParams::V1;
    let mut seed = 7u64;
    let mut n_acc = 0u64;
    for &d in &DS {
        let di = d as i128;
        let (h1, h2) = ((di - 1) / 2, di / 2);
        let mut zs: Vec<u64> = (0..1500).map(|_| lcg(&mut seed)).collect();
        zs.extend([0, 1, 2, P - 1, P - 2, (P - 1) / 2, (P + 1) / 2, (P - 1) / 2 - 1, (P + 3) / 2]);
        for k in [0i128, 1, (1 << 31) - 1, 1 << 31] {
            for z in [k * di + h2, k * di + h2 + 1, k * di - h1, k * di - h1 - 1] {
                zs.push(to_field(z));
                zs.push(to_field(-z));
            }
        }
        for z in zs {
            let zc = centered(z);
            let q = requant_ref(zc, di);
            let m = q.unsigned_abs();
            let mut want: Vec<(u64, u64)> = vec![];
            if m < 1u128 << rp.qb {
                for sigma in [0u64, 1] {
                    let y = if sigma == 0 { zc } else { -zc };
                    let r = y - m as i128 * di;
                    if -h1 <= r && r <= h2 {
                        want.push((sigma, m as u64));
                    }
                }
                assert!(!want.is_empty(), "honest witness missing z={z} d={d}");
            }
            let got = solve_requant(z, d, rp);
            assert_eq!(got, want, "z={z} (centred {zc}) d={d}");
            for &(sigma, m) in &got {
                assert_eq!((1 - 2 * sigma as i128) * m as i128, q);
                let (a, b) = req_legs(z, d, sigma, m);
                let lo = |x: u64| x & ((1 << RT) - 1);
                let w = ReqWitness { sigma, m_lo: lo(m), m_hi: m >> RT, a_lo: lo(a), b_lo: lo(b) };
                assert_eq!(check_requant(z, d, &w, rp), Ok(q));
                n_acc += 1;
            }
        }
    }
    eprintln!("form H: {n_acc} accepted (sigma, m) pairs, every one equal to round_div");
}

#[test]
fn requant_wrap_mutant_is_not_unique() {
    // qb = 32 at dmb = 32 breaks the no-wrap check: 2 q pass for one z.
    let bad = ReqParams { dmb: 32, qb: 32 };
    let (z, d) = (1u64 << 63, 1u64 << 32);
    let got = solve_requant(z, d, bad);
    let qs: Vec<i128> = got.iter().map(|&(s, m)| (1 - 2 * s as i128) * m as i128).collect();
    assert!(qs.contains(&(1i128 << 31)), "{qs:?}");
    assert!(qs.iter().any(|&q| q < 0), "{qs:?}");
    // The real parameters: one q, the rounding of the centred z.
    let good = solve_requant(z, d, ReqParams::V1);
    let q = requant_ref(centered(z), d as i128);
    assert!(good.iter().all(|&(s, m)| (1 - 2 * s as i128) * m as i128 == q));
}

// The digit-prefix TabExp build against the per-entry chain (integer code: every feature set).
#[cfg(test)]
mod shared_digit_prefix_tests {

    use super::exp::*;
    use std::sync::OnceLock;

    const ND: usize = 6;

    fn lcg(s: &mut u64) -> u64 {
        *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        *s >> 11
    }

    /// The production attention shape's `TabExp`, built once.
    fn prod() -> &'static TabExp {
        static C: OnceLock<TabExp> = OnceLock::new();
        C.get_or_init(|| TabExp::build(&ExpTables::build(ExpCfg::attention(ND).unwrap()).unwrap()).unwrap())
    }

    /// A small config: `LB = 8`.
    fn small_cfg() -> ExpCfg {
        ExpCfg { digit_bits: 4, num_digits: 4, frac_bits: 4, out_frac_bits: 16 }
    }

    /// Every config the deployed tree builds (wide_exp.rs:512-517) plus a small one.
    fn configs() -> Vec<ExpCfg> {
        let mut v: Vec<ExpCfg> = [2, 4, 6, 8, 10, 12].iter().map(|&nd| ExpCfg::attention(nd).unwrap()).collect();
        for (db, n, f, o) in [(8, 8, 16, 30), (8, 4, 16, 30), (4, 8, 12, 30), (8, 8, 18, 20), (8, 4, 16, 40), (8, 8, 20, 48)] {
            v.push(ExpCfg { digit_bits: db, num_digits: n, frac_bits: f, out_frac_bits: o });
        }
        v.push(small_cfg());
        v
    }

    // --- the digit-prefix table builder against the per-entry chain ----------

    /// Does the prefix form cover these tables (every `T_j[0]` is `2^out`, no entry above it)?
    fn covered(t: &ExpTables) -> bool {
        let one = 1u64 << t.cfg.out_frac_bits;
        t.digits.iter().all(|d| d.first() == Some(&one)) && t.digits.iter().flatten().all(|&e| e <= one)
    }

    /// A table that differs from `chain` on a single entry is not equal.
    fn first_diff(a: &[u64], b: &[u64]) -> Option<usize> {
        if a.len() != b.len() {
            return Some(a.len().min(b.len()));
        }
        a.iter().zip(b).position(|(x, y)| x != y)
    }

    /// The per-entry reference table of `tables`, `chain(d)` for each `d < 2^lb`.
    fn by_chain(tables: &ExpTables) -> Vec<u64> {
        let lb = tables.live_bits().unwrap();
        (0..1u64 << lb).map(|d| tables.chain(d)).collect()
    }

    #[test]
    fn shared_digit_prefix_build_equals_the_per_entry_chain_production() {
        let tab = prod();
        let tables = ExpTables::build(tab.cfg).unwrap();
        assert_eq!(tab.t.len(), 1 << 25);
        // every one of the 2^25 entries, against `chain` written one entry at a time
        let mut bad = None;
        for lo in (0..1usize << 25).step_by(1 << 16) {
            let want: Vec<u64> = (lo as u64..(lo + (1 << 16)) as u64).map(|d| tables.chain(d)).collect();
            if let Some(i) = first_diff(&tab.t[lo..lo + (1 << 16)], &want) {
                bad = Some(lo + i);
                break;
            }
        }
        assert_eq!(bad, None, "first entry that differs from chain");
        // and against the build that never takes the prefix form
        let r = TabExp::build_by_chain(&tables).unwrap();
        assert_eq!((r.lb, r.cfg), (tab.lb, tab.cfg));
        assert_eq!(first_diff(&tab.t, &r.t), None, "build equals build_by_chain");
    }

    /// The control of the comparison above: the digits folded from the highest
    /// (a wrong order) give another table, and `first_diff` sees it.
    #[test]
    fn shared_digit_prefix_comparison_sees_a_wrong_digit_order() {
        let tab = prod();
        let tables = ExpTables::build(tab.cfg).unwrap();
        let (db, out) = (tables.cfg.digit_bits, tables.cfg.out_frac_bits);
        let high_first = |d: u64| -> u64 {
            let mut acc = 1u128 << out;
            for (j, t) in tables.digits.iter().enumerate().rev() {
                let sh = j as u32 * db;
                let dj = if sh >= 64 { 0 } else { (d >> sh) & ((1u64 << db) - 1) };
                acc = (acc * t[dj as usize] as u128) >> out;
            }
            acc as u64
        };
        let ds: Vec<u64> = (0..1u64 << 25).step_by(997).collect();
        let right: Vec<u64> = ds.iter().map(|&d| tables.chain(d)).collect();
        let wrong: Vec<u64> = ds.iter().map(|&d| high_first(d)).collect();
        assert!(first_diff(&right, &wrong).is_some(), "the wrong order must change some entry");
        let from_build: Vec<u64> = ds.iter().map(|&d| tab.t[d as usize]).collect();
        assert_eq!(first_diff(&from_build, &right), None);
        assert!(first_diff(&from_build, &wrong).is_some());
        // 1 changed entry is seen
        let mut one_off = tab.t.clone();
        one_off[(1 << 24) + 12345] ^= 1;
        assert_eq!(first_diff(&tab.t, &one_off), Some((1 << 24) + 12345));
    }

    /// Random digit tables, random digit widths and counts: the prefix form equals
    /// the per-entry chain. Four classes: every `T_j[0]` is `2^out` (the prefix
    /// form runs), 1 digit with another `T_j[0]`, every `T_j[0]` random, and an
    /// entry above `2^out` (the last 3 take the reference form).
    #[test]
    fn shared_digit_prefix_build_equals_the_per_entry_chain_random_tables() {
        let mut st = 0x5eed_7ab1u64;
        let mut classes = [0usize; 4];
        let mut prefix_form = 0usize;
        for case in 0..400 {
            let db = 1 + (lcg(&mut st) % 4) as u32; // 1..=4
            let nd = 1 + (lcg(&mut st) % (14 / db as u64).min(6)) as u32; // db nd <= 14: at most 2^14 entries
            let out = 4 + (lcg(&mut st) % 40) as u32;
            let one = 1u64 << out;
            let class = case % 4;
            let odd = (lcg(&mut st) % nd as u64) as usize;
            let mut digits: Vec<Vec<u64>> = Vec::new();
            for j in 0..nd as usize {
                let c = 1 + (lcg(&mut st) % (1u64 << db)) as usize; // nonzero prefix length
                let mut t: Vec<u64> = (0..1usize << db)
                    .map(|i| if i < c { 1 + lcg(&mut st) % one } else { 0 })
                    .collect();
                t[0] = match class {
                    0 => one,
                    1 if j == odd => 1 + lcg(&mut st) % (one - 1), // below 2^out
                    1 => one,
                    2 => 1 + lcg(&mut st) % one,
                    _ => one,
                };
                if class == 0 && c > 1 && lcg(&mut st) % 3 == 0 {
                    t[c - 1] = one; // the top entry at the bound
                }
                digits.push(t);
            }
            if class == 3 {
                // an entry above 2^out
                let j = odd;
                let k = digits[j].iter().position(|&e| e == 0).unwrap_or(0);
                digits[j][k] = one + 1 + lcg(&mut st) % 1000;
                if k > 0 && digits[j][..k].iter().any(|&e| e == 0) {
                    continue;
                }
            }
            let tables = ExpTables {
                cfg: ExpCfg { digit_bits: db, num_digits: nd, frac_bits: 8, out_frac_bits: out },
                digits,
            };
            let Ok(lb) = tables.live_bits() else { continue };
            let mine = TabExp::build(&tables).unwrap();
            assert_eq!(mine.lb, lb);
            let chain = by_chain(&tables);
            assert_eq!(first_diff(&mine.t, &chain), None, "case {case} class {class} db {db} nd {nd} out {out} lb {lb}");
            // the path taken: the prefix form runs exactly on the covered tables, and gives the chain table
            let shared = shared_table(&tables, lb);
            assert_eq!(shared.is_some(), covered(&tables), "case {case} class {class}: path");
            if let Some(sh) = shared {
                assert_eq!(first_diff(&sh, &chain), None, "case {case} class {class}: prefix form");
                prefix_form += 1;
            }
            classes[class] += 1;
        }
        assert!(classes.iter().all(|&n| n >= 60), "the 4 classes ran: {classes:?}");
        assert!(prefix_form >= classes[0], "the prefix form ran on every class 0 case: {prefix_form} of {}", classes[0]);
    }

    /// Every config the verifier can build, whatever its size (LB at most 25, so
    /// at most 2^25 entries): the attention config of every even head-dim
    /// exponent whose mask dominates, and the other configs of the tree. The
    /// prefix form equals the per-entry chain entry by entry, and the table the
    /// verifier would use for a config is the table of the first form.
    #[test]
    fn shared_digit_prefix_build_equals_the_per_entry_chain_other_configs() {
        let mut cfgs = configs();
        cfgs.extend((0..=16usize).step_by(2).filter_map(|nd| ExpCfg::attention(nd).ok()));
        let (mut ran, mut entries, mut max_lb, mut covered_cfgs) = (0usize, 0usize, 0u32, 0usize);
        for c in cfgs {
            let tables = ExpTables::build(c).unwrap();
            let Ok(lb) = tables.live_bits() else { continue };
            let mine = TabExp::build(&tables).unwrap();
            let chain = by_chain(&tables);
            assert_eq!(first_diff(&mine.t, &chain), None, "{c:?}");
            // the path: the prefix form covers every config of the tree, and gives the chain table
            let shared = shared_table(&tables, lb);
            assert_eq!(shared.is_some(), covered(&tables), "{c:?}: path");
            if let Some(sh) = shared {
                assert_eq!(first_diff(&sh, &chain), None, "{c:?}: prefix form");
                covered_cfgs += 1;
            }
            ran += 1;
            entries += mine.t.len();
            max_lb = max_lb.max(lb);
        }
        assert!(ran >= 8 && max_lb == 25 && entries > 1 << 25, "ran {ran} entries {entries} max_lb {max_lb}");
        assert_eq!(covered_cfgs, ran, "the prefix form covers every config the verifier builds");
    }

    /// Guard of the allocation (spec of `live_bits`): a table with LB 26 or more is refused by name
    /// before the table is allocated, whatever the digit tables hold.
    #[test]
    fn a_table_wider_than_2_pow_25_is_refused_by_name_before_the_allocation() {
        // 4 digits of 8 bits; digit 3 live for 3 values: sum (c_j - 1) 2^(8 j) has 26 bits
        let mut digits: Vec<Vec<u64>> = (0..4).map(|_| (0..256).map(|i| if i == 0 { 1 << 20 } else { 5 }).collect()).collect();
        digits[3] = (0..256).map(|i| match i { 0 => 1 << 20, 1 | 2 => 5, _ => 0 }).collect();
        let cfg = ExpCfg { digit_bits: 8, num_digits: 4, frac_bits: 21, out_frac_bits: 20 };
        let t = ExpTables { cfg, digits };
        assert_eq!(t.live_bits(), Err(ExpRefuse::TooWide), "LB 26 is refused");
        assert_eq!(TabExp::build(&t).err(), Some(ExpRefuse::TooWide), "build refuses before it allocates 2^26 words");
        // far past it: a crash (an allocation of 2^60 words) would show the bound moved after the allocation
        let mut wide = t.clone();
        wide.cfg = ExpCfg { digit_bits: 8, num_digits: 8, frac_bits: 21, out_frac_bits: 20 };
        wide.digits = (0..8).map(|_| (0..256).map(|i| if i == 0 { 1 << 20 } else { 5 }).collect()).collect();
        assert_eq!(wide.live_bits(), Err(ExpRefuse::TooWide), "LB 64 is refused");
        assert_eq!(TabExp::build(&wide).err(), Some(ExpRefuse::TooWide));
        // the bound is exact: LB 25 builds
        let mut ok = t.clone();
        ok.digits[3] = (0..256).map(|i| match i { 0 => 1 << 20, 1 => 5, _ => 0 }).collect();
        assert_eq!(ok.live_bits(), Ok(25));
        assert_eq!(TabExp::build(&ok).map(|x| x.t.len()), Ok(1 << 25));
    }
}
