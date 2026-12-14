//! I-021 (2611.29188): Binade-boundary asymmetric cast interval tests at
//! GF(p^3) (`Gl3`) for OCP E4M3 FP8 and BF16.
//!
//! At every normal binade boundary `c = 2^e` above the subnormal/FTZ floor,
//! the upper ULP is `u` while the lower-binade step is `u/2`. The exact
//! acceptance interval is asymmetric `[c - u/4, c + u/2]` (or `c + u/2 - 1`
//! under `TIE_AWAY`), NEVER the symmetric `[c - u/2, c + u/2]`. Every point
//! in `[c - u/2, c - u/4)` belongs to the lower binade and MUST be refused
//! when claimed as `c`. Positive controls prove both `Site::RangeIdentity` and
//! a planted symmetric-interval table bug `[c - u/2, c + u/2]` are caught.

use super::*;
use ark_ff::Zero;
use crate::fasr_next::cast_exact::LayerStmt;
use crate::fasr_next::mlph::MlpH;
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::site::{Site, mutate};
use zkml_verifier::fasr_next::{GRID_OCP448, TIE_EVEN, TYPE_FP8, ZERO_Z1};

fn ocp_fp8q(f: u32, saturable: u8) -> CastQuantizer {
    CastQuantizer {
        ty: TYPE_FP8,
        grid: GRID_OCP448,
        tie: TIE_EVEN,
        zero: ZERO_Z1,
        f,
        saturable,
    }
}

/// Companion option-(c) `mlp.h` instance required by STMT_V3 (OCP E4M3).
fn v3_mlph() -> (CastInst, CastWitness) {
    let m = MlpH::new(20, 8, 2, vec![12; 4]).expect("valid v3 MlpH");
    let h_an = m.h_an;
    let ci = CastInst::mlp_h_v3(0, NV, h_an, m);
    let mh = ci.mlph.as_ref().unwrap();
    let n = 1usize << ci.n();
    let c0 = code(&mh.subs[0], 0).expect("code for 0");
    let codes = (0..n).map(|x| mh.index(x, c0)).collect();
    let w = CastWitness {
        w: vec![B::zero(); n],
        codes,
        leg_codes: None,
    };
    (ci, w)
}

fn v3_cast_layer(c: CastInst, mh: CastInst) -> LayerStmt {
    LayerStmt {
        layer: 3,
        rt: rt_t(),
        policy: 0,
        casts: vec![c, mh],
        reqs: Vec::new(),
        exp: None,
        c2p: false,
        version: 3,
    }
}

fn bf16_layer(c: CastInst) -> LayerStmt {
    LayerStmt {
        layer: 3,
        rt: rt_t(),
        policy: 0,
        casts: vec![c],
        reqs: Vec::new(),
        exp: None,
        c2p: false,
        version: 2,
    }
}

/// I-021 (OCP E4M3 FP8): verify exact `[c - u/4, c + u/2]` binade boundaries
/// across all normal binades `e = 1..=15` (and saturable/non-saturable kinds),
/// full `Gl3` STMT_V3 prover/verifier refusal on `[c - u/2, c - u/4)`, and two
/// failing positive controls (RangeIdentity off + planted symmetric table).
#[test]
fn i021_ocp_e4m3_fp8_binade_asymmetric_interval_with_controls() {
    let nonsat = inst(cast_kind::NORMED, 0, ocp_fp8q(22, 0), WMODE_COMMITTED);
    let sat = inst(cast_kind::N1_WIDE, 1, ocp_fp8q(22, 1), WMODE_COMMITTED);
    let gate = inst(cast_kind::GATE, 2, ocp_fp8q(18, 1), WMODE_VIRTUAL);
    let (mh, mhw) = v3_mlph();

    // 1. Exhaustive table check on every binade boundary e = 1..=15.
    for ci in [&nonsat, &sat, &gate] {
        let tb = &ci.table;
        // Row 0x7F is NaN (EMPTY) on OCP E4M3 (GRID_OCP448).
        assert!(tb.rows[0x7F].is_empty() && tb.rows[0xFF].is_empty());
        for e in 1usize..=15 {
            let k = 8 * e;
            let row = tb.rows[k];
            let next = tb.rows[k + 1];
            let prev = tb.rows[k - 1];
            let c = row.val as i128;
            let u = (next.val as i128) - c;
            assert!(u > 0 && u % 8 == 0, "e={e}: u={u} divisible by 8");

            if e == 1 {
                // First normal binade meets equal subnormals: symmetric.
                assert_eq!(row.lo as i128, c - u / 2, "e=1 pos lo");
                assert_eq!(row.hi as i128, c + u / 2, "e=1 pos hi");
            } else {
                // Higher binades: lower step u/2 -> asymmetric [c-u/4, c+u/2].
                assert_eq!(row.lo as i128, c - u / 4, "e={e} pos lo = c - u/4");
                assert_eq!(row.hi as i128, c + u / 2, "e={e} pos hi = c + u/2");
                assert_eq!(prev.val as i128, c - u / 2, "e={e} prev val = c - u/2");
                assert_eq!(prev.hi as i128, c - u / 4 - 1, "e={e} prev hi");

                // Negative mirror: [-c - u/2, -c + u/4].
                let nrow = tb.rows[0x80 | k];
                assert_eq!(nrow.val as i128, -c, "e={e} neg val");
                assert_eq!(nrow.lo as i128, -c - u / 2, "e={e} neg lo");
                assert_eq!(nrow.hi as i128, -c + u / 4, "e={e} neg hi");
            }
        }
    }

    // 2. End-to-end Gl3 prover + verifier checks on binades e = 2, 7, 15.
    let st = v3_cast_layer(nonsat.clone(), mh.clone());
    let tb = &nonsat.table;
    let mut accepted = 0usize;
    let mut refused = 0usize;

    for e in [2usize, 7, 15] {
        let k = 8 * e;
        let c = tb.rows[k].val as i128;
        let u = (tb.rows[k + 1].val as i128) - c;

        // Honest endpoints in [c - u/4, c + u/2] + lower-half points as k-1.
        let lower_pts = [c - u / 4 - 1, c - 3 * u / 8, c - u / 2];
        let honest_ws = [
            c - u / 4,
            c,
            c + u / 2,
            -c + u / 4,
            -c,
            -c - u / 2,
            lower_pts[0],
            lower_pts[1],
            lower_pts[2],
            -lower_pts[0],
            -lower_pts[1],
            -lower_pts[2],
        ];
        let w_hon = wit(&nonsat, &honest_ws, &[]);
        assert_eq!(w_hon.codes[0], k);
        assert_eq!(w_hon.codes[2], k);
        assert_eq!(w_hon.codes[3], 0x80 | k);
        assert_eq!(w_hon.codes[5], 0x80 | k);
        for j in 0..3 {
            assert_eq!(w_hon.codes[6 + j], k - 1);
            assert_eq!(w_hon.codes[9 + j], 0x80 | (k - 1));
        }
        assert_eq!(
            run_g::<Gl3>(&st, &[w_hon, mhw.clone()], Cheat::default(), None),
            Ok(())
        );
        accepted += 1;

        // Lower-half [c - u/2, c - u/4): every point claimed as k MUST refuse.
        for (label, w_pos) in [
            ("c - u/4 - 1", lower_pts[0]),
            ("c - 3u/8", lower_pts[1]),
            ("c - u/2", lower_pts[2]),
        ] {
            assert_eq!(code(tb, w_pos), Some(k - 1), "e={e} {label} rounds to k-1");
            assert_eq!(
                run_g::<Gl3>(
                    &st,
                    &[wit(&nonsat, &[w_pos], &[(0, k)]), mhw.clone()],
                    Cheat::default(),
                    None,
                ),
                Err(Some(Site::RangeIdentity)),
                "e={e} {label} claimed as k must refuse"
            );
            refused += 1;
        }
        // Negative mirror in (-c + u/4, -c + u/2]: refuse as -k.
        assert_eq!(
            run_g::<Gl3>(
                &st,
                &[wit(&nonsat, &[-lower_pts[1]], &[(0, 0x80 | k)]), mhw.clone()],
                Cheat::default(),
                None,
            ),
            Err(Some(Site::RangeIdentity)),
            "e={e} neg c - 3u/8 claimed as -k must refuse"
        );
        refused += 1;
    }

    // Saturable site also enforces exact binade lower bound on e = 2.
    let st_sat = v3_cast_layer(sat.clone(), mh.clone());
    let k2 = 0x10usize;
    let c2 = sat.table.rows[k2].val as i128;
    let u2 = (sat.table.rows[k2 + 1].val as i128) - c2;
    assert_eq!(
        run_g::<Gl3>(
            &st_sat,
            &[wit(&sat, &[c2 - 3 * u2 / 8], &[(0, k2)]), mhw.clone()],
            Cheat::default(),
            None,
        ),
        Err(Some(Site::RangeIdentity)),
        "saturable FP8 binade forgery must refuse"
    );
    refused += 1;

    // Non-saturable OCP top 0x7E (448): refuse (448 << 22) + 1 and NaN 0x7F.
    let t448 = 448i128 << 22;
    assert_eq!(
        run_g::<Gl3>(&st, &[wit(&nonsat, &[t448], &[]), mhw.clone()], Cheat::default(), None),
        Ok(())
    );
    assert_eq!(
        run_g::<Gl3>(
            &st,
            &[wit(&nonsat, &[t448 + 1], &[(0, 0x7E)]), mhw.clone()],
            Cheat::default(),
            None,
        ),
        Err(Some(Site::RangeIdentity)),
    );
    assert_eq!(
        run_g::<Gl3>(
            &st,
            &[wit(&nonsat, &[t448], &[(0, 0x7F)]), mhw.clone()],
            Cheat::default(),
            None,
        ),
        Err(Some(Site::RangeIdentity)),
    );
    refused += 2;

    // 3. Control A: disabling Site::RangeIdentity lets [c - u/2, c - u/4) pass.
    let k7 = 8 * 7usize;
    let c7 = tb.rows[k7].val as i128;
    let u7 = (tb.rows[k7 + 1].val as i128) - c7;
    {
        let _g = mutate(Site::RangeIdentity);
        assert_eq!(
            run_g::<Gl3>(
                &st,
                &[wit(&nonsat, &[c7 - 3 * u7 / 8], &[(0, k7)]), mhw.clone()],
                Cheat::default(),
                None,
            ),
            Ok(()),
            "CONTROL A: RangeIdentity off must accept lower-half binade forgery"
        );
    }

    // 4. Control B: planted buggy symmetric table [c - u/2, c + u/2] overlaps
    // k7-1 and accepts all 3 lower-binade values as k7 with all checks active!
    let mut buggy = nonsat.clone();
    buggy.table.rows[k7].lo = (c7 - u7 / 2) as i64;
    let bad_fp8 = [c7 - u7 / 4 - 1, c7 - 3 * u7 / 8, c7 - u7 / 2];
    for w_bad in bad_fp8 {
        assert_eq!(
            buggy.table.codes_of(w_bad),
            vec![k7 - 1, k7],
            "CONTROL B: symmetric table overlaps k7-1 and k7 at {w_bad}"
        );
    }
    let st_buggy = v3_cast_layer(buggy, mh);
    assert_eq!(
        run_g::<Gl3>(
            &st_buggy,
            &[wit(&nonsat, &bad_fp8, &[(0, k7), (1, k7), (2, k7)]), mhw.clone()],
            Cheat::default(),
            None,
        ),
        Ok(()),
        "CONTROL B: symmetric [c - u/2, c + u/2] table wrongly accepts lower binade"
    );
    println!(
        "I021_FP8_BINADE_PASS accepted={accepted} refused={refused} controls=2/2"
    );
}

/// I-021 (BF16): verify exact `[c - u/4, c + u/2 - 1]` (`TIE_AWAY`) binade
/// boundaries across all live binades `e = 114..=165` plus `e = 113` FTZ edge,
/// full `Gl3` prover/verifier refusal on `[c - u/2, c - u/4)`, and two
/// failing positive controls (RangeIdentity off + planted symmetric table).
#[test]
fn i021_bf16_binade_asymmetric_interval_with_controls() {
    let x3 = inst(cast_kind::X3, 0, bf16q(22), WMODE_VIRTUAL);
    let x2 = inst(cast_kind::X2, 1, bf16q(22), WMODE_VIRTUAL);
    let mlp_out = inst(cast_kind::MLP_OUT, 2, bf16q(22), WMODE_VIRTUAL);

    // 1. Exhaustive table check on e = 113 (FTZ) and e = 114..=165.
    for ci in [&x3, &x2, &mlp_out] {
        let tb = &ci.table;
        // e = 113 FTZ edge (0x3880): val = 2^(22-14) = 256, lo = 256.
        let r113 = tb.rows[113 << 7];
        assert_eq!(r113.val, 256);
        assert_eq!(r113.lo, 256);
        assert_eq!(tb.rows[0].hi, 255);

        for e in 114usize..=165 {
            let k = e << 7;
            let row = tb.rows[k];
            let next = tb.rows[k + 1];
            let prev = tb.rows[((e - 1) << 7) | 127];
            let c = row.val as i128;
            let u = (next.val as i128) - c;
            assert!(u >= 4 && u % 4 == 0, "bf16 e={e}: u={u} divisible by 4");
            // Exact asymmetric lower bound c - u/4, TIE_AWAY upper c + u/2 - 1.
            assert_eq!(row.lo as i128, c - u / 4, "bf16 e={e} pos lo");
            assert_eq!(row.hi as i128, c + u / 2 - 1, "bf16 e={e} pos hi");
            assert_eq!(prev.val as i128, c - u / 2, "bf16 e={e} prev val");
            assert_eq!(prev.hi as i128, c - u / 4 - 1, "bf16 e={e} prev hi");

            let nrow = tb.rows[0x8000 | k];
            assert_eq!(nrow.lo as i128, -c - u / 2 + 1, "bf16 e={e} neg lo");
            assert_eq!(nrow.hi as i128, -c + u / 4, "bf16 e={e} neg hi");
        }
    }

    // 2. End-to-end Gl3 prover + verifier checks on e = 114, 127, 135.
    let st = bf16_layer(x3.clone());
    let tb = &x3.table;
    let mut accepted = 0usize;
    let mut refused = 0usize;

    // FTZ edge e = 113 (0x3880): 256 accepts, 255 refuses as 0x3880.
    assert_eq!(run_g::<Gl3>(&st, &[wit(&x3, &[256, 255], &[])], Cheat::default(), None), Ok(()));
    assert_eq!(
        run_g::<Gl3>(&st, &[wit(&x3, &[255], &[(0, 113 << 7)])], Cheat::default(), None),
        Err(Some(Site::RangeIdentity)),
    );
    accepted += 1;
    refused += 1;

    for e in [114usize, 127, 135] {
        let k = e << 7;
        let prev_k = ((e - 1) << 7) | 127;
        let c = tb.rows[k].val as i128;
        let u = (tb.rows[k + 1].val as i128) - c;

        // Honest endpoints in [c - u/4, c + u/2 - 1] + lower-half as prev_k.
        let lower_pts = if u >= 8 {
            vec![c - u / 4 - 1, c - 3 * u / 8, c - u / 2]
        } else {
            vec![c - u / 4 - 1, c - u / 2]
        };
        let mut honest_ws = vec![c - u / 4, c, c + u / 2 - 1, -c + u / 4, -c, -c - u / 2 + 1];
        for &wp in &lower_pts {
            honest_ws.push(wp);
            honest_ws.push(-wp);
        }
        let w_hon = wit(&x3, &honest_ws, &[]);
        assert_eq!(w_hon.codes[0], k);
        assert_eq!(w_hon.codes[2], k);
        assert_eq!(w_hon.codes[3], 0x8000 | k);
        for j in 0..lower_pts.len() {
            assert_eq!(w_hon.codes[6 + 2 * j], prev_k);
            assert_eq!(w_hon.codes[6 + 2 * j + 1], 0x8000 | prev_k);
        }
        assert_eq!(run_g::<Gl3>(&st, &[w_hon], Cheat::default(), None), Ok(()));
        accepted += 1;

        // Upper tie c + u/2 rounds AWAY to k + 1 (refuses as k).
        assert_eq!(code(tb, c + u / 2), Some(k + 1));
        assert_eq!(
            run_g::<Gl3>(&st, &[wit(&x3, &[c + u / 2], &[(0, k)])], Cheat::default(), None),
            Err(Some(Site::RangeIdentity)),
        );
        refused += 1;

        // Lower-half [c - u/2, c - u/4): every point claimed as k MUST refuse.
        for &w_pos in &lower_pts {
            assert_eq!(code(tb, w_pos), Some(prev_k));
            assert_eq!(
                run_g::<Gl3>(&st, &[wit(&x3, &[w_pos], &[(0, k)])], Cheat::default(), None),
                Err(Some(Site::RangeIdentity)),
            );
            refused += 1;
        }
        // Negative mirror in (-c + u/4, -c + u/2]: refuse as -k.
        assert_eq!(
            run_g::<Gl3>(
                &st,
                &[wit(&x3, &[-lower_pts[0]], &[(0, 0x8000 | k)])],
                Cheat::default(),
                None,
            ),
            Err(Some(Site::RangeIdentity)),
        );
        refused += 1;
    }

    // 3. Control A: RangeIdentity off lets lower-half binade forgery pass.
    let k127 = 127usize << 7;
    let c127 = tb.rows[k127].val as i128;
    let u127 = (tb.rows[k127 + 1].val as i128) - c127;
    {
        let _g = mutate(Site::RangeIdentity);
        assert_eq!(
            run_g::<Gl3>(
                &st,
                &[wit(&x3, &[c127 - 3 * u127 / 8], &[(0, k127)])],
                Cheat::default(),
                None,
            ),
            Ok(()),
            "CONTROL A: RangeIdentity off must accept BF16 lower-half forgery"
        );
    }

    // 4. Control B: planted buggy symmetric table [c - u/2, c + u/2 - 1]
    // overlaps prev_k and accepts all 3 lower-binade values as 1.0 (0x3F80)!
    let mut buggy = x3.clone();
    buggy.table.rows[k127].lo = (c127 - u127 / 2) as i64;
    let prev127 = (126usize << 7) | 127;
    let bad_bf16 = [c127 - u127 / 4 - 1, c127 - 3 * u127 / 8, c127 - u127 / 2];
    for w_bad in bad_bf16 {
        assert_eq!(
            buggy.table.codes_of(w_bad),
            vec![prev127, k127],
            "CONTROL B: symmetric BF16 table overlaps prev127 and k127 at {w_bad}"
        );
    }
    let st_buggy = bf16_layer(buggy);
    assert_eq!(
        run_g::<Gl3>(
            &st_buggy,
            &[wit(&x3, &bad_bf16, &[(0, k127), (1, k127), (2, k127)])],
            Cheat::default(),
            None,
        ),
        Ok(()),
        "CONTROL B: symmetric BF16 table wrongly accepts lower binade as 0x3F80"
    );
    println!(
        "I021_BF16_BINADE_PASS accepted={accepted} refused={refused} controls=2/2"
    );
}
