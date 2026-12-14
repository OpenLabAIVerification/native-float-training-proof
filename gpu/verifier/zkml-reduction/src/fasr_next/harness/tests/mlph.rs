//! Option (c) at `mlp.h`, statement version 3 (spec v1.3.5 10.18 (c0)-(c11),
//! 1.3 rows 11 and 14): honest accepts at the frac edges; the named `f`
//! domain refusals; rule L6' against the RED-L6 forgery; T-5 per sub-table
//! against the RED-W1 field-wrap forgery; the `SEG` binding. Each forgery
//! asserts its site, has an honest twin and a kill, at k = 2 and k = 3.
//!
//! The prover side of option (c) does not exist yet (lane C3): every proof
//! here comes from this harness's test-only prover, honest or forging. Each
//! run is composed: the C6 claim on `w` meets its producer at once
//! (`run_full`); the `h` exhibit join is a port argument outside the slice,
//! so each forgery checks its own exhibits (`opf(m_b) = f_b`) in the test.

use super::*;
use crate::fasr_next::field::{gl3::Gl3, lift_centred};
use crate::fasr_next::mlph::MlpH;
use crate::fasr_next::site::set_no_seg;

/// In-block index bits: blocks of 128 cells (`operand_block`).
const NC: u32 = 7;
/// 2 blocks of 128.
const NV8: u32 = 8;
/// `(lf.silu, lf.up)` with `h_an = 37` (the measured `h_frac`).
const LF37: (u32, u32) = (20, 8);
/// `(lf.silu, lf.up)` with `h_an = 30` (RSND's F4 instance).
const LF30: (u32, u32) = (13, 8);

fn verdict(r: &Result<(), Option<Site>>) -> String {
    match r {
        Ok(()) => "ACCEPTED".into(),
        Err(s) => format!("REJECTED at {s:?}"),
    }
}

/// `2^e` in GF(p).
fn p2b(e: i64) -> B {
    use ark_ff::Field;
    let t = B::from(2u64).pow([e.unsigned_abs()]);
    if e >= 0 { t } else { t.inverse().unwrap() }
}

/// `operand_frac` at sat 448: the least `f` with `m <= 448 2^f`.
fn opf(m: u128) -> u32 {
    let mut f = 0;
    while m > 448u128 << f {
        f += 1;
    }
    f
}

/// `n`-variable cells: block `b` starts with `blocks[b]`, then zeros.
fn cells(n: u32, blocks: Vec<Vec<i128>>) -> Vec<i128> {
    let bs = 1usize << NC;
    let mut v = vec![0i128; 1 << n];
    for (b, vals) in blocks.iter().enumerate() {
        v[b * bs..b * bs + vals.len()].copy_from_slice(vals);
    }
    v
}

/// `w = W 2^(d - a)` in GF(p): `W` the integers at the analytic frac `a`.
fn w_at(ws: &[i128], a: u32, d: u32) -> Vec<B> {
    let s = p2b(d as i64 - a as i64);
    ws.iter().map(|&v| embed_i128(v) * s).collect()
}

/// The block fracs a prover reads off `w`: `opf` of each block's largest
/// lift (the honest `hfracs` when `w` is the honest one).
fn fracs_of(w: &[B]) -> Vec<u32> {
    w.chunks(1 << NC)
        .map(|b| opf(b.iter().map(|&v| lift_centred(v).unsigned_abs()).max().unwrap()))
        .collect()
}

/// Every block has an exhibit cell with `|lift| < 2^62` and `opf = f_b`
/// (the port's exhibit check; its join ties the cell to `h`).
fn exhibits_ok(w: &[B], hf: &[u32]) -> bool {
    w.chunks(1 << NC).zip(hf).all(|(b, &f)| {
        b.iter().any(|&v| {
            let m = lift_centred(v).unsigned_abs();
            m < 1u128 << 62 && opf(m) == f
        })
    })
}

/// The option (c) instance: `d` the declared `h_frac`, `hf` the `hfracs`.
fn hinst(n: u32, lf: (u32, u32), d: u32, hf: Vec<u32>) -> CastInst {
    CastInst::mlp_h_v3(0, n, d, MlpH::new(lf.0, lf.1, NC, hf).unwrap())
}

/// Witness from field `w`: each cell's code in its block's sub-table (a
/// forger with no fiber takes `+max`, 0x7E), `I = 256 j_b + c`; `forge`
/// sets `(cell, I)`.
fn hwit(i: &CastInst, w: &[B], forge: &[(usize, usize)]) -> CastWitness {
    let m = i.mlph.as_ref().unwrap();
    let mut codes: Vec<usize> = w
        .iter()
        .enumerate()
        .map(|(x, &v)| {
            let sub = &m.subs[m.jb[m.block_of(x)] as usize];
            m.index(x, code(sub, lift_centred(v)).unwrap_or(0x7E))
        })
        .collect();
    for &(x, ix) in forge {
        codes[x] = ix;
    }
    CastWitness {
        w: w.to_vec(),
        codes,
        leg_codes: None,
    }
}

/// The real operand per cell, as `VAL 2^-d` scaled by `2^(a_max)`: equal
/// vectors mean the same down-GEMM operand (spec 10.18 (c7)).
fn operand(i: &CastInst, wt: &CastWitness) -> Vec<i128> {
    let d = i.p.wide_frac;
    wt.codes
        .iter()
        .map(|&ix| (i.table.rows[ix].val as i128) << (60 - d.min(60)))
        .collect()
}

/// An honest option (c) layer from integers at `a`: `hfracs` from `opf`.
fn honest(n: u32, lf: (u32, u32), ws: &[i128]) -> (LayerStmt, Vec<CastWitness>) {
    let a = lf.0 + 9 + lf.1;
    let w = w_at(ws, a, a);
    let i = hinst(n, lf, a, fracs_of(&w));
    let wt = hwit(&i, &w, &[]);
    (layer(vec![i]), vec![wt])
}

/// Block values with maximum `448 2^f` and the edges of its sub-table.
fn edge_block(f: u32) -> Vec<i128> {
    let t = 448i128 << f;
    let s = 1i128 << (f - 10);
    vec![t, -t, 432 << f, -(432 << f), s, -s, s + 1, 3 * s, -1, 1, 5, 0, 7 << (f - 3)]
}

fn accept_at<C: ChallengeField>(st: &LayerStmt, w: &[CastWitness]) -> Result<(), Option<Site>> {
    run_g::<C>(st, w, Cheat::default(), None)
}

/// The frac-edge cases of option (c): 12 `f_b next to 21`, F = 10, F = 53 and the
/// measured range. Each has 1 test per field below.
fn frac_edge_cases() -> Vec<(String, Vec<u32>)> {
    let mut cases: Vec<(String, Vec<u32>)> = (10..=21).map(|f| (format!("f_b {f} next to 21"), vec![f, 21])).collect();
    cases.push(("F = 10 (both blocks at 10)".into(), vec![10, 10]));
    cases.push(("F = 53 (blocks 10 and 53, spread 43)".into(), vec![10, 53]));
    cases.push(("blocks 38 and 25 (the measured range)".into(), vec![38, 25]));
    cases
}

const FRAC_EDGE_CASES: usize = 15;

/// Honest option (c) layer of case `i` at field `C`: accepted.
fn option_c_honest_at_edge<C: ChallengeField>(i: usize) {
    let cases = frac_edge_cases();
    assert_eq!(cases.len(), FRAC_EDGE_CASES, "every frac-edge case has its tests");
    let (name, fr) = &cases[i];
    let (b0, b1) = (edge_block(fr[0]), edge_block(fr[1]));
    let ws = cells(NV8, vec![b0, b1]);
    let (st, w) = honest(NV8, LF37, &ws);
    assert_eq!(st.casts[0].mlph.as_ref().unwrap().hfracs, *fr, "{name}");
    let r = accept_at::<C>(&st, &w);
    println!("HONEST mlp.h option (c) {name} (k = {}): {}", C::DEGREE, verdict(&r));
    assert_eq!(r, Ok(()), "{name}");
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_00_k3() {
    option_c_honest_at_edge::<Gl3>(0);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_00_k2() {
    option_c_honest_at_edge::<E>(0);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_01_k3() {
    option_c_honest_at_edge::<Gl3>(1);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_01_k2() {
    option_c_honest_at_edge::<E>(1);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_02_k3() {
    option_c_honest_at_edge::<Gl3>(2);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_02_k2() {
    option_c_honest_at_edge::<E>(2);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_03_k3() {
    option_c_honest_at_edge::<Gl3>(3);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_03_k2() {
    option_c_honest_at_edge::<E>(3);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_04_k3() {
    option_c_honest_at_edge::<Gl3>(4);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_04_k2() {
    option_c_honest_at_edge::<E>(4);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_05_k3() {
    option_c_honest_at_edge::<Gl3>(5);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_05_k2() {
    option_c_honest_at_edge::<E>(5);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_06_k3() {
    option_c_honest_at_edge::<Gl3>(6);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_06_k2() {
    option_c_honest_at_edge::<E>(6);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_07_k3() {
    option_c_honest_at_edge::<Gl3>(7);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_07_k2() {
    option_c_honest_at_edge::<E>(7);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_08_k3() {
    option_c_honest_at_edge::<Gl3>(8);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_08_k2() {
    option_c_honest_at_edge::<E>(8);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_09_k3() {
    option_c_honest_at_edge::<Gl3>(9);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_09_k2() {
    option_c_honest_at_edge::<E>(9);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_10_k3() {
    option_c_honest_at_edge::<Gl3>(10);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_10_k2() {
    option_c_honest_at_edge::<E>(10);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_11_k3() {
    option_c_honest_at_edge::<Gl3>(11);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_11_k2() {
    option_c_honest_at_edge::<E>(11);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_12_k3() {
    option_c_honest_at_edge::<Gl3>(12);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_12_k2() {
    option_c_honest_at_edge::<E>(12);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_13_k3() {
    option_c_honest_at_edge::<Gl3>(13);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_13_k2() {
    option_c_honest_at_edge::<E>(13);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_14_k3() {
    option_c_honest_at_edge::<Gl3>(14);
}

#[test]
fn option_c_honest_layer_accepts_at_frac_edge_14_k2() {
    option_c_honest_at_edge::<E>(14);
}

#[test]
fn option_c_shares_the_depth_16_family_with_bf16_at_version_3() {
    let ocp = CastQuantizer {
        ty: TYPE_FP8,
        grid: GRID_OCP448,
        tie: TIE_EVEN,
        zero: ZERO_Z1,
        f: 22,
        saturable: 1,
    };
    let n1 = inst_n(cast_kind::N1_WIDE, 0, ocp, WMODE_COMMITTED, NV8);
    let x3 = inst_n(cast_kind::X3, 0, bf16q(22), WMODE_VIRTUAL, NV8);
    let (b0, b1) = (edge_block(38), edge_block(14));
    let w = w_at(&cells(NV8, vec![b0, b1]), 37, 37);
    let h = hinst(NV8, LF37, 37, fracs_of(&w));
    let ws = vec![
        wit(&n1, &[5, -9, 1 << 33, 448 << 22], &[]),
        hwit(&h, &w, &[]),
        wit(&x3, &[65_535, -1, 1 << 40], &[]),
    ];
    let st = layer(vec![n1, h, x3]);
    assert_eq!(st.stmt_version(), 3);
    assert_eq!(st.families(), vec![TYPE_FP8, TYPE_BF16]);
    assert_eq!(st.family(TYPE_BF16), vec![1, 2], "mlp.h in table order with bf16");
    for (k, r) in [(2, accept_at::<E>(&st, &ws)), (3, accept_at::<Gl3>(&st, &ws))] {
        println!("HONEST mlp.h option (c) with fp8 OCP and bf16 at version 3 (k = {k}): {}", verdict(&r));
        assert_eq!(r, Ok(()));
    }
    // A version-2 instance in a version-3 layer: refused before any challenge.
    for (name, c) in [("PIERRE480 n1_wide", sat22()), ("pre-shift mlp.h", nonsat22())] {
        let mut st2 = layer(vec![st.casts[1].clone()]);
        st2.casts.push(inst_n(c.p.kind, 1, c.p.q, c.p.w_mode, NV8));
        let t = tb2!(one => {
            let st2 = st2.clone();
            move |_, _, s: &mut LayerStmt| *s = st2.clone()
        });
        let hw = vec![ws[1].clone()];
        let r = forgery_t2(&format!("version 3 layer with a {name} instance"), &layer(vec![st.casts[1].clone()]), &hw, &[], &t);
        assert_eq!(r, Err(Some(Site::StmtVerForm)), "{name}");
    }
}

/// Verify `vst` against already-proved `(p2, p3)` of `st` (honest + kill reuse).
fn screen_class_proved(
    name: &str,
    p2: &mut FullProved<'_, E>,
    p3: &mut FullProved<'_, Gl3>,
    vst: &LayerStmt,
    site: Site,
) -> bool {
    let t = tb2!(one => {
        let v = vst.clone();
        move |_, _, s: &mut LayerStmt| *s = v.clone()
    });
    let r = forgery_t2_proved(&format!("{name} (expected: {site:?})"), p2, p3, &t);
    let mut ok = r == Err(Some(site));
    // The named site off: the next defence still refuses before any challenge.
    for k in [2, 3] {
        let _off = mutate(site);
        let kr = if k == 2 {
            p2.verify(Some(&*t.0)).0
        } else {
            p3.verify(Some(&*t.1)).0
        };
        println!(
            "KILL {name} (k = {k}), {site:?} off: {} (2nd defence: the other f check, or no sub-table outside [10, 53])",
            verdict(&kr).replace("REJECTED", "refused")
        );
        ok &= matches!(kr, Err(Some(s)) if s != site);
    }
    ok
}

/// Prove `st`, verify `vst` (a statement the prover's P2 absorbed as `st`).
fn screen_class(name: &str, st: &LayerStmt, w: &[CastWitness], vst: &LayerStmt, site: Site) -> bool {
    let mut p2 = run_full_prove::<E>(st, w, &[], Cheat::default());
    let mut p3 = run_full_prove::<Gl3>(st, w, &[], Cheat::default());
    screen_class_proved(name, &mut p2, &mut p3, vst, site)
}

#[test]
fn option_c_refuses_fracs_outside_the_domain_by_name_before_any_challenge() {
    let ws = cells(NV8, vec![edge_block(10), edge_block(21)]);
    let (st, w) = honest(NV8, LF37, &ws);
    let with = |hf: Vec<u32>| layer(vec![hinst(NV8, LF37, 37, hf)]);
    let mut p2 = run_full_prove::<E>(&st, &w, &[], Cheat::default());
    let mut p3 = run_full_prove::<Gl3>(&st, &w, &[], Cheat::default());
    let mut ok = true;
    ok &= screen_class_proved("mlp.h block frac 9 next to 21", &mut p2, &mut p3, &with(vec![9, 21]), Site::MlpHBlockFrac);
    ok &= screen_class_proved("mlp.h F = 9 (blocks 9, 9)", &mut p2, &mut p3, &with(vec![9, 9]), Site::MlpHFracF);
    ok &= screen_class_proved("mlp.h F = 54 (blocks 10, 54)", &mut p2, &mut p3, &with(vec![10, 54]), Site::MlpHFracF);
    // The cast frac is F of the hfracs, never another value.
    let mut bad = with(vec![10, 21]);
    bad.casts[0].p.q.f = 22;
    let t = tb2!(one => {
        let v = bad.clone();
        move |_, _, s: &mut LayerStmt| *s = v.clone()
    });
    ok &= forgery_t2_proved("mlp.h cast frac 22, F = 21 (expected: Statement)", &mut p2, &mut p3, &t) == Err(Some(Site::Statement));
    drop((p2, p3));
    // An honest layer with an all-zero block (true hfracs (20, 0)): the
    // declared completeness limit. The proof is made at (20, 10).
    let ws0 = cells(NV8, vec![edge_block(20), vec![]]);
    let (st0, w0) = {
        let w = w_at(&ws0, 37, 37);
        assert_eq!(fracs_of(&w), vec![20, 0]);
        let i = hinst(NV8, LF37, 37, vec![20, 10]);
        let wt = hwit(&i, &w, &[]);
        (layer(vec![i]), vec![wt])
    };
    ok &= screen_class("mlp.h honest all-zero block, f_b (20, 0)", &st0, &w0, &with(vec![20, 0]), Site::MlpHBlockFrac);
    assert!(ok);
}

/// A forgery at field `C` refused at `site`, then its kill (site off).
fn class<C: ChallengeField>(name: &str, st: &LayerStmt, w: &[CastWitness], cheat: Cheat, site: Site) -> bool {
    let k = C::DEGREE;
    let mut fp = run_full_prove::<C>(st, w, &[], cheat);
    let r = fp.verify(None).0;
    let ok = r == Err(Some(site));
    println!(
        "FORGERY {name} (k = {k}): {} (expected: {site:?}){}",
        verdict(&r),
        if ok { "" } else { " WRONG SITE" }
    );
    let kr = {
        let _off = mutate(site);
        fp.verify(None).0
    };
    let okk = kr == Ok(());
    println!(
        "KILL {name} (k = {k}), {site:?} off: {} [{}]",
        if okk { "the layer accepts (the only defence)" } else { "UNEXPECTED" },
        verdict(&kr).replace("REJECTED", "refused")
    );
    ok && okk
}

fn class2(name: &str, st: &LayerStmt, w: &[CastWitness], cheat: Cheat, site: Site) -> bool {
    class::<E>(name, st, w, cheat, site) & class::<Gl3>(name, st, w, cheat, site)
}

/// The cheat of a RED-L6 instance: declared frac `d`, its `hfracs` read off
/// `w = W 2^(d - a)` in GF(p) (lifts), exhibits checked.
fn red_l6(ws: &[i128], lf: (u32, u32), d: u32) -> (LayerStmt, Vec<CastWitness>) {
    let a = lf.0 + 9 + lf.1;
    let w = w_at(ws, a, d);
    let hf = fracs_of(&w);
    assert!(hf.iter().all(|f| (10..=53).contains(f)), "cheat fracs {hf:?}");
    assert!(exhibits_ok(&w, &hf), "the cheat's exhibits pass opf");
    let i = hinst(NV8, lf, d, hf);
    let wt = hwit(&i, &w, &[]);
    (layer(vec![i]), vec![wt])
}

/// RED-L6 units (1 of the 4 tests below each): 0 F4, 1 F4', 2 and 3 the
/// row moved at `h_frac` 36 and 38 (the honest twin runs with unit 2).
const RED_L6_UNITS: usize = 4;

fn option_c_rule_l6(unit: usize) {
    let want = |u: usize| u == unit;
    assert!(unit < RED_L6_UNITS);
    let mut ok = true;
    // RSND p_l6.txt 5.4 (F4): 2 blocks at analytic frac 30, cheat d = 20.
    // In GF(p) block 1's cells 1, 3 become 2^-10, 3 2^-10 (lifts about
    // -2^54, -3 2^54), so f_b = (10, 47): every f_b in [10, 53].
    let f4 = cells(NV8, vec![vec![469_762_048, 3 << 10, 0, 5 << 10], vec![1024, 1, 3, 0]]);
    if want(0) {
        let (stc, wc) = red_l6(&f4, LF30, 20);
        assert_eq!(stc.casts[0].mlph.as_ref().unwrap().hfracs, vec![10, 47]);
        ok &= class2("mlp.h RED-L6 F4 (RSND), h_frac 20 for 30, f_b (10, 47)", &stc, &wc, Cheat::default(), Site::MlpHRow);
        // F4 itself has no honest proof under (c2): honest f_b = (20, 2). The
        // proof is made at (20, 10); the verifier reads the true hfracs.
        let w4 = w_at(&f4, 30, 30);
        assert_eq!(fracs_of(&w4), vec![20, 2]);
        let i4 = hinst(NV8, LF30, 30, vec![20, 10]);
        let w4t = vec![hwit(&i4, &w4, &[])];
        let v4 = layer(vec![hinst(NV8, LF30, 30, vec![20, 2])]);
        ok &= screen_class("mlp.h F4 honest h_frac 30, f_b (20, 2)", &layer(vec![i4]), &w4t, &v4, Site::MlpHBlockFrac);
    }
    if want(1) {
        // F4' (block 1's 1024 -> 448 2^10): an honest twin exists, f_b (20, 10).
        let f4p = cells(NV8, vec![vec![469_762_048, 3 << 10, 0, 5 << 10], vec![448 << 10, 1, 3, 0]]);
        let (sth, wh) = honest(NV8, LF30, &f4p);
        for (k, r) in [(2, accept_at::<E>(&sth, &wh)), (3, accept_at::<Gl3>(&sth, &wh))] {
            println!("HONEST mlp.h F4' h_frac 30, f_b (20, 10) (k = {k}): {}", verdict(&r));
            ok &= r == Ok(());
        }
        let (stc, wc) = red_l6(&f4p, LF30, 20);
        assert_eq!(stc.casts[0].mlph.as_ref().unwrap().hfracs, vec![10, 47]);
        // The forward moves: block 1 cell 1 is +0 honestly, about -128 2^-47 x
        // 2^37 under the cheat.
        let (oh, oc) = (operand(&sth.casts[0], &wh[0]), operand(&stc.casts[0], &wc[0]));
        let moved = oh.iter().zip(&oc).filter(|(a, b)| a != b).count();
        println!("NOTE mlp.h F4' cheat moves the down operand at {moved} cells");
        ok &= moved > 0;
        ok &= class2("mlp.h RED-L6 F4', h_frac 20 for 30, f_b (10, 47)", &stc, &wc, Cheat::default(), Site::MlpHRow);
    }
    // The row moved by +1 and -1 (spec 10.18 Tests (2)): an even W keeps
    // every cell an integer, so only the row refuses.
    let ev = cells(NV8, vec![vec![448 << 38, 2, -4, 0], vec![448 << 20, 6, 0]]);
    if want(2) {
        let (sth, wh) = honest(NV8, LF37, &ev);
        for (k, r) in [(2, accept_at::<E>(&sth, &wh)), (3, accept_at::<Gl3>(&sth, &wh))] {
            println!("HONEST mlp.h row data at h_an 37 (k = {k}): {}", verdict(&r));
            ok &= r == Ok(());
        }
    }
    for (u, d) in [(2, 36), (3, 38)] {
        if !want(u) {
            continue;
        }
        let a = 37;
        let w = w_at(&ev, a, d);
        let i = hinst(NV8, LF37, d, fracs_of(&w));
        let st = layer(vec![i]);
        let wt = vec![hwit(&st.casts[0], &w, &[])];
        ok &= class2(&format!("mlp.h row h_frac {d} for h_an 37"), &st, &wt, Cheat::default(), Site::MlpHRow);
    }
    assert!(ok);
}

#[test]
fn option_c_rule_l6_refuses_the_red_l6_forgery_f4() {
    option_c_rule_l6(0);
}

#[test]
fn option_c_rule_l6_refuses_the_red_l6_forgery_f4_prime() {
    option_c_rule_l6(1);
}

#[test]
fn option_c_rule_l6_refuses_the_moved_row_at_h_frac_36() {
    option_c_rule_l6(2);
}

#[test]
fn option_c_rule_l6_refuses_the_moved_row_at_h_frac_38() {
    option_c_rule_l6(3);
}

fn red_w1_fixture() -> (Vec<i128>, Vec<B>) {
    // RSND p_l6_v2.txt 4 / spec 10.18 (T8): h_an 37; block A max 448 2^38;
    // block B has X = ceil(p / 2^24) (h = 8.0) and 448 2^14.
    let x = (P as i128 + (1 << 24) - 1) >> 24;
    assert_eq!(x, 1_099_511_627_521);
    let ws = cells(NV8, vec![vec![448 << 38, 5, 0, 0], vec![x, 448 << 14, 3, 0]]);
    let w = w_at(&ws, 37, 37);
    (ws, w)
}

#[test]
fn option_c_t5_per_sub_table_refuses_the_red_w1_wrap_honest_and_red_w1() {
    let (ws, w) = red_w1_fixture();
    let (sth, wh) = honest(NV8, LF37, &ws);
    assert_eq!(sth.casts[0].mlph.as_ref().unwrap().hfracs, vec![38, 32]);
    let mut ok = true;
    for (k, r) in [(2, accept_at::<E>(&sth, &wh)), (3, accept_at::<Gl3>(&sth, &wh))] {
        println!("HONEST mlp.h RED-W1 data, f_b (38, 32) (k = {k}): {}", verdict(&r));
        ok &= r == Ok(());
    }
    // The cheat f_B = 14: its exhibit is the 448 2^14 cell (opf 14).
    assert!(exhibits_ok(&w, &[38, 14]));
    let i = hinst(NV8, LF37, 37, vec![38, 14]);
    let wc = vec![hwit(&i, &w, &[])];
    let stc = layer(vec![i]);
    ok &= class2("mlp.h RED-W1 f_B 14 for 32, X = ceil(p/2^24) read in sub-table 14", &stc, &wc, Cheat::default(), Site::RangeIdentity);
    assert!(ok);
}

#[test]
fn option_c_t5_per_sub_table_refuses_block0_and_v2_preshift_red() {
    let (_ws, w) = red_w1_fixture();
    let mut ok = true;
    // 1 block's f_b moved by -1 (spec 10.18 Tests (4)): its maximum is above
    // T-5 of the lower sub-table.
    let i = hinst(NV8, LF37, 37, vec![37, 32]);
    let wd = vec![hwit(&i, &w, &[])];
    ok &= class2("mlp.h block 0 f_b 37 for 38 (T-5 of the lower sub-table)", &layer(vec![i]), &wd, Cheat::default(), Site::RangeIdentity);
    // Documented red: the v1.3.2 pre-shift design at statement version 2
    // (1 plain table at F = 38 over h' = 2^(F - f_b) h) accepts the cheat:
    // X 2^24 = p + 2^24 - 1 lifts to 2^24 - 1 and casts to +0.
    let pre = inst_n(cast_kind::H, 0, fp8q(38, 0), WMODE_VIRTUAL, NV8);
    let pre = CastInst {
        p: CastParams { wide_frac: 37, ..pre.p },
        ..pre
    };
    let s: Vec<B> = (0..2).map(|b| p2b(38 - [38i64, 14][b])).collect();
    let wp: Vec<B> = w.iter().enumerate().map(|(x, &v)| v * s[x >> NC]).collect();
    assert_eq!(lift_centred(wp[128]), (1 << 24) - 1);
    let wpv: Vec<i128> = wp.iter().map(|&v| lift_centred(v)).collect();
    let wpre = vec![wit(&pre, &wpv, &[])];
    for (k, r) in [(2, accept_at::<E>(&layer(vec![pre.clone()]), &wpre)), (3, accept_at::<Gl3>(&layer(vec![pre.clone()]), &wpre))] {
        println!("REDTEST mlp.h RED-W1 under the v1.3.2 pre-shift at statement version 2 (k = {k}): {} (documented red; option (c) refuses it above)", verdict(&r));
        ok &= r == Ok(());
    }
    assert!(ok);
}

fn seg_fixture() -> (LayerStmt, Vec<CastWitness>, Vec<CastWitness>, usize) {
    // Blocks at f_b 14 (j 0) and 38 (j 1). Cell 1 of block 0 (W = -64) reads
    // row 256 + 0x80 (-0 of sub-table 38; no block-1 cell uses it) instead
    // of its own code in sub-table 14: legs, range and LS all pass.
    let ws = cells(NV8, vec![vec![448 << 14, -64, 7, 0], vec![448 << 38, 1 << 30, 3 << 30, 0]]);
    let (sth, wh) = honest(NV8, LF37, &ws);
    let m = sth.casts[0].mlph.as_ref().unwrap();
    assert_eq!((m.fset.clone(), m.jb.clone()), (vec![14, 38], vec![0, 1]));
    let swap = 256 + 0x80;
    assert!(m.subs[1].rows[0x80].holds(-64) && wh[0].codes[1] != swap);
    assert!(!wh[0].codes[128..].contains(&swap));
    let wf = vec![hwit(&sth.casts[0], &wh[0].w, &[(1, swap)])];
    let (oh, of) = (operand(&sth.casts[0], &wh[0]), operand(&sth.casts[0], &wf[0]));
    assert_ne!(oh[1], of[1], "the cross read moves the operand (-2^-8 -> -0)");
    (sth, wh, wf, swap)
}

#[test]
fn option_c_seg_binds_each_cell_to_its_block_sub_table_cross_read_and_no_seg() {
    let (sth, wh, wf, _swap) = seg_fixture();
    let mut ok = true;
    for (k, r) in [(2, accept_at::<E>(&sth, &wh)), (3, accept_at::<Gl3>(&sth, &wh))] {
        println!("HONEST mlp.h SEG data, f_b (14, 38) (k = {k}): {}", verdict(&r));
        ok &= r == Ok(());
    }
    // Honest continuation: X7 round 0 of the depth-16 IP DS refuses.
    ok &= class2("mlp.h SEG cell 1 of block 0 reads sub-table 38", &sth, &wf, Cheat::default(), Site::ScRoundSum);
    // The SEG term off in the verifier and the prover (a test hook, not a
    // site): the cross read is then accepted, so SEG is its only defence.
    for k in [2, 3] {
        set_no_seg(true);
        let r = if k == 2 { accept_at::<E>(&sth, &wf) } else { accept_at::<Gl3>(&sth, &wf) };
        set_no_seg(false);
        println!("HOOK mlp.h SEG term left out of X7, cross read (k = {k}): {}", verdict(&r));
        ok &= r == Ok(());
    }
    assert!(ok);
}

#[test]
fn option_c_seg_binds_each_cell_to_its_block_sub_table_seg_row_and_padding() {
    let (sth, wh, wf, swap) = seg_fixture();
    let mut ok = true;
    // The prover's SEG column changed at that row (SEG' = 0 = j_b): every
    // round sum passes; the closed-form SEG~ at the end refuses.
    let seg_row = Cheat {
        seg_row: Some((swap, 0)),
        ..Cheat::default()
    };
    ok &= class2("mlp.h SEG value changed at row 256 + 0x80 to 0 for the cross read", &sth, &wf, seg_row, Site::IpFinal);
    // SEG = 0 on the padding rows (T-3's default), honest witness.
    let pad = Cheat {
        seg_pad_zero: true,
        ..Cheat::default()
    };
    ok &= class2("mlp.h SEG value changed to 0 on the padding rows", &sth, &wh, pad, Site::IpFinal);
    assert!(ok);
}

struct SplitInner<C: ChallengeField> {
    ph: Phase1,
    claims: Vec<CastClaim<C>>,
    pr: LayerProof<C>,
    p_digest: [u8; 32],
    mark: (usize, usize),
}

struct SplitProved<'a, C: ChallengeField> {
    st: &'a LayerStmt,
    w: &'a [CastWitness],
    hfracs: bool,
    hb: Vec<u8>,
    state: (u128, u8, u64),
    asked: u128,
    inner: Option<SplitInner<C>>,
}

fn split_p2_absorb(st: &LayerStmt, ph: &Phase1, hfracs: bool, hb: &[u8], ch: &mut dyn FsChain) {
    let mut ch = ch;
    for (k, (id, r)) in ph.roots.iter().enumerate() {
        if hfracs && ph.hfracs_at == Some(k) {
            ch.absorb(GLOBAL_HFRACS, hb);
        }
        absorb_root(*id, r, &mut ch);
    }
    if hfracs && ph.hfracs_at == Some(ph.roots.len()) {
        ch.absorb(GLOBAL_HFRACS, hb);
    }
    ch.absorb(GLOBAL_CODE_TABLES, &code_tables_payload(&st.code_tables()));
}

fn run_split_prove<'a, C: ChallengeField>(
    st: &'a LayerStmt,
    w: &'a [CastWitness],
    hfracs: bool,
    hb: Vec<u8>,
) -> SplitProved<'a, C> {
    let state = crate::fasr_next::site::mutation_state();
    crate::fasr_next::site::reset_on_asked();
    let mut ph = phase1(st, w, &[]);
    let claims = claims_for::<C>(st, w);
    let mut pch = chain_for(C::FIELD_ID, st.policy);
    split_p2_absorb(st, &ph, hfracs, &hb, &mut pch);
    let pr = prove_layer(st, &mut ph, w, &[], &claims, &[], Cheat::default(), &mut pch);
    let asked = crate::fasr_next::site::on_asked();
    let (p_digest, mark) = (pch.digest(), (ph.oracle.log.len(), ph.oracle.claims.len()));
    SplitProved {
        st,
        w,
        hfracs,
        hb,
        state,
        asked,
        inner: Some(SplitInner { ph, claims, pr, p_digest, mark }),
    }
}

impl<C: ChallengeField> SplitProved<'_, C> {
    fn verify(&mut self) -> Result<(), Option<Site>> {
        let now = crate::fasr_next::site::mutation_state();
        let reuse = now.1 == self.state.1
            && now.2 == self.state.2
            && (now.0 ^ self.state.0) & self.asked == 0;
        if !reuse {
            self.inner = None;
            let hb = self.hb.clone();
            *self = run_split_prove(self.st, self.w, self.hfracs, hb);
        }
        let SplitInner { ph, claims, pr, p_digest, mark } = self.inner.as_mut().expect("proved");
        ph.oracle.log.truncate(mark.0);
        ph.oracle.claims.truncate(mark.1);
        let (st, hfracs, hb) = (self.st, self.hfracs, &self.hb);
        let mut vch = chain_for(C::FIELD_ID, st.policy);
        clear_reject();
        let r = (|| {
            let lp2 = {
                let ph2 = &*ph;
                let mut f = |ch: &mut dyn FsChain| split_p2_absorb(st, ph2, hfracs, hb, ch);
                LayerV::<C, _>::p2(st, &mut vch, &mut f)?
            };
            let mut v = lp2.begin(pr)?;
            let pcs = &mut ph.oracle;
            v.cast(0, &claims[0], pcs)?;
            v.finish(pcs)
        })();
        match r {
            Some(_) => {
                assert_eq!(*p_digest, vch.digest(), "prover and verifier transcripts agree");
                Ok(())
            }
            None => Err(Some(last_reject().expect("a named refusal"))),
        }
    }
}

#[test]
fn option_c_hfracs_are_absorbed_before_rg_mu() {
    let ws = cells(NV8, vec![edge_block(38), edge_block(14)]);
    let (st, w) = honest(NV8, LF37, &ws);
    let hb = hfracs_payload(&st).unwrap();
    fn go<C: ChallengeField>(st: &LayerStmt, w: &[CastWitness], hb: &[u8], k: usize) -> bool {
        let h = run_split_prove::<C>(st, w, true, hb.to_vec()).verify();
        println!("HONEST mlp.h hfracs at P2 row 11, split P2 API (k = {k}): {}", verdict(&h));
        let mut fp = run_split_prove::<C>(st, w, false, hb.to_vec());
        let r = fp.verify();
        let site = Site::TranscriptOrder;
        println!("FORGERY mlp.h P2 without global/hfracs on both sides, split P2 API (k = {k}): {} (expected: {site:?})", verdict(&r));
        let kr = {
            let _off = mutate(site);
            fp.verify()
        };
        println!(
            "KILL mlp.h P2 without global/hfracs on both sides, split P2 API (k = {k}), {site:?} off: {} [{}]",
            if kr == Ok(()) { "the layer accepts (the only defence)" } else { "UNEXPECTED" },
            verdict(&kr).replace("REJECTED", "refused")
        );
        h == Ok(()) && r == Err(Some(site)) && kr == Ok(())
    }
    assert!(go::<E>(&st, &w, &hb, 2) & go::<Gl3>(&st, &w, &hb, 3));
}

/// A version-3 statement is refused by name before any challenge when its
/// layer has no option (c) `mlp.h` (spec 10.1 S-V, 10.18 status). The
/// version is the auditor-held `LayerStmt::version`, never read from the proof.
#[test]
fn version_3_statement_refuses_a_layer_without_option_c_before_any_challenge_class_a() {
    let mut ok = true;
    // Class A: a version-3 registry layer (OCP448 n1_wide, bf16 x3) that
    // dropped mlp.h. No other check refuses it: the version site is the
    // only defence.
    let ocp = CastQuantizer { ty: TYPE_FP8, grid: GRID_OCP448, tie: TIE_EVEN, zero: ZERO_Z1, f: 22, saturable: 1 };
    let n1 = inst_n(cast_kind::N1_WIDE, 0, ocp, WMODE_COMMITTED, NV8);
    let x3 = inst_n(cast_kind::X3, 0, bf16q(22), WMODE_VIRTUAL, NV8);
    let wa = vec![wit(&n1, &[5, -9, 1 << 33, 448 << 22], &[]), wit(&x3, &[65_535, -1, 1 << 40], &[])];
    let mut sa = layer(vec![n1, x3]);
    assert_eq!(sa.version, 2, "the helper derives 2 without an option (c) instance");
    for k in [2, 3] {
        let r = if k == 2 { accept_at::<E>(&sa, &wa) } else { accept_at::<Gl3>(&sa, &wa) };
        println!("NOTE version 2 statement with an OCP448 n1_wide is refused at version 2 (k = {k}): {}", verdict(&r));
        ok &= r == Err(Some(Site::Statement));
    }
    sa.version = 3;
    ok &= class2("version 3 statement, layer without mlp.h (OCP448 n1_wide, bf16 x3)", &sa, &wa, Cheat::default(), Site::StmtVerForm);
    assert!(ok);
}

#[test]
fn version_3_statement_refuses_a_layer_without_option_c_before_any_challenge_class_b() {
    let mut ok = true;
    // Class B (Y4, Y5 of RT b5_fresh_d2s6): the downgrade. The layer drops
    // mlp.h and keeps PIERRE480 sites, which a version-2 screen would take.
    let (p1, p2) = (sat22(), nonsat22());
    let wb = vec![wit(&p1, &[5, -9, 1 << 33, 448 << 22], &[]), wit(&p2, &[7, -3, 1 << 30], &[])];
    let mut sb = layer(vec![p1, p2]);
    for k in [2, 3] {
        let r = if k == 2 { accept_at::<E>(&sb, &wb) } else { accept_at::<Gl3>(&sb, &wb) };
        println!("HONEST version 2 statement with PIERRE480 sites, no mlp.h (k = {k}): {}", verdict(&r));
        ok &= r == Ok(());
    }
    sb.version = 3;
    let name = "version 3 statement, PIERRE480 layer without mlp.h";
    let site = Site::StmtVerForm;
    fn check<C: ChallengeField>(name: &str, sb: &LayerStmt, wb: &[CastWitness], site: Site, k: usize) -> bool {
        let mut fp = run_full_prove::<C>(sb, wb, &[], Cheat::default());
        let r = fp.verify(None).0;
        println!("FORGERY {name} (k = {k}): {} (expected: {site:?})", verdict(&r));
        let kr = {
            let _off = mutate(site);
            fp.verify(None).0
        };
        println!("KILL {name} (k = {k}), {site:?} off: {} (2nd defence: the version 3 registry refuses PIERRE480 at Statement)", verdict(&kr).replace("REJECTED", "refused"));
        r == Err(Some(site)) && kr == Err(Some(Site::Statement))
    }
    ok &= check::<E>(name, &sb, &wb, site, 2) & check::<Gl3>(name, &sb, &wb, site, 3);
    // A version-3 layer with option (c) and a version-2-only form beside it
    // is refused at the same site (the form screen), with the honest twin
    // accepting in option_c_shares_the_depth_16_family_with_bf16_at_version_3.
    assert!(ok);
}

/// The version comes from the statement, not the layer's contents: a
/// version-2 statement with an option (c) instance, and a version outside
/// {2, 3, 4} (v1.4.4: 4 is built), are refused by name (spec 10.1 S-V.1).
#[test]
fn statement_version_2_with_option_c_is_refused_and_honest_v3_accepts() {
    let ws = cells(NV8, vec![edge_block(38), edge_block(14)]);
    let (st, w) = honest(NV8, LF37, &ws);
    assert_eq!(st.version, 3);
    let mut ok = class2("version 2 statement, honest option (c) layer", &{ let mut x = st.clone(); x.version = 2; x }, &w, Cheat::default(), Site::StmtVersion);
    for k in [2, 3] {
        let r = if k == 2 { accept_at::<E>(&st, &w) } else { accept_at::<Gl3>(&st, &w) };
        println!("HONEST version 3 statement with option (c) (k = {k}): {}", verdict(&r));
        ok &= r == Ok(());
    }
    assert!(ok);
}

#[test]
fn statement_version_outside_the_field_v5_and_v0_is_refused() {
    let ws = cells(NV8, vec![edge_block(38), edge_block(14)]);
    let (st, w) = honest(NV8, LF37, &ws);
    assert_eq!(st.version, 3);
    let mut ok = true;
    for (name, v) in [("version 5 statement", 5u8), ("version 0 statement", 0u8)] {
        let mut s = st.clone();
        s.version = v;
        ok &= class2(&format!("{name}, honest option (c) layer"), &s, &w, Cheat::default(), Site::StmtVersion);
    }
    assert!(ok);
}

/// A `global/hfracs` payload other than `MlpH::payload` is refused at the
/// order guard, even when both sides absorb it (RT b5_fresh_d2s6 Y1).
fn hfracs_payload_must_equal_derived<C: ChallengeField>(k: usize) {
    let ws = cells(NV8, vec![edge_block(38), edge_block(14)]);
    let (st, w) = honest(NV8, LF37, &ws);
    let good = hfracs_payload(&st).unwrap();
    let mut other_f = good.clone();
    other_f[2] ^= 1;
    let mut other_layer = good.clone();
    other_layer[0] ^= 1;
    let mut short = good.clone();
    short.truncate(good.len() - 4);
    let mut ok = true;
    let h = run_split_prove::<C>(&st, &w, true, good).verify();
    println!("HONEST mlp.h hfracs payload = MlpH::payload, split P2 API (k = {k}): {}", verdict(&h));
    ok &= h == Ok(());
    for (name, hb) in [("f_0 bit flipped", &other_f), ("layer id changed", &other_layer), ("block 1 dropped", &short)] {
        let site = Site::TranscriptOrder;
        let mut fp = run_split_prove::<C>(&st, &w, true, hb.clone());
        let r = fp.verify();
        println!("FORGERY mlp.h hfracs payload with {name} on both sides, split P2 API (k = {k}): {} (expected: {site:?})", verdict(&r));
        let kr = {
            let _off = mutate(site);
            fp.verify()
        };
        println!(
            "KILL mlp.h hfracs payload with {name} on both sides, split P2 API (k = {k}), {site:?} off: {} [{}]",
            if kr == Ok(()) { "the layer accepts (the only defence)" } else { "UNEXPECTED" },
            verdict(&kr).replace("REJECTED", "refused")
        );
        ok &= r == Err(Some(site)) && kr == Ok(());
    }
    assert!(ok);
}

#[test]
fn option_c_hfracs_payload_must_equal_the_derived_one_k2() {
    hfracs_payload_must_equal_derived::<E>(2);
}

#[test]
fn option_c_hfracs_payload_must_equal_the_derived_one_k3() {
    hfracs_payload_must_equal_derived::<Gl3>(3);
}

/// R-SC3: `Phase1::scrub` zeroes the private columns and the oracle
/// messages in place (read back through the private fields).
#[test]
fn phase1_scrub_reads_back_as_zero() {
    let ws = cells(NV8, vec![edge_block(38), edge_block(14)]);
    let (st, w) = honest(NV8, LF37, &ws);
    let mut ph = phase1(&st, &w, &[]);
    let live = |p: &Phase1| {
        let c = p.limbs.iter().flatten().flatten().flatten().filter(|&&x| x != B::from(0u64)).count()
            + p.atoms.iter().flatten().flatten().filter(|&&x| x != B::from(0u64)).count()
            + p.oracle.msgs.values().flat_map(|(m, _)| m).filter(|&&x| x != B::from(0u64)).count();
        c
    };
    assert!(live(&ph) > 0, "the honest phase 1 holds secret-derived cells");
    ph.scrub();
    assert_eq!(live(&ph), 0);
    assert!(ph.mr.iter().all(|&x| x == 0));
    assert!(!ph.oracle.msgs.is_empty(), "lengths stay");
    drop(ph);
}

/// v1.4.4 (spec 10.18 (c0), data-driven operand frac): a normed
/// buffer with operand frac 8 gives `h_an = silu + 8 + up`; a ledger row 1
/// above or below is refused at `mlp.h` (rule L6'); a frac above 9 is not
/// derivable.
#[test]
fn operand_frac_8_gives_h_an_silu_plus_8_plus_up_and_a_moved_row_is_refused_v144() {
    let operand_f = 8u32;
    let a = LF37.0 + operand_f + LF37.1;
    assert_eq!(a, 36);
    let ws = cells(NV8, vec![edge_block(38), edge_block(14)]);
    let mk = |d: u32| {
        // d = a - 1 halves every value: double them first so lifts stay exact
        let src: Vec<i128> = ws.iter().map(|&x| if d < a { 2 * x } else { x }).collect();
        let w = w_at(&src, a, d);
        let hf = fracs_of(&w);
        let m = MlpH::with_operand_f(LF37.0, LF37.1, operand_f, NC, hf).unwrap();
        assert_eq!(m.h_an, a);
        let i = CastInst::mlp_h_v3(0, NV8, d, m);
        let wt = hwit(&i, &w, &[]);
        (layer(vec![i]), vec![wt])
    };
    let (st, w) = mk(a);
    let mut ok = true;
    for k in [2, 3] {
        let r = if k == 2 { accept_at::<E>(&st, &w) } else { accept_at::<Gl3>(&st, &w) };
        println!("HONEST mlp.h operand frac 8, h_an 36 v1.4.4 (k = {k}): {}", verdict(&r));
        ok &= r == Ok(());
    }
    for (name, d) in [("row h_frac +1 for operand frac 8", a + 1), ("row h_frac -1 for operand frac 8", a - 1)] {
        let (s, ww) = mk(d);
        // the instance keeps h_an = 36 while the row says d
        ok &= class2(&format!("{name} v1.4.4"), &s, &ww, Cheat::default(), Site::MlpHRow);
    }
    // the committed-arm default stays 9: the same row at operand frac 9 is h_an 37
    assert_eq!(MlpH::new(LF37.0, LF37.1, NC, vec![38, 14]).unwrap().h_an, 37);
    assert!(MlpH::with_operand_f(LF37.0, LF37.1, 10, NC, vec![38, 14]).is_none());
    assert!(ok);
}
