//! Shared edge generators of `a2a` and `a2b`: the routing split, the cast param
//! lists, the length lists, the exception placements and the target codes. The
//! value classes of `w`, `wide` and the residuals (`u`, `v`, saturation) need
//! the grid step `t` of each param and are not here yet.
#![allow(dead_code)]
use super::*;
use zkml_reduction::bf16::Bf16;
use zkml_reduction::fp8::Fp8;

/// `WIT_CHUNK` of `src/committed_cast_lean.rs:53`.
pub const WIT_CHUNK: usize = 1 << 14;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExcPlace {
    None,
    First,
    Last,
    /// `{3, 7, C+1, C+2, 3C+9}`, `C = WIT_CHUNK`.
    PlantedChunks,
    /// Both sides of the first chunk border: `C - 1, C, C + 1` (pin `tests.rs:1936-1942` pattern).
    ChunkBorder,
    All,
}
impl ExcPlace {
    /// Exception indices below `n`, ascending.
    pub fn positions(self, n: usize) -> Vec<usize> {
        let c = WIT_CHUNK;
        let mut v: Vec<usize> = match self {
            ExcPlace::None => vec![],
            ExcPlace::First => vec![0],
            ExcPlace::Last => vec![n.wrapping_sub(1)],
            ExcPlace::PlantedChunks => vec![3, 7, c + 1, c + 2, 3 * c + 9],
            ExcPlace::ChunkBorder => vec![c - 1, c, c + 1],
            ExcPlace::All => (0..n).collect(),
        };
        v.retain(|&i| i < n);
        v.sort();
        v.dedup();
        v
    }
}
pub const ALL_PLACES: [ExcPlace; 6] =
    [ExcPlace::None, ExcPlace::First, ExcPlace::Last, ExcPlace::PlantedChunks, ExcPlace::ChunkBorder, ExcPlace::All];

/// All 256 fp8 codes in struct form (sign, exp 0..=15, mantissa 0..=7; `-0` is sign=1, exp=0,
/// mantissa=0), then the non-canonical structs (`exp = 16`, `mantissa = 8`).
pub fn fp8_codes() -> Vec<Fp8> {
    let mut v = Vec::new();
    for sign in [false, true] {
        for exp in 0..16u8 {
            for mantissa in 0..8u8 {
                v.push(Fp8 { sign, exp, mantissa });
            }
        }
    }
    for sign in [false, true] {
        v.push(Fp8 { sign, exp: 16, mantissa: 0 });
        v.push(Fp8 { sign, exp: 16, mantissa: 7 });
        v.push(Fp8 { sign, exp: 0, mantissa: 8 });
        v.push(Fp8 { sign, exp: 15, mantissa: 8 });
    }
    v
}
/// Canonical structs only.
pub fn fp8_canonical(x: &Fp8) -> bool {
    x.exp <= 15 && x.mantissa <= 7
}
/// bf16 targets: exponent and mantissa boundaries, both signs, and the non-canonical `mantissa > 127`.
pub fn bf16_codes() -> Vec<Bf16> {
    let mut v = Vec::new();
    for sign in [false, true] {
        for exp in [0u8, 1, 2, 100, 126, 127, 128, 150, 253, 254] {
            for mantissa in [0u8, 1, 64, 127, 128] {
                v.push(Bf16 { sign, exp, mantissa });
            }
        }
    }
    v
}

/// One case kind per file part.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Kind {
    /// A cast param and where the pin routes it. `in_lane`: the twin accepts it; else the hook returns
    /// `None` (host body).
    Param { p: CastParam, route: Route, in_lane: bool },
    /// Witness length `n = 2^n_vars` or an odd `n`; the param is a routed one.
    Witness { p: CastParam, n: usize, exc: ExcPlace },
    /// Zero-check length; `n = 1` expects `None` with the digest unchanged.
    ZeroCheck { p: CastParam, n: usize, exc: ExcPlace, expect_none: bool },
    /// Target codes for the routed fp8 params.
    Fp8Codes { codes: Vec<Fp8> },
    Bf16Codes { codes: Vec<Bf16> },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Case {
    pub name: String,
    pub class: &'static str,
    pub kind: Kind,
}

fn pname(p: &CastParam) -> String {
    format!("{:?}-f{}-r{}-w{}", p.alphabet, p.f, p.range_bits, p.bound_w as u8)
}

/// The params routed to `lane`: all supported params the pin routes to it.
pub fn in_lane(lane: Route) -> Vec<CastParam> {
    cast_params().into_iter().filter(|c| route(c) == lane).collect()
}
/// Params not routed to `lane` (expect the host body): the other module's and
/// the unsupported ones.
pub fn out_of_lane(lane: Route, fp8_fs: &[u32]) -> Vec<CastParam> {
    cast_params()
        .into_iter()
        .filter(|c| route(c) != lane && (c.alphabet != Alphabet::Fp8 || fp8_fs.contains(&c.f)))
        .collect()
}

/// Witness lengths: A2a, and A2b (`n_vars` 1, 2, 5, 14, 15, 16, 18, 20).
pub fn witness_lengths(lane: Route) -> Vec<usize> {
    let mut v: Vec<usize> = match lane {
        Route::A2a => vec![1, 3, (1 << 14) + 5, 4 << 14],
        _ => [1u32, 2, 5, 14, 15, 16, 18].iter().map(|&k| 1usize << k).collect(),
    };
    v.sort();
    v
}
/// Box only: `n >= 2^20`.
pub fn witness_lengths_big() -> Vec<usize> {
    vec![1 << 20, (1 << 20) + 3]
}
pub fn zc_lengths(lane: Route) -> Vec<usize> {
    match lane {
        Route::A2a => vec![1, 2, 4, 1 << 13],
        _ => vec![2, 4, 1 << 14, 1 << 18],
    }
}

pub fn cases_for(lane: Route, out_fp8_fs: &[u32]) -> Vec<Case> {
    let tag = if lane == Route::A2a { "a2a" } else { "a2b" };
    let mut out = Vec::new();
    for p in in_lane(lane) {
        out.push(Case { name: format!("{tag}/param/in/{}", pname(&p)), class: "param", kind: Kind::Param { p, route: lane, in_lane: true } });
    }
    for p in out_of_lane(lane, out_fp8_fs) {
        out.push(Case { name: format!("{tag}/param/out/{}", pname(&p)), class: "param", kind: Kind::Param { p, route: route(&p), in_lane: false } });
    }
    // witness and zero-check axes on a few routed params
    let lane_params = in_lane(lane);
    let pick: Vec<CastParam> = lane_params
        .iter()
        .copied()
        .filter(|p| (p.range_bits == 16 || (p.alphabet == Alphabet::Fp8 && p.range_bits == 10)) && (p.f % 2 == 0 || p.alphabet == Alphabet::Bf16))
        .take(8)
        .collect();
    for p in &pick {
        for &n in witness_lengths(lane).iter() {
            for exc in ALL_PLACES {
                if exc == ExcPlace::All && n > 1 << 14 {
                    continue;
                }
                if p.alphabet == Alphabet::Bf16 && exc != ExcPlace::None {
                    continue; // exception lists are the fp8 regime
                }
                if exc.positions(n).is_empty() && exc != ExcPlace::None {
                    continue;
                }
                out.push(Case { name: format!("{tag}/witness/{}/n{n}/{exc:?}", pname(p)), class: "witness", kind: Kind::Witness { p: *p, n, exc } });
            }
        }
        for &n in zc_lengths(lane).iter() {
            for exc in [ExcPlace::None, ExcPlace::First, ExcPlace::Last, ExcPlace::ChunkBorder] {
                if p.alphabet == Alphabet::Bf16 && exc != ExcPlace::None {
                    continue;
                }
                if exc.positions(n).is_empty() && exc != ExcPlace::None {
                    continue;
                }
                out.push(Case {
                    name: format!("{tag}/zerocheck/{}/n{n}/{exc:?}", pname(p)),
                    class: "zerocheck",
                    kind: Kind::ZeroCheck { p: *p, n, exc, expect_none: n == 1 },
                });
            }
        }
    }
    out.push(Case { name: format!("{tag}/codes/fp8"), class: "codes", kind: Kind::Fp8Codes { codes: fp8_codes() } });
    out.push(Case { name: format!("{tag}/codes/bf16"), class: "codes", kind: Kind::Bf16Codes { codes: bf16_codes() } });
    out
}

pub fn big_for(lane: Route) -> Vec<Case> {
    let tag = if lane == Route::A2a { "a2a" } else { "a2b" };
    let mut out = Vec::new();
    if let Some(p) = in_lane(lane).into_iter().find(|p| p.range_bits == 16) {
        for n in witness_lengths_big() {
            for exc in [ExcPlace::None, ExcPlace::Last] {
                out.push(Case { name: format!("{tag}/witness/{}/n{n}/{exc:?}", pname(&p)), class: "witness", kind: Kind::Witness { p, n, exc } });
            }
        }
        out.push(Case {
            name: format!("{tag}/zerocheck/{}/n{}/None", pname(&p), 1 << 20),
            class: "zerocheck",
            kind: Kind::ZeroCheck { p, n: 1 << 20, exc: ExcPlace::None, expect_none: false },
        });
    }
    out
}

// ---------------------------------------------------------------------------
// Value classes: `w` / `wide`, residuals, saturation
// ---------------------------------------------------------------------------

use zkml_reduction::committed_cast_lean as cl;

/// The target codes of one value case, in the type of the alphabet.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Targets {
    Fp8(Vec<Fp8>),
    Bf16(Vec<Bf16>),
}
impl Targets {
    pub fn len(&self) -> usize {
        match self {
            Targets::Fp8(v) => v.len(),
            Targets::Bf16(v) => v.len(),
        }
    }
}

/// How the pin `build_witness` answers: `Some` (builds) or `None` (an honest prover cannot proceed).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Expect {
    Some,
    None,
}

/// A literal (wide, out) pair of 1 to 3 elements, with the answer the class implies. `wide` is raw
/// canonical limbs of base elements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValueCase {
    pub name: String,
    pub class: &'static str,
    pub p: CastParam,
    pub wide: Vec<u64>,
    pub out: Targets,
    pub expect: Expect,
}

/// `v * 2^-f` as a base element (`|v| < 2^64`).
fn wide_of(v: i128, f: u32) -> u64 {
    use ark_ff::Field;
    let inv = b_of(1u64 << f.min(63)).inverse().unwrap_or_else(|| b_of(1));
    let inv = if f > 63 { inv * b_of(1u64 << (f - 63)).inverse().unwrap_or_else(|| b_of(1)) } else { inv };
    let m = b_of(v.unsigned_abs() as u64) * inv;
    raw_b(if v < 0 { -m } else { m })
}

/// Fp8 targets used by the residual classes: the subnormal shelf, a middle row, the row below the top.
fn fp8_probe_codes() -> Vec<Fp8> {
    let mut v = Vec::new();
    for sign in [false, true] {
        for (exp, mantissa) in [(0u8, 5u8), (1, 0), (7, 3), (14, 7), (15, 6)] {
            v.push(Fp8 { sign, exp, mantissa });
        }
    }
    v
}
fn fp8_top(sign: bool) -> Fp8 {
    Fp8 { sign, exp: 15, mantissa: 7 }
}
/// bf16 targets for the residual classes (mantissa 128..255 are the normal rows).
fn bf16_probe_codes() -> Vec<Bf16> {
    let mut v = Vec::new();
    for sign in [false, true] {
        for (exp, mantissa) in [(0u8, 0u8), (127, 0), (127, 127), (140, 64), (100, 1)] {
            v.push(Bf16 { sign, exp, mantissa });
        }
    }
    v
}

/// The (hb, step) pair that turns a residual offset into `u`/`v`: scaled regime `u = hb - q*d`, per-row
/// `u = hb_row - d` with `hb_row = q_int`.
fn residual_units(lp: &cl::LeanParams, q_int: i128) -> Option<(i128, i128)> {
    if lp.row_halfulp() {
        Some((q_int, 1))
    } else {
        let hb = lp.hb();
        if q_int > 0 && hb % q_int == 0 { Some((hb, q_int)) } else { None }
    }
}

fn pname_v(p: &CastParam) -> String {
    format!("{:?}-f{}-r{}-w{}", p.alphabet, p.f, p.range_bits, p.bound_w as u8)
}

/// Value cases for one param. Expectations are class-level, and the self-test runs the pin to check each.
pub fn value_cases_for(p: &CastParam, tag: &str) -> Vec<ValueCase> {
    let lp = lean_params(p);
    let f = p.f;
    let wmax = 1i128 << (lp.w_bits() - 1);
    let mut out: Vec<ValueCase> = Vec::new();
    let mut push = |class: &'static str, nm: String, wide: Vec<i128>, tg: Targets, expect: Expect| {
        out.push(ValueCase {
            name: format!("{tag}/value/{class}/{}/{nm}", pname_v(p)),
            class,
            p: *p,
            wide: wide.iter().map(|&v| wide_of(v, f)).collect(),
            out: tg,
            expect,
        });
    };
    match p.alphabet {
        Alphabet::Fp8 => {
            let zero = |s| Fp8 { sign: s, exp: 0, mantissa: 0 };
            // w = 0 with both zero codes
            push("w", "zero".into(), vec![0], Targets::Fp8(vec![zero(false)]), Expect::Some);
            push("w", "zero_negzero".into(), vec![0], Targets::Fp8(vec![zero(true)]), Expect::Some);
            // saturation boundary t - 1, t, t + 1
            let t = lp.t();
            for s in [false, true] {
                let sg = if s { -1 } else { 1 };
                if t + 1 < wmax {
                    push("sat", format!("tm1_{s}"), vec![sg * (t - 1)], Targets::Fp8(vec![fp8_top(s)]), Expect::Some);
                    push("sat", format!("t_{s}"), vec![sg * t], Targets::Fp8(vec![fp8_top(s)]), Expect::Some);
                    push("sat", format!("tp1_{s}"), vec![sg * (t + 1)], Targets::Fp8(vec![fp8_top(s)]), Expect::Some);
                    // saturation with a wrong `a` or sign
                    push("sat_wrong", format!("a_{s}"), vec![sg * (t + 1)], Targets::Fp8(vec![Fp8 { sign: s, exp: 15, mantissa: 6 }]), Expect::None);
                    push("sat_wrong", format!("sign_{s}"), vec![sg * (t + 1)], Targets::Fp8(vec![fp8_top(!s)]), Expect::None);
                }
                // 2^(w_bits-1) - 1 builds, 2^(w_bits-1) is refused
                if t < wmax - 1 {
                    push("w", format!("magmax_{s}"), vec![sg * (wmax - 1)], Targets::Fp8(vec![fp8_top(s)]), Expect::Some);
                }
                push("w", format!("magover_{s}"), vec![sg * wmax], Targets::Fp8(vec![fp8_top(s)]), Expect::None);
            }
            // residuals at the tie and one step either side of the bound
            for tc in fp8_probe_codes() {
                let Some((a_int, q_int)) = cl::pair_of(tc, &lp) else { continue };
                let Some((hb, step)) = residual_units(&lp, q_int) else { continue };
                let unit = hb / step; // |d| at the tie
                if a_int.abs() + unit + 1 >= wmax || a_int.abs() >= lp.t() {
                    continue;
                }
                let nm = format!("e{}m{}s{}", tc.exp, tc.mantissa, tc.sign as u8);
                for (cls, d, ex) in [
                    ("u_tie_zero", unit, Expect::Some),
                    ("u_tie_2hb", -unit, Expect::Some),
                    ("res_in_up", unit - 1, Expect::Some),
                    ("res_in_down", 1 - unit, Expect::Some),
                    ("res_out_u_neg", unit + 1, Expect::None),
                    ("res_out_v_neg", -unit - 1, Expect::None),
                ] {
                    push(cls, nm.clone(), vec![a_int + d], Targets::Fp8(vec![tc]), ex);
                }
            }
        }
        Alphabet::Bf16 => {
            let zero = |s| Bf16 { sign: s, exp: 0, mantissa: 0 };
            push("w", "zero".into(), vec![0], Targets::Bf16(vec![zero(false)]), Expect::Some);
            push("w", "zero_negzero".into(), vec![0], Targets::Bf16(vec![zero(true)]), Expect::Some);
            for s in [false, true] {
                let sg = if s { -1 } else { 1 };
                push("w", format!("magover_{s}"), vec![sg * wmax], Targets::Bf16(vec![Bf16 { sign: s, exp: 150, mantissa: 1 }]), Expect::None);
            }
            for tc in bf16_probe_codes() {
                let Some((a_int, q_int)) = cl::pair_of(tc, &lp) else { continue };
                let Some((hb, step)) = residual_units(&lp, q_int) else { continue };
                let unit = hb / step;
                if a_int.abs() + unit + 1 >= wmax {
                    continue;
                }
                let nm = format!("e{}m{}s{}", tc.exp, tc.mantissa, tc.sign as u8);
                for (cls, d, ex) in [
                    ("u_tie_zero", unit, Expect::Some),
                    ("u_tie_2hb", -unit, Expect::Some),
                    ("res_in_up", unit - 1, Expect::Some),
                    ("res_in_down", 1 - unit, Expect::Some),
                    ("res_out_u_neg", unit + 1, Expect::None),
                    ("res_out_v_neg", -unit - 1, Expect::None),
                ] {
                    // a zero half-ulp has only the exact tie
                    if unit == 0 && cls != "u_tie_zero" {
                        continue;
                    }
                    push(cls, nm.clone(), vec![a_int + d], Targets::Bf16(vec![tc]), ex);
                }
            }
            // target corner values
            for sign in [false, true] {
                for exp in [112u8, 113, 114, 127, 134, 141, 150, 190, 197, 254] {
                    for mantissa in [0u8, 127] {
                        let tc = Bf16 { sign, exp, mantissa };
                        let nm = format!("e{exp}m{mantissa}s{}", sign as u8);
                        match cl::pair_of(tc, &lp) {
                            None => push("bf16_refused", nm, vec![0], Targets::Bf16(vec![tc]), Expect::None),
                            Some((a_int, q_int)) => {
                                // w = a, or wmax - 1 with u, v by arithmetic
                                let (w, ex) = if a_int.abs() < wmax {
                                    (a_int, Expect::Some)
                                } else {
                                    let w = if a_int < 0 { -(wmax - 1) } else { wmax - 1 };
                                    let hb = if lp.row_halfulp() { q_int } else { lp.hb() };
                                    let u = hb - (w - a_int);
                                    let v = 2 * hb - u;
                                    (w, if u >= 0 && v >= 0 { Expect::Some } else { Expect::None })
                                };
                                push("bf16_corner", nm, vec![w], Targets::Bf16(vec![tc]), ex);
                            }
                        }
                    }
                }
            }
        }
    }
    // a non-dyadic wide (2^-(f+1)) and wide near (p-1)/2
    let half = crate::gpu1to1::edges::raw_b({
        use ark_ff::Field;
        b_of(1u64 << f.min(62)).inverse().unwrap_or_else(|| b_of(1)) * b_of(2).inverse().unwrap_or_else(|| b_of(1))
    });
    let tg = |n: usize| match p.alphabet {
        Alphabet::Fp8 => Targets::Fp8(vec![Fp8 { sign: false, exp: 0, mantissa: 0 }; n]),
        Alphabet::Bf16 => Targets::Bf16(vec![Bf16 { sign: false, exp: 0, mantissa: 0 }; n]),
    };
    out.push(ValueCase {
        name: format!("{tag}/value/non_dyadic/{}", pname_v(p)),
        class: "non_dyadic",
        p: *p,
        wide: vec![half],
        out: tg(1),
        expect: Expect::None,
    });
    for (nm, w) in [("below_half_p", (P - 1) / 2), ("above_half_p", (P + 1) / 2)] {
        out.push(ValueCase { name: format!("{tag}/value/{nm}/{}", pname_v(p)), class: "near_half_p", p: *p, wide: vec![w], out: tg(1), expect: Expect::None });
    }
    out
}

/// The value cases of a module: fp8 params at range 16 (both `bound_w`, up to
/// 8) and, for a2b, bf16 params at range 16 with `bound_w` on (f = 0, 13, 14,
/// 22, 40, 62).
pub fn value_cases(lane: Route) -> Vec<ValueCase> {
    let tag = if lane == Route::A2a { "a2a" } else { "a2b" };
    let lane_params: Vec<CastParam> = in_lane(lane).into_iter().filter(|p| p.range_bits == 16).collect();
    let mut pick: Vec<CastParam> = lane_params.iter().copied().filter(|p| p.alphabet == Alphabet::Fp8).take(8).collect();
    pick.extend(lane_params.iter().copied().filter(|p| p.alphabet == Alphabet::Bf16 && p.bound_w && [0u32, 13, 14, 22, 40, 62].contains(&p.f)));
    let mut out = Vec::new();
    for p in pick {
        out.extend(value_cases_for(&p, tag));
    }
    out
}

#[cfg(test)]
pub fn selftest_values(lane: Route) {
    use zkml_reduction::committed_cast_lean as cl;
    let cases = value_cases(lane);
    let names: Vec<String> = cases.iter().map(|x| x.name.clone()).collect();
    assert!(first_dup(&names).is_none(), "{:?}", first_dup(&names));
    assert!(cases.len() > 60, "{}", cases.len());
    let (mut some, mut none) = (0, 0);
    for c in &cases {
        let lp = lean_params(&c.p);
        let wide: Vec<B> = c.wide.iter().map(|&x| b_of(x)).collect();
        let got = match &c.out {
            Targets::Fp8(o) => crate::committed_cast_lean::build_witness(&wide, o, &lp).is_some(),
            Targets::Bf16(o) => crate::committed_cast_lean::build_witness(&wide, o, &lp).is_some(),
        };
        assert_eq!(c.out.len(), wide.len(), "{}", c.name);
        assert_eq!(got, c.expect == Expect::Some, "{}: pin answer", c.name);
        if got { some += 1 } else { none += 1 }
    }
    eprintln!("CAST_VALUES {lane:?} some {some} none {none}");
    assert!(some > 20 && none > 15);
    // every value class is present
    for cls in ["w", "sat", "sat_wrong", "u_tie_zero", "u_tie_2hb", "res_out_u_neg", "res_out_v_neg", "non_dyadic", "near_half_p"] {
        assert!(cases.iter().any(|c| c.class == cls), "class {cls}");
    }
    if lane == Route::A2b {
        for cls in ["bf16_refused", "bf16_corner"] {
            assert!(cases.iter().any(|c| c.class == cls), "class {cls}");
        }
    }
    let _ = cl::K_MAX;
}

#[cfg(test)]
pub fn selftest_lane(lane: Route, cases: &[Case], big: &[Case]) {
    let names: Vec<String> = cases.iter().map(|x| x.name.clone()).collect();
    assert!(first_dup(&names).is_none(), "{:?}", first_dup(&names));
    assert!(!cases.is_empty() && !big.is_empty());
    // routing follows the pin slot count
    for x in cases {
        match &x.kind {
            Kind::Param { p, in_lane, .. } => assert_eq!(route(p) == lane, *in_lane, "{}", x.name),
            Kind::Witness { p, .. } | Kind::ZeroCheck { p, .. } => assert_eq!(route(p), lane, "{}", x.name),
            _ => {}
        }
    }
    let params: Vec<&CastParam> = cases.iter().filter_map(|x| if let Kind::Param { p, in_lane: true, .. } = &x.kind { Some(p) } else { None }).collect();
    assert!(!params.is_empty());
    for rb in RANGE_BITS {
        assert!(params.iter().any(|p| p.range_bits == rb), "range_bits {rb}");
    }
    assert!(params.iter().any(|p| p.bound_w) && params.iter().any(|p| !p.bound_w));
    assert!(cases.iter().any(|x| matches!(&x.kind, Kind::Param { in_lane: false, .. })), "an out-of-lane param");
    // zero-check n = 1 expects None; n >= 2 does not
    for x in cases {
        if let Kind::ZeroCheck { n, expect_none, .. } = &x.kind {
            assert_eq!(*expect_none, *n == 1);
        }
    }
    // codes
    let fp8 = fp8_codes();
    assert_eq!(fp8.iter().filter(|c| fp8_canonical(c)).count(), 256);
    assert!(fp8.contains(&Fp8 { sign: true, exp: 0, mantissa: 0 }), "-0");
    assert!(fp8.contains(&Fp8 { sign: false, exp: 15, mantissa: 7 }), "top row");
    assert!(fp8.iter().any(|c| c.exp == 16) && fp8.iter().any(|c| c.mantissa == 8));
    assert!(bf16_codes().iter().any(|c| c.mantissa > 127));
    // sizes
    assert!(big.iter().all(|x| match &x.kind { Kind::Witness { n, .. } | Kind::ZeroCheck { n, .. } => *n >= 1 << 20, _ => true }));
}
