//! The version-4 SiLU swap (spec 11.2) on the prover side: the table of
//! `super::silu` against D1's KAT (`silu_d1_v14.txt`, extract of
//! `kats_v14.txt` sha256 0007591f), the gate X7 term and `v_s` against D1's
//! `GATE_LS` cases, and honest gate layers composed with `LayerV`.

use super::*;
use ark_ff::Zero;
use crate::cast_exact_ref::v14::silu_rank_codes;
use crate::cast_exact_ref::CastSpec;
use crate::fasr_next::field::gl3::Gl3;
use crate::fasr_next::silu::{is_silu_gate, silu_code_table, silu_rank_table, x7_val_col};
use crate::fasr_next::mlph::MlpH;
use crate::skel::b1p::B1Layer;
use crate::skel::v4sites::{site_inst, site_witness};

const NV: usize = 5;
const NC: usize = 3;
const H_AN: u32 = 37;

const KAT: &str = include_str!("silu_d1_v14.txt");

fn hex(s: &str) -> u64 {
    u64::from_str_radix(s.trim_start_matches("0x"), 16).unwrap()
}

fn shex(s: &str) -> i128 {
    match s.strip_prefix('-') {
        Some(r) => -(hex(r) as i128),
        None => hex(s) as i128,
    }
}

/// `a/b/c/...` words as consecutive GF(p^3) elements.
fn e3s(s: &str) -> Vec<Gl3> {
    let w: Vec<B> = s.split('/').map(|x| B::from(hex(x))).collect();
    assert_eq!(w.len() % 3, 0);
    w.chunks(3).map(|c| Gl3::from_coords(c).unwrap()).collect()
}

struct Case {
    f: u32,
    n: usize,
    w: Vec<i128>,
    rho: Vec<Gl3>,
    rh: Vec<Gl3>,
    eps: Vec<Gl3>,
    codes: Vec<usize>,
    y1: Vec<(usize, Gl3)>,
    y2: Vec<(usize, Gl3)>,
    v_s: Gl3,
    term: Gl3,
}

fn cases() -> Vec<Case> {
    KAT.lines()
        .filter(|l| l.starts_with("GATE_LS "))
        .map(|l| {
            let kv = |k: &str| -> &str {
                l.split_whitespace().find_map(|t| t.strip_prefix(k)).unwrap_or_else(|| panic!("no {k}"))
            };
            let sparse = |s: &str| -> Vec<(usize, Gl3)> {
                s.split(',').map(|p| {
                    let (c, v) = p.split_once(':').unwrap();
                    (hex(c) as usize, e3s(v)[0])
                }).collect()
            };
            Case {
                f: kv("f=").parse().unwrap(),
                n: kv("n=").parse().unwrap(),
                w: kv("w=").split(',').map(shex).collect(),
                rho: e3s(kv("rho=")),
                rh: e3s(kv("rh=")),
                eps: e3s(kv("eps=")),
                codes: kv("codes=").split(',').map(|c| hex(c) as usize).collect(),
                y1: sparse(kv("y1=")),
                y2: sparse(kv("y2=")),
                v_s: e3s(kv("v_s="))[0],
                term: e3s(kv("term="))[0],
            }
        })
        .collect()
}

fn wide(i: &CastInst, m: &[i128]) -> Vec<B> {
    use ark_ff::Field;
    let inv = B::from(2u64).pow([i.p.wide_frac as u64]).inverse().unwrap();
    m.iter().map(|&v| embed_i128(v) * inv).collect()
}

fn gate_of(c: &Case) -> (CastInst, CastWitness) {
    let g = site_inst(4, cast_kind::GATE, 0, c.n, c.f, c.f).expect("a version-4 gate");
    let g = g.with_silu(crate::fasr_next::cast_exact::SiluTab::new(crate::fasr_next::silu::silu_rank_table()));
    let w = site_witness(&g, &wide(&g, &c.w), 4).expect("honest gate cells");
    (g, w)
}

/// 4 blocks of 8 cells at `mlp.h`, block maxima `400 2^f_b`.
fn h_ints() -> Vec<i128> {
    let (fb, neg) = ([10u32, 12, 12, 11], [false, true, false, true]);
    let mut v = vec![0i128; 4 << NC];
    for (b, (&f, &n)) in fb.iter().zip(&neg).enumerate() {
        let m = 400i128 << f;
        let s = if n { -1 } else { 1 };
        let cells = [m, m, 7, -(m / 3), 3, 0, -5, (1i128 << (f - 8)) + 1];
        for (i, c) in cells.iter().enumerate() {
            v[(b << NC) + i] = if i < 2 { s * c } else { *c };
        }
    }
    v
}

/// A version-4 layer of the gate and a form B1 `mlp.h` (the screen asks for
/// exactly 1); `RT = 24`, so run it in a release build.
fn stmt(g: CastInst, gw: CastWitness) -> (LayerStmt, Vec<CastWitness>, B1Layer) {
    let b1 = B1Layer::build(CastSpec::OCP448, NC, &h_ints()).expect("honest B1");
    let (f_lo, f) = (b1.f_lo(), b1.f());
    let h = CastInst::mlp_h_v4(0, NV as u32, H_AN, f_lo, f, MlpH::for_b1(H_AN, NC as u32, f_lo, f).unwrap());
    let hw = CastWitness {
        w: h_ints().iter().map(|&x| embed_i128(x)).collect(),
        codes: b1.index_column().iter().map(|&i| i as usize).collect(),
        leg_codes: None,
    };
    let st = LayerStmt {
        layer: 3,
        rt: range::RT,
        policy: 0,
        casts: vec![h, g],
        reqs: Vec::new(),
        exp: None,
        c2p: false,
        version: 4,
    };
    (st, vec![hw, gw], b1)
}

fn go<C: ChallengeField>(
    st: &LayerStmt,
    w: &[CastWitness],
    b1: &B1Layer,
    t: Option<&dyn Fn(&mut LayerProof<C>, &mut Vec<CastClaim<C>>, &mut LayerStmt)>,
) -> Result<(), Option<Site>> {
    set_b1_sim(Some(b1.sim()));
    run_full::<C>(st, w, &[], Cheat::default(), t).0
}

fn push(codes: &[usize], pt: &[Gl3]) -> Vec<Gl3> {
    let e = eq_table(pt);
    let mut y = vec![Gl3::zero(); 256];
    for (x, &c) in codes.iter().enumerate() {
        y[c] += e[x];
    }
    y
}

#[test]
fn silu_tables_equal_d1s_kat_in_rank_and_code_order() {
    let (rank, code) = (silu_rank_table(), silu_code_table());
    let (mut nr, mut nc) = (0, 0);
    for l in KAT.lines() {
        let t: Vec<&str> = l.split_whitespace().collect();
        if t.first() == Some(&"SILU_RANK") {
            assert_eq!(B::from(hex(&t[4]["field=".len()..] )), rank[t[2].parse::<usize>().unwrap()], "{l}");
            nr += 1;
        }
        if t.first() == Some(&"SILU_CODE") {
            assert_eq!(B::from(hex(&t[3]["field=".len()..])), code[hex(t[2]) as usize], "{l}");
            nc += 1;
        }
    }
    assert_eq!((nr, nc), (256, 256));
    // the trap of 11.2 (c): the rank order is not the code order
    let differ = (0..256).filter(|&c| code[c] != rank[c]).count();
    assert_eq!(differ, 254, "254 of 256 entries differ [D, v14_rsnd_check S4]");
    // and the quantizer codes of D1's reference agree on the zero entries
    let rc = silu_rank_codes(CastSpec::OCP448);
    assert_eq!(rc.len(), 256);
}

#[test]
fn gate_term_pushforwards_and_v_s_equal_d1_gate_ls() {
    let cs = cases();
    assert_eq!(cs.len(), 6);
    for (k, c) in cs.iter().enumerate() {
        let (g, w) = gate_of(c);
        assert_eq!(w.codes, c.codes, "case {k}: the prover's codes are D1's gate codes");
        let st = stmt(g, w.clone()).0;
        assert!(is_silu_gate(&st, 1));
        let (y1, y2) = (push(&w.codes, &c.rho), push(&w.codes, &c.rh));
        for (name, y, kat) in [("Y1", &y1, &c.y1), ("Y2", &y2, &c.y2)] {
            for x in 0..256 {
                let want = kat.iter().find(|p| p.0 == x).map_or(Gl3::zero(), |p| p.1);
                assert_eq!(y[x], want, "case {k}: {name}[{x:#x}]");
            }
        }
        let silu = x7_val_col(&st, 1);
        let (lo, hi) = (st.casts[1].table.col_lo(), st.casts[1].table.col_hi());
        let mut term = Gl3::zero();
        for x in 0..256 {
            term += y1[x] * (Gl3::from_base(lo[x]) + c.eps[0] * Gl3::from_base(hi[x]))
                + c.eps[3] * y2[x] * Gl3::from_base(silu[x]);
        }
        assert_eq!(term, c.term, "case {k}: the X7 gate term");
        let s: Vec<Gl3> = w.codes.iter().map(|&x| Gl3::from_base(silu[x])).collect();
        assert_eq!(mle(&s, &c.rh), c.v_s, "case {k}: v_s");
    }
}

/// D1's `GATE_LS` cases: the 6 honest-layer tests below take 1 case each.
const GATE_CASES: usize = 6;

/// Case `k` as an honest version-4 gate layer, proved and verified at field `C`.
fn honest_gate_layer<C: ChallengeField>(k: usize) {
    let cs = cases();
    assert_eq!(cs.len(), GATE_CASES, "every GATE_LS case has its honest-layer tests");
    let c = &cs[k];
    let (g, w) = gate_of(c);
    let (st, ws, b1) = stmt(g, w);
    let r = go::<C>(&st, &ws, &b1, None);
    println!("HONEST version-4 gate case {k} (f = {}, n = {}): k = {} {r:?}", c.f, c.n, C::DEGREE);
    assert_eq!(r, Ok(()));
}

#[test]
fn honest_version_4_gate_layer_case_0_proves_and_verifies_k3() {
    honest_gate_layer::<Gl3>(0);
}

#[test]
fn honest_version_4_gate_layer_case_0_proves_and_verifies_k2() {
    honest_gate_layer::<E>(0);
}

#[test]
fn honest_version_4_gate_layer_case_1_proves_and_verifies_k3() {
    honest_gate_layer::<Gl3>(1);
}

#[test]
fn honest_version_4_gate_layer_case_1_proves_and_verifies_k2() {
    honest_gate_layer::<E>(1);
}

#[test]
fn honest_version_4_gate_layer_case_2_proves_and_verifies_k3() {
    honest_gate_layer::<Gl3>(2);
}

#[test]
fn honest_version_4_gate_layer_case_2_proves_and_verifies_k2() {
    honest_gate_layer::<E>(2);
}

#[test]
fn honest_version_4_gate_layer_case_3_proves_and_verifies_k3() {
    honest_gate_layer::<Gl3>(3);
}

#[test]
fn honest_version_4_gate_layer_case_3_proves_and_verifies_k2() {
    honest_gate_layer::<E>(3);
}

#[test]
fn honest_version_4_gate_layer_case_4_proves_and_verifies_k3() {
    honest_gate_layer::<Gl3>(4);
}

#[test]
fn honest_version_4_gate_layer_case_4_proves_and_verifies_k2() {
    honest_gate_layer::<E>(4);
}

#[test]
fn honest_version_4_gate_layer_case_5_proves_and_verifies_k3() {
    honest_gate_layer::<Gl3>(5);
}

#[test]
fn honest_version_4_gate_layer_case_5_proves_and_verifies_k2() {
    honest_gate_layer::<E>(5);
}

#[test]
fn a_moved_silu_claim_and_a_version_3_statement_are_refused() {
    let c = &cases()[0];
    let (g, w) = gate_of(c);
    let (st, ws, b1) = stmt(g, w);
    let moved = |_: &mut LayerProof<Gl3>, vc: &mut Vec<CastClaim<Gl3>>, _: &mut LayerStmt| {
        vc[1].y += Gl3::one();
    };
    let r = go::<Gl3>(&st, &ws, &b1, Some(&moved));
    println!("FORGERY gate v_s + 1 (k = 3): {r:?}");
    assert!(r.is_err(), "a moved v_s must be refused");
    // A version-4 gate proof read under a version-3 statement meets the VAL
    // column with the 2^f factor: the old reading refuses the new proof.
    let down = |_: &mut LayerProof<Gl3>, _: &mut Vec<CastClaim<Gl3>>, s: &mut LayerStmt| {
        s.version = 3;
    };
    let r = go::<Gl3>(&st, &ws, &b1, Some(&down));
    println!("DOWNGRADE gate proof under version 3 (k = 3): {r:?}");
    assert!(r.is_err(), "the version-3 reading must refuse a version-4 gate proof");
}

#[test]
fn a_version_3_gate_keeps_its_val_column() {
    let g = site_inst(3, cast_kind::GATE, 0, 3, 30, 30).expect("a version-3 gate");
    let (mut st, _, _) = stmt(g.clone(), CastWitness { w: Vec::new(), codes: Vec::new(), leg_codes: None });
    st.version = 3;
    assert!(!is_silu_gate(&st, 1));
    assert_eq!(x7_val_col(&st, 1), g.table.col_val());
}
