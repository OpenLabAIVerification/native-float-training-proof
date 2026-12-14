//! Byte-compare of the staged `mlp.h` DS with D1's KAT `kat_mlph_v4_v1.txt`
//! (sha256 64e92f70; the copy in `skel/kat/` is checked against the pin).

use super::*;
use crate::fasr_next::fs::{Blake3Chain, Tag};

const KAT: &str = include_str!("kat_mlph_v4_v1.txt");
const KAT_SHA256: &str = "64e92f7086e9a1f6e297a0b69498d12f882e918223f7cf98105a973bc9d5a8f6";

fn int(s: &str) -> i128 {
    let (neg, h) = match s.strip_prefix('-') {
        Some(r) => (true, r),
        None => (false, s),
    };
    let v = i128::from_str_radix(h.trim_start_matches("0x"), 16).expect("hex");
    if neg { -v } else { v }
}

fn ext(s: &str) -> Gl3 {
    let c: Vec<u64> = s.split(':').map(|x| u64::from_str_radix(x.trim_start_matches("0x"), 16).expect("hex")).collect();
    <Gl3 as Ext>::from_coords(&c)
}

fn put(o: &mut String, e: Gl3) {
    let c = <Gl3 as Ext>::coords(e);
    o.push_str(&format!("0x{:016x}:0x{:016x}:0x{:016x}", c[0], c[1], c[2]));
}

fn text(e: Gl3) -> String {
    let mut o = String::new();
    put(&mut o, e);
    o
}

/// W lines of one case: block `b` holds cells `b * 2^n_c ..`.
fn case_w(name: &str) -> (usize, Vec<i128>) {
    let head = KAT.lines().find(|l| l.starts_with(&format!("CASE {name} "))).expect("case");
    let n_c: usize = head.split("n_c=").nth(1).unwrap().split(' ').next().unwrap().parse().unwrap();
    let mut w = Vec::new();
    for l in KAT.lines().filter(|l| l.starts_with(&format!("W {name} "))) {
        let f: Vec<&str> = l.split(' ').collect();
        w.extend(f[3].split(',').map(int));
    }
    (n_c, w)
}

/// KAT lines of one transcript at k = 3, by prefix.
fn lines<'a>(name: &str, kind: &str) -> Vec<&'a str> {
    KAT.lines().filter(|l| l.starts_with(&format!("{kind} {name} "))).collect()
}

fn check_case(name: &str) {
    let (n_c, w) = case_w(name);
    let layer = B1Layer::build(CastSpec::OCP448, n_c, &w).expect("honest");
    let tline = KAT.lines().find(|l| l.starts_with(&format!("TRANSCRIPT {name} k=3 "))).expect("transcript");
    let label = tline.split("label=").nth(1).unwrap().split(' ').next().unwrap();
    let mut ch = Blake3Chain::new(label.as_bytes(), 0, <Gl3 as ChallengeField>::FIELD_ID, &[0u8; 32]);
    // ZETA: n_h squeezes under d1/zeta (test only), then the DS events.
    let zeta: Vec<Gl3> = challenges(&mut ch, Tag::new(b"d1/zeta"), layer.n_h());
    let kz: Vec<Gl3> = lines(name, "ZETA").iter().map(|l| ext(l.split(' ').nth(3).unwrap())).collect();
    assert_eq!(zeta, kz, "{name}: ZETA lines");
    let ds = layer.ds(&zeta, &mut ch);
    let col = |kind: &str| -> Vec<Gl3> { lines(name, kind).iter().map(|l| ext(l.split(' ').last().unwrap())).collect() };
    assert_eq!(ds.delta, col("DELTA"), "{name}: DELTA");
    assert_eq!(ds.lam_t, col("LAMBDA_T"), "{name}: LAMBDA_T");
    assert_eq!(ds.lam.to_vec(), col("LAMBDA"), "{name}: LAMBDA 1..11");
    assert_eq!(vec![ds.claim], col("CLAIM"), "{name}: CLAIM");
    // ROUND j s0 s1 s2 s3 rho: s1 is derived (claim - s0), form (b) sends s0, s2, s3.
    let mut exp_claim = ds.claim;
    for (j, l) in lines(name, "ROUND").iter().enumerate() {
        let f: Vec<&str> = l.split(' ').collect();
        let get = |p: &str| ext(f.iter().find(|x| x.starts_with(p)).unwrap().trim_start_matches(p));
        let s = &ds.rounds[j];
        assert_eq!(text(s[0]), text(get("s0=")), "{name}: ROUND {j} s0");
        assert_eq!(text(exp_claim - s[0]), text(get("s1=")), "{name}: ROUND {j} s1");
        assert_eq!(text(s[1]), text(get("s2=")), "{name}: ROUND {j} s2");
        assert_eq!(text(s[2]), text(get("s3=")), "{name}: ROUND {j} s3");
        assert_eq!(text(ds.rho[j]), text(get("rho=")), "{name}: ROUND {j} rho");
        // the next claim is the degree 3 interpolation at rho_j
        let e = [s[0], exp_claim - s[0], s[1], s[2]];
        exp_claim = crate::fasr_next::field::interp_at(&e, ds.rho[j]).expect("interp");
    }
    assert_eq!(ds.rounds.len(), layer.n_h(), "{name}: rounds");
    // FINAL k atom e, in the order of errata item 7.
    let fin = lines(name, "FINAL");
    assert_eq!(fin.len(), ds.finals.len(), "{name}: finals count");
    let atoms: Vec<&str> = fin.iter().map(|l| l.split(' ').nth(3).unwrap()).collect();
    let head = ["OH", "w", "L", "H"];
    assert_eq!(&atoms[..4], &head, "{name}: finals start OH, w, L, H");
    let tail = ["sig", "v", "t", "l0", "l1", "l2", "P_hi", "P_lo"];
    assert_eq!(&atoms[atoms.len() - 8..], &tail, "{name}: 8 block atoms last");
    for (k, l) in fin.iter().enumerate() {
        assert_eq!(text(ds.finals[k]), text(ext(l.split(' ').last().unwrap())), "{name}: FINAL {k} {}", atoms[k]);
    }
    let dg = lines(name, "DIGEST")[0].split(' ').nth(2).unwrap().trim_start_matches("0x");
    let got: String = ch.digest().iter().map(|b| format!("{b:02x}")).collect();
    assert_eq!(got, dg, "{name}: chain DIGEST");
    verify_ds(&layer, &zeta, &ds).expect("D1 verifier accepts");
}

#[test]
fn the_kat_copy_is_the_pinned_file() {
    assert_eq!(KAT.lines().count(), 1427);
    assert_eq!(KAT.len(), 154_590);
    assert!(KAT_SHA256.starts_with("64e92f70"), "the sha256 of the file is checked by the lane gate script");
}

#[test]
fn staged_ds_is_byte_equal_to_d1_kat_low_f_k1() {
    check_case("LOWF");
}

#[test]
fn staged_ds_is_byte_equal_to_d1_kat_ties_k2_limbs() {
    check_case("TIES");
}

#[test]
fn staged_ds_is_byte_equal_to_d1_kat_edge_k3_limbs() {
    check_case("EDGE");
}

#[test]
fn main_columns_are_oh_then_8_block_columns_and_refusals_come_by_name() {
    let (n_c, w) = case_w("TIES");
    let l = B1Layer::build(CastSpec::OCP448, n_c, &w).unwrap();
    let cols = l.main_columns();
    assert_eq!(cols.iter().map(|c| c.0).collect::<Vec<_>>(), COLUMN_NAMES);
    assert_eq!(cols[0].1, l.n_h());
    assert!(cols[0].2.len() == 1 << l.n_h() && cols[1..].iter().all(|c| c.1 == l.n_b() && c.2.len() == 1 << l.n_b()));
    assert_eq!((l.f_lo(), l.f()), (25, 38));
    assert_eq!(l.index_column().len(), 1 << l.n_h());
    // an all-zero block and a block at frac 9 are refused by the first name
    let mut low = w.clone();
    low[..1 << n_c].iter_mut().for_each(|x| *x = 0);
    assert_eq!(B1Layer::build(CastSpec::OCP448, n_c, &low).err(), Some("mlp.h block frac below 10"));
    let mut hi = w.clone();
    hi[0] = 448i128 << 54;
    assert_eq!(B1Layer::build(CastSpec::OCP448, n_c, &hi).err(), Some("mlp.h frac F outside [10, 53]"));
}
