//! First honest ACCEPT: MREF KAT unstack v1 (DEV, d0 v2 text; v3 D14 pad
//! coefficient not covered, pads enter as the verifier's own input).
use super::super::E;
use super::*;
use crate::goldilocks::{Goldilocks, Goldilocks3};

fn kat_path() -> String {
    std::env::var("MV2_KAT_DIR")
        .expect("Set MV2_KAT_DIR to the reviewed MREF KAT fixture directory")
        + "/mref_kat_unstack_v1.txt"
}

fn e3(s: &str) -> E {
    let v: Vec<u64> = s.trim_matches(|c| c == '(' || c == ')').split(',').map(|h| u64::from_str_radix(h, 16).unwrap()).collect();
    assert_eq!(v.len(), 3);
    Goldilocks3::new(Goldilocks::from(v[0]), Goldilocks::from(v[1]), Goldilocks::from(v[2]))
}

fn field<'a>(line: &'a str, k: &str) -> &'a str {
    let pat = format!(" {}=", k);
    let i = line.find(&pat).unwrap_or_else(|| panic!("no field {} in {}", k, line)) + pat.len();
    let rest = &line[i..];
    let end = if rest.starts_with('[') { rest.find(']').unwrap() + 1 } else { rest.find(' ').unwrap_or(rest.len()) };
    &rest[..end]
}

fn pts(s: &str) -> Vec<E> {
    s.trim_matches(|c| c == '[' || c == ']').split(';').map(e3).collect()
}

fn load() -> (Vec<(String, Inst)>, String, usize) {
    let txt = std::fs::read_to_string(kat_path()).expect("KAT file must exist (R-295)");
    let z = || E::zero();
    let hc = || HalfClaim { public_half: z(), pads: z(), value: z(), terms: vec![] };
    let mut v: Vec<(String, Inst)> = vec![];
    let mut count = String::new();
    let mut sg = 0;
    for l in txt.lines() {
        let k = l.split(' ').next().unwrap();
        if l.starts_with('#') || k.is_empty() || k == "BODY_SHA256" {
            continue;
        }
        if k == "COUNT" {
            count = l.into();
            continue;
        }
        if k == "SCALARGROUP" {
            // d0 D14: coef = c_w (1+X)(1+X^2), value = c_w u, point as the masks
            let x = gen_x();
            let one = E::one();
            let cw = e3(field(l, "c_w"));
            assert_eq!(e3(field(l, "coef")), cw * (one + x) * (one + x * x));
            assert_eq!(e3(field(l, "value")), cw * e3(field(l, "u")));
            sg += 1;
            continue;
        }
        let name = field(l, "name").to_string();
        if k == "INST" {
            v.push((name, Inst { kinds: field(l, "kinds").into(), zeta_tree: vec![], zeta_leaf: vec![], true_pq: [z(); 2], kids: [z(); 4], kappa_m: z(), u: [z(); 4], masked_pq: [z(); 2], halves: [hc(), hc()] }));
            continue;
        }
        assert_eq!(v.last().unwrap().0, name);
        let i = &mut v.last_mut().unwrap().1;
        match k {
            "POINT" => {
                i.zeta_leaf = pts(field(l, "zeta_leaf"));
                i.zeta_tree = pts(field(l, "zeta_tree"));
            }
            "BOTTOM" => {
                i.true_pq = [e3(field(l, "P_true")), e3(field(l, "Q_true"))];
                i.kids = [e3(field(l, "a0")), e3(field(l, "a1")), e3(field(l, "b0")), e3(field(l, "b1"))];
            }
            "MASKEDBOTTOM" => {
                i.kappa_m = e3(field(l, "kappa_m"));
                i.u = [e3(field(l, "u_a0")), e3(field(l, "u_a1")), e3(field(l, "u_b0")), e3(field(l, "u_b1"))];
                i.masked_pq = [e3(field(l, "P_masked")), e3(field(l, "Q_masked"))];
            }
            "CLAIM" => {
                let h = if field(l, "half") == "P" { 0 } else { 1 };
                i.halves[h].public_half = e3(field(l, "public_half"));
                i.halves[h].pads = e3(field(l, "pads"));
                i.halves[h].value = e3(field(l, "value"));
            }
            "TERMLIN" => {
                let h = if field(l, "half") == "P" { 0 } else { 1 };
                let r = field(l, "ref");
                let kind = if field(l, "kind") == "leaf" {
                    Kind::Leaf(r[1..2].parse().unwrap())
                } else {
                    Kind::Mask(r[r.len() - 1..].parse().unwrap())
                };
                assert_eq!(field(l, "j").parse::<usize>().unwrap(), i.halves[h].terms.len());
                i.halves[h].terms.push(Term { kind, point: pts(field(l, "point")), coef: e3(field(l, "coef")) });
            }
            _ => panic!("unknown line kind {}", k),
        }
    }
    (v, count, sg)
}

fn cnt(count: &str, k: &str) -> usize {
    field(count, k).parse().unwrap()
}

#[test]
fn unstack_kat_honest_accept() {
    let (v, count, sg) = load();
    let claims: usize = v.len() * 2;
    let terms: usize = v.iter().map(|(_, i)| i.halves[0].terms.len() + i.halves[1].terms.len()).sum();
    assert_eq!((v.len(), claims, terms), (cnt(&count, "instances"), cnt(&count, "claims"), cnt(&count, "terms")));
    assert!(v.len() > 0 && sg == 1);
    let mut checks = 0;
    for (n, i) in &v {
        let c = check_unstack(i).unwrap_or_else(|e| panic!("{}: {}", n, e));
        assert!(c >= 7, "{}: {} checks", n, c);
        checks += c;
    }
    eprintln!("UNSTACK_KAT instances={} claims={} terms={} equalities={}", v.len(), claims, terms, checks);
}

#[test]
fn unstack_kat_mutants_die() {
    let (v, _c, _s) = load();
    let one = E::one();
    let mut killed = 0;
    for (n, i) in &v {
        let mut ms: Vec<(&str, Inst)> = vec![];
        let mut m = i.clone();
        m.halves[0].terms[0].coef += one;
        ms.push(("leaf coef", m));
        let mut m = i.clone();
        let nt = m.halves[1].terms.len();
        m.halves[1].terms[nt - 1].coef = m.halves[1].terms[nt - 1].coef * m.kappa_m.inverse().unwrap();
        ms.push(("kappa dropped", m));
        let mut m = i.clone();
        m.halves[1].value += one;
        ms.push(("value", m));
        let mut m = i.clone();
        m.halves[0].public_half += one;
        ms.push(("public half from elsewhere", m));
        let mut m = i.clone();
        m.halves[1].pads += one;
        ms.push(("pads", m));
        let mut m = i.clone();
        m.masked_pq[0] += one;
        ms.push(("masked bottom", m));
        let mut m = i.clone();
        let nt = m.halves[0].terms.len();
        m.halves[0].terms[nt - 2].point[0] += one;
        ms.push(("mask point", m));
        let mut m = i.clone();
        m.halves[1].terms.pop();
        ms.push(("dropped term", m));
        let mut m = i.clone();
        m.zeta_tree[0] += one;
        ms.push(("zeta_tree", m));
        let mut m = i.clone();
        m.halves[1].terms.swap(0, 1);
        ms.push(("term order (Q)", m));
        for (what, m) in ms {
            assert!(check_unstack(&m).is_err(), "{}: mutant '{}' accepted", n, what);
            killed += 1;
        }
    }
    assert!(killed >= v.len() * 9, "killed {}", killed);
    eprintln!("UNSTACK_KAT mutants killed={}", killed);
}
