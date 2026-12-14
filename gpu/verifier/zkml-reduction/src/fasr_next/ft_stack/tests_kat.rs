//! Replay of E1's KAT of the stacked FT at version 4 (spec 11.9b (a)): the
//! verifier author's `verify_ft_stacked` on E1's bytes. The data part of
//! `E1/b2/kat_b2_v1.txt` (12 header lines dropped) has sha256 222cbc48, the
//! digest of E1's gate output. Separate author: E1's host model wrote it.

use super::*;
use crate::fasr_next::field::{B, gl3::Gl3};
use crate::fasr_next::fs::Blake3Chain;
use crate::fasr_next::site::{clear_reject, last_reject};

pub(crate) type C = Gl3;
const KAT: &str = include_str!("kat_b2_v1_data.txt");

fn el(s: &str) -> C {
    let c: Vec<B> = s.split(',').map(|h| B::from(u64::from_str_radix(h, 16).unwrap())).collect();
    C::from_coords(&c).unwrap()
}

pub(crate) struct Case {
    pub(crate) n: usize,
    pub(crate) tabs: Vec<(bool, Vec<C>, Vec<C>)>, // (sent_q, P table, Q table)
    pub(crate) pr: StackProof<C>,
    pub(crate) zn: Vec<C>,
    pub(crate) digest: String,
}

fn mle_ext(t: &[C], z: &[C]) -> C {
    let mut cur = t.to_vec();
    for &zi in z {
        cur = cur.chunks(2).map(|p| p[0] + zi * (p[1] - p[0])).collect();
    }
    cur[0]
}

pub(crate) fn parse() -> Vec<(String, Case)> {
    let mut out = Vec::new();
    let mut cur: Option<(String, Case, Vec<(usize, usize, Vec<C>)>)> = None;
    let (mut k, mut big_n) = (0usize, 0usize);
    for l in KAT.lines() {
        let w: Vec<&str> = l.split_whitespace().collect();
        match w[0] {
            "CASE" => {
                let kv = |key: &str| -> usize { w.iter().find_map(|x| x.strip_prefix(&format!("{key}="))).unwrap().parse().unwrap() };
                (k, big_n) = (kv("k"), kv("N"));
                let pr = StackProof { roots: vec![], layers: vec![], unstack: vec![] };
                let c = Case { n: kv("n"), tabs: vec![], pr, zn: vec![], digest: String::new() };
                cur = Some((w[1].into(), c, vec![]));
            }
            "TREE" => {
                let (_, c, _) = cur.as_mut().unwrap();
                c.tabs.push((w[3] == "sent=q", vec![], vec![]));
            }
            "LEAF" => {
                let (_, c, _) = cur.as_mut().unwrap();
                let (t, x): (usize, usize) = (w[1].parse().unwrap(), w[3].parse().unwrap());
                let v = el(w[4]);
                let tab = if w[2] == "P" { &mut c.tabs[t].1 } else { &mut c.tabs[t].2 };
                assert_eq!(tab.len(), x, "LEAF lines in index order");
                tab.push(v);
            }
            "ROOT" => {
                let (_, c, _) = cur.as_mut().unwrap();
                let t: usize = w[1].parse().unwrap();
                if w[2] == "P" {
                    c.pr.roots.push([el(w[3]), C::zero()]);
                } else {
                    c.pr.roots[t][1] = el(w[3]);
                }
            }
            "LAYER" => {
                let (_, c, _) = cur.as_mut().unwrap();
                c.pr.layers.push(StackLayer { rounds: vec![], children: [C::zero(); 4] });
            }
            "ROUND" => {
                let (_, c, _) = cur.as_mut().unwrap();
                let l = c.pr.layers.last_mut().unwrap();
                l.rounds.push(vec![el(w[4]), el(w[6])]);
            }
            "CHILDREN" => {
                let (_, c, _) = cur.as_mut().unwrap();
                c.pr.layers.last_mut().unwrap().children = [el(w[3]), el(w[5]), el(w[7]), el(w[9])];
            }
            "UNSTACK" => cur.as_mut().unwrap().1.pr.unstack.push(el(w[2])),
            "ZN" => cur.as_mut().unwrap().1.zn.push(el(w[2])),
            "CHAIN_DIGEST" => cur.as_mut().unwrap().1.digest = w[1].into(),
            "END" => {
                let (name, c, _) = cur.take().unwrap();
                assert_eq!(c.pr.layers.len(), big_n - k, "layers of {name}");
                out.push((name, c));
            }
            _ => {}
        }
    }
    out
}

fn hex(b: [u8; 32]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

pub(crate) fn run(c: &Case) -> (Option<FtOut<C>>, String) {
    let mut ch = Blake3Chain::new_versioned(4, b"fasr-b2-kat", 0, C::FIELD_ID, &[7u8; 32]);
    let public = |t: usize, z: &[C]| {
        let (q, p, qq) = &c.tabs[t];
        if *q { Public::Num(mle_ext(p, z)) } else { Public::Den(mle_ext(qq, z)) }
    };
    let out = verify_ft_stacked(c.tabs.len(), c.n, &c.pr, &public, &mut ch);
    (out, hex(ch.digest()))
}

#[test]
fn e1s_stacked_ft_kat_replays_on_the_verifier_of_record_v144() {
    let cases = parse();
    assert_eq!(cases.len(), 2);
    for (name, c) in &cases {
        let (out, dg) = run(c);
        let out = out.unwrap_or_else(|| panic!("{name}: refused at {:?}", last_reject()));
        assert_eq!(dg, c.digest, "{name}: chain digest");
        assert_eq!(out.zeta, c.zn[..c.n], "{name}: zeta_leaf");
        println!("KAT b2 {name}: ACCEPTED, zeta_leaf and chain digest {} equal E1's (data part sha256 222cbc48)", &dg[..8]);
        // Mutants: 1 byte of a round, of the unstack, of a root: refused.
        for (what, f) in [
            ("round", Box::new(|c: &mut Case| c.pr.layers.last_mut().unwrap().rounds[0][1] += C::one()) as Box<dyn Fn(&mut Case)>),
            ("unstack", Box::new(|c: &mut Case| c.pr.unstack[0] += C::one())),
            ("root", Box::new(|c: &mut Case| c.pr.roots[0][0] += C::one())),
        ] {

            let mut m = Case { n: c.n, tabs: c.tabs.clone(), pr: c.pr.clone(), zn: vec![], digest: String::new() };
            f(&mut m);
            clear_reject();
            let (o, _) = run(&m);
            println!("KAT b2 {name} mutant {what}: {}", if o.is_none() { format!("REJECTED at {:?}", last_reject()) } else { "ACCEPTED".into() });
            assert!(o.is_none(), "{name} {what}");
        }
    }
}
