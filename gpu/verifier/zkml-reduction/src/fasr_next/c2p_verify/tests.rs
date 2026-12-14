//! KAT acceptance, tampers and forgeries for the separate C2' verifier.

use super::gf::E;
use super::gf::F;
use super::verify::{
    check_header, check_settled, is_hiding, pad_coeffs, pad_coeffs_of, schedule, verify, verify_rec, verify_kat, Claim,
    Commitment, Layout, Params, Refusal, Regime, Shape, Site, Statement, FIELD_GF2, FIELD_GF3, MODE_H1,
    ORACLE_MASK, ZK_COORDS,
};
use crate::fasr_next::field::B;
use crate::fasr_next::fs::{Blake3Chain, FsChain, Tag};

/// A chain that records its events (kind, tag, payload) and forwards them.
pub(crate) struct Rec<C> {
    pub inner: C,
    pub ev: Vec<(u8, &'static [u8], Vec<u8>)>,
}

impl<C: FsChain> Rec<C> {
    pub fn new(inner: C) -> Self {
        Rec { inner, ev: Vec::new() }
    }
    fn payload(&self, tag: &[u8]) -> &[u8] {
        &self.ev.iter().find(|e| e.1 == tag).expect("event").2
    }
}

impl<C: FsChain> FsChain for Rec<C> {
    fn absorb(&mut self, tag: Tag, payload: &[u8]) {
        self.ev.push((0xA5, tag.bytes(), payload.to_vec()));
        self.inner.absorb(tag, payload)
    }
    fn squeeze_coords(&mut self, tag: Tag, k: u32) -> Vec<B> {
        self.ev.push((0x5A, tag.bytes(), Vec::new()));
        self.inner.squeeze_coords(tag, k)
    }
    fn index(&mut self, tag: Tag, n: u64) -> u64 {
        self.ev.push((0x5A, tag.bytes(), Vec::new()));
        self.inner.index(tag, n)
    }
    fn digest(&self) -> [u8; 32] {
        self.inner.digest()
    }
}

pub(crate) const KAT_OPEN: &str = include_str!("kat/c2p_kat_open_v1.3.1.txt");
const KAT_OPEN_PROOF_SHA: &str = "ce8dda1628c3994c8a8bf752067be257deead605c65b1f9df46bf5c5d23dc750";
const KAT_OOD1: &str = include_str!("kat/c2p_kat_open_ood1_v1.3.1.txt");
const KAT_OOD1_PROOF_SHA: &str = "2be3c44f77b5f250947aeef69f9cc7580e4ee78c2fb386ccfb933722f415672c";
const KAT_OPEN_V0: &str = include_str!("kat/c2p_kat_open_v0.txt");

pub(crate) fn unhex(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0, "odd hex");
    (0..s.len() / 2).map(|i| u8::from_str_radix(&s[2 * i..2 * i + 2], 16).expect("hex")).collect()
}

pub(crate) fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

#[derive(Clone)]
pub(crate) struct Kat {
    pub seeds: Vec<u64>,
    pub params: Params,
    pub t0: u32,
    pub t_tail: u32,
    pub cs: Vec<Commitment>,
    pub claims: Vec<Vec<Claim>>,
    pub proof: Vec<u8>,
    pub digest: Vec<u8>,
    /// H1 KATs: ZKPOINT coordinates and ZKVAL values in `k` order.
    pub zk_points: Vec<E>,
    pub zk_vals: Vec<E>,
}

fn kv(line: &str) -> std::collections::HashMap<&str, &str> {
    line.split_whitespace().filter_map(|w| w.split_once('=')).collect()
}

pub(crate) fn parse_kat(text: &str) -> Kat {
    let mut params = None;
    let (mut t0, mut t_tail) = (0, 0);
    let mut cs = Vec::new();
    let mut claims: Vec<Vec<Claim>> = Vec::new();
    let mut proof = Vec::new();
    let mut digest = Vec::new();
    let mut want_len = 0usize;
    let mut proof_sha = String::new();
    let mut seeds = Vec::new();
    let (mut zk_points, mut zk_vals) = (Vec::new(), Vec::new());
    let num = |s: &str| -> u64 {
        if let Some(h) = s.strip_prefix("0x") { u64::from_str_radix(h, 16).unwrap() } else { s.parse().unwrap() }
    };
    for line in text.lines() {
        let head = line.split_whitespace().next().unwrap_or("");
        let m = kv(line);
        match head {
            "PARAMS" => {
                params = Some(Params {
                    rate0: num(m["rate0"]) as u32,
                    rate_tail: num(m["rate_tail"]) as u32,
                    fold: num(m["fold"]) as u32,
                    final_log: num(m["final_log"]) as u32,
                    sec_bits: num(m["sec_bits"]) as u32,
                    ood: num(m["ood"]) as u32,
                });
                t0 = num(m["t0"]) as u32;
                t_tail = num(m["t_tail"]) as u32;
            }
            "COMMIT" => {
                assert_eq!(num(m["x"]) as usize, cs.len());
                seeds.push(m.get("cells_seed").map(|s| num(s)).unwrap_or(0));
                let mode = m.get("mode").or(m.get("salted")).map(|s| num(s) as u8).expect("mode or salted");
                cs.push(Commitment {
                    root: unhex(m["root"]).try_into().unwrap(),
                    log_n: num(m["log_n"]) as u32,
                    log_m: num(m["log_m"]) as u32,
                    layer: num(m["layer"]) as u32,
                    oracle: num(m["oracle"]) as u32,
                    mode,
                });
                claims.push(Vec::new());
            }
            "CLAIM" => {
                let x = num(m["x"]) as usize;
                let pb = unhex(m["point"]);
                claims[x].push(Claim {
                    offset: num(m["offset"]),
                    log_size: num(m["log_size"]) as u32,
                    point: pb.chunks(24).map(|c| E::from_bytes(c).expect("canonical point")).collect(),
                    value: E::from_bytes(&unhex(m["value"])).expect("canonical value"),
                });
            }
            "PROOF" => {
                want_len = num(m["len"]) as usize;
                proof_sha = m["sha256"].to_string();
            }
            "TRANSCRIPT" => digest = unhex(m["final_digest"]),
            "ZKPOINT" => {
                assert_eq!(num(m["k"]) as usize, zk_points.len());
                zk_points.push(E::from_bytes(&unhex(m["coordinate"])).expect("canonical"));
            }
            "ZKVAL" => {
                assert_eq!(num(m["k"]) as usize, zk_vals.len());
                zk_vals.push(E::from_bytes(&unhex(m["value"])).expect("canonical"));
            }
            "PROOF_HEX" => proof = unhex(line.split_whitespace().nth(1).unwrap()),
            _ => {}
        }
    }
    assert_eq!(proof.len(), want_len, "PROOF len");
    {
        use sha2::Digest;
        assert_eq!(hex(&sha2::Sha256::digest(&proof)), proof_sha, "PROOF sha256");
    }
    Kat { seeds, params: params.expect("PARAMS"), t0, t_tail, cs, claims, proof, digest, zk_points, zk_vals }
}

/// The v1.3.1 KAT chain: spec 2.2 init of a v1.3 statement (minor 3).
pub(crate) fn kat_chain() -> Blake3Chain {
    Blake3Chain::new_versioned(3, b"c2p-kat", 1, FIELD_GF3, &[0u8; 32])
}

/// The auditor's view of a test opening: its header, GF(p^3), Unique.
pub(crate) fn statement_of(p: &Params, cs: &[Commitment]) -> Statement {
    Statement {
        field_id: FIELD_GF3,
        regime: Regime::Unique,
        params: *p,
        layer: cs[0].layer,
        mode: cs[0].mode,
        shapes: cs.iter().map(|c| Shape { log_n: c.log_n, log_m: c.log_m, oracle: c.oracle }).collect(),
    }
}

pub(crate) fn run(k: &Kat, proof: &[u8]) -> Result<[u8; 32], Refusal> {
    let mut ch = kat_chain();
    verify_kat(&mut ch, &statement_of(&k.params, &k.cs), &k.params, &k.cs, &k.claims, proof)?;
    Ok(ch.digest())
}

#[test]
fn kat_open_v131_accepts() {
    use sha2::Digest;
    for (name, text, sha, ood) in [("ood 0", KAT_OPEN, KAT_OPEN_PROOF_SHA, 0), ("ood 1", KAT_OOD1, KAT_OOD1_PROOF_SHA, 1)] {
        let k = parse_kat(text);
        assert_eq!(hex(&sha2::Sha256::digest(&k.proof)), sha, "{name}");
        assert_eq!(k.params.ood, ood);
        assert_eq!(k.cs.iter().map(|c| c.oracle).collect::<Vec<_>>(), vec![1, 2, 3]);
        let s = super::verify::schedule(&k.params, &k.cs, &k.claims).unwrap();
        assert_eq!((s.t0, s.t_tail), (k.t0, k.t_tail));
        let d = run(&k, &k.proof).unwrap_or_else(|e| panic!("{name}: honest KAT refused: {e:?}"));
        assert_eq!(hex(&d), hex(&k.digest), "{name}: final transcript digest");
        println!("KAT open v1.3.1 {name}: ACCEPT ({} B), digest {} equal", k.proof.len(), hex(&d));
    }
}

/// The v0 KAT (oracle ids 0-2, minor 2) is history: its oracle 0 is refused
/// before any transcript event.
#[test]
fn kat_open_v0_refused_oracle_0() {
    let k = parse_kat(KAT_OPEN_V0);
    let mut ch = Blake3Chain::new_versioned(2, b"c2p-kat", 1, FIELD_GF3, &[0u8; 32]);
    let before = ch.digest();
    let r = verify_kat(&mut ch, &statement_of(&k.params, &k.cs), &k.params, &k.cs, &k.claims, &k.proof);
    assert_eq!(r.as_ref().map_err(|e| e.site), Err(Site::Input), "{r:?}");
    assert_eq!(ch.digest(), before);
}

/// Commitments and 1 claim per data commitment for a statement's shapes.
fn shaped_input(st: &Statement) -> (Vec<Commitment>, Vec<Vec<Claim>>) {
    let cs: Vec<Commitment> = st
        .shapes
        .iter()
        .map(|s| Commitment { root: [0; 32], log_n: s.log_n, log_m: s.log_m, layer: st.layer, oracle: s.oracle, mode: st.mode })
        .collect();
    let one = Claim { offset: 0, log_size: 0, point: vec![], value: E::ZERO };
    let cl = cs.iter().map(|c| if c.oracle == ORACLE_MASK { vec![] } else { vec![one.clone()] }).collect();
    (cs, cl)
}

#[test]
fn settled_statement_matches_spec() {
    let st = Statement::settled(7, false, false);
    assert_eq!((st.params, st.mode), (super::verify::SETTLED, 0));
    let sh: Vec<(u32, u32, u32)> = st.shapes.iter().map(|s| (s.log_n, s.log_m, s.oracle)).collect();
    assert_eq!(sh, vec![(31, 6, 1), (21, 3, 2), (27, 3, 3)]);
    assert_eq!(Statement::settled(7, false, true).shapes[0], Shape { log_n: 33, log_m: 8, oracle: 1 });
    for a in [false, true] {
        let hs = Statement::settled(7, true, a);
        assert_eq!(hs.mode, MODE_H1);
        assert_eq!(hs.shapes[3], Shape { log_n: 27, log_m: 2, oracle: 4 }, "ZK mask (ell_max + 2, 2)");
        let (cs, cl) = shaped_input(&hs);
        let s = schedule(&hs.params, &cs, &cl).unwrap();
        assert_eq!((s.ell_max, s.ell[3]), (25, 25));
    }
    let (cs, cl) = shaped_input(&st);
    let s = schedule(&st.params, &cs, &cl).unwrap();
    let q = s.t0 + s.t_tail * s.tails.len() as u32;
    assert_eq!((s.ell_max, s.tails.len(), s.fm, s.t0, s.t_tail, q), (25, 4, 9, 189, 155, 809));
}

/// YELLOW-RV-1: verify() itself accepts only a settled statement. A
/// hand-built one with sec_bits 1 passes the statement compare and the input
/// checks, and verify() refuses it with 0 transcript events.
#[test]
fn verify_refuses_a_statement_off_the_settled_point() {
    let mut n = 0;
    for hiding in [false, true] {
        for option_a in [false, true] {
            let st = Statement::settled(3, hiding, option_a);
            assert_eq!(check_settled(&st), Ok(()));
            let mut cases: Vec<(&str, Statement)> = Vec::new();
            let mut s1 = st.clone();
            s1.params.sec_bits = 1;
            cases.push(("sec_bits 1", s1));
            let mut s2 = st.clone();
            s2.params.final_log = 3;
            cases.push(("final_log 3 (KAT Params)", s2));
            let mut s3 = st.clone();
            if hiding {
                s3.params.rate_tail = 2;
                cases.push(("rate_tail 2", s3));
            } else {
                s3.mode = 1;
                cases.push(("mode 1 (salted only)", s3));
            }
            let mut s4 = st.clone();
            s4.shapes[1].log_n = 22;
            cases.push(("cast Y (22, 3)", s4));
            for (name, bad) in cases {
                let (cs, cl) = shaped_input(&bad);
                // Without check_settled the statement and input checks pass.
                assert!(schedule(&bad.params, &cs, &cl).is_ok(), "{name}");
                assert!(check_header(&bad, &bad.params, &cs).is_ok(), "{name}");
                let mut ch = Rec::new(kat_chain());
                let r = verify(&mut ch, &bad, &bad.params, &cs, &cl, &[0u8; 4096]);
                let e = r.expect_err(name);
                assert_eq!(e.site, Site::Statement, "{name}: {e:?}");
                assert!(ch.ev.is_empty(), "{name}: {} events", ch.ev.len());
                println!("SETTLED hiding={hiding} option_a={option_a} {name:<26} REFUSE Statement ({}), 0 events", e.why);
                n += 1;
            }
        }
    }
    // The KAT statements are not settled: verify() refuses them too.
    for text in [KAT_OPEN, KAT_H1K3] {
        let k = parse_kat(text);
        let mut ch = Rec::new(kat_chain());
        let r = verify(&mut ch, &statement_of(&k.params, &k.cs), &k.params, &k.cs, &k.claims, &k.proof);
        assert_eq!(r.map_err(|e| e.site), Err(Site::Statement));
        assert!(ch.ev.is_empty());
        n += 1;
    }
    println!("SETTLED {n} off-point statements refused inside verify(), 0 events each");
}

#[test]
fn query_counts_settled_point() {
    use super::verify::query_count;
    assert_eq!(query_count(128, 2), 189);
    assert_eq!(query_count(128, 3), 155);
    assert_eq!(query_count(128, 1), 309);
}


pub(crate) fn layout(k: &Kat) -> Layout {
    let mut lay = Layout::default();
    let mut ch = kat_chain();
    let st = statement_of(&k.params, &k.cs);
    verify_rec(&mut ch, &st, &k.params, &k.cs, &k.claims, &k.proof, Some(&mut lay)).expect("honest");
    lay
}

fn e_bytes(v: &[E]) -> Vec<u8> {
    v.iter().flat_map(|e| e.to_bytes()).collect()
}

fn e_at(b: &[u8], off: usize) -> E {
    E::from_bytes(&b[off..off + 24]).expect("canonical")
}

fn e_put(b: &mut [u8], off: usize, e: E) {
    b[off..off + 24].copy_from_slice(&e.to_bytes());
}

fn e_add1(b: &mut [u8], off: usize) {
    let e = e_at(b, off) + E::ONE;
    e_put(b, off, e);
}

/// One tamper: a new statement, public input or proof, and the check that
/// must refuse.
struct Tamper {
    name: &'static str,
    want: Site,
    kat: Kat,
    st: Statement,
}

fn clone_kat(k: &Kat) -> Kat {
    k.clone()
}

fn byte_tampers(k: &Kat, lay: &Layout) -> Vec<Tamper> {
    let mut out = Vec::new();
    let mut add = |name: &'static str, want: Site, f: &dyn Fn(&mut Kat)| {
        let mut t = clone_kat(k);
        f(&mut t);
        assert!(t.proof != k.proof || t.claims != k.claims || t.cs != k.cs || t.params != k.params, "{name}: no change");
        out.push(Tamper { name, want, kat: t, st: statement_of(&k.params, &k.cs) });
    };
    let ell = k.cs.iter().map(|c| c.log_n - c.log_m).max().unwrap() as usize;
    let salt = 32usize;
    let m0 = 1usize << k.cs[0].log_m;
    // Prover messages.
    add("sc_reduce round 2 s0 + 1", Site::ScReduce, &|t| e_add1(&mut t.proof, lay.sc_reduce + 72 * 2));
    add("sc_reduce round 0 s2 + 1", Site::ScReduce, &|t| e_add1(&mut t.proof, lay.sc_reduce + 48));
    add("sc_reduce last round s2 + 1", Site::RowVals, &|t| e_add1(&mut t.proof, lay.sc_reduce + 72 * (ell - 1) + 48));
    add("sc_reduce rounds 0 and 1 swapped", Site::ScReduce, &|t| {
        let a = lay.sc_reduce;
        let r0: Vec<u8> = t.proof[a..a + 72].to_vec();
        let r1: Vec<u8> = t.proof[a + 72..a + 144].to_vec();
        t.proof[a..a + 72].copy_from_slice(&r1);
        t.proof[a + 72..a + 144].copy_from_slice(&r0);
    });
    add("row value X1 row 3 + 1", Site::RowVals, &|t| e_add1(&mut t.proof, lay.row_vals + 24 * (m0 + 3)));
    add("row values X0 rows 0 and 1 swapped", Site::RowVals, &|t| {
        let a = lay.row_vals;
        let r0 = e_at(&t.proof, a);
        let r1 = e_at(&t.proof, a + 24);
        e_put(&mut t.proof, a, r1);
        e_put(&mut t.proof, a + 24, r0);
    });
    add("sc_tail g1 round 1 s1 + 1", Site::ScTail, &|t| e_add1(&mut t.proof, lay.sc_tail + 24));
    add("sc_tail g2 round 1 s0 + 1", Site::ScTail, &|t| e_add1(&mut t.proof, lay.sc_tail + 72 * k.params.fold as usize));
    let fin_rounds_at = lay.sc_tail + 72 * (k.params.fold as usize * lay.tail.len());
    add("final round s0 + 1", Site::FinalSc, &|t| e_add1(&mut t.proof, fin_rounds_at));
    add("last final round s2 + 1", Site::FinalCheck, &|t| e_add1(&mut t.proof, fin_rounds_at + 48));
    add("final message value 0 + 1", Site::FinalQuery, &|t| e_add1(&mut t.proof, lay.final_msg));
    add("final message 1 value short", Site::BaseOpen, &|t| {
        t.proof.drain(lay.final_msg..lay.final_msg + 24);
    });
    add("tail root g1 byte 0 flipped", Site::BaseOpen, &|t| t.proof[lay.tail_roots] ^= 1);
    add("tail root g2 byte 31 flipped", Site::TailOpen, &|t| t.proof[lay.tail_roots + 63] ^= 0x80);
    // Base openings.
    let (q0l0, o0) = lay.base[0][0];
    let _ = q0l0;
    add("base body X0 leaf 0 value 0 + 1", Site::BaseOpen, &|t| {
        let off = o0 + salt;
        let v = u64::from_le_bytes(t.proof[off..off + 8].try_into().unwrap());
        let n = (F::reduce(v) + F::ONE).to_u64();
        t.proof[off..off + 8].copy_from_slice(&n.to_le_bytes());
    });
    add("base body X0 leaf 1 value 5 = p", Site::BaseOpen, &|t| {
        let off = lay.base[0][1].1 + salt + 8 * 5;
        t.proof[off..off + 8].copy_from_slice(&super::gf::P.to_le_bytes());
    });
    add("base body value v + p (non-canonical)", Site::BaseOpen, &|t| {
        let off = lay.base[1][2].1 + salt;
        let v = u64::from_le_bytes(t.proof[off..off + 8].try_into().unwrap());
        if let Some(w) = v.checked_add(super::gf::P) {
            t.proof[off..off + 8].copy_from_slice(&w.to_le_bytes());
        } else {
            t.proof[off..off + 8].copy_from_slice(&super::gf::P.to_le_bytes());
        }
    });
    add("salt bit flipped X2 leaf 5", Site::BaseOpen, &|t| t.proof[lay.base[2][5].1 + 7] ^= 0x10);
    add("salt dropped X1 leaf 4", Site::BaseOpen, &|t| {
        let o = lay.base[1][4].1;
        t.proof.drain(o..o + 32);
    });
    add("path 1 short X1 leaf 0", Site::BaseOpen, &|t| {
        let end = lay.base[1][0].1 + lay.base_leaf[1];
        t.proof.drain(end - 32..end);
    });
    add("path 1 long X0 leaf 2", Site::BaseOpen, &|t| {
        let end = lay.base[0][2].1 + lay.base_leaf[0];
        let extra = t.proof[end - 32..end].to_vec();
        t.proof.splice(end..end, extra);
    });
    add("path sibling bit flipped X0 leaf 3 level 4", Site::BaseOpen, &|t| {
        let off = lay.base[0][3].1 + salt + 8 * m0 + 32 * 4 + 9;
        t.proof[off] ^= 0x01;
    });
    add("opened leaf removed X0 leaf 10", Site::BaseOpen, &|t| {
        let o = lay.base[0][10].1;
        t.proof.drain(o..o + lay.base_leaf[0]);
    });
    add("leaf order X0 leaves 6 and 7 swapped", Site::BaseOpen, &|t| {
        let (a, b) = (lay.base[0][6].1, lay.base[0][7].1);
        let l = lay.base_leaf[0];
        let la = t.proof[a..a + l].to_vec();
        let lb = t.proof[b..b + l].to_vec();
        t.proof[a..a + l].copy_from_slice(&lb);
        t.proof[b..b + l].copy_from_slice(&la);
    });
    add("query index reuse: X2 leaf 9 sent as a copy of leaf 8", Site::BaseOpen, &|t| {
        let (a, b) = (lay.base[2][8].1, lay.base[2][9].1);
        let l = lay.base_leaf[2];
        let la = t.proof[a..a + l].to_vec();
        t.proof[b..b + l].copy_from_slice(&la);
    });
    add("X0 and X1 openings blocks swapped order (X1 first)", Site::BaseOpen, &|t| {
        let s0 = lay.base[0][0].1;
        let s1 = lay.base[1][0].1;
        let e1 = lay.base[2][0].1;
        let b0 = t.proof[s0..s1].to_vec();
        let b1 = t.proof[s1..e1].to_vec();
        let mut v = b1;
        v.extend_from_slice(&b0);
        t.proof[s0..e1].copy_from_slice(&v);
    });
    // Tail openings.
    let width = 1usize << k.params.fold;
    add("tail body g1 leaf 0 value 3 + 1", Site::TailOpen, &|t| e_add1(&mut t.proof, lay.tail[0][0].1 + salt + 24 * 3));
    add("tail body g2 leaf 2 limb 1 = p", Site::TailOpen, &|t| {
        let off = lay.tail[1][2].1 + salt + 24 * 7 + 8;
        t.proof[off..off + 8].copy_from_slice(&super::gf::P.to_le_bytes());
    });
    add("tail salt bit flipped g1 leaf 7", Site::TailOpen, &|t| t.proof[lay.tail[0][7].1] ^= 0x80);
    add("tail path bit flipped g2 leaf 0 level 0", Site::TailOpen, &|t| {
        t.proof[lay.tail[1][0].1 + salt + 24 * width] ^= 0x04;
    });
    add("tail leaf removed g1 leaf 3", Site::TailOpen, &|t| {
        let o = lay.tail[0][3].1;
        t.proof.drain(o..o + lay.tail_leaf[0]);
    });
    add("tail salt dropped g1 leaf 2", Site::TailOpen, &|t| {
        let o = lay.tail[0][2].1;
        t.proof.drain(o..o + 32);
    });
    add("tail path 1 short g1 leaf 1", Site::TailOpen, &|t| {
        let end = lay.tail[0][1].1 + lay.tail_leaf[0];
        t.proof.drain(end - 32..end);
    });
    add("tail path 1 long g1 leaf 2 (leaf 3 shifted)", Site::TailOpen, &|t| {
        let end = lay.tail[0][2].1 + lay.tail_leaf[0];
        let extra = t.proof[end - 32..end].to_vec();
        t.proof.splice(end..end, extra);
    });
    add("tail leaf reuse: g1 leaf 5 sent as a copy of leaf 4", Site::TailOpen, &|t| {
        let (a, b) = (lay.tail[0][4].1, lay.tail[0][5].1);
        let la = t.proof[a..a + lay.tail_leaf[0]].to_vec();
        t.proof[b..b + lay.tail_leaf[0]].copy_from_slice(&la);
    });
    add("tail leaf order g1 leaves 6 and 7 swapped", Site::TailOpen, &|t| {
        let (a, b, l) = (lay.tail[0][6].1, lay.tail[0][7].1, lay.tail_leaf[0]);
        let la = t.proof[a..a + l].to_vec();
        let lb = t.proof[b..b + l].to_vec();
        t.proof[a..a + l].copy_from_slice(&lb);
        t.proof[b..b + l].copy_from_slice(&la);
    });
    // Length.
    add("last byte removed", Site::Shape, &|t| {
        t.proof.pop();
    });
    add("1 byte appended", Site::Shape, &|t| t.proof.push(0));
    add("32 bytes appended", Site::Shape, &|t| t.proof.extend_from_slice(&[0u8; 32]));
    add("empty proof", Site::Shape, &|t| t.proof.clear());
    add("sc_reduce limb = p", Site::Shape, &|t| {
        let o = lay.sc_reduce + 8;
        t.proof[o..o + 8].copy_from_slice(&super::gf::P.to_le_bytes());
    });
    add("row value X0 row 2 limb 1 = p", Site::Shape, &|t| {
        let o = lay.row_vals + 24 * 2 + 8;
        t.proof[o..o + 8].copy_from_slice(&super::gf::P.to_le_bytes());
    });
    add("final message value 1 limb 2 = p", Site::Shape, &|t| {
        let o = lay.final_msg + 24 + 16;
        t.proof[o..o + 8].copy_from_slice(&super::gf::P.to_le_bytes());
    });
    add("sc_tail g1 round 1 s0 limb 1 = p", Site::Shape, &|t| {
        let o = lay.sc_tail + 72 + 8;
        t.proof[o..o + 8].copy_from_slice(&super::gf::P.to_le_bytes());
    });
    // Public input (statement side).
    for c in 0..7usize {
        let names = [
            "claim 0 value + 1",
            "claim 1 value + 1",
            "claim 2 value + 1",
            "claim 3 value + 1",
            "claim 4 value + 1",
            "claim 5 value + 1",
            "claim 6 value + 1",
        ];
        add(names[c], Site::ScReduce, &|t| {
            let mut n = 0;
            for l in t.claims.iter_mut() {
                for cl in l.iter_mut() {
                    if n == c {
                        cl.value = cl.value + E::ONE;
                    }
                    n += 1;
                }
            }
        });
    }
    add("claim point coordinate + 1", Site::ScReduce, &|t| {
        t.claims[1][1].point[2] = t.claims[1][1].point[2] + E::ONE;
    });
    add("claim slot moved (aligned)", Site::ScReduce, &|t| t.claims[0][1].offset += 512);
    add("claim dropped", Site::ScReduce, &|t| {
        t.claims[2].pop();
    });
    add("commitment root X1 byte flipped", Site::ScReduce, &|t| t.cs[1].root[0] ^= 1);
    add("commitments X0 and X1 swapped", Site::Input, &|t| {
        t.cs.swap(0, 1);
        t.claims.swap(0, 1);
    });
    add("final_log = u32::MAX (no tail): statement change", Site::Statement, &|t| t.params.final_log = u32::MAX);
    add("mode 0 (open) for all vs statement mode 1", Site::Statement, &|t| {
        for c in t.cs.iter_mut() {
            c.mode = 0;
        }
    });
    out
}

/// Public-input refusals: before any transcript event.
fn input_tampers(k: &Kat) -> Vec<Tamper> {
    let mut out = Vec::new();
    let mut add = |name: &'static str, f: &dyn Fn(&mut Kat)| {
        let mut t = clone_kat(k);
        f(&mut t);
        out.push(Tamper { name, want: Site::Input, kat: t, st: statement_of(&k.params, &k.cs) });
    };
    add("unaligned slot", &|t| t.claims[0][1].offset += 8);
    add("slot past the end", &|t| t.claims[0][2].offset = 1 << 15);
    add("point length != log_size", &|t| {
        t.claims[1][0].point.pop();
    });
    add("log_size > log_n", &|t| {
        t.claims[2][0].log_size = 11;
        t.claims[2][0].point.push(E::ONE);
    });
    add("2 commitments with the same oracle id", &|t| t.cs[2].oracle = 1);
    add("different layers", &|t| t.cs[1].layer = 4);
    add("mixed modes (batch config)", &|t| t.cs[2].mode = 0);
    add("mode 2 (H1 bit without salt)", &|t| {
        for c in t.cs.iter_mut() {
            c.mode = 2;
        }
    });
    add("mode 5", &|t| {
        for c in t.cs.iter_mut() {
            c.mode = 5;
        }
    });
    add("X2 with 0 claims (v1.3.2 D13 (a))", &|t| t.claims[2].clear());
    add("X0 with 0 claims", &|t| t.claims[0].clear());
    add("oracle ids of X1 and X2 swapped (not ascending)", &|t| {
        t.cs[1].oracle = 3;
        t.cs[2].oracle = 2;
    });
    add("oracle 0x100", &|t| t.cs[0].oracle = 0x100);
    add("oracle id 4", &|t| t.cs[2].oracle = 4);
    add("oracle id 0", &|t| t.cs[0].oracle = 0);
    add("layer 0x10000 (reserved bits)", &|t| {
        for c in t.cs.iter_mut() {
            c.layer = 0x1_0000;
        }
    });
    add("log_m > 8", &|t| {
        t.cs[0].log_m = 9;
    });
    add("log_m > log_n", &|t| t.cs[2].log_m = 11);
    add("ell + rate0 > 32", &|t| t.cs[0].log_n = 39);
    add("rate0 = 0", &|t| t.params.rate0 = 0);
    add("rate_tail = 0", &|t| t.params.rate_tail = 0);
    add("fold = 0", &|t| t.params.fold = 0);
    add("fold = 9", &|t| t.params.fold = 9);
    add("final_log + 1 < fold", &|t| t.params.final_log = 2);
    add("sec_bits = 0", &|t| t.params.sec_bits = 0);
    add("sec_bits = 257", &|t| t.params.sec_bits = 257);
    add("rate0 = u32::MAX", &|t| t.params.rate0 = u32::MAX);
    add("K = 0", &|t| {
        t.cs.clear();
        t.claims.clear();
    });
    add("claim lists != K", &|t| {
        t.claims.pop();
    });
    out
}

/// Auditor-held statement: the opening's T1 data (roots aside), the field
/// or the regime differ; refused before any transcript event.
fn statement_tampers(k: &Kat) -> Vec<Tamper> {
    let mut out = Vec::new();
    let st0 = statement_of(&k.params, &k.cs);
    let mut add = |name: &'static str, f: &dyn Fn(&mut Kat, &mut Statement)| {
        let mut t = clone_kat(k);
        let mut st = st0.clone();
        f(&mut t, &mut st);
        out.push(Tamper { name, want: Site::Statement, kat: t, st });
    };
    add("sec_bits 1 (t0 = 2)", &|t, _| t.params.sec_bits = 1);
    add("tail rate 1/4 (rate_tail 2)", &|t, _| t.params.rate_tail = 2);
    add("tail rate 1/16 (rate_tail 4)", &|t, _| t.params.rate_tail = 4);
    add("rate0 3", &|t, _| t.params.rate0 = 3);
    add("fold 3", &|t, _| t.params.fold = 3);
    add("ood 1 vs statement ood 0", &|t, _| t.params.ood = 1);
    add("shape X1 log_n 13", &|t, _| t.cs[1].log_n = 13);
    add("shape X0 log_m 5", &|t, _| t.cs[0].log_m = 5);
    add("K 2 (X2 dropped)", &|t, _| {
        t.cs.pop();
        t.claims.pop();
    });
    add("layer 4 for all vs statement 3", &|t, _| {
        for c in t.cs.iter_mut() {
            c.layer = 4;
        }
    });
    add("GF(p^2) field id 0x474C0207", &|_, st| st.field_id = FIELD_GF2);
    add("field id 0", &|_, st| st.field_id = 0);
    add("regime Johnson, row lengths differ (P-PCS1)", &|_, st| st.regime = Regime::Johnson);
    add("regime Capacity, equal row lengths", &|t, st| {
        st.regime = Regime::Capacity;
        st.shapes.pop();
        t.cs.pop();
        t.claims.pop();
    });
    out
}

/// Run tampers against `base`; assert each site; Input and Statement
/// refusals leave 0 events. Prints how many change the proof bytes.
fn run_tampers(label: &str, base: &Kat, ts: Vec<Tamper>) -> usize {
    let st0 = statement_of(&base.params, &base.cs);
    let mut fails = Vec::new();
    let (mut n, mut n_bytes, mut n_pub, mut n_pre) = (0, 0, 0, 0);
    for t in ts {
        n += 1;
        let mut ch = Rec::new(kat_chain());
        let got = verify_kat(&mut ch, &t.st, &t.kat.params, &t.kat.cs, &t.kat.claims, &t.kat.proof);
        let (site, why) = match &got {
            Ok(()) => (None, String::from("ACCEPTED")),
            Err(r) => (Some(r.site), r.why.clone()),
        };
        if matches!(site, Some(Site::Input | Site::Statement)) {
            assert!(ch.ev.is_empty(), "{}: refusal before T1 made {} events", t.name, ch.ev.len());
        }
        if ch.ev.is_empty() {
            n_pre += 1;
        }
        if t.name.contains("P-PCS1") {
            assert!(why.contains("P-PCS1"), "{}: {why}", t.name);
        }
        let bytes = t.kat.proof != base.proof;
        let public = t.kat.cs != base.cs || t.kat.claims != base.claims || t.kat.params != base.params || t.st != st0;
        if bytes {
            n_bytes += 1;
        } else if public {
            n_pub += 1;
        }
        let what = if bytes { "bytes" } else { "input" };
        println!(
            "TAMPER {label} {:<58} {what:<5} want {:<10} got {:<10} events {:>4} {}",
            t.name,
            format!("{:?}", t.want),
            format!("{site:?}"),
            ch.ev.len(),
            why
        );
        if site != Some(t.want) {
            fails.push(t.name);
        } else if let Some((_, w)) = t.name.split_once(" => ") {
            if why != w {
                fails.push(t.name);
            }
        }
    }
    println!(
        "TAMPERS {label}: {n} run, {n_bytes} change proof bytes, {n_pub} change only public input or statement, \
         {n_pre} refused with 0 events, {} off-site",
        fails.len()
    );
    assert_eq!(n, n_bytes + n_pub, "a tamper changed nothing");
    assert!(fails.is_empty(), "off-site or accepted: {fails:?}");
    n
}

#[test]
fn kat_tampers_refused_at_named_checks() {
    let k = parse_kat(KAT_OPEN);
    let lay = layout(&k);
    assert_eq!(lay.len, k.proof.len());
    let ts = byte_tampers(&k, &lay).into_iter().chain(input_tampers(&k)).chain(statement_tampers(&k)).collect();
    run_tampers("v1.3.1", &k, ts);
}

// ---- Test prover: NTT and byte twin, then forgeries (RED-1) and far words.

use super::prover::{self, Cheat, ClaimIn, CommitIn, Order};

const KAT_NTT: &str = include_str!("kat/c2p_kat_ntt_v0.txt");

fn full_line(prefix: &str) -> Vec<F> {
    let l = KAT_NTT.lines().find(|l| l.starts_with(prefix)).expect(prefix);
    l[prefix.len()..].split_whitespace().map(|h| F::from_canonical(u64::from_str_radix(h, 16).unwrap()).unwrap()).collect()
}

#[test]
fn prover_ntt_matches_ntt_kat() {
    for (d, seed) in [(4u32, 0x4e54_5404u64), (10, 0x4e54_540a)] {
        let x = prover::splitmix(seed, 1 << d);
        if d == 4 {
            assert_eq!(x, full_line("FULL INPUT d=4: "));
        }
        assert_eq!(prover::encode(&x, d), full_line(&format!("FULL LEAF d={d}: ")), "LEAF d={d}");
    }
}

/// Prover input of a KAT: its data commitments (H1: pad slots zeroed; the
/// prover adds the pads and the ZK mask) and their claim slots and points.
fn kat_inputs(k: &Kat) -> (Vec<CommitIn>, Vec<Vec<ClaimIn>>) {
    let data: Vec<usize> = (0..k.cs.len()).filter(|&x| k.cs[x].oracle != ORACLE_MASK).collect();
    let ins = data
        .iter()
        .map(|&x| {
            let c = &k.cs[x];
            let mut cells = prover::splitmix(k.seeds[x], 1 << c.log_n);
            if is_hiding(c.mode) {
                let pad = (1usize << c.log_n).checked_sub((pad_coeffs_of(c.mode, c.oracle) as usize) << c.log_m).expect("row too short for the zk pads");
                cells[pad..].fill(F::ZERO);
            }
            CommitIn { log_n: c.log_n, log_m: c.log_m, layer: c.layer, oracle: c.oracle, mode: c.mode, cells }
        })
        .collect();
    let cl = data
        .iter()
        .map(|&x| {
            k.claims[x].iter().map(|c| ClaimIn { offset: c.offset, log_size: c.log_size, point: c.point.clone() }).collect()
        })
        .collect();
    (ins, cl)
}

const TEST_SEED: [u8; 32] = {
    let mut s = [0u8; 32];
    let mut i = 0;
    while i < 32 {
        s[i] = i as u8;
        i += 1;
    }
    s
};

/// The test prover, run on the KAT inputs, rebuilds the KAT bytes (ood 0
/// and ood 1).
#[test]
fn prover_reproduces_kat_open_bytes() {
    for text in [KAT_OPEN, KAT_OOD1] {
        prover_twin(text);
    }
}

fn prover_twin(text: &str) {
    let k = parse_kat(text);
    let (ins, cl) = kat_inputs(&k);
    for (x, l) in cl.iter().enumerate() {
        for (n, c) in l.iter().enumerate() {
            assert_eq!(prover::claim_value(&ins[x].cells, c), k.claims[x][n].value, "claim value X{x} {n}");
        }
    }
    let mut ch = kat_chain();
    let pr = prover::prove(&mut ch, &k.params, &ins, &cl, &TEST_SEED, Order::Whir, Cheat::None);
    for x in 0..k.cs.len() {
        assert_eq!(pr.cs[x], k.cs[x], "commitment X{x}");
    }
    let lay = layout(&k);
    let first = pr.proof.iter().zip(&k.proof).position(|(a, b)| a != b);
    let secs = [
        ("zk_vals", lay.zk_vals),
        ("sc_reduce", lay.sc_reduce),
        ("row_vals", lay.row_vals),
        ("tail_roots", lay.tail_roots),
        ("final_msg", lay.final_msg),
        ("sc_tail", lay.sc_tail),
        ("base", lay.base[0][0].1),
        ("tail", lay.tail[0][0].1),
    ];
    if let Some(at) = first {
        let sec = secs.iter().rev().find(|(_, o)| *o <= at).map(|s| s.0).unwrap_or("?");
        panic!("first byte difference at {at} (section {sec}); lengths {} vs {}", pr.proof.len(), k.proof.len());
    }
    assert_eq!(pr.proof.len(), k.proof.len());
    assert_eq!(hex(&ch.digest()), hex(&k.digest));
    println!(
        "TWIN mode {} ood {} K {}: prover bytes == KAT bytes ({} B), roots and digest equal",
        k.cs[0].mode,
        k.params.ood,
        k.cs.len(),
        pr.proof.len()
    );
}

fn small_params(final_log: u32, ood: u32) -> Params {
    Params { rate0: 2, rate_tail: 3, fold: 4, final_log, sec_bits: 128, ood }
}

fn run_proved(p: &Params, pr: &prover::Proved) -> Result<[u8; 32], Refusal> {
    let mut ch = kat_chain();
    verify_kat(&mut ch, &statement_of(p, &pr.cs), p, &pr.cs, &pr.claims, &pr.proof)?;
    Ok(ch.digest())
}

fn show(name: &str, r: &Result<[u8; 32], Refusal>) -> String {
    let s = match r {
        Ok(_) => "ACCEPT".to_string(),
        Err(e) => format!("REFUSE {:?} ({})", e.site, e.why),
    };
    println!("FORGERY {name:<58} {s}");
    s
}

/// Honest variants: OOD on, no tail (M = 0), and the KAT shape; each accepts.
#[test]
fn prover_honest_variants_accept() {
    let k = parse_kat(KAT_OPEN);
    let (ins, cl) = kat_inputs(&k);
    for (name, p) in [("ood 1", small_params(3, 1)), ("ood 2", small_params(3, 2)), ("M = 0", small_params(9, 0))] {
        let mut ch = kat_chain();
        let pr = prover::prove(&mut ch, &p, &ins, &cl, &TEST_SEED, Order::Whir, Cheat::None);
        let r = run_proved(&p, &pr);
        assert_eq!(r, Ok(ch.digest()), "{name}");
        println!("HONEST {name:<20} ACCEPT ({} B)", pr.proof.len());
    }
    // OOD answer tamper and M = 0 final-message tamper are refused.
    let p = small_params(3, 1);
    let mut ch = kat_chain();
    let pr = prover::prove(&mut ch, &p, &ins, &cl, &TEST_SEED, Order::Whir, Cheat::None);
    let s = super::verify::schedule(&p, &pr.cs, &pr.claims).unwrap();
    let ood_at = 72 * s.ell_max as usize + 24 * 136 + 32 * s.tails.len();
    let mut bad = prover::Proved { cs: pr.cs.clone(), claims: pr.claims.clone(), proof: pr.proof.clone() };
    e_add1(&mut bad.proof, ood_at);
    assert!(run_proved(&p, &bad).is_err());
    show("ood 1: OOD answer of g1 + 1", &run_proved(&p, &bad));
}

/// RED-1, forgery F-C2P-1 (spec v1.3.1 10.7): a false claim proved by
/// interpolating g1 through the queried points, with an honest or an
/// adaptive continuation. The WHIR order refuses it (sc_tail, final_check);
/// a verifier in the listed order (queries before the root of g1) is the
/// mutant this test must kill: there the listed-order forgeries accept.
#[test]
fn red1_interpolation_forgery_refused() {
    let k = parse_kat(KAT_OPEN);
    let (ins, cl) = kat_inputs(&k);
    let p = k.params;
    let fc = |x, idx, adaptive| Cheat::FalseClaim { x, idx, adaptive };
    let mut out = Vec::new();
    for (name, order, cheat) in [
        ("RED-1 false claim X1#0, g1 after the queries (listed)", Order::Listed, fc(1, 0, false)),
        ("RED-1 false claim X0#2, g1 after the queries (listed)", Order::Listed, fc(0, 2, false)),
        ("RED-1 false claim X2#1, g1 guessed before queries (WHIR)", Order::Whir, fc(2, 1, false)),
        ("far word X0, g1 after the queries (listed)", Order::Listed, Cheat::FarWord),
        ("far word X0, g1 guessed before queries (WHIR)", Order::Whir, Cheat::FarWord),
        ("honest rows, listed order", Order::Listed, Cheat::None),
        ("F-C2P-1 X0#0 WHIR, honest continuation", Order::Whir, fc(0, 0, false)),
        ("F-C2P-1 X0#0 WHIR, adaptive continuation", Order::Whir, fc(0, 0, true)),
        ("F-C2P-1 X1#1 WHIR, adaptive continuation", Order::Whir, fc(1, 1, true)),
        ("F-C2P-1 X0#0 listed, honest continuation", Order::Listed, fc(0, 0, false)),
        ("F-C2P-1 X0#0 listed, adaptive continuation", Order::Listed, fc(0, 0, true)),
    ] {
        let mut ch = kat_chain();
        let pr = prover::prove(&mut ch, &p, &ins, &cl, &TEST_SEED, order, cheat.clone());
        let r = run_proved(&p, &pr);
        show(name, &r);
        out.push((name, r));
    }
    for (name, r) in &out {
        assert!(r.is_err(), "{name}: ACCEPTED");
    }
    let site = |i: usize| out[i].1.as_ref().unwrap_err().site;
    // WHIR order: an honest continuation loses at the first tail round, an
    // adaptive one at the final check.
    for (i, want) in [(2, Site::ScTail), (4, Site::ScTail), (6, Site::ScTail), (7, Site::FinalCheck), (8, Site::FinalCheck)] {
        assert_eq!(site(i), want, "{}", out[i].0);
    }
    // Listed order against the shipped verifier: the round-0 query set moves.
    for i in [0, 1, 3, 5, 9, 10] {
        assert_eq!(site(i), Site::BaseOpen, "{}", out[i].0);
    }
}

/// F-C2P-1 under H1-K3 (K = 4, mode 3, item 0): refused at ScTail (honest
/// continuation) and FinalCheck (adaptive); listed order at BaseOpen here,
/// and the listed-order mutant M1 accepts it. The true-claim control passes.
#[test]
fn red1_interpolation_forgery_refused_under_h1k3() {
    let k = parse_kat(KAT_H1K3);
    let (ins, cl) = kat_inputs(&k);
    let p = k.params;
    let fc = |x, idx, adaptive| Cheat::FalseClaim { x, idx, adaptive };
    let mut out = Vec::new();
    for (name, order, cheat, want) in [
        ("H1K3 F-C2P-1 X0#0 WHIR, honest continuation", Order::Whir, fc(0, 0, false), Some(Site::ScTail)),
        ("H1K3 F-C2P-1 X0#0 WHIR, adaptive continuation", Order::Whir, fc(0, 0, true), Some(Site::FinalCheck)),
        ("H1K3 F-C2P-1 X2#1 WHIR, adaptive continuation", Order::Whir, fc(2, 1, true), Some(Site::FinalCheck)),
        ("H1K3 F-C2P-1 X0#0 listed, honest continuation", Order::Listed, fc(0, 0, false), Some(Site::BaseOpen)),
        ("H1K3 F-C2P-1 X0#0 listed, adaptive continuation", Order::Listed, fc(0, 0, true), Some(Site::BaseOpen)),
        ("H1K3 true claims, WHIR (control)", Order::Whir, Cheat::None, None),
    ] {
        let mut ch = kat_chain();
        let pr = prover::prove(&mut ch, &p, &ins, &cl, &TEST_SEED, order, cheat);
        assert_eq!(pr.cs.len(), 4);
        let r = run_proved(&p, &pr);
        show(name, &r);
        out.push((name, r.map(|_| ()).map_err(|e| e.site), want));
    }
    for (name, got, want) in out {
        match want {
            Some(w) => assert_eq!(got, Err(w), "{name}"),
            None => assert_eq!(got, Ok(()), "{name}"),
        }
    }
}

/// The OOD answers are bound: g1's before the round-0 queries (T7), g2's
/// before the queries on g1 (T10).
#[test]
fn kat_ood1_tampers() {
    let k = parse_kat(KAT_OOD1);
    let lay = layout(&k);
    let ood_g1 = lay.ood_ans;
    let ood_g2 = lay.ood_ans + 24;
    for (name, off, want) in [("OOD answer g1 + 1", ood_g1, Site::BaseOpen), ("OOD answer g2 + 1", ood_g2, Site::TailOpen)] {
        let mut b = k.proof.clone();
        e_add1(&mut b, off);
        let r = run(&k, &b);
        println!("OOD1 {name:<24} {:?}", r.as_ref().map_err(|e| (e.site, e.why.clone())));
        assert_eq!(r.map_err(|e| e.site), Err(want), "{name}");
    }
    let mut b = k.proof.clone();
    b[ood_g2 + 8..ood_g2 + 16].copy_from_slice(&super::gf::P.to_le_bytes());
    let r = run(&k, &b);
    println!("OOD1 {:<24} {:?}", "OOD answer g2 limb 1 = p", r.as_ref().map_err(|e| (e.site, e.why.clone())));
    assert_eq!(r.map_err(|e| e.site), Err(Site::Shape));
}

/// 1-core verify time on honest proofs at the settled point (m 64, rate 1/4,
/// tail 1/8, fold 4, final 2^9). Env `RPCSV_TIMING` lists the shapes, e.g.
/// `20,22,24,b24` (b24: 2^24 m 64 + 2^21 m 8 + 2^14 m 8, 1 shared tail).
#[test]
#[ignore]
fn timing_verify_1core() {
    let list = std::env::var("RPCSV_TIMING").unwrap_or_else(|_| "16".into());
    let reps: usize = std::env::var("RPCSV_REPS").ok().and_then(|s| s.parse().ok()).unwrap_or(15);
    let p = Params { rate0: 2, rate_tail: 3, fold: 4, final_log: 9, sec_bits: 128, ood: 0 };
    for shape in list.split(',') {
        let dims: Vec<(u32, u32)> = match shape {
            "b24" => vec![(24, 6), (21, 3), (14, 3)],
            s => vec![(s.parse().unwrap(), 6)],
        };
        let ins: Vec<CommitIn> = dims
            .iter()
            .enumerate()
            .map(|(x, &(n, mm))| CommitIn {
                log_n: n,
                log_m: mm,
                layer: 3,
                oracle: x as u32 + 1,
                mode: 1,
                cells: prover::splitmix(0x7100 + x as u64, 1 << n),
            })
            .collect();
        // 16 claims per commitment: 1 full cube and 15 aligned sub-cubes.
        let mut seedp = 0x5000u64;
        let mut pt = |n: u32| -> Vec<E> {
            seedp += 1;
            prover::splitmix(seedp, 3 * n as usize).chunks(3).map(|c| E([c[0], c[1], c[2]])).collect()
        };
        let cl: Vec<Vec<ClaimIn>> = dims
            .iter()
            .map(|&(n, _)| {
                let mut v = vec![ClaimIn { offset: 0, log_size: n, point: pt(n) }];
                for i in 0..15u64 {
                    let ls = n - 4 - (i % 3) as u32;
                    v.push(ClaimIn { offset: i << ls, log_size: ls, point: pt(ls) });
                }
                v
            })
            .collect();
        let t = std::time::Instant::now();
        let mut ch = kat_chain();
        let pr = prover::prove(&mut ch, &p, &ins, &cl, &TEST_SEED, Order::Whir, Cheat::None);
        let prove_s = t.elapsed().as_secs_f64();
        let want = ch.digest();
        let st = statement_of(&p, &pr.cs);
        let mut ms = Vec::with_capacity(reps);
        for _ in 0..reps {
            let mut ch = kat_chain();
            let t = std::time::Instant::now();
            let r = verify_kat(&mut ch, &st, &p, &pr.cs, &pr.claims, &pr.proof);
            ms.push(t.elapsed().as_secs_f64() * 1e3);
            assert_eq!(r, Ok(()), "{shape}: honest proof refused");
            assert_eq!(ch.digest(), want, "{shape}: digest");
        }
        ms.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let s = super::verify::schedule(&p, &pr.cs, &pr.claims).unwrap();
        let mut bad = pr.proof.clone();
        let n = bad.len();
        bad[n - 40] ^= 1;
        let mut ch = kat_chain();
        let tamper = verify_kat(&mut ch, &st, &p, &pr.cs, &pr.claims, &bad).map_err(|e| e.site);
        println!(
            "TIMING shape={shape} K={} ell_max={} tails={} queries={} bytes={} verify_ms median={:.3} min={:.3} max={:.3} reps={reps} prove_s={prove_s:.1} tamper_last_leaf={tamper:?}",
            dims.len(),
            s.ell_max,
            s.tails.len(),
            s.t0 + s.t_tail * s.tails.len() as u32,
            pr.proof.len(),
            ms[reps / 2],
            ms[0],
            ms[reps - 1],
        );
    }
}

// ---- The other RPCS KAT files: commit (leaves, salts, roots) and NTT.

const KAT_COMMIT: &str = include_str!("kat/c2p_kat_commit_v1.3.1.txt");
const KAT_NTT_BIG: &str = include_str!("kat/c2p_kat_ntt_big_v0.txt");

fn sha_f(v: &[F]) -> String {
    use sha2::Digest;
    let b: Vec<u8> = v.iter().flat_map(|x| x.to_u64().to_le_bytes()).collect();
    hex(&sha2::Sha256::digest(&b))
}

fn first4(v: &[F]) -> String {
    v[..4].iter().map(|x| format!("{:016x}", x.to_u64())).collect::<Vec<_>>().join(" ")
}

#[test]
fn kat_commit_v131_matches() {
    use super::merkle;
    use sha2::Digest;
    let mut cases = 0;
    let mut checks = 0;
    let mut cur: Option<(u32, u32, u32, u32, Vec<Vec<F>>, Vec<[u8; 32]>)> = None;
    for line in KAT_COMMIT.lines() {
        let head = line.split_whitespace().next().unwrap_or("");
        let m = kv(line);
        let num = |s: &str| -> u64 {
            if let Some(h) = s.strip_prefix("0x") { u64::from_str_radix(h, 16).unwrap() } else { s.parse().unwrap() }
        };
        match head {
            "CASE" => {
                let (ln, lm, layer, oracle) =
                    (num(m["log_n"]) as u32, num(m["log_m"]) as u32, num(m["layer"]) as u32, num(m["oracle"]) as u32);
                let d = num(m["d"]) as u32;
                assert_eq!(d, ln - lm + 2);
                assert_eq!(num(m["tree_domain"]) as u32, super::verify::base_domain(oracle));
                let cells = prover::splitmix(num(m["cells_seed"]), 1 << ln);
                let mm = 1usize << lm;
                let code: Vec<Vec<F>> = (0..mm)
                    .map(|j| prover::encode(&cells.iter().skip(j).step_by(mm).copied().collect::<Vec<_>>(), d))
                    .collect();
                let n = 1usize << d;
                let leaves: Vec<[u8; 32]> = (0..n)
                    .map(|q| {
                        let body: Vec<u8> = code.iter().flat_map(|c| c[q].to_u64().to_le_bytes()).collect();
                        let s = prover::salt(&TEST_SEED, layer, oracle, q as u64);
                        merkle::leaf_digest(super::verify::base_domain(oracle), Some(&s), &body)
                    })
                    .collect();
                cur = Some((ln, lm, layer, oracle, code, leaves));
                cases += 1;
            }
            "ROWMAJOR" | "COLMAJOR" | "ROW0" | "SALT" | "LEAFBYTES" | "LEAFDIGEST" | "DIGESTS" | "L9" | "ROOT" => {
                let (_, lm, layer, oracle, code, leaves) = cur.as_ref().unwrap();
                let n = leaves.len();
                match head {
                    "ROWMAJOR" => {
                        let v: Vec<F> = code.iter().flatten().copied().collect();
                        assert_eq!(sha_f(&v), m["sha256"]);
                    }
                    "COLMAJOR" => {
                        let v: Vec<F> = (0..n).flat_map(|q| code.iter().map(move |c| c[q])).collect();
                        assert_eq!(sha_f(&v), m["sha256"]);
                    }
                    "ROW0" => assert_eq!(first4(&code[0]), line.split_once("first4=").unwrap().1),
                    "SALT" => {
                        let q = num(m["q"]);
                        let want = line.split_whitespace().nth(2).unwrap();
                        assert_eq!(hex(&prover::salt(&TEST_SEED, *layer, *oracle, q)), want);
                    }
                    "LEAFBYTES" => {
                        let q = num(m["q"]) as usize;
                        let bytes = unhex(line.split_whitespace().nth(3).unwrap());
                        assert_eq!(bytes.len() as u64, num(m["len"]));
                        let salt = &bytes[12..44];
                        let body = &bytes[44..];
                        assert_eq!(body.len(), 8 << lm);
                        let want: Vec<u8> = code.iter().flat_map(|c| c[q].to_u64().to_le_bytes()).collect();
                        assert_eq!(body, &want[..]);
                        let d = merkle::leaf_digest(super::verify::base_domain(*oracle), Some(salt), body);
                        assert_eq!(d, leaves[q]);
                    }
                    "LEAFDIGEST" => {
                        let q = num(m["q"]) as usize;
                        assert_eq!(hex(&leaves[q]), line.split_whitespace().nth(2).unwrap());
                    }
                    "DIGESTS" => {
                        let b: Vec<u8> = leaves.iter().flatten().copied().collect();
                        assert_eq!(hex(&sha2::Sha256::digest(&b)), m["sha256"]);
                    }
                    "L9" | "ROOT" => {
                        let mut lv = leaves.clone();
                        let mut level = 0;
                        while lv.len() > 1 && !(head == "L9" && level == 9) {
                            lv = lv.chunks_exact(2).map(|p| merkle::node_digest(&p[0], &p[1])).collect();
                            level += 1;
                        }
                        if head == "L9" {
                            assert_eq!(lv.len() as u64, num(m["count"]));
                            let b: Vec<u8> = lv.iter().flatten().copied().collect();
                            assert_eq!(hex(&sha2::Sha256::digest(&b)), m["sha256"]);
                        } else {
                            assert_eq!(hex(&lv[0]), line.split_whitespace().nth(1).unwrap());
                            // Each path rebuilds the root.
                            let all: Vec<Vec<[u8; 32]>> = {
                                let mut ls = vec![leaves.clone()];
                                while ls.last().unwrap().len() > 1 {
                                    let p = ls.last().unwrap();
                                    ls.push(p.chunks_exact(2).map(|x| merkle::node_digest(&x[0], &x[1])).collect());
                                }
                                ls
                            };
                            let depth = all.len() as u32 - 1;
                            for q in [0usize, 1, n / 2, n - 1] {
                                let path: Vec<u8> =
                                    (0..depth as usize).flat_map(|b| all[b][(q >> b) ^ 1]).collect();
                                assert!(merkle::path_ok(leaves[q], q as u64, depth, &path, &lv[0]));
                                assert!(!merkle::path_ok(leaves[q], q as u64, depth, &path[32..], &lv[0]));
                            }
                        }
                    }
                    _ => unreachable!(),
                }
                checks += 1;
            }
            "TAILLEAF" => {
                let bytes = unhex(m["bytes"]);
                assert_eq!(bytes.len() as u64, num(m["len"]));
                let dom = u32::from_le_bytes(bytes[..4].try_into().unwrap());
                assert_eq!(dom, num(m["tree_domain"]) as u32);
                assert_eq!(dom, super::verify::tail_domain(1));
                let len = u64::from_le_bytes(bytes[4..12].try_into().unwrap());
                assert_eq!(len, 24 * 16);
                let salt = prover::salt(&TEST_SEED, num(m["layer"]) as u32, num(m["oracle"]) as u32, num(m["q"]));
                assert_eq!(&bytes[12..44], &salt[..]);
                let d = merkle::leaf_digest(dom, Some(&bytes[12..44]), &bytes[44..]);
                assert_eq!(hex(&d), m["digest"]);
                checks += 1;
            }
            _ => {}
        }
    }
    assert_eq!(cases, 8);
    println!("KAT_COMMIT {cases} cases, {checks} lines matched");
}

#[test]
fn kat_commit_cells_lines() {
    for line in KAT_COMMIT.lines().filter(|l| l.starts_with("CASE")) {
        let m = kv(line);
        let seed = u64::from_str_radix(m["cells_seed"].trim_start_matches("0x"), 16).unwrap();
        let ln: u32 = m["log_n"].parse().unwrap();
        let cells = prover::splitmix(seed, 1 << ln);
        let next = KAT_COMMIT.lines().skip_while(|l| *l != line).nth(1).unwrap();
        let mc = kv(next);
        assert_eq!(sha_f(&cells), mc["sha256"], "CELLS {seed:x}");
    }
}

/// d = 25 NTT and 1 row of 2^25 on D_27 (release only).
#[test]
#[ignore]
fn kat_ntt_big_v0_matches() {
    let get = |k: &str| kv(KAT_NTT_BIG.lines().find(|l| l.starts_with(k)).unwrap());
    let inp = prover::splitmix(0x4e54_5419, 1 << 25);
    assert_eq!(sha_f(&inp), get("INPUT d=25")["sha256"]);
    assert_eq!(sha_f(&prover::encode(&inp, 25)), get("LEAF d=25")["sha256"]);
    let row = prover::splitmix(0x524f_5700, 1 << 25);
    assert_eq!(sha_f(&prover::encode(&row, 27)), get("ROW25")["sha256"]);
    println!("KAT_NTT_BIG LEAF d=25 and ROW25 d=27 match");
}

const KAT_COMMIT_BIG: &str = include_str!("kat/c2p_kat_commit_big_v1.3.1.txt");

fn sha_stream(it: impl Iterator<Item = F>) -> String {
    use sha2::Digest;
    let mut h = sha2::Sha256::new();
    let mut buf = Vec::with_capacity(1 << 16);
    for x in it {
        buf.extend_from_slice(&x.to_u64().to_le_bytes());
        if buf.len() >= 1 << 16 {
            h.update(&buf);
            buf.clear();
        }
    }
    h.update(&buf);
    hex(&h.finalize())
}

/// The 4 space-separated words after `key=` in `line`.
fn four(line: &str, key: &str) -> String {
    let at = line.find(&format!("{key}=")).expect(key) + key.len() + 1;
    line[at..].split_whitespace().take(4).collect::<Vec<_>>().join(" ")
}

fn hex4(v: &[F]) -> String {
    v.iter().map(|x| format!("{:016x}", x.to_u64())).collect::<Vec<_>>().join(" ")
}

/// 2 production-size commits (2^23 and 2^27 cells, m 64, salted): cells,
/// codeword, sampled leaves, every tree level from 9 up, root (release only).
#[test]
#[ignore]
fn kat_commit_big_v131_matches() {
    use super::merkle;
    use sha2::Digest;
    let num = |s: &str| -> u64 {
        if let Some(h) = s.strip_prefix("0x") { u64::from_str_radix(h, 16).unwrap() } else { s.parse().unwrap() }
    };
    let lines: Vec<&str> = KAT_COMMIT_BIG.lines().filter(|l| !l.starts_with('#')).collect();
    let mut cases = 0;
    let mut checks = 0;
    let mut i = 0;
    while i < lines.len() {
        let line = lines[i];
        assert!(line.starts_with("CASE "), "{line}");
        let m = kv(line);
        let (ln, lm, layer, oracle) =
            (num(m["log_n"]) as u32, num(m["log_m"]) as u32, num(m["layer"]) as u32, num(m["oracle"]) as u32);
        let d = num(m["d"]) as u32;
        assert_eq!(num(m["ell"]) as u32, ln - lm);
        assert_eq!(d, ln - lm + 2);
        let dom = super::verify::base_domain(oracle);
        assert_eq!(num(m["tree_domain"]) as u32, dom);
        assert!(super::verify::ORACLES.contains(&oracle));
        let t = std::time::Instant::now();
        let cells = prover::splitmix(num(m["cells_seed"]), 1 << ln);
        let mm = 1usize << lm;
        let n = 1usize << d;
        let code: Vec<Vec<F>> = (0..mm)
            .map(|j| prover::encode(&cells.iter().skip(j).step_by(mm).copied().collect::<Vec<_>>(), d))
            .collect();
        let body = |q: usize| -> Vec<u8> { code.iter().flat_map(|c| c[q].to_u64().to_le_bytes()).collect() };
        let salt = |q: usize| prover::salt(&TEST_SEED, layer, oracle, q as u64);
        let mut levels: Vec<Vec<[u8; 32]>> =
            vec![(0..n).map(|q| merkle::leaf_digest(dom, Some(&salt(q)), &body(q))).collect()];
        while levels.last().unwrap().len() > 1 {
            let p = levels.last().unwrap();
            levels.push(p.chunks_exact(2).map(|x| merkle::node_digest(&x[0], &x[1])).collect());
        }
        let built = t.elapsed().as_secs_f64();
        i += 1;
        while i < lines.len() && !lines[i].starts_with("CASE ") {
            let l = lines[i];
            let k = kv(l);
            match l.split_whitespace().next().unwrap() {
                "CELLS" => {
                    assert_eq!(sha_stream(cells.iter().copied()), k["sha256"], "CELLS");
                    assert_eq!(hex4(&cells[..4]), four(l, "first4"));
                    assert_eq!(hex4(&cells[cells.len() - 4..]), four(l, "last4"));
                }
                "ROWMAJOR" => assert_eq!(sha_stream(code.iter().flatten().copied()), k["sha256"], "ROWMAJOR"),
                "COLMAJOR" => {
                    assert_eq!(sha_stream((0..n).flat_map(|q| code.iter().map(move |c| c[q]))), k["sha256"], "COLMAJOR")
                }
                "ROW0" => {
                    assert_eq!(sha_stream(code[0].iter().copied()), k["sha256"], "ROW0");
                    assert_eq!(hex4(&code[0][..4]), four(l, "first4"));
                    assert_eq!(hex4(&code[0][n - 4..]), four(l, "last4"));
                }
                "LEAF" => {
                    let q = num(k["q"]) as usize;
                    let s = salt(q);
                    assert_eq!(hex(&s), k["salt"], "LEAF {q} salt");
                    let mut want = Vec::new();
                    want.extend_from_slice(&dom.to_le_bytes());
                    want.extend_from_slice(&(8 * mm as u64).to_le_bytes());
                    want.extend_from_slice(&s);
                    want.extend_from_slice(&body(q));
                    assert_eq!(hex(&want), k["bytes"], "LEAF {q} bytes");
                    assert_eq!(hex(&levels[0][q]), k["digest"], "LEAF {q} digest");
                }
                "LEVEL" => {
                    let lv = l.split_whitespace().nth(1).unwrap().parse::<usize>().unwrap();
                    let nodes = &levels[lv];
                    assert_eq!(nodes.len() as u64, num(k["count"]), "LEVEL {lv} count");
                    let b: Vec<u8> = nodes.iter().flatten().copied().collect();
                    assert_eq!(hex(&sha2::Sha256::digest(&b)), k["sha256"], "LEVEL {lv} sha");
                    if let Some(f) = k.get("first") {
                        assert_eq!(hex(&nodes[0]), *f, "LEVEL {lv} first");
                        assert_eq!(hex(nodes.last().unwrap()), k["last"], "LEVEL {lv} last");
                    }
                }
                "ROOT" => {
                    let root = l.split_whitespace().nth(1).unwrap();
                    assert_eq!(hex(&levels[d as usize][0]), root, "ROOT");
                    // 3 sampled paths rebuild the root; a short path does not.
                    for q in [0usize, n / 2 + 1, n - 1] {
                        let path: Vec<u8> = (0..d as usize).flat_map(|b| levels[b][(q >> b) ^ 1]).collect();
                        let r: [u8; 32] = levels[d as usize][0];
                        assert!(merkle::path_ok(levels[0][q], q as u64, d, &path, &r));
                        assert!(!merkle::path_ok(levels[0][q], q as u64, d, &path[32..], &r));
                    }
                }
                other => panic!("unknown line {other}"),
            }
            checks += 1;
            i += 1;
        }
        cases += 1;
        println!("KAT_COMMIT_BIG case log_n={ln} log_m={lm} d={d} oracle={oracle} layer={layer}: built in {built:.1} s");
    }
    assert_eq!(cases, 2);
    println!("KAT_COMMIT_BIG {cases} cases, {checks} lines matched");
}

// ---- Hiding mode H1-K3 (RPCS/hiding_pads_v1.txt 1, RPCS/note_h1_rpcsv.txt).

const KAT_H1K3: &str = include_str!("kat/c2p_kat_open_h1k3_v1.txt");
const KAT_H1K3_PROOF_SHA: &str = "7b8d27c19e8642227f48a47bc0f2140f559c03072dd86bae414dcd75220ccc46";
const KAT_H1: &str = include_str!("kat/c2p_kat_open_h1_v1.txt");
const KAT_H1_PROOF_SHA: &str = "f49acb5acaaaf23bd9e2e249f891f5e501c2ca4280ef7dedb83886bc526f5202";

fn ids(line: &str) -> Vec<u64> {
    kv(line)["idx"].split(',').map(|v| v.parse().unwrap()).collect()
}

/// The H1-K3 KAT verifies with its transcript digest; T1 carries K = 4 and
/// mode 3; T2 carries the mask's 3 built claims as X^2, X, X + X^2; the
/// round-0 and tail queries and the opened leaf sets equal the KAT lines.
#[test]
fn kat_open_h1k3_accepts() {
    use sha2::Digest;
    let k = parse_kat(KAT_H1K3);
    assert_eq!(hex(&sha2::Sha256::digest(&k.proof)), KAT_H1K3_PROOF_SHA);
    assert_eq!(k.zk_points, ZK_COORDS.to_vec(), "ZKPOINT lines = the verifier's constants");
    let item0: Vec<E> = k.proof[..72].chunks(24).map(|c| E::from_bytes(c).unwrap()).collect();
    assert_eq!(item0, k.zk_vals, "wire item 0 = ZKVAL k = 0..2");
    assert!(k.cs.iter().all(|c| c.mode == MODE_H1));
    assert_eq!(k.cs.iter().map(|c| c.oracle).collect::<Vec<_>>(), vec![1, 2, 3, 4]);
    let mask = &k.cs[3];
    assert_eq!((mask.log_n, mask.log_m), (12, 2), "(ell_max + 2, 2), ell_max 10");
    assert!(k.claims[3].is_empty(), "the caller gives no mask claim");
    let st = statement_of(&k.params, &k.cs);
    let mut ch = Rec::new(kat_chain());
    let mut lay = Layout::default();
    verify_rec(&mut ch, &st, &k.params, &k.cs, &k.claims, &k.proof, Some(&mut lay)).expect("H1-K3 KAT refused");
    assert_eq!(hex(&ch.digest()), hex(&k.digest), "final transcript digest");
    // T1: Params (6 u32), K = 4, then per X: root, 4 u32, mode byte 3.
    let t1 = ch.payload(b"c2p/open");
    assert_eq!(t1.len(), 28 + 4 * 49);
    assert_eq!(u32::from_le_bytes(t1[24..28].try_into().unwrap()), 4);
    for x in 0..4 {
        assert_eq!(t1[28 + 49 * x + 48], 3, "X{x} mode byte");
    }
    // T2: the mask block is last: count 3, then X^2, X, X + X^2.
    let t2 = ch.payload(b"c2p/claims");
    let one = 8 + 4 + 24 * 12 + 24;
    let blk = &t2[t2.len() - (4 + 3 * one)..];
    assert_eq!(u32::from_le_bytes(blk[..4].try_into().unwrap()), 3);
    let mut order = Vec::new();
    for j in 0..3 {
        let c = &blk[4 + one * j..4 + one * (j + 1)];
        assert_eq!(u64::from_le_bytes(c[..8].try_into().unwrap()), 0, "offset 0");
        assert_eq!(u32::from_le_bytes(c[8..12].try_into().unwrap()), 12, "log_size log_n");
        let pt: Vec<E> = c[12..12 + 24 * 12].chunks(24).map(|b| E::from_bytes(b).unwrap()).collect();
        let kk = ZK_COORDS.iter().position(|z| pt.iter().all(|p| p == z)).expect("a mask point");
        assert_eq!(E::from_bytes(&c[12 + 24 * 12..]).unwrap(), k.zk_vals[kk], "value of claim k = {kk}");
        order.push(kk);
    }
    assert_eq!(order, vec![1, 0, 2], "T2 order X^2, X, X + X^2");
    // Event list: T1, T2, gamma, 10 reduction rounds, row values, alpha, ...
    let n_abs = ch.ev.iter().filter(|e| e.0 == 0xA5).count();
    let n_sq = ch.ev.len() - n_abs;
    // Queries, leaf sets and tail queries equal the KAT lines.
    let q0 = KAT_H1K3.lines().find(|l| l.starts_with("QUERY0 ")).unwrap();
    assert_eq!(ids(q0), lay.q0);
    for l in KAT_H1K3.lines().filter(|l| l.starts_with("U ")) {
        let x: usize = kv(l)["x"].parse().unwrap();
        assert_eq!(ids(l), lay.base[x].iter().map(|b| b.0).collect::<Vec<_>>(), "U x={x}");
    }
    for l in KAT_H1K3.lines().filter(|l| l.starts_with("QUERY tail=")) {
        let i: usize = kv(l)["tail"].parse().unwrap();
        assert_eq!(ids(l), lay.tq[i - 1], "QUERY tail={i}");
    }
    println!(
        "KAT open H1-K3: ACCEPT ({} B), digest {} equal; T1 K 4 mode 3; T2 mask order X^2, X, X+X^2; \
         {n_abs} absorbs, {n_sq} squeezes; QUERY0, 4 U lines, 2 QUERY lines equal",
        k.proof.len(),
        hex(&ch.digest())
    );
}

/// The session-3 KAT (H1, 2 mask claims, leaks) against the H1-K3 verifier.
/// Its public input equals the H1-K3 KAT's; only the proof differs: item 0
/// holds 48 B, not 72 B. A byte stream carries no count, so (spec v1.3.2 10.7
/// D8) the first check the shifted bytes reach refuses it: ScReduce, round 0.
#[test]
fn kat_open_h1_two_mask_claims_refused() {
    use sha2::Digest;
    let k = parse_kat(KAT_H1);
    let k3 = parse_kat(KAT_H1K3);
    assert_eq!(hex(&sha2::Sha256::digest(&k.proof)), KAT_H1_PROOF_SHA);
    assert_eq!(k.zk_vals.len(), 2);
    assert_eq!((&k.cs, &k.claims, k.params), (&k3.cs, &k3.claims, k3.params), "same public input");
    assert_eq!(&k.proof[..48], &e_bytes(&k.zk_vals)[..], "item 0: 2 values");
    assert_eq!(&k.proof[..48], &k3.proof[..48], "v_0, v_1 equal (1 seed, 1 mask)");
    let mut ch = Rec::new(kat_chain());
    let r = verify_kat(&mut ch, &statement_of(&k.params, &k.cs), &k.params, &k.cs, &k.claims, &k.proof);
    let e = r.expect_err("the 2-claim H1 KAT was ACCEPTED");
    let tags: Vec<String> = ch.ev.iter().map(|e| String::from_utf8_lossy(e.1).into_owned()).collect();
    println!("KAT open H1 (2 mask claims): REFUSE {:?} ({}), events {:?}", e.site, e.why, tags);
    assert_eq!((e.site, e.why.as_str()), (Site::ScReduce, "round 0"));
    assert_eq!(tags, vec!["c2p/open", "c2p/claims", "c2p/gamma"]);
    // Only a proof shorter than item 0 is a parse that runs out before T1.
    let mut ch = Rec::new(kat_chain());
    let r = verify_kat(&mut ch, &statement_of(&k.params, &k.cs), &k.params, &k.cs, &k.claims, &k.proof[..48]);
    assert_eq!(r.map_err(|e| e.site), Err(Site::Shape));
    assert!(ch.ev.is_empty());
}

/// PADCELL lines: label bytes and `LE u256 mod p` values (hiding_pads_v1 1.2).
#[test]
fn pad_cell_matches_kat() {
    let mut n = 0;
    for l in KAT_H1K3.lines().filter(|l| l.starts_with("PADCELL ")) {
        let m = kv(l);
        let (layer, oracle, cell): (u32, u32, u64) =
            (m["layer"].parse().unwrap(), m["oracle"].parse().unwrap(), m["cell"].parse().unwrap());
        let mut lab = [0u8; 32];
        lab[..15].copy_from_slice(b"fasr.c2p.pad.v1");
        lab[16..20].copy_from_slice(&layer.to_le_bytes());
        lab[20..24].copy_from_slice(&oracle.to_le_bytes());
        lab[24..].copy_from_slice(&cell.to_le_bytes());
        assert_eq!(hex(&lab), m["label"]);
        let v = prover::pad_cell(&TEST_SEED, layer, oracle, cell);
        assert_eq!(format!("{:016x}", v.to_u64()), m["value"], "{l}");
        n += 1;
    }
    assert_eq!(n, 4);
}

/// The test prover rebuilds the H1-K3 KAT: pads, mask cells, the 4 roots, the
/// mask values, every proof byte and the digest.
#[test]
fn prover_reproduces_kat_h1k3_bytes() {
    let k = parse_kat(KAT_H1K3);
    let (ins, cl) = kat_inputs(&k);
    let (all, acl) = prover::h1_inputs(&ins, &cl, &TEST_SEED);
    assert_eq!((all.len(), acl.len()), (4, 4));
    for l in KAT_H1K3.lines().filter(|l| l.starts_with("PADS ")) {
        let m = kv(l);
        let x: usize = m["x"].parse().unwrap();
        let c = &all[x];
        let pad = (1usize << c.log_n) - (256 << c.log_m);
        assert_eq!(pad as u64, kv(KAT_H1K3.lines().find(|l| l.starts_with(&format!("COMMIT x={x} "))).unwrap())["pad_start"].parse::<u64>().unwrap());
        assert_eq!((c.cells.len() - pad).to_string(), m["count"]);
        assert_eq!(sha_f(&c.cells[pad..]), m["sha256"], "PADS x={x}");
        assert_eq!(hex4(&c.cells[pad..pad + 4]), four(l, "first4"));
    }
    let ml = KAT_H1K3.lines().find(|l| l.starts_with("COMMIT x=3 ")).unwrap();
    assert_eq!(sha_f(&all[3].cells), kv(ml)["sha256"], "mask cells");
    assert_eq!(hex4(&all[3].cells[..4]), four(ml, "first4"));
    for kk in 0..3 {
        assert_eq!(prover::claim_value(&all[3].cells, &acl[3][kk]), k.zk_vals[kk], "v_{kk}");
    }
    prover_twin(KAT_H1K3);
}

/// Tampers of every H1-K3 field: the 3 mask values, item 0 counts, the mask
/// row values and leaves, the mask root, a 4th claim, claims on pad slots,
/// and the input and statement rules (each with 0 events).
#[test]
fn kat_h1k3_tampers_refused_at_named_checks() {
    let k = parse_kat(KAT_H1K3);
    let lay = layout(&k);
    let st0 = statement_of(&k.params, &k.cs);
    let mut ts = Vec::new();
    let mut add = |name: &'static str, want: Site, f: &dyn Fn(&mut Kat, &mut Statement)| {
        let mut t = k.clone();
        let mut st = st0.clone();
        f(&mut t, &mut st);
        ts.push(Tamper { name, want, kat: t, st });
    };
    let z = lay.zk_vals;
    let mrow = lay.row_vals + 24 * (64 + 8 + 8);
    let (salt, m3) = (32usize, 4usize);
    // Wire item 0 and the mask's wire items.
    add("mask value v_0 + 1", Site::ScReduce, &|t, _| e_add1(&mut t.proof, z));
    add("mask value v_1 + 1", Site::ScReduce, &|t, _| e_add1(&mut t.proof, z + 24));
    add("mask value v_2 + 1", Site::ScReduce, &|t, _| e_add1(&mut t.proof, z + 48));
    add("mask values v_0 and v_2 swapped", Site::ScReduce, &|t, _| {
        let (a, b) = (e_at(&t.proof, z), e_at(&t.proof, z + 48));
        e_put(&mut t.proof, z, b);
        e_put(&mut t.proof, z + 48, a);
    });
    add("item 0: 2 values (v_2 removed; D8 shift)", Site::ScReduce, &|t, _| {
        t.proof.drain(z + 48..z + 72);
    });
    add("item 0: 4 values (1 appended; D8 shift)", Site::ScReduce, &|t, _| {
        t.proof.splice(z + 72..z + 72, E::ONE.to_bytes());
    });
    add("item 0: 0 values (D8 shift)", Site::ScReduce, &|t, _| {
        t.proof.drain(z..z + 72);
    });
    add("proof cut to 71 B (item 0 runs out)", Site::Shape, &|t, _| t.proof.truncate(71));
    add("item 0 limb = p", Site::Shape, &|t, _| t.proof[z + 32..z + 40].copy_from_slice(&super::gf::P.to_le_bytes()));
    add("mask row value X3 row 0 + 1", Site::RowVals, &|t, _| e_add1(&mut t.proof, mrow));
    add("mask row value X3 row 3 + 1", Site::RowVals, &|t, _| e_add1(&mut t.proof, mrow + 72));
    add("mask leaf X3 leaf 0 value 0 + 1", Site::BaseOpen, &|t, _| {
        let off = lay.base[3][0].1 + salt;
        let v = u64::from_le_bytes(t.proof[off..off + 8].try_into().unwrap());
        t.proof[off..off + 8].copy_from_slice(&(F::reduce(v) + F::ONE).to_u64().to_le_bytes());
    });
    add("mask leaf X3 leaf 5 value 3 = p", Site::BaseOpen, &|t, _| {
        let off = lay.base[3][5].1 + salt + 8 * 3;
        t.proof[off..off + 8].copy_from_slice(&super::gf::P.to_le_bytes());
    });
    add("mask leaf X3 leaf 2 salt bit", Site::BaseOpen, &|t, _| t.proof[lay.base[3][2].1 + 3] ^= 0x20);
    add("mask leaf X3 leaf 4 path bit (level 7)", Site::BaseOpen, &|t, _| {
        t.proof[lay.base[3][4].1 + salt + 8 * m3 + 32 * 7 + 1] ^= 0x01;
    });
    add("mask leaf X3 leaf 9 removed", Site::BaseOpen, &|t, _| {
        let o = lay.base[3][9].1;
        t.proof.drain(o..o + lay.base_leaf[3]);
    });
    add("padded leaf X0 leaf 1 value 63 + 1", Site::BaseOpen, &|t, _| {
        let off = lay.base[0][1].1 + salt + 8 * 63;
        let v = u64::from_le_bytes(t.proof[off..off + 8].try_into().unwrap());
        t.proof[off..off + 8].copy_from_slice(&(F::reduce(v) + F::ONE).to_u64().to_le_bytes());
    });
    add("sc_reduce round 0 s2 + 1", Site::ScReduce, &|t, _| e_add1(&mut t.proof, lay.sc_reduce + 48));
    add("tail body g1 leaf 0 value 0 + 1", Site::TailOpen, &|t, _| e_add1(&mut t.proof, lay.tail[0][0].1 + salt));
    // T10 absorbs the final message before the queries on g_2 (2^5 leaves,
    // all 32 opened here), so the tamper moves that query set: TailOpen (D9).
    add("final message value 0 + 1 (moves the g_2 queries)", Site::TailOpen, &|t, _| e_add1(&mut t.proof, lay.final_msg));
    add("last byte removed", Site::Shape, &|t, _| {
        t.proof.pop();
    });
    // Tail roots, tail and final rounds, tail openings under mode 3.
    let fold = k.params.fold as usize;
    let fm = schedule(&k.params, &k.cs, &k.claims).unwrap().fm as usize;
    let fin = lay.sc_tail + 72 * fold * lay.tail.len();
    add("tail root g1 byte 0 flipped (moves the round-0 queries)", Site::BaseOpen, &|t, _| t.proof[lay.tail_roots] ^= 1);
    add("tail root g2 byte 31 flipped", Site::TailOpen, &|t, _| t.proof[lay.tail_roots + 63] ^= 0x80);
    add("sc_tail g1 round 0 s1 + 1", Site::ScTail, &|t, _| e_add1(&mut t.proof, lay.sc_tail + 24));
    add("sc_tail g2 round 2 s0 + 1", Site::ScTail, &|t, _| e_add1(&mut t.proof, lay.sc_tail + 72 * (fold + 2)));
    add("final round 0 s0 + 1", Site::FinalSc, &|t, _| e_add1(&mut t.proof, fin));
    add("final round 1 s1 + 1", Site::FinalSc, &|t, _| e_add1(&mut t.proof, fin + 72 + 24));
    add("last final round s2 + 1", Site::FinalCheck, &|t, _| e_add1(&mut t.proof, fin + 72 * (fm - 1) + 48));
    add("sc_tail final round 0 limb 0 = p", Site::Shape, &|t, _| {
        t.proof[fin..fin + 8].copy_from_slice(&super::gf::P.to_le_bytes());
    });
    add("tail salt dropped g1 leaf 2", Site::TailOpen, &|t, _| {
        let o = lay.tail[0][2].1;
        t.proof.drain(o..o + 32);
    });
    add("tail path bit g2 leaf 3 level 2", Site::TailOpen, &|t, _| {
        t.proof[lay.tail[1][3].1 + salt + 24 * 16 + 32 * 2 + 5] ^= 0x40;
    });
    add("tail leaf order g1 leaves 1 and 2 swapped", Site::TailOpen, &|t, _| {
        let (a, b, l) = (lay.tail[0][1].1, lay.tail[0][2].1, lay.tail_leaf[0]);
        let la = t.proof[a..a + l].to_vec();
        let lb = t.proof[b..b + l].to_vec();
        t.proof[a..a + l].copy_from_slice(&lb);
        t.proof[b..b + l].copy_from_slice(&la);
    });
    // Public input that reaches the transcript.
    add("mask root byte 0 flipped", Site::ScReduce, &|t, _| t.cs[3].root[0] ^= 1);
    add("main root byte 31 flipped", Site::ScReduce, &|t, _| t.cs[0].root[31] ^= 0x80);
    add("data claim X1#1 value + 1", Site::ScReduce, &|t, _| t.claims[1][1].value = t.claims[1][1].value + E::ONE);
    // Input rules (hiding_pads_v1 1.9, v1.3.2 D13 (a)): 0 events each.
    let all_mode = |t: &mut Kat, m: u8| t.cs.iter_mut().for_each(|c| c.mode = m);
    add("mode 2 for all", Site::Input, &|t, _| all_mode(t, 2));
    add("mode 7 for all", Site::Input, &|t, _| all_mode(t, 7));
    add("mixed modes: X1 mode 1 (batch config)", Site::Input, &|t, _| t.cs[1].mode = 1);
    add("mode 1 for all with the mask (oracle id)", Site::Input, &|t, _| all_mode(t, 1));
    add("mask dropped (zk mask missing)", Site::Input, &|t, _| {
        t.cs.pop();
        t.claims.pop();
    });
    add("mask alone", Site::Input, &|t, _| {
        t.cs.drain(..3);
        t.claims.drain(..3);
    });
    add("mask log_n 13 (zk mask shape)", Site::Input, &|t, _| t.cs[3].log_n = 13);
    add("mask log_m 3 (zk mask shape)", Site::Input, &|t, _| t.cs[3].log_m = 3);
    add("mask oracle 5", Site::Input, &|t, _| t.cs[3].oracle = 5);
    add("mask first (oracles 4, 1, 2, 3)", Site::Input, &|t, _| {
        t.cs.rotate_right(1);
        t.claims.rotate_right(1);
    });
    add("X1 rows of 2^8 (row too short)", Site::Input, &|t, _| t.cs[1].log_n = 11);
    add("claim on the pad slot: X0 cell 49152", Site::Input, &|t, _| {
        t.claims[0].push(Claim { offset: 49152, log_size: 0, point: vec![], value: E::ZERO });
    });
    add("claim on the pad slot: X2 slot [4096, 8192)", Site::Input, &|t, _| {
        t.claims[2].push(Claim { offset: 4096, log_size: 12, point: vec![E::ONE; 12], value: E::ZERO });
    });
    add("claim on the pad slot: X1 cell 4095", Site::Input, &|t, _| {
        t.claims[1].push(Claim { offset: 4095, log_size: 0, point: vec![], value: E::ZERO });
    });
    add("4th mask claim given by the caller", Site::Input, &|t, _| {
        let v = t.zk_vals[0];
        t.claims[3].push(Claim { offset: 0, log_size: 12, point: vec![ZK_COORDS[0]; 12], value: v });
    });
    add("X2 with 0 claims", Site::Input, &|t, _| t.claims[2].clear());
    // Statement (auditor-held): 0 events each.
    add("statement mode 1 vs mode-3 proof", Site::Statement, &|_, st| st.mode = 1);
    add("statement without the mask shape", Site::Statement, &|_, st| {
        st.shapes.pop();
    });
    add("statement mask (13, 2)", Site::Statement, &|_, st| st.shapes[3].log_n = 13);
    add("open statement (mode 0, 3 shapes)", Site::Statement, &|_, st| {
        st.mode = 0;
        st.shapes.pop();
    });
    run_tampers("H1-K3", &k, ts);

    // A salted-only proof (v1.3.1 KAT, mode 1) against a hiding statement.
    let s1 = parse_kat(KAT_OPEN);
    let mut st = statement_of(&s1.params, &s1.cs);
    st.mode = MODE_H1;
    let ell = s1.cs.iter().map(|c| c.log_n - c.log_m).max().unwrap();
    st.shapes.push(Shape { log_n: ell + 2, log_m: 2, oracle: ORACLE_MASK });
    let mut ch = Rec::new(kat_chain());
    let r = verify_kat(&mut ch, &st, &s1.params, &s1.cs, &s1.claims, &s1.proof);
    let e = r.expect_err("salted-only proof accepted under a hiding statement");
    assert_eq!(e.site, Site::Statement);
    assert!(e.why.contains("commitments differ from the statement"), "{}", e.why);
    assert!(ch.ev.is_empty());
    println!("TAMPER H1-K3 salted-only proof vs hiding statement: REFUSE Statement ({}), 0 events", e.why);
}

/// Forgeries that 1 check alone stops (RT YELLOW-RV-3): the shipped verifier
/// refuses each at its check; the mutant without that check accepts it
/// (M8 V2, M2 V3, M17 mask claims in T2, M14 pad-slot rule, M16 0 claims).
#[test]
fn single_check_forgeries_refused() {
    let mut out = Vec::new();
    for (label, text) in [("v1.3.1", KAT_OPEN), ("H1K3", KAT_H1K3)] {
        let k = parse_kat(text);
        let (ins, cl) = kat_inputs(&k);
        let p = k.params;
        let h1 = k.cs[0].mode == MODE_H1;
        let mut cases: Vec<(String, Cheat, Vec<Vec<ClaimIn>>, Option<Site>)> = vec![
            (format!("{label} false claim X0#1, honest rounds"), Cheat::LooseRounds { x: 0, idx: 1 }, cl.clone(), Some(Site::ScReduce)),
            (format!("{label} false claim X1#0, fitted rounds, honest rows"), Cheat::HonestRows { x: 1, idx: 0 }, cl.clone(), Some(Site::RowVals)),
            (format!("{label} false claim X2#1, fitted rounds, honest rows"), Cheat::HonestRows { x: 2, idx: 1 }, cl.clone(), Some(Site::RowVals)),
            (format!("{label} honest rows, X2 with 0 claims"), Cheat::None, { let mut c = cl.clone(); c[2].clear(); c }, Some(Site::Input)),
            (format!("{label} honest (control)"), Cheat::None, cl.clone(), None),
        ];
        if h1 {
            cases.push(("H1K3 false claim X0#0 cancelled by v_2 after gamma".into(), Cheat::MaskCancels { x: 0, idx: 0 }, cl.clone(), Some(Site::ScReduce)));
            let mut c = cl.clone();
            c[0].push(ClaimIn { offset: 49152, log_size: 0, point: vec![] });
            cases.push(("H1K3 true claim on X0's pad cell 49152".into(), Cheat::None, c, Some(Site::Input)));
            let mut c = cl.clone();
            c[2].push(ClaimIn { offset: 4096, log_size: 12, point: (0..12).map(|i| E::from_base(F::reduce(i + 3))).collect() });
            cases.push(("H1K3 true claim on X2 slot [4096, 8192) (pads inside)".into(), Cheat::None, c, Some(Site::Input)));
        }
        for (name, cheat, c, want) in cases {
            let mut ch = kat_chain();
            let pr = prover::prove(&mut ch, &p, &ins, &c, &TEST_SEED, Order::Whir, cheat);
            let r = run_proved(&p, &pr);
            show(&name, &r);
            out.push((name, r.map(|_| ()).map_err(|e| e.site), want));
        }
    }
    for (name, got, want) in out {
        match want {
            Some(w) => assert_eq!(got, Err(w), "{name}"),
            None => assert_eq!(got, Ok(()), "{name}"),
        }
    }
}

// ---- Kill checks (fasr-arith 3.1) and the forgery classes at SETTLED Params.

use super::verify::{kill, verify_test, Rule, MODE_H1K3E, MODE_OPEN, SETTLED, ZK_PAD_COEFFS};

/// 1 forgery per soundness site, and the site that must refuse it.
fn site_forgeries() -> Vec<(Site, &'static str, Cheat)> {
    vec![
        (Site::ScReduce, "false claim X0#1, honest reduction rounds", Cheat::LooseRounds { x: 0, idx: 1 }),
        (Site::RowVals, "false claim X1#0, fitted rounds, honest rows", Cheat::HonestRows { x: 1, idx: 0 }),
        (Site::BaseOpen, "X1 root of its cells, all else from other cells (X1#0)", Cheat::OtherData { x: 1, idx: 0 }),
        (Site::ScTail, "F-C2P-1 X0#0, g1 guessed, honest continuation", Cheat::FalseClaim { x: 0, idx: 0, adaptive: false }),
        (Site::TailOpen, "false claim X0#0, g1 opened as h + delta after q0", Cheat::LateG1 { x: 0, idx: 0 }),
        (Site::FinalQuery, "false claim X2#1, tail rounds fitted, final msg fitted", Cheat::FitFinal { x: 2, idx: 1 }),
        (Site::FinalSc, "false claim X0#1, tail rounds fitted, honest final", Cheat::ShiftTail { x: 0, idx: 1 }),
        (Site::FinalCheck, "F-C2P-1 X1#1, adaptive continuation", Cheat::FalseClaim { x: 1, idx: 1, adaptive: true }),
    ]
}

type Vf = fn(&Params, &prover::Proved) -> Result<[u8; 32], Refusal>;

fn verdict(r: &Result<[u8; 32], Refusal>) -> String {
    match r {
        Ok(_) => "ACCEPT".into(),
        Err(e) => format!("REFUSE {:?} ({})", e.site, e.why),
    }
}

/// Each forgery is refused at its site; with only that site's check off,
/// the same proof bytes are ACCEPTED with the prover's transcript digest.
/// Without a tail (M = 0) ScTail and TailOpen do not run.
fn kill_table(label: &str, p: &Params, ins: &[CommitIn], cl: &[Vec<ClaimIn>], vf: Vf) {
    let mut fails = Vec::new();
    let (mut ch0, mut n) = (kat_chain(), 0);
    let honest = prover::prove(&mut ch0, p, ins, cl, &TEST_SEED, Order::Whir, Cheat::None);
    let tail = !schedule(p, &honest.cs, &honest.claims).unwrap().tails.is_empty();
    for (site, name, cheat) in site_forgeries() {
        if !tail && matches!(site, Site::ScTail | Site::TailOpen) {
            continue;
        }
        n += 1;
        let mut ch = kat_chain();
        let pr = prover::prove(&mut ch, p, ins, cl, &TEST_SEED, Order::Whir, cheat);
        let shipped = vf(p, &pr);
        let off = {
            let _g = kill::off(site);
            vf(p, &pr)
        };
        println!(
            "KILL {label} {:<10} {name:<56} shipped {}; {site:?} off: {}",
            format!("{site:?}"),
            verdict(&shipped),
            verdict(&off)
        );
        if shipped.as_ref().map_err(|e| e.site) != Err(site) || off != Ok(ch.digest()) {
            fails.push(format!("{site:?} {name}"));
        }
    }
    println!("KILLS {label}: {n} sites, {} fail", fails.len());
    assert!(fails.is_empty(), "{label}: {fails:?}");
}

#[test]
fn kill_checks_at_kat_params() {
    for text in [KAT_OPEN, KAT_H1K3] {
        let k = parse_kat(text);
        let (ins, cl) = kat_inputs(&k);
        let label = if k.cs[0].mode == MODE_H1 { "KAT-H1K3" } else { "KAT-v1.3.1" };
        kill_table(label, &k.params, &ins, &cl, run_proved);
    }
}

/// Through [`verify_test`]: the settled `Params` at a small shape.
fn run_settled(p: &Params, pr: &prover::Proved) -> Result<[u8; 32], Refusal> {
    let mut ch = kat_chain();
    verify_test(&mut ch, &statement_of(p, &pr.cs), p, &pr.cs, &pr.claims, &pr.proof)?;
    Ok(ch.digest())
}

/// Commitments `(log_n, log_m)` as oracles 1, 2, 3 of layer 3; 3 claims each,
/// below the pad slot; under H1 the pad slots are zero (the prover fills them).
fn settled_instance(dims: &[(u32, u32)], mode: u8) -> (Vec<CommitIn>, Vec<Vec<ClaimIn>>) {
    let ins: Vec<CommitIn> = dims
        .iter()
        .enumerate()
        .map(|(x, &(n, mm))| {
            let mut cells = prover::splitmix(0x5E70 + x as u64, 1 << n);
            if is_hiding(mode) {
                let pad = (1usize << n).checked_sub((pad_coeffs_of(mode, x as u32 + 1) as usize) << mm).expect("row too short for the zk pads");
                cells[pad..].fill(F::ZERO);
            }
            CommitIn { log_n: n, log_m: mm, layer: 3, oracle: x as u32 + 1, mode, cells }
        })
        .collect();
    let mut sp = 0x5E80u64;
    let mut pt = |n: u32| -> Vec<E> {
        sp += 1;
        prover::splitmix(sp, 3 * n as usize).chunks(3).map(|c| E([c[0], c[1], c[2]])).collect()
    };
    let cl = dims
        .iter()
        .map(|&(n, _)| {
            vec![
                ClaimIn { offset: 0, log_size: n - 1, point: pt(n - 1) },
                ClaimIn { offset: 1 << (n - 2), log_size: n - 3, point: pt(n - 3) },
                ClaimIn { offset: 16, log_size: 4, point: pt(4) },
            ]
        })
        .collect();
    (ins, cl)
}

/// Y3: the forgery classes at the SETTLED Params (rate0 2, rate_tail 3, fold
/// 4, final_log 9, sec_bits 128, ood 0; m 64 main, m 8 Y) on small
/// settled-shape instances: ell_max 9 (M = 0), 10 (M = 1), 14 (M = 2), open
/// and H1-K3. The H1-K3 instances are below the mode-3 floor: the scope rule
/// refuses them by name with 0 events, then the opening checks run with it off.
#[test]
fn forgery_classes_at_settled_params() {
    for (label, dims) in [
        ("M0", [(15u32, 6u32), (12, 3), (12, 3)]),
        ("M1", [(16, 6), (12, 3), (13, 3)]),
        ("M2", [(20, 6), (12, 3), (16, 3)]),
    ] {
        for mode in [MODE_OPEN, MODE_H1] {
            settled_classes(label, &dims, mode);
        }
    }
}

/// Y1: on an honest proof the verifier checks every drawn query: per round
/// (0 = base, i = `g_i`) `(drawn, checked)` = `(t, t)`, `t0` then `t_tail`.
fn query_checks_equal_drawn(tag: &str, s: &super::verify::Schedule, run: impl FnOnce()) {
    use super::verify::qcount;
    let _ = qcount::take();
    run();
    let got = qcount::take();
    let mut want = vec![(s.t0 as u64, s.t0 as u64)];
    want.extend(s.tails.iter().map(|_| (s.t_tail as u64, s.t_tail as u64)));
    assert_eq!(got, want, "{tag}: (drawn, checked) per round");
    println!("QCHECK {tag}: {} rounds, (drawn, checked) {got:?}", got.len());
}

/// Y1 on the KAT proofs (KAT `Params`, M >= 1): counts equal per round.
#[test]
fn query_checks_equal_drawn_on_kats() {
    for (name, text) in [("open", KAT_OPEN), ("ood1", KAT_OOD1), ("h1k3", KAT_H1K3), ("h1k3e", kat_h1k3e())] {
        let k = parse_kat(text);
        let s = schedule(&k.params, &k.cs, &k.claims).unwrap();
        assert!(!s.tails.is_empty(), "{name}: M >= 1");
        assert_eq!((s.t0, s.t_tail), (k.t0, k.t_tail), "{name}");
        query_checks_equal_drawn(&format!("KAT-{name}"), &s, || assert_eq!(hex(&run(&k, &k.proof).unwrap()), hex(&k.digest)));
    }
}

/// The honest proof of a hiding instance below its floor: refused by the
/// scope rule at `Input` with 0 events; returns the guard that turns it off.
fn floor_refused(tag: &str, p: &Params, pr: &prover::Proved, name: &str) -> kill::Off {
    let mut rc = Rec::new(kat_chain());
    let r = verify_test(&mut rc, &statement_of(p, &pr.cs), p, &pr.cs, &pr.claims, &pr.proof);
    let e = r.expect_err("below the floor, accepted");
    assert_eq!((e.site, e.why.as_str()), (Site::Input, name), "{tag}");
    assert!(rc.ev.is_empty(), "{tag}: {} events", rc.ev.len());
    println!("SETTLED {tag}: scope rule REFUSE Input ({name}), 0 events; rule off below");
    kill::off_rule(Rule::Scope)
}

fn settled_classes(label: &str, dims: &[(u32, u32)], mode: u8) {
    let p = SETTLED;
    let fc = |x, idx, adaptive| Cheat::FalseClaim { x, idx, adaptive };
    let tag = format!("SETTLED-{label}-mode{mode}");
    let (ins, cl) = settled_instance(dims, mode);
    let mut ch = kat_chain();
    let pr = prover::prove(&mut ch, &p, &ins, &cl, &TEST_SEED, Order::Whir, Cheat::None);
    let _scope = match mode {
        MODE_H1 => Some(floor_refused(&tag, &p, &pr, "hiding opening below the H1-K3 floor")),
        MODE_H1K3E => Some(floor_refused(&tag, &p, &pr, "hiding opening below the H1-K3E floor")),
        _ => None,
    };
    let s = schedule(&p, &pr.cs, &pr.claims).unwrap();
    query_checks_equal_drawn(&tag, &s, || assert_eq!(run_settled(&p, &pr), Ok(ch.digest()), "{tag}: honest proof refused"));
    let cells: u64 = pr.cs.iter().map(|c| 1u64 << c.log_n).sum();
    println!(
        "SETTLED {tag}: K {} shapes {:?} cells {cells} ell_max {} M {} fm {} queries {} + {} x {} = {} proof {} B: honest ACCEPT",
        pr.cs.len(),
        pr.cs.iter().map(|c| (c.log_n, c.log_m)).collect::<Vec<_>>(),
        s.ell_max,
        s.tails.len(),
        s.fm,
        s.t0,
        s.tails.len(),
        s.t_tail,
        s.t0 + s.t_tail * s.tails.len() as u32,
        pr.proof.len()
    );
    assert_eq!((s.t0, s.t_tail), (189, 155));
    // The settled check of a build of record refuses this test shape.
    let mut rc = Rec::new(kat_chain());
    let r = verify(&mut rc, &statement_of(&p, &pr.cs), &p, &pr.cs, &pr.claims, &pr.proof);
    assert_eq!(r.map_err(|e| e.site), Err(Site::Statement));
    assert!(rc.ev.is_empty());
    kill_table(&tag, &p, &ins, &cl, run_settled);
    if is_hiding(mode) {
        hiding_kill_table(&tag, &p, &ins, &cl, true);
    }
    let mut cases: Vec<(&str, Order, Cheat, Vec<Vec<ClaimIn>>, Site)> = vec![
        ("F-C2P-1 X0#0 listed, honest continuation", Order::Listed, fc(0, 0, false), cl.clone(), Site::BaseOpen),
        ("F-C2P-1 X2#1 WHIR, adaptive continuation", Order::Whir, fc(2, 1, true), cl.clone(), Site::FinalCheck),
        ("far word X0, g1 guessed before queries (WHIR)", Order::Whir, Cheat::FarWord, cl.clone(), Site::ScTail),
        ("far word X0, g1 after the queries (listed)", Order::Listed, Cheat::FarWord, cl.clone(), Site::BaseOpen),
        ("false claim X2#1, fitted rounds, honest rows", Order::Whir, Cheat::HonestRows { x: 2, idx: 1 }, cl.clone(), Site::RowVals),
        ("honest rows, X2 with 0 claims", Order::Whir, Cheat::None, { let mut c = cl.clone(); c[2].clear(); c }, Site::Input),
    ];
    if is_hiding(mode) {
        let pad0 = (1u64 << dims[0].0) - (pad_coeffs(mode) << dims[0].1);
        let mut c = cl.clone();
        c[0].push(ClaimIn { offset: pad0, log_size: 0, point: vec![] });
        cases.push(("false claim X0#0 cancelled by v_2 after gamma", Order::Whir, Cheat::MaskCancels { x: 0, idx: 0 }, cl.clone(), Site::ScReduce));
        cases.push(("true claim on X0's first pad cell", Order::Whir, Cheat::None, c, Site::Input));
    }
    if s.tails.is_empty() {
        cases.retain(|c| c.1 == Order::Whir && !matches!(c.2, Cheat::FarWord));
    }
    for (name, order, cheat, c, want) in cases {
        let mut ch = kat_chain();
        let pr = prover::prove(&mut ch, &p, &ins, &c, &TEST_SEED, order, cheat);
        let r = run_settled(&p, &pr);
        show(&format!("{tag} {name}"), &r);
        assert_eq!(r.map_err(|e| e.site), Err(want), "{tag} {name}");
    }
}

/// The test-build door keeps the settled `Params`: KAT `Params` are refused
/// at `Statement` with 0 events; a salted-only (mode 1) proof at SETTLED
/// passes the door, and `verify` refuses it.
#[test]
fn verify_test_keeps_settled_params() {
    for text in [KAT_OPEN, KAT_H1K3] {
        let k = parse_kat(text);
        let mut ch = Rec::new(kat_chain());
        let r = verify_test(&mut ch, &statement_of(&k.params, &k.cs), &k.params, &k.cs, &k.claims, &k.proof);
        let e = r.expect_err("KAT Params passed the test-shape door");
        assert_eq!(e.site, Site::Statement, "{}", e.why);
        assert!(ch.ev.is_empty());
        println!("DOOR mode {} final_log {}: REFUSE {:?} ({}), 0 events", k.cs[0].mode, k.params.final_log, e.site, e.why);
    }
    let (ins, cl) = settled_instance(&[(16, 6), (12, 3), (13, 3)], 1);
    let mut ch = kat_chain();
    let pr = prover::prove(&mut ch, &SETTLED, &ins, &cl, &TEST_SEED, Order::Whir, Cheat::None);
    assert_eq!(run_proved(&SETTLED, &pr), Ok(ch.digest()), "honest mode-1 proof (KAT entry)");
    assert_eq!(run_settled(&SETTLED, &pr), Ok(ch.digest()), "mode 1 at the door");
    let mut rc = Rec::new(kat_chain());
    let r = verify(&mut rc, &statement_of(&SETTLED, &pr.cs), &SETTLED, &pr.cs, &pr.claims, &pr.proof);
    assert_eq!(r.map_err(|e| e.site), Err(Site::Statement), "mode 1 at verify");
    assert!(rc.ev.is_empty());
    println!("DOOR mode 1 at SETTLED Params: ACCEPT at the door; verify() REFUSE Statement, 0 events");
}

/// N6: byte tampers on an open (mode 0, unsalted) proof, the open
/// proof-level mode, at SETTLED Params on the M2 instance; each at its site.
#[test]
fn mode0_byte_tampers_at_settled() {
    let p = SETTLED;
    let (ins, cl) = settled_instance(&[(20, 6), (12, 3), (16, 3)], MODE_OPEN);
    let mut ch = kat_chain();
    let pr = prover::prove(&mut ch, &p, &ins, &cl, &TEST_SEED, Order::Whir, Cheat::None);
    let st = statement_of(&p, &pr.cs);
    let mut lay = Layout::default();
    verify_rec(&mut kat_chain(), &st, &p, &pr.cs, &pr.claims, &pr.proof, Some(&mut lay)).expect("honest");
    let (m1, fold) = (8usize, p.fold as usize);
    let fin = lay.sc_tail + 72 * fold * lay.tail.len();
    let ts: Vec<(&str, Site, Box<dyn Fn(&mut Vec<u8>) + '_>)> = vec![
        ("base body X0 leaf 0 value 0 + 1", Site::BaseOpen, Box::new(|b| {
            let o = lay.base[0][0].1;
            let v = u64::from_le_bytes(b[o..o + 8].try_into().unwrap());
            b[o..o + 8].copy_from_slice(&(F::reduce(v) + F::ONE).to_u64().to_le_bytes());
        })),
        ("base body X2 leaf 3 value 1 = p", Site::BaseOpen, Box::new(|b| {
            let o = lay.base[2][3].1 + 8;
            b[o..o + 8].copy_from_slice(&super::gf::P.to_le_bytes());
        })),
        ("base path bit X1 leaf 2 level 3", Site::BaseOpen, Box::new(|b| b[lay.base[1][2].1 + 8 * m1 + 32 * 3 + 1] ^= 1)),
        ("base leaf removed X2 leaf 4", Site::BaseOpen, Box::new(|b| {
            let o = lay.base[2][4].1;
            b.drain(o..o + lay.base_leaf[2]);
        })),
        ("32 B salt inserted before X0 leaf 1", Site::BaseOpen, Box::new(|b| {
            let o = lay.base[0][1].1;
            b.splice(o..o, [7u8; 32]);
        })),
        ("tail root g1 byte 0 flipped", Site::BaseOpen, Box::new(|b| b[lay.tail_roots] ^= 1)),
        ("tail root g2 byte 9 flipped", Site::TailOpen, Box::new(|b| b[lay.tail_roots + 32 + 9] ^= 2)),
        ("tail body g1 leaf 0 value 2 + 1", Site::TailOpen, Box::new(|b| e_add1(b, lay.tail[0][0].1 + 48))),
        ("tail path bit g2 leaf 1 level 0", Site::TailOpen, Box::new(|b| b[lay.tail[1][1].1 + 24 * 16] ^= 8)),
        ("tail leaf order g1 leaves 0 and 1 swapped", Site::TailOpen, Box::new(|b| {
            let (a, c, l) = (lay.tail[0][0].1, lay.tail[0][1].1, lay.tail_leaf[0]);
            let la = b[a..a + l].to_vec();
            let lc = b[c..c + l].to_vec();
            b[a..a + l].copy_from_slice(&lc);
            b[c..c + l].copy_from_slice(&la);
        })),
        ("row value X2 row 7 + 1", Site::RowVals, Box::new(|b| e_add1(b, lay.row_vals + 24 * (64 + 8 + 7)))),
        ("sc_tail g2 round 0 s1 + 1", Site::ScTail, Box::new(|b| e_add1(b, lay.sc_tail + 72 * fold + 24))),
        ("final round 3 s0 + 1", Site::FinalSc, Box::new(|b| e_add1(b, fin + 72 * 3))),
        ("last byte removed", Site::Shape, Box::new(|b| {
            b.pop();
        })),
        ("1 byte appended", Site::Shape, Box::new(|b| b.push(0))),
    ];
    let mut off = Vec::new();
    for (name, want, f) in &ts {
        let mut b = pr.proof.clone();
        f(&mut b);
        let mut c = kat_chain();
        let r = verify_test(&mut c, &st, &p, &pr.cs, &pr.claims, &b);
        println!("TAMPER mode0 {name:<44} want {:<10} got {:?}", format!("{want:?}"), r.as_ref().map_err(|e| (e.site, &e.why)));
        if r.map_err(|e| e.site) != Err(*want) {
            off.push(*name);
        }
    }
    println!("TAMPERS mode0 SETTLED-M2: {} run, {} off-site", ts.len(), off.len());
    assert!(off.is_empty(), "{off:?}");
}

// ---- Hiding mode H1-K3E (mode 7; spec v1.3.4 10.21, RPCS/note_h1_rpcsv.txt
// E1-E7, RPCS/hiding_pads_v2.txt).

/// RPCS lever-B KAT files (pads 2048 per row, model oracle 2^19), committed
/// under kat/lb/ and checked against the accepted file sha256 (P-PROOF-138).
pub(crate) fn lb_kat(name: &str, sha: &str) -> String {
    use sha2::Digest;
    let b: &str = match name {
        "c2p_kat_open_h1k3e_lb_v1.txt" => include_str!("kat/lb/c2p_kat_open_h1k3e_lb_v1.txt"),
        "c2p_kat_end_open_m7_lb_v1.txt" => include_str!("kat/lb/c2p_kat_end_open_m7_lb_v1.txt"),
        "c2p_kat_defer_n2_m7_lb_v1.txt" => include_str!("kat/lb/c2p_kat_defer_n2_m7_lb_v1.txt"),
        "c2p_kat_end_layout_m7_lb_v1.txt" => include_str!("kat/lb/c2p_kat_end_layout_m7_lb_v1.txt"),
        "c2p_kat_end_layout_pe128x1_m7_lb_v1.txt" => include_str!("kat/lb/c2p_kat_end_layout_pe128x1_m7_lb_v1.txt"),
        "c2p_kat_end_layout_pe128x16_m7_lb_v1.txt" => include_str!("kat/lb/c2p_kat_end_layout_pe128x16_m7_lb_v1.txt"),
        _ => panic!("{name}: not a committed lb KAT"),
    };
    assert_eq!(hex(&sha2::Sha256::digest(b.as_bytes())), sha, "{name}: file sha256 against the accepted pin");
    b.to_string()
}

fn kat_h1k3e() -> &'static str {
    static T: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    T.get_or_init(|| lb_kat("c2p_kat_open_h1k3e_lb_v1.txt", "e7eded929fab4293e4ef6f04c69f605adc3f9f3839d76f8033d473ec9714c1f8"))
}
const KAT_H1K3E_PROOF_SHA: &str = "78904132ec223009a435bb5e64fd3b1f50440fd4c3ed3599df687371bc6be9c8";

/// Run with event tags; `settled` picks [`verify_test`], else the KAT entry.
fn run_ev(p: &Params, pr: &prover::Proved, settled: bool) -> (Result<[u8; 32], Refusal>, Vec<String>) {
    let mut ch = Rec::new(kat_chain());
    let st = statement_of(p, &pr.cs);
    let r = if settled {
        verify_test(&mut ch, &st, p, &pr.cs, &pr.claims, &pr.proof)
    } else {
        verify_kat(&mut ch, &st, p, &pr.cs, &pr.claims, &pr.proof)
    };
    let tags = ch.ev.iter().map(|e| String::from_utf8_lossy(e.1).into_owned()).collect();
    (r.map(|_| ch.digest()), tags)
}

/// The mode-7 KAT verifies with its transcript digest; T1 carries K = 4 and
/// mode 7 with the mask `(ell_max + 1, 1)`; T2 ends with the mask's 3 built
/// claims as X^2, X, X + X^2 (so they take the last 3 gamma powers, R4); T5
/// holds 82 values; the mask leaf is salt || 48 B || path; queries and leaf
/// sets equal the KAT lines. The scope rules are skipped at its test Params.
#[test]
fn kat_open_h1k3e_accepts() {
    use sha2::Digest;
    let k = parse_kat(kat_h1k3e());
    assert_eq!(hex(&sha2::Sha256::digest(&k.proof)), KAT_H1K3E_PROOF_SHA);
    assert_eq!(k.proof.len(), 719_576);
    assert_eq!(k.zk_points, ZK_COORDS.to_vec(), "ZKPOINT lines = the verifier's constants");
    let item0: Vec<E> = k.proof[..72].chunks(24).map(|c| E::from_bytes(c).unwrap()).collect();
    assert_eq!(item0, k.zk_vals, "wire item 0 = ZKVAL k = 0..2");
    assert!(k.cs.iter().all(|c| c.mode == MODE_H1K3E));
    assert_eq!(k.cs.iter().map(|c| c.oracle).collect::<Vec<_>>(), vec![1, 2, 3, 4]);
    let s = schedule(&k.params, &k.cs, &k.claims).unwrap();
    assert_eq!((s.ell_max, s.tails.len(), s.fm, s.t0, s.t_tail), (13, 3, 1, 189, 155));
    assert_eq!((k.cs[3].log_n, k.cs[3].log_m), (s.ell_max + 1, 1), "mask (ell_max + 1, 1)");
    assert!(k.claims[3].is_empty(), "the caller gives no mask claim");
    let st = statement_of(&k.params, &k.cs);
    let mut ch = Rec::new(kat_chain());
    let mut lay = Layout::default();
    verify_rec(&mut ch, &st, &k.params, &k.cs, &k.claims, &k.proof, Some(&mut lay)).expect("H1-K3E KAT refused");
    assert_eq!(hex(&ch.digest()), hex(&k.digest), "final transcript digest");
    let t1 = ch.payload(b"c2p/open");
    assert_eq!(t1.len(), 28 + 4 * 49);
    assert_eq!(u32::from_le_bytes(t1[24..28].try_into().unwrap()), 4);
    for x in 0..4 {
        let b = &t1[28 + 49 * x..28 + 49 * (x + 1)];
        assert_eq!(b[48], 7, "X{x} mode byte");
        let ln = u32::from_le_bytes(b[32..36].try_into().unwrap());
        let lm = u32::from_le_bytes(b[36..40].try_into().unwrap());
        assert_eq!((ln, lm), (k.cs[x].log_n, k.cs[x].log_m));
    }
    let t2 = ch.payload(b"c2p/claims");
    let n = 14usize;
    let one = 8 + 4 + 24 * n + 24;
    let blk = &t2[t2.len() - (4 + 3 * one)..];
    assert_eq!(u32::from_le_bytes(blk[..4].try_into().unwrap()), 3);
    let mut order = Vec::new();
    for j in 0..3 {
        let c = &blk[4 + one * j..4 + one * (j + 1)];
        assert_eq!(u64::from_le_bytes(c[..8].try_into().unwrap()), 0, "offset 0");
        assert_eq!(u32::from_le_bytes(c[8..12].try_into().unwrap()), n as u32, "log_size ell_max + 1");
        let pt: Vec<E> = c[12..12 + 24 * n].chunks(24).map(|b| E::from_bytes(b).unwrap()).collect();
        let kk = ZK_COORDS.iter().position(|z| pt.iter().all(|p| p == z)).expect("a mask point");
        assert_eq!(E::from_bytes(&c[12 + 24 * n..]).unwrap(), k.zk_vals[kk], "value of claim k = {kk}");
        order.push(kk);
    }
    assert_eq!(order, vec![1, 0, 2], "T2 order X^2, X, X + X^2");
    let n_data: usize = k.claims[..3].iter().map(|l| l.len()).sum();
    assert_eq!(ch.payload(b"c2p/row_vals").len(), 24 * 82, "T5: 64 + 8 + 8 + 2 row values");
    assert_eq!(lay.base_leaf[3], 32 + 48 + 32 * (s.ell_max as usize + 2), "mask leaf salt || 2 E || path");
    let q0 = kat_h1k3e().lines().find(|l| l.starts_with("QUERY0 ")).unwrap();
    assert_eq!(ids(q0), lay.q0);
    for l in kat_h1k3e().lines().filter(|l| l.starts_with("U ")) {
        let x: usize = kv(l)["x"].parse().unwrap();
        assert_eq!(ids(l), lay.base[x].iter().map(|b| b.0).collect::<Vec<_>>(), "U x={x}");
    }
    for l in kat_h1k3e().lines().filter(|l| l.starts_with("QUERY tail=")) {
        let i: usize = kv(l)["tail"].parse().unwrap();
        assert_eq!(ids(l), lay.tq[i - 1], "QUERY tail={i}");
    }
    let n_abs = ch.ev.iter().filter(|e| e.0 == 0xA5).count();
    println!(
        "KAT open H1-K3E: ACCEPT ({} B), digest {} equal; T1 K 4 mode 7, mask (14, 1); T2 mask order X^2, X, \
         X+X^2 = gamma^{n_data}..gamma^{}; T5 82 values; mask leaf {} B, |U_4| {}; {n_abs} absorbs, {} squeezes",
        k.proof.len(),
        hex(&ch.digest()),
        n_data + 2,
        lay.base_leaf[3],
        lay.base[3].len(),
        ch.ev.len() - n_abs
    );
}

/// MASKCELL, MASKLEAF, PADS and the mask COMMIT line from the test prover's
/// inputs (labels `3 c + t`, the 512 m slot, Horner over `E` at `y_q`, the
/// 92 B leaf), then the twin: every proof byte, the 4 roots, the digest.
#[test]
fn prover_reproduces_kat_h1k3e_bytes() {
    let k = parse_kat(kat_h1k3e());
    let (ins, cl) = kat_inputs(&k);
    let (all, acl) = prover::h1_inputs(&ins, &cl, &TEST_SEED);
    assert_eq!((all.len(), acl.len()), (4, 4));
    let line = |pre: &str| kat_h1k3e().lines().find(|l| l.starts_with(pre)).unwrap_or_else(|| panic!("{pre}"));
    let mut n_lines = 0;
    for x in 0..3 {
        let c = &all[x];
        let pad = (1usize << c.log_n) - (2048 << c.log_m);
        assert_eq!(pad.to_string(), kv(line(&format!("COMMIT x={x} ")))["pad_start"], "pad_start x={x}");
        let l = line(&format!("PADS x={x} "));
        assert_eq!((c.cells.len() - pad).to_string(), kv(l)["count"]);
        assert_eq!(sha_f(&c.cells[pad..]), kv(l)["sha256"], "PADS x={x}");
        assert_eq!(hex4(&c.cells[pad..pad + 4]), four(l, "first4"));
        assert_eq!(hex4(&c.cells[c.cells.len() - 4..]), four(l, "last4"));
        n_lines += 1;
    }
    let mask = &all[3];
    assert_eq!((mask.log_n, mask.log_m, mask.layer), (14, 1, 3));
    let ml = line("COMMIT x=3 ");
    assert_eq!(mask.cells.len().to_string(), kv(ml)["coords"], "3 coordinates per E cell");
    assert_eq!(sha_f(&mask.cells), kv(ml)["sha256"], "mask coordinates");
    assert_eq!(hex4(&mask.cells[..4]), four(ml, "first4"));
    assert_eq!(hex4(&mask.cells[mask.cells.len() - 4..]), four(ml, "last4"));
    for l in kat_h1k3e().lines().filter(|l| l.starts_with("MASKCELL ")) {
        let c: u64 = kv(l)["c"].parse().unwrap();
        let want = four(l, "coords");
        let got: Vec<F> = (0..3).map(|t| prover::pad_cell(&TEST_SEED, 3, 4, 3 * c + t)).collect();
        assert_eq!(hex4(&got), want, "MASKCELL c={c} from labels 3c + t");
        assert_eq!(&mask.cells[3 * c as usize..3 * c as usize + 3], &got[..]);
        n_lines += 1;
    }
    // mu_j[i] = E cell j + 2 i; leaf q holds mu_0(y_q), mu_1(y_q), a_0 first.
    let mu: Vec<Vec<E>> = (0..2)
        .map(|j| {
            (0..1usize << 13)
                .map(|i| {
                    let c = 3 * (j + 2 * i);
                    E([mask.cells[c], mask.cells[c + 1], mask.cells[c + 2]])
                })
                .collect()
        })
        .collect();
    for l in kat_h1k3e().lines().filter(|l| l.starts_with("MASKLEAF ")) {
        let m = kv(l);
        let q: u64 = m["q"].parse().unwrap();
        let y = super::gf::point(15, q);
        let body: Vec<u8> = mu.iter().flat_map(|r| super::gf::univariate_at(r, y).to_bytes()).collect();
        let limbs: Vec<F> = body.chunks(8).map(|b| F::reduce(u64::from_le_bytes(b.try_into().unwrap()))).collect();
        let lb = &l[l.find("body=").unwrap() + 5..];
        assert_eq!(hex4(&limbs), lb.split_whitespace().take(6).collect::<Vec<_>>().join(" "), "MASKLEAF q={q} body");
        let salt = prover::salt(&TEST_SEED, 3, 4, q);
        let mut bytes = 0xC200_0004u32.to_le_bytes().to_vec();
        bytes.extend_from_slice(&48u64.to_le_bytes());
        bytes.extend_from_slice(&salt);
        bytes.extend_from_slice(&body);
        assert_eq!(bytes.len(), 92);
        assert_eq!(hex(&bytes), m["bytes"], "MASKLEAF q={q} bytes");
        let d = super::merkle::leaf_digest(0xC200_0004, Some(&salt), &body);
        assert_eq!(hex(&d), m["digest"], "MASKLEAF q={q} digest");
        n_lines += 1;
    }
    for kk in 0..3 {
        assert_eq!(prover::claim_value_of(mask, &acl[3][kk]), k.zk_vals[kk], "v_{kk}");
    }
    println!("KAT H1-K3E lines: {n_lines} PADS, MASKCELL and MASKLEAF lines equal; mask sha, v_0..v_2 equal");
    prover_twin(kat_h1k3e());
}

/// Byte, input and statement tampers of every mode-7 field; each at its site,
/// Input and Statement with 0 events.
#[test]
fn kat_h1k3e_tampers_refused_at_named_checks() {
    let k = parse_kat(kat_h1k3e());
    let lay = layout(&k);
    let st0 = statement_of(&k.params, &k.cs);
    let mut ts = Vec::new();
    let mut add = |name: &'static str, want: Site, f: &dyn Fn(&mut Kat, &mut Statement)| {
        let mut t = k.clone();
        let mut st = st0.clone();
        f(&mut t, &mut st);
        ts.push(Tamper { name, want, kat: t, st });
    };
    let z = lay.zk_vals;
    let mrow = lay.row_vals + 24 * (64 + 8 + 8);
    let rows_end = mrow + 48;
    let salt = 32usize;
    let p_bytes = super::gf::P.to_le_bytes();
    let limb_add1 = |b: &mut Vec<u8>, off: usize| {
        let v = u64::from_le_bytes(b[off..off + 8].try_into().unwrap());
        b[off..off + 8].copy_from_slice(&(F::reduce(v) + F::ONE).to_u64().to_le_bytes());
    };
    // Wire item 0: the 3 mask claim values.
    add("mask value v_0 + 1", Site::ScReduce, &|t, _| e_add1(&mut t.proof, z));
    add("mask value v_1 + 1", Site::ScReduce, &|t, _| e_add1(&mut t.proof, z + 24));
    add("mask value v_2 + 1", Site::ScReduce, &|t, _| e_add1(&mut t.proof, z + 48));
    add("mask value v_1 + X (coordinate 1)", Site::ScReduce, &|t, _| {
        let e = e_at(&t.proof, z + 24) + E([F::ZERO, F::ONE, F::ZERO]);
        e_put(&mut t.proof, z + 24, e);
    });
    add("mask values v_0 and v_2 swapped", Site::ScReduce, &|t, _| {
        let (a, b) = (e_at(&t.proof, z), e_at(&t.proof, z + 48));
        e_put(&mut t.proof, z, b);
        e_put(&mut t.proof, z + 48, a);
    });
    add("item 0: 2 values (v_2 removed; D18 shift)", Site::ScReduce, &|t, _| {
        t.proof.drain(z + 48..z + 72);
    });
    add("item 0: 4 values (1 appended; D18 shift)", Site::ScReduce, &|t, _| {
        t.proof.splice(z + 72..z + 72, E::ONE.to_bytes());
    });
    add("item 0: 0 values (D18 shift)", Site::ScReduce, &|t, _| {
        t.proof.drain(z..z + 72);
    });
    add("proof cut to 71 B (item 0 runs out)", Site::Shape, &|t, _| t.proof.truncate(71));
    add("item 0 v_1 limb 2 = p", Site::Shape, &|t, _| t.proof[z + 40..z + 48].copy_from_slice(&p_bytes));
    // T5: the 2 E rows of the mask.
    add("mask row value u_(4,0) + 1", Site::RowVals, &|t, _| e_add1(&mut t.proof, mrow));
    add("mask row value u_(4,1) + X^2", Site::RowVals, &|t, _| {
        let e = e_at(&t.proof, mrow + 24) + E([F::ZERO, F::ZERO, F::ONE]);
        e_put(&mut t.proof, mrow + 24, e);
    });
    add("mask row values u_(4,0) and u_(4,1) swapped", Site::RowVals, &|t, _| {
        let (a, b) = (e_at(&t.proof, mrow), e_at(&t.proof, mrow + 24));
        e_put(&mut t.proof, mrow, b);
        e_put(&mut t.proof, mrow + 24, a);
    });
    add("mask row value u_(4,1) limb 0 = p", Site::Shape, &|t, _| {
        t.proof[mrow + 24..mrow + 32].copy_from_slice(&p_bytes);
    });
    // A 3rd mask row value shifts the root of g_1, so the round-0 queries
    // move: BaseOpen (D9); 2 more (the mode-3 count) likewise.
    add("3rd mask row value inserted after T5 (D8 shift)", Site::BaseOpen, &|t, _| {
        t.proof.splice(rows_end..rows_end, E::ONE.to_bytes());
    });
    add("4 mask row values (mode-3 count; D8 shift)", Site::BaseOpen, &|t, _| {
        let two: Vec<u8> = E::ONE.to_bytes().iter().chain(E::ONE.to_bytes().iter()).copied().collect();
        t.proof.splice(rows_end..rows_end, two);
    });
    // Mask leaves: body = mu_0(y_q), mu_1(y_q), 6 limbs, a_0 first.
    let (_, ml0) = lay.base[3][0];
    add("mask leaf 0 limb 0 (mu_0 a_0) + 1", Site::BaseOpen, &|t, _| limb_add1(&mut t.proof, ml0 + salt));
    add("mask leaf 0 limb 1 (mu_0 a_1) + 1", Site::BaseOpen, &|t, _| limb_add1(&mut t.proof, ml0 + salt + 8));
    add("mask leaf 0 limb 2 (mu_0 a_2) + 1", Site::BaseOpen, &|t, _| limb_add1(&mut t.proof, ml0 + salt + 16));
    add("mask leaf 0 limb 3 (mu_1 a_0) + 1", Site::BaseOpen, &|t, _| limb_add1(&mut t.proof, ml0 + salt + 24));
    add("mask leaf 0 limb 4 (mu_1 a_1) + 1", Site::BaseOpen, &|t, _| limb_add1(&mut t.proof, ml0 + salt + 32));
    add("mask leaf 0 limb 5 (mu_1 a_2) + 1", Site::BaseOpen, &|t, _| limb_add1(&mut t.proof, ml0 + salt + 40));
    add("mask leaf 3 limb 4 = p", Site::BaseOpen, &|t, _| {
        let o = lay.base[3][3].1 + salt + 32;
        t.proof[o..o + 8].copy_from_slice(&p_bytes);
    });
    add("mask leaf 6 limb 2 = v + p (non-canonical)", Site::BaseOpen, &|t, _| {
        let o = lay.base[3][6].1 + salt + 16;
        let v = u64::from_le_bytes(t.proof[o..o + 8].try_into().unwrap());
        let w = v.checked_add(super::gf::P).unwrap_or(super::gf::P);
        t.proof[o..o + 8].copy_from_slice(&w.to_le_bytes());
    });
    add("mask leaf 0 body of 4 limbs (16 B removed; D8 shift)", Site::BaseOpen, &|t, _| {
        t.proof.drain(ml0 + salt + 32..ml0 + salt + 48);
    });
    add("mask leaf 2 body mu_0 and mu_1 swapped", Site::BaseOpen, &|t, _| {
        let o = lay.base[3][2].1 + salt;
        let a: Vec<u8> = t.proof[o..o + 24].to_vec();
        let b: Vec<u8> = t.proof[o + 24..o + 48].to_vec();
        t.proof[o..o + 24].copy_from_slice(&b);
        t.proof[o + 24..o + 48].copy_from_slice(&a);
    });
    add("mask leaf 5 salt bit", Site::BaseOpen, &|t, _| t.proof[lay.base[3][5].1 + 9] ^= 0x02);
    add("mask leaf 7 path bit (level 11)", Site::BaseOpen, &|t, _| {
        t.proof[lay.base[3][7].1 + salt + 48 + 32 * 11 + 3] ^= 0x10;
    });
    add("mask leaf 9 path 1 short", Site::BaseOpen, &|t, _| {
        let end = lay.base[3][9].1 + lay.base_leaf[3];
        t.proof.drain(end - 32..end);
    });
    add("mask leaf 10 removed", Site::BaseOpen, &|t, _| {
        let o = lay.base[3][10].1;
        t.proof.drain(o..o + lay.base_leaf[3]);
    });
    add("mask leaves 11 and 12 swapped", Site::BaseOpen, &|t, _| {
        let (a, b, l) = (lay.base[3][11].1, lay.base[3][12].1, lay.base_leaf[3]);
        let la = t.proof[a..a + l].to_vec();
        let lb = t.proof[b..b + l].to_vec();
        t.proof[a..a + l].copy_from_slice(&lb);
        t.proof[b..b + l].copy_from_slice(&la);
    });
    add("padded leaf X0 leaf 1 value 63 + 1", Site::BaseOpen, &|t, _| limb_add1(&mut t.proof, lay.base[0][1].1 + salt + 8 * 63));
    // Other wire items under mode 7.
    let fold = k.params.fold as usize;
    let fin = lay.sc_tail + 72 * fold * lay.tail.len();
    let sch = schedule(&k.params, &k.cs, &k.claims).unwrap();
    let (ell_max, fm) = (sch.ell_max as usize, sch.fm as usize);
    add("sc_reduce round 0 s1 + 1", Site::ScReduce, &|t, _| e_add1(&mut t.proof, lay.sc_reduce + 24));
    add("sc_reduce last round s2 + 1", Site::RowVals, &|t, _| e_add1(&mut t.proof, lay.sc_reduce + 72 * (ell_max - 1) + 48));
    add("tail root g1 byte 0 flipped (moves the round-0 queries)", Site::BaseOpen, &|t, _| t.proof[lay.tail_roots] ^= 1);
    add("tail root g2 byte 31 flipped", Site::TailOpen, &|t, _| t.proof[lay.tail_roots + 63] ^= 0x80);
    add("sc_tail g1 round 1 s0 + 1", Site::ScTail, &|t, _| e_add1(&mut t.proof, lay.sc_tail + 72));
    add("final round 0 s1 + 1", Site::FinalSc, &|t, _| e_add1(&mut t.proof, fin + 24));
    add("last final round s2 + 1", Site::FinalCheck, &|t, _| e_add1(&mut t.proof, fin + 72 * (fm - 1) + 48));
    add("final message value 0 + 1 (moves the g_3 queries)", Site::FinalQuery, &|t, _| e_add1(&mut t.proof, lay.final_msg));
    add("tail body g1 leaf 0 value 0 + 1", Site::TailOpen, &|t, _| e_add1(&mut t.proof, lay.tail[0][0].1 + salt));
    add("tail salt bit g2 leaf 1", Site::TailOpen, &|t, _| t.proof[lay.tail[1][1].1 + 30] ^= 0x01);
    add("last byte removed", Site::Shape, &|t, _| {
        t.proof.pop();
    });
    add("1 byte appended", Site::Shape, &|t, _| t.proof.push(0));
    // Public input that reaches the transcript.
    add("mask root byte 0 flipped", Site::ScReduce, &|t, _| t.cs[3].root[0] ^= 1);
    add("mask root byte 31 flipped", Site::ScReduce, &|t, _| t.cs[3].root[31] ^= 0x40);
    add("main root byte 31 flipped", Site::ScReduce, &|t, _| t.cs[0].root[31] ^= 0x80);
    add("data claim X0#3 (last cell below the pad slot) + 1", Site::ScReduce, &|t, _| {
        t.claims[0][3].value = t.claims[0][3].value + E::ONE;
    });
    // Input rules: 0 events each.
    let all_mode = |t: &mut Kat, m: u8| t.cs.iter_mut().for_each(|c| c.mode = m);
    add("mode 3 for all (mask (14, 1) is not the mode-3 shape)", Site::Input, &|t, _| all_mode(t, 3));
    add("mode 2 for all", Site::Input, &|t, _| all_mode(t, 2));
    add("mode 4 for all (E mask bit without hiding)", Site::Input, &|t, _| all_mode(t, 4));
    add("mode 5 for all", Site::Input, &|t, _| all_mode(t, 5));
    add("mode 6 for all (unsalted)", Site::Input, &|t, _| all_mode(t, 6));
    add("mode 15 for all", Site::Input, &|t, _| all_mode(t, 15));
    add("mode 1 for all with the mask (oracle id)", Site::Input, &|t, _| all_mode(t, 1));
    add("mode 0 for all with the mask (oracle id)", Site::Input, &|t, _| all_mode(t, 0));
    add("mixed modes: X1 mode 3 (batch config)", Site::Input, &|t, _| t.cs[1].mode = 3);
    add("mixed modes: mask mode 3 (batch config)", Site::Input, &|t, _| t.cs[3].mode = 3);
    add("mask dropped (zk mask missing)", Site::Input, &|t, _| {
        t.cs.pop();
        t.claims.pop();
    });
    add("mask alone", Site::Input, &|t, _| {
        t.cs.drain(..3);
        t.claims.drain(..3);
    });
    add("mask (15, 2): the mode-3 shape", Site::Input, &|t, _| {
        t.cs[3].log_n = 15;
        t.cs[3].log_m = 2;
    });
    add("1-row mask (13, 0)", Site::Input, &|t, _| {
        t.cs[3].log_n = 13;
        t.cs[3].log_m = 0;
    });
    add("longer mask (15, 1)", Site::Input, &|t, _| t.cs[3].log_n = 15);
    add("mask log_m 2 (14, 2)", Site::Input, &|t, _| t.cs[3].log_m = 2);
    add("mask oracle 5", Site::Input, &|t, _| t.cs[3].oracle = 5);
    // PAD_PLACE: the 5th place of the mode-7 pad count (cuda/c2p/pad_places.sh).
    const PAD_P_TEST: u64 = 2048;
    assert_eq!(PAD_P_TEST, super::verify::ZK_PAD_COEFFS_E);
    // X1 (15, 3) has rows of 2^12 = P + 2048 (accepted by the KAT); (14, 3)
    // has rows of 2^11 = P, with the claims cleared so no earlier check fires.
    add("X1 rows of 2^11 at P = 2048 => row too short for the zk pads", Site::Input, &|t, _| {
        t.cs[1].log_n = 14;
        t.claims[1].clear();
    });
    add("claim on the pad slot: X0 cell 393216 (first pad cell)", Site::Input, &|t, _| {
        t.claims[0].push(Claim { offset: 393_216, log_size: 0, point: vec![], value: E::ZERO });
    });
    add("claim on the pad slot: X0 cell 409599 (lowest 256-block)", Site::Input, &|t, _| {
        t.claims[0].push(Claim { offset: 409_599, log_size: 0, point: vec![], value: E::ZERO });
    });
    add("claim on the pad slot: X0 cell 524287 (last cell)", Site::Input, &|t, _| {
        t.claims[0].push(Claim { offset: 524_287, log_size: 0, point: vec![], value: E::ZERO });
    });
    add("claim on the pad slot: X1 cell 16384", Site::Input, &|t, _| {
        t.claims[1].push(Claim { offset: 16_384, log_size: 0, point: vec![], value: E::ZERO });
    });
    add("claim on the pad slot: X2 slot [49152, 65536)", Site::Input, &|t, _| {
        t.claims[2].push(Claim { offset: 49_152, log_size: 14, point: vec![E::ONE; 14], value: E::ZERO });
    });
    add("claim on the pad slot: X1 row [0, 32768) over the slot", Site::Input, &|t, _| {
        t.claims[1].push(Claim { offset: 0, log_size: 15, point: vec![E::ONE; 15], value: E::ZERO });
    });
    add("mask claim given by the caller", Site::Input, &|t, _| {
        let v = t.zk_vals[0];
        t.claims[3].push(Claim { offset: 0, log_size: 14, point: vec![ZK_COORDS[0]; 14], value: v });
    });
    add("X2 with 0 claims", Site::Input, &|t, _| t.claims[2].clear());
    // Statement (auditor-held): 0 events each.
    add("statement mode 3 and mask (15, 2) vs mode-7 proof", Site::Statement, &|_, st| {
        st.mode = 3;
        st.shapes[3] = Shape { log_n: 15, log_m: 2, oracle: 4 };
    });
    add("statement mode 3 with the mode-7 shapes", Site::Statement, &|_, st| st.mode = 3);
    add("statement mask (15, 1)", Site::Statement, &|_, st| st.shapes[3].log_n = 15);
    add("statement without the mask", Site::Statement, &|_, st| {
        st.shapes.pop();
    });
    add("open statement (mode 0, 3 shapes)", Site::Statement, &|_, st| {
        st.mode = 0;
        st.shapes.pop();
    });
    run_tampers("H1-K3E", &k, ts);
}

/// An H1-K3 (mode 3) proof of the same data commitments is refused against
/// mode-7 refs and statement, and back (ScReduce after 3 events: T1 differs);
/// mixed refs and statement are refused at Statement with 0 events.
#[test]
fn mode3_and_mode7_proofs_refused_across() {
    let k = parse_kat(kat_h1k3e());
    let p = k.params;
    let (ins7, cl) = kat_inputs(&k);
    let ins3: Vec<CommitIn> = ins7.iter().map(|c| CommitIn { mode: MODE_H1, ..c.clone() }).collect();
    let mut c7 = kat_chain();
    let pr7 = prover::prove(&mut c7, &p, &ins7, &cl, &TEST_SEED, Order::Whir, Cheat::None);
    let mut c3 = kat_chain();
    let pr3 = prover::prove(&mut c3, &p, &ins3, &cl, &TEST_SEED, Order::Whir, Cheat::None);
    assert_eq!(pr7.proof, k.proof);
    assert_eq!(run_proved(&p, &pr3), Ok(c3.digest()), "honest mode-3 proof");
    assert_eq!(pr3.claims[..3], pr7.claims[..3], "same data claims");
    assert_eq!((pr3.cs[3].log_n, pr3.cs[3].log_m), (15, 2));
    let mut n = 0;
    for (name, bytes, refs, st_of) in
        [("mode-3 bytes, mode-7 refs and statement", &pr3.proof, &pr7, &pr7), ("mode-7 bytes, mode-3 refs and statement", &pr7.proof, &pr3, &pr3)]
    {
        let mut ch = Rec::new(kat_chain());
        let r = verify_kat(&mut ch, &statement_of(&p, &st_of.cs), &p, &refs.cs, &refs.claims, bytes);
        let tags: Vec<String> = ch.ev.iter().map(|e| String::from_utf8_lossy(e.1).into_owned()).collect();
        let e = r.expect_err(name);
        println!("CROSS {name:<46} REFUSE {:?} ({}), events {tags:?}", e.site, e.why);
        assert_eq!((e.site, e.why.as_str()), (Site::ScReduce, "round 0"), "{name}");
        assert_eq!(tags, vec!["c2p/open", "c2p/claims", "c2p/gamma"], "{name}");
        n += 1;
    }
    for (name, refs, st_of) in [("mode-7 refs, mode-3 statement", &pr7, &pr3), ("mode-3 refs, mode-7 statement", &pr3, &pr7)] {
        let mut ch = Rec::new(kat_chain());
        let r = verify_kat(&mut ch, &statement_of(&p, &st_of.cs), &p, &refs.cs, &refs.claims, &refs.proof);
        let e = r.expect_err(name);
        println!("CROSS {name:<46} REFUSE {:?} ({}), 0 events", e.site, e.why);
        assert_eq!(e.site, Site::Statement, "{name}");
        assert!(e.why.contains("commitments differ from the statement"), "{name}: {}", e.why);
        assert!(ch.ev.is_empty());
        n += 1;
    }
    println!("CROSS {n} cases refused; proof bytes mode 3 {} B, mode 7 {} B", pr3.proof.len(), pr7.proof.len());
}

/// F-C2P-1 under H1-K3E: ScTail (honest continuation), FinalCheck (adaptive),
/// BaseOpen in the listed order; the per-site kill table and the mask kill
/// table at the KAT Params (modes 7 and 3).
#[test]
fn forgeries_and_kills_h1k3e_at_kat_params() {
    let k = parse_kat(kat_h1k3e());
    let (ins, cl) = kat_inputs(&k);
    let p = k.params;
    let fc = |x, idx, adaptive| Cheat::FalseClaim { x, idx, adaptive };
    for (name, order, cheat, want) in [
        ("H1K3E F-C2P-1 X0#0 WHIR, honest continuation", Order::Whir, fc(0, 0, false), Some(Site::ScTail)),
        ("H1K3E F-C2P-1 X0#0 WHIR, adaptive continuation", Order::Whir, fc(0, 0, true), Some(Site::FinalCheck)),
        ("H1K3E F-C2P-1 X2#1 WHIR, adaptive continuation", Order::Whir, fc(2, 1, true), Some(Site::FinalCheck)),
        ("H1K3E F-C2P-1 X0#0 listed, honest continuation", Order::Listed, fc(0, 0, false), Some(Site::BaseOpen)),
        ("H1K3E F-C2P-1 X1#2 listed, adaptive continuation", Order::Listed, fc(1, 2, true), Some(Site::BaseOpen)),
        ("H1K3E far word X0, g1 guessed (WHIR)", Order::Whir, Cheat::FarWord, Some(Site::ScTail)),
        ("H1K3E true claims, WHIR (control)", Order::Whir, Cheat::None, None),
    ] {
        let mut ch = kat_chain();
        let pr = prover::prove(&mut ch, &p, &ins, &cl, &TEST_SEED, order, cheat);
        assert_eq!(pr.cs.len(), 4);
        let r = run_proved(&p, &pr);
        show(name, &r);
        match want {
            Some(w) => assert_eq!(r.map_err(|e| e.site), Err(w), "{name}"),
            None => assert_eq!(r, Ok(ch.digest()), "{name}"),
        }
    }
    kill_table("KAT-H1K3E", &p, &ins, &cl, run_proved);
    hiding_kill_table("KAT-H1K3E", &p, &ins, &cl, false);
    let k3 = parse_kat(KAT_H1K3);
    let (ins3, cl3) = kat_inputs(&k3);
    hiding_kill_table("KAT-H1K3", &k3.params, &ins3, &cl3, false);
}

/// Which check a hiding-field forgery's kill switch turns off.
enum Knock {
    S(Site),
    R(Rule),
}

/// Mask and pad fields: 1 forgery each, refused at its site (with the
/// refusal text); with only that site or rule off the same bytes ACCEPT
/// with the prover's digest. F-C2P-2 is refused at ScReduce after exactly 3
/// events; its switch leaves the mask claims out of T2 (mutant M17).
fn hiding_kill_table(label: &str, p: &Params, ins: &[CommitIn], cl: &[Vec<ClaimIn>], settled: bool) {
    let mode = ins[0].mode;
    let (n0, m0) = (ins[0].log_n, ins[0].log_m);
    let low = (1u64 << n0) - (ZK_PAD_COEFFS << m0) - 1;
    let mut rows: Vec<(&str, Site, &str, Cheat, Option<u64>, Knock)> = vec![
        ("mask leaves of another mask, X3 root kept", Site::BaseOpen, "X3 leaf", Cheat::OtherData { x: 3, idx: 0 }, None, Knock::S(Site::BaseOpen)),
        ("false mask value v_0 in item 0, fitted rounds, honest rows", Site::RowVals, "", Cheat::HonestRows { x: 3, idx: 0 }, None, Knock::S(Site::RowVals)),
        ("false mask value v_1 in item 0, honest rounds", Site::ScReduce, "round 0", Cheat::LooseRounds { x: 3, idx: 1 }, None, Knock::S(Site::ScReduce)),
        ("F-C2P-2 false claim X0#0, v_2 moved after gamma", Site::ScReduce, "round 0", Cheat::MaskCancels { x: 0, idx: 0 }, None, Knock::R(Rule::MaskInT2)),
        ("1-row mask (ell_max, 0)", Site::Input, "zk mask shape", Cheat::OneRowMask, None, Knock::R(Rule::MaskShape)),
    ];
    if mode == MODE_H1K3E {
        rows.push(("true claim on X0 cell 2^n - 256 m - 1 (lower pad block)", Site::Input, "claim on the pad slot", Cheat::None, Some(low), Knock::R(Rule::PadSlotE)));
    }
    let mut fails = Vec::new();
    for (name, want, why, cheat, extra, knock) in rows {
        let mut c = cl.to_vec();
        if let Some(off) = extra {
            c[0].push(ClaimIn { offset: off, log_size: 0, point: vec![] });
        }
        let mut ch = kat_chain();
        let pr = prover::prove(&mut ch, p, ins, &c, &TEST_SEED, Order::Whir, cheat.clone());
        let (shipped, tags) = run_ev(p, &pr, settled);
        let off = {
            let _g = match knock {
                Knock::S(s) => kill::off(s),
                Knock::R(r) => kill::off_rule(r),
            };
            run_ev(p, &pr, settled).0
        };
        println!("KILL {label} {:<10} {name:<58} shipped {} ({} events); off: {}", format!("{want:?}"), verdict(&shipped), tags.len(), verdict(&off));
        let ok_site = matches!(&shipped, Err(e) if e.site == want && e.why.contains(why));
        let ok_ev = match want {
            Site::Input => tags.is_empty(),
            _ if matches!(cheat, Cheat::MaskCancels { .. }) => tags == ["c2p/open", "c2p/claims", "c2p/gamma"],
            _ => true,
        };
        if !ok_site || !ok_ev || off != Ok(ch.digest()) {
            fails.push(name);
        }
    }
    if mode == MODE_H1K3E {
        // With the 256 m rule (switch off) the upper block stays refused.
        let mut c = cl.to_vec();
        c[0].push(ClaimIn { offset: low + 1, log_size: 0, point: vec![] });
        let mut ch = kat_chain();
        let pr = prover::prove(&mut ch, p, ins, &c, &TEST_SEED, Order::Whir, Cheat::None);
        let _g = kill::off_rule(Rule::PadSlotE);
        let r = run_ev(p, &pr, settled).0;
        assert_eq!(r.map_err(|e| (e.site, e.why)), Err((Site::Input, "claim on the pad slot".into())), "{label}");
    }
    println!("KILLS {label} hiding fields: {} fail", fails.len());
    assert!(fails.is_empty(), "{label}: {fails:?}");
}

/// The forgery classes in mode 7 at the SETTLED Params on small shapes:
/// ell_max 12 (M = 1) and 14 (M = 2); rows >= 2^12 (P = 2048). Both are below
/// the H1-K3E floor: refused by name, then run with the scope rule off.
#[test]
fn forgery_classes_at_settled_params_mode7() {
    for (label, dims) in [("E-M1", [(18u32, 6u32), (15, 3), (15, 3)]), ("E-M2", [(20, 6), (15, 3), (17, 3)])] {
        settled_classes(label, &dims, MODE_H1K3E);
    }
}

/// 10.21 rules 5 and 6 at the SETTLED Params, before any event: the K = 1
/// fallback (modes 3 and 7, any n), the floors (n < 19 mode 7, n < 25
/// mode 3) and the ceiling (n > 25); the boundary cases pass the input
/// check. At test Params, or with the rule off, they are skipped.
#[test]
fn scope_rules_at_settled_params() {
    let p = SETTLED;
    let fb = "hiding opening under the K = 1 fallback";
    let f7 = "hiding opening below the H1-K3E floor";
    let f3 = "hiding opening below the H1-K3 floor";
    let c7 = "hiding opening above the H1-K3E ceiling";
    let c3 = "hiding opening above the H1-K3 ceiling";
    let cases: Vec<(&str, u8, Vec<(u32, u32, u32)>, Option<&str>)> = vec![
        ("mode 7, K = 1 main", 7, vec![(31, 6, 1), (26, 1, 4)], Some(fb)),
        ("mode 7, K = 1 exp Y", 7, vec![(27, 3, 3), (25, 1, 4)], Some(fb)),
        ("mode 7, K = 1 cast Y (21, 2)", 7, vec![(21, 2, 2), (20, 1, 4)], Some(fb)),
        ("mode 7, 2 data commitments (main, exp Y)", 7, vec![(31, 6, 1), (27, 3, 3), (26, 1, 4)], Some(fb)),
        ("mode 7, 2 data commitments (cast Y, exp Y)", 7, vec![(21, 3, 2), (27, 3, 3), (25, 1, 4)], Some(fb)),
        ("mode 7, K = 1 main, mode-3 mask (fallback first)", 7, vec![(31, 6, 1), (27, 2, 4)], Some(fb)),
        ("mode 3, K = 1 main", 3, vec![(31, 6, 1), (27, 2, 4)], Some(fb)),
        ("mode 3, K = 1 cast Y (21, 2)", 3, vec![(21, 2, 2), (21, 2, 4)], Some(fb)),
        ("mode 3, 2 data commitments (main, cast Y)", 3, vec![(31, 6, 1), (21, 3, 2), (27, 2, 4)], Some(fb)),
        ("mode 7, ell_max 18", 7, vec![(24, 6, 1), (21, 3, 2), (21, 3, 3), (19, 1, 4)], Some(f7)),
        ("mode 7, ell_max 18, mask (20, 2) (shape before floor)", 7, vec![(24, 6, 1), (21, 3, 2), (21, 3, 3), (20, 2, 4)], Some("zk mask shape")),
        ("mode 7, ell_max 19 (boundary)", 7, vec![(25, 6, 1), (21, 3, 2), (22, 3, 3), (20, 1, 4)], None),
        ("mode 7, ell_max 19, cast Y rows 2^9", 7, vec![(25, 6, 1), (12, 3, 2), (22, 3, 3), (20, 1, 4)], Some("row too short for the zk pads")),
        ("mode 7, ell_max 19, cast Y rows 2^11 (= P: refused)", 7, vec![(25, 6, 1), (14, 3, 2), (22, 3, 3), (20, 1, 4)], Some("row too short for the zk pads")),
        ("mode 7, ell_max 19, cast Y rows 2^12 (P + 1 doubling: passes)", 7, vec![(25, 6, 1), (15, 3, 2), (22, 3, 3), (20, 1, 4)], None),
        ("mode 7, settled (31, 6)", 7, vec![(31, 6, 1), (21, 3, 2), (27, 3, 3), (26, 1, 4)], None),
        ("mode 7, settled option A (33, 8)", 7, vec![(33, 8, 1), (21, 3, 2), (27, 3, 3), (26, 1, 4)], None),
        ("mode 3, ell_max 24", 3, vec![(30, 6, 1), (21, 3, 2), (27, 3, 3), (26, 2, 4)], Some(f3)),
        ("mode 3, settled (ell_max 25)", 3, vec![(31, 6, 1), (21, 3, 2), (27, 3, 3), (27, 2, 4)], None),
        ("mode 7, ell_max 26", 7, vec![(32, 6, 1), (21, 3, 2), (27, 3, 3), (27, 1, 4)], Some(c7)),
        ("mode 3, ell_max 26", 3, vec![(32, 6, 1), (21, 3, 2), (27, 3, 3), (28, 2, 4)], Some(c3)),
        ("mode 0, ell_max 26 (open: no scope rule)", 0, vec![(32, 6, 1), (21, 3, 2), (27, 3, 3)], None),
        ("mode 0, K = 1 main (open: no scope rule)", 0, vec![(31, 6, 1)], None),
    ];
    let mut n = 0;
    for (name, mode, shapes, want) in &cases {
        let cs: Vec<Commitment> = shapes
            .iter()
            .map(|&(log_n, log_m, oracle)| Commitment { root: [0; 32], log_n, log_m, layer: 2, oracle, mode: *mode })
            .collect();
        let one = Claim { offset: 0, log_size: 0, point: vec![], value: E::ZERO };
        let cl: Vec<Vec<Claim>> = cs.iter().map(|c| if c.oracle == ORACLE_MASK { vec![] } else { vec![one.clone()] }).collect();
        let st = statement_of(&p, &cs);
        let mut ch = Rec::new(kat_chain());
        let r = verify_test(&mut ch, &st, &p, &cs, &cl, &[0u8; 64]);
        let e = r.expect_err("a 64 B proof");
        assert!(ch.ev.is_empty(), "{name}: {} events", ch.ev.len());
        match want {
            Some(w) => assert_eq!((e.site, e.why.as_str()), (Site::Input, *w), "{name}"),
            None => {
                assert!(schedule(&p, &cs, &cl).is_ok(), "{name}");
                assert_eq!(e.site, Site::Shape, "{name}: past the input check: {}", e.why);
            }
        }
        println!("SCOPE {name:<52} {:?} ({}), 0 events", e.site, e.why);
        if want.is_some_and(|w| [fb, f7, f3, c7, c3].contains(&w)) && !name.contains("fallback first") {
            // Skipped at test Params and with the rule off.
            assert!(schedule(&small_params(3, 0), &cs, &cl).is_ok(), "{name}: test Params");
            let _g = kill::off_rule(Rule::Scope);
            assert!(schedule(&p, &cs, &cl).is_ok(), "{name}: rule off");
        }
        n += 1;
    }
    println!("SCOPE {n} cases at SETTLED Params, each before any event");
}

/// N1: a hiding opening in `mode` with `n = ell_max` in 26..=30 (the range
/// the schedule allows) is refused at `Input` by `want`, with 0 events,
/// through verify() with the statement in force and through the test door;
/// `n` on main or on exp `Y`. `n = 25` passes the input check. With the
/// rule off, 26..=29 pass and 30 meets the tail size rule.
fn ceiling_refused(mode: u8, want: &str) {
    use super::verify::{mask_log_m, ZK_MAX_ELL};
    let p = SETTLED;
    let lm = mask_log_m(mode);
    let in_force = Statement::settled(2, true, false);
    assert_eq!(ZK_MAX_ELL, 25);
    let mut k = 0;
    for n in ZK_MAX_ELL..=31 {
        for on_exp in [false, true] {
            let data = if on_exp { [(31, 6, 1), (21, 3, 2), (n + 3, 3, 3)] } else { [(n + 6, 6, 1), (21, 3, 2), (27, 3, 3)] };
            let cs: Vec<Commitment> = data
                .into_iter()
                .chain([(n + lm, lm, ORACLE_MASK)])
                .map(|(log_n, log_m, oracle)| Commitment { root: [0; 32], log_n, log_m, layer: 2, oracle, mode })
                .collect();
            let one = Claim { offset: 0, log_size: 0, point: vec![], value: E::ZERO };
            let cl: Vec<Vec<Claim>> = cs.iter().map(|c| if c.oracle == ORACLE_MASK { vec![] } else { vec![one.clone()] }).collect();
            let door = statement_of(&p, &cs);
            let tag = format!("mode {mode} n {n} on {}", if on_exp { "exp Y" } else { "main" });
            for (entry, st) in [("verify()", &in_force), ("verify_test", &door)] {
                let mut ch = Rec::new(kat_chain());
                let r = if entry == "verify()" {
                    verify(&mut ch, st, &p, &cs, &cl, &[0u8; 64])
                } else {
                    verify_test(&mut ch, st, &p, &cs, &cl, &[0u8; 64])
                };
                let e = r.expect_err("a 64 B proof");
                assert!(ch.ev.is_empty(), "{tag} {entry}: {} events", ch.ev.len());
                let size_rule = "ell + rate0 > 32";
                match n {
                    25 => assert_ne!(e.site, Site::Input, "{tag} {entry}: n = 25 refused at Input ({})", e.why),
                    31 => assert_eq!((e.site, e.why.as_str()), (Site::Input, size_rule), "{tag} {entry}"),
                    _ => assert_eq!((e.site, e.why.as_str()), (Site::Input, want), "{tag} {entry}"),
                }
                println!("CEILING {tag:<22} {entry:<11} {:?} ({}), 0 events", e.site, e.why);
                k += 1;
            }
            if (26..=30).contains(&n) {
                assert!(schedule(&small_params(3, 0), &cs, &cl).is_ok() || n == 30, "{tag}: test Params");
                let _g = kill::off_rule(Rule::Scope);
                let r = schedule(&p, &cs, &cl).map(|_| ()).map_err(|e| e.why);
                let off = if n == 30 { Err("tail oracle > 2^32".to_string()) } else { Ok(()) };
                assert_eq!(r, off, "{tag}: rule off");
            }
        }
    }
    println!("CEILING mode {mode}: {k} entries, n 26..=30 refused by name ({want}), 0 events each");
}

#[test]
fn ceiling_h1k3e_refused_by_name() {
    ceiling_refused(MODE_H1K3E, "hiding opening above the H1-K3E ceiling");
}

#[test]
fn ceiling_h1k3_refused_by_name() {
    ceiling_refused(MODE_H1, "hiding opening above the H1-K3 ceiling");
}

/// Statement rule 2: mode 3 stays in force. A settled mode-7 statement has
/// the mask (26, 1); verify() refuses it by name with 0 events; the
/// test-build door lets it through to the opening (here: Shape).
#[test]
fn statement_mode7_is_not_in_force() {
    use super::verify::HIDING_MODE_IN_FORCE;
    assert_eq!(HIDING_MODE_IN_FORCE, MODE_H1);
    for a in [false, true] {
        let s7 = Statement::settled_mode(5, MODE_H1K3E, a);
        assert_eq!(s7.mode, 7);
        assert_eq!(s7.shapes[3], Shape { log_n: 26, log_m: 1, oracle: 4 }, "mask (ell_max + 1, 1)");
        assert_eq!(Statement::settled(5, true, a), Statement::settled_mode(5, MODE_H1, a));
        assert_eq!(Statement::settled(5, false, a), Statement::settled_mode(5, MODE_OPEN, a));
        let (cs, cl) = shaped_input(&s7);
        let s = schedule(&s7.params, &cs, &cl).unwrap();
        assert_eq!((s.ell_max, s.ell[3]), (25, 25));
        let mut ch = Rec::new(kat_chain());
        let e = verify(&mut ch, &s7, &s7.params, &cs, &cl, &[0u8; 64]).expect_err("mode 7 at verify()");
        assert_eq!((e.site, e.why.as_str()), (Site::Statement, "mode 7 is not the hiding mode in force (3)"));
        assert!(ch.ev.is_empty());
        let mut ch = Rec::new(kat_chain());
        let e = verify_test(&mut ch, &s7, &s7.params, &cs, &cl, &[0u8; 64]).expect_err("64 B");
        assert_eq!(e.site, Site::Shape, "{}", e.why);
        assert!(ch.ev.is_empty());
        println!("STATEMENT mode 7 option_a={a}: verify() REFUSE Statement ({}), door -> Shape, 0 events", "not in force");
    }
}

/// Box run (release): a mode-7 instance AT the floor (ell_max 19, scope
/// rules on) at the SETTLED Params: main (25, 6), cast Y (21, 3), exp Y
/// (22, 3), mask (20, 1); honest ACCEPT through the test door with a mode-7
/// statement, the per-site and hiding kill tables, byte tampers of the
/// mode-7 fields; ell_max 18 refused by name.
#[test]
#[ignore]
fn mode7_at_the_floor_settled() {
    let p = SETTLED;
    let t = std::time::Instant::now();
    let dims = [(25u32, 6u32), (21, 3), (22, 3)];
    let (ins, cl) = settled_instance(&dims, MODE_H1K3E);
    let mut ch = kat_chain();
    let pr = prover::prove(&mut ch, &p, &ins, &cl, &TEST_SEED, Order::Whir, Cheat::None);
    let s = schedule(&p, &pr.cs, &pr.claims).unwrap();
    assert_eq!((s.ell_max, s.tails.len(), s.fm), (19, 3, 7));
    assert_eq!((pr.cs[3].log_n, pr.cs[3].log_m), (20, 1));
    let st = statement_of(&p, &pr.cs);
    assert_eq!(st.mode, MODE_H1K3E);
    let mut lay = Layout::default();
    {
        let mut c = kat_chain();
        let mut rc = Rec::new(kat_chain());
        query_checks_equal_drawn("FLOOR19-mode7", &s, || {
            assert_eq!(verify_test(&mut rc, &st, &p, &pr.cs, &pr.claims, &pr.proof), Ok(()), "honest at the floor")
        });
        assert_eq!(rc.digest(), ch.digest());
        verify_rec(&mut c, &st, &p, &pr.cs, &pr.claims, &pr.proof, Some(&mut lay)).unwrap();
    }
    assert_eq!(lay.base_leaf[3], 32 + 48 + 32 * 21, "mask leaf salt || 2 E || 21 x 32 B");
    println!(
        "FLOOR mode 7 ell_max 19: honest ACCEPT via verify_test, {} B, |U_4| {}, M {}, queries {}, prove {:.1} s",
        pr.proof.len(),
        lay.base[3].len(),
        s.tails.len(),
        s.t0 + s.t_tail * s.tails.len() as u32,
        t.elapsed().as_secs_f64()
    );
    kill_table("FLOOR19-mode7", &p, &ins, &cl, run_settled);
    hiding_kill_table("FLOOR19-mode7", &p, &ins, &cl, true);
    let fold = p.fold as usize;
    let fin = lay.sc_tail + 72 * fold * lay.tail.len();
    let mrow = lay.row_vals + 24 * (64 + 8 + 8);
    let ml = lay.base[3][4].1 + 32;
    let pb = super::gf::P.to_le_bytes();
    let ts: Vec<(&str, Site, Box<dyn Fn(&mut Vec<u8>) + '_>)> = vec![
        ("mask value v_2 + 1", Site::ScReduce, Box::new(|b| e_add1(b, lay.zk_vals + 48))),
        ("item 0: 2 values (D18 shift)", Site::ScReduce, Box::new(|b| {
            b.drain(48..72);
        })),
        ("mask row value u_(4,1) + 1", Site::RowVals, Box::new(|b| e_add1(b, mrow + 24))),
        ("mask leaf 4 limb 5 + 1", Site::BaseOpen, Box::new(|b| {
            let v = u64::from_le_bytes(b[ml + 40..ml + 48].try_into().unwrap());
            b[ml + 40..ml + 48].copy_from_slice(&(F::reduce(v) + F::ONE).to_u64().to_le_bytes());
        })),
        ("mask leaf 4 limb 0 = p", Site::BaseOpen, Box::new(|b| b[ml..ml + 8].copy_from_slice(&pb))),
        ("mask leaf 4 body of 4 limbs (D8 shift)", Site::BaseOpen, Box::new(|b| {
            b.drain(ml + 32..ml + 48);
        })),
        ("tail root g1 byte 0 flipped", Site::BaseOpen, Box::new(|b| b[lay.tail_roots] ^= 1)),
        ("tail root g3 byte 5 flipped", Site::TailOpen, Box::new(|b| b[lay.tail_roots + 64 + 5] ^= 4)),
        ("sc_tail g3 round 2 s0 + 1", Site::ScTail, Box::new(|b| e_add1(b, lay.sc_tail + 72 * (2 * fold + 2)))),
        ("final round 6 s1 + 1", Site::FinalSc, Box::new(|b| e_add1(b, fin + 72 * 6 + 24))),
        ("last byte removed", Site::Shape, Box::new(|b| {
            b.pop();
        })),
    ];
    let mut off = Vec::new();
    for (name, want, f) in &ts {
        let mut b = pr.proof.clone();
        f(&mut b);
        let r = verify_test(&mut kat_chain(), &st, &p, &pr.cs, &pr.claims, &b);
        println!("TAMPER FLOOR19-mode7 {name:<40} want {:<10} got {:?}", format!("{want:?}"), r.as_ref().map_err(|e| (e.site, &e.why)));
        if r.map_err(|e| e.site) != Err(*want) {
            off.push(*name);
        }
    }
    assert!(off.is_empty(), "{off:?}");
    // ell_max 18: refused by the floor before any event.
    let (ins18, cl18) = settled_instance(&[(24, 6), (21, 3), (21, 3)], MODE_H1K3E);
    let mut c18 = kat_chain();
    let pr18 = prover::prove(&mut c18, &p, &ins18, &cl18, &TEST_SEED, Order::Whir, Cheat::None);
    let _g = floor_refused("FLOOR18-mode7", &p, &pr18, "hiding opening below the H1-K3E floor");
    assert_eq!(run_settled(&p, &pr18), Ok(c18.digest()), "ell_max 18 with the rule off");
    println!("FLOOR mode 7: {} tampers at site; ell_max 18 refused by name; total {:.1} s", ts.len(), t.elapsed().as_secs_f64());
}
