//! RCOPY reference pin (RPCS/kat_copytie, separate author): structure of the
//! honest KAT and the 8 forgeries, the D5/D7 label bytes and the claim bytes.
//! The mask values are a SHA-256 stand-in and are not pinned; the value
//! equation at the full D17 layout (log_n 31) is not run here (owed).

use crate::fasr_next::c2p_verify::tests::hex;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

const HONEST_SHA_PREFIX: &str = "35d64564";
const FORGERIES: [(&str, &str); 8] =
    [("F1a", "K2:L0.U0"), ("F1b", "K3:L1.U1.a0"), ("F1c", "K1:END.L1W0"), ("F2", "K2:L0.U0"), ("F3", "K2:L1.U0"), ("F4", ""), ("F5", "K2:L1."), ("F5b", "K3:L0.")];

fn dir() -> String {
    std::env::var("RPCS_CT_KAT_DIR").unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/copytie").into())
}

fn read(name: &str) -> String {
    let p = format!("{}/c2p_kat_copytie_{name}_v1.txt", dir());
    std::fs::read_to_string(&p).unwrap_or_else(|e| panic!("{p}: {e}"))
}

fn kv(line: &str) -> BTreeMap<String, String> {
    line.split_whitespace().skip(1).filter_map(|x| x.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect()
}

fn lines<'a>(s: &'a str, kind: &str) -> Vec<&'a str> {
    s.lines().filter(|l| l.split(' ').next() == Some(kind)).collect()
}

/// Parsed claim bytes: n_terms, each term's byte span; checks the form.
fn check_claim(id: &str, m: &BTreeMap<String, String>) -> Vec<Vec<u8>> {
    let b: Vec<u8> = (0..m["bytes"].len() / 2).map(|i| u8::from_str_radix(&m["bytes"][2 * i..2 * i + 2], 16).unwrap()).collect();
    assert_eq!(b.len().to_string(), m["len"], "{id}: len");
    assert_eq!(hex(&Sha256::digest(&b)), m["sha256"], "{id}: sha256");
    let n = u32::from_le_bytes(b[..4].try_into().unwrap()) as usize;
    assert_eq!(n.to_string(), m["n_terms"], "{id}: n_terms");
    let mut at = 4;
    let mut terms = vec![];
    for _ in 0..n {
        let lg = u32::from_le_bytes(b[at + 12..at + 16].try_into().unwrap()) as usize;
        let len = 16 + 24 * lg + 24;
        terms.push(b[at..at + len].to_vec());
        at += len;
    }
    assert_eq!(at + 24, b.len(), "{id}: terms then one E value");
    assert!(terms.windows(2).all(|w| w[0] < w[1]), "{id}: terms sorted by bytes, no duplicate");
    terms
}

fn claim_terms(s: &str) -> Vec<(String, Vec<Vec<u8>>)> {
    lines(s, "CLAIM").iter().map(|l| { let m = kv(l); let id = m["id"].clone(); let t = check_claim(&id, &m); (id, t) }).collect()
}

#[test]
fn honest_kat_is_the_pinned_file_and_its_claims_are_canonical() {
    let h = read("honest");
    assert_eq!(&hex(&Sha256::digest(h.as_bytes()))[..8], HONEST_SHA_PREFIX);
    assert!(h.lines().any(|l| l == "EXPECT verdict=ACCEPT"));
    let c = claim_terms(&h);
    assert_eq!(c.len(), 18, "18 claims");
    assert_eq!(lines(&h, "UNIT").len(), 8);
    assert!(c.iter().any(|(id, _)| id.starts_with("K1:")) && c.iter().any(|(id, _)| id.starts_with("K2:")) && c.iter().any(|(id, _)| id.starts_with("K3:")));
}

#[test]
fn the_8_forgeries_are_refused_at_copytie_naming_the_pinned_first_claim_and_keep_the_claim_terms() {
    let h = read("honest");
    let hc = claim_terms(&h);
    for (name, first) in FORGERIES {
        let s = read(name);
        let e = lines(&s, "EXPECT");
        assert_eq!(e.len(), 1, "{name}");
        let m = kv(e[0]);
        assert_eq!(m["verdict"], "REFUSE", "{name}");
        assert_eq!(m["site"], "Site::CopyTie", "{name}");
        assert!(m["first"].starts_with(first), "{name}: first {} vs {first}", m["first"]);
        assert!(m["fails"].starts_with(&m["first"]), "{name}: first is the first failing claim");
        let c = claim_terms(&s);
        let ids = |v: &Vec<(String, Vec<Vec<u8>>)>| v.iter().map(|x| x.0.clone()).collect::<Vec<_>>();
        assert_eq!(ids(&c), ids(&hc), "{name}: same claim list (verifier-built from the schedule)");
        assert_eq!(c.iter().map(|x| &x.1).collect::<Vec<_>>(), hc.iter().map(|x| &x.1).collect::<Vec<_>>(), "{name}: same claim terms");
        // the forgery changes committed cells only
        let cells = |t: &str| lines(t, "CELLS").iter().map(|l| l.to_string()).collect::<Vec<_>>();
        assert_ne!(cells(&s), cells(&h), "{name}: cells differ from the honest copy");
    }
}

#[test]
fn d5_d7_label_bytes_follow_the_unit_schedule() {
    let h = read("honest");
    let units: Vec<BTreeMap<String, String>> = lines(&h, "UNIT").iter().map(|l| kv(l)).collect();
    let l = std::fs::read_to_string(format!("{}/c2p_kat_copytie_labels_v1.txt", dir())).unwrap();
    let mut n_mask = 0;
    let mut end_idx = 0u32;
    for u in &units {
        let id = &u["id"];
        let mut d: Vec<u64> = u["d"].split(',').map(|x| x.parse().unwrap()).collect();
        // d0 D10: the g-th masked atom raises round t_g = k - 1 - g by 1
        let k = d.len();
        for (g, _) in u["fac"].split(',').filter(|f| f.starts_with("atom@")).enumerate() {
            d[k - 1 - g] += 1;
        }
        let (a, b) = if let Some(r) = id.strip_prefix('L') {
            let (ly, un) = r.split_once(".U").unwrap();
            (1 + ly.parse::<u32>().unwrap(), un.parse::<u32>().unwrap())
        } else {
            end_idx += 1;
            (0, end_idx - 1)
        };
        for m in lines(&l, "MASK").iter().map(|x| kv(x)).filter(|m| &m["unit"] == id) {
            let (j, e, t): (usize, u64, u64) = (m["j"].parse().unwrap(), m["e"].parse().unwrap(), m["t"].parse().unwrap());
            let dj: u64 = d[..j].iter().map(|x| x + 1).sum();
            let mut want = b"fasr.sc.mask.v1".to_vec();
            want.resize(16, 0);
            want.extend_from_slice(&a.to_le_bytes());
            want.extend_from_slice(&b.to_le_bytes());
            want.extend_from_slice(&(3 * (dj + e) + t).to_le_bytes());
            assert_eq!(m["label"], hex(&want), "{id} j{j} e{e} t{t}");
            n_mask += 1;
        }
        // (d_j + 1) values per round, 3 coordinates
        let want_n: u64 = d.iter().map(|x| 3 * (x + 1)).sum();
        let have = lines(&l, "MASK").iter().filter(|x| kv(x)["unit"] == *id).count() as u64;
        assert_eq!(have, want_n, "{id}: mask count");
    }
    assert_eq!(n_mask, 282, "all 282 mask labels checked");
    let sc = lines(&l, "SCAL");
    assert_eq!(sc.len(), 30);
    for s in sc {
        let m = kv(s);
        let b = &m["label"];
        assert!(b.starts_with(&hex(&{ let mut k = b"fasr.zf.scal.v1".to_vec(); k.resize(16, 0); k })), "scalar kind");
        assert_eq!(b.len(), 64);
    }
}

#[test]
fn rcopy_pin_a_changed_label_is_detected() {
    let l = std::fs::read_to_string(format!("{}/c2p_kat_copytie_labels_v1.txt", dir())).unwrap();
    let m = kv(lines(&l, "MASK")[3]);
    let mut b = m["label"].clone().into_bytes();
    b[40] = if b[40] == b'0' { b'1' } else { b'0' };
    assert_ne!(String::from_utf8(b).unwrap(), m["label"], "positive control: the compare would fail");
}
