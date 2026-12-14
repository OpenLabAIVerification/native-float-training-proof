//! CC-25: second parser of the block KAT; calls none of the code the KAT checks.
//! Each mutant dies sealed (by the seal) and resealed (by its own check).
use super::super::E;
use crate::goldilocks::{Goldilocks, Goldilocks3};
use ark_ff::{Field, One, Zero};
use sha2::{Digest, Sha256};

type Limbs = [u64; 3];

fn kat_path() -> String {
    std::env::var("MV2_KAT_DIR").expect("MV2_KAT_DIR must name the KAT dir (the red env sets it)") + "/mref_kat_block_v1.txt"
}

fn to_e(l: Limbs) -> E {
    Goldilocks3::new(Goldilocks::from(l[0]), Goldilocks::from(l[1]), Goldilocks::from(l[2]))
}

fn hex3(s: &str) -> Result<Limbs, String> {
    let s = s.trim_matches(|c| c == '(' || c == ')');
    let v: Vec<&str> = s.split(',').collect();
    if v.len() != 3 || v.iter().any(|x| x.len() != 16) {
        return Err(format!("PARSE limbs {s}"));
    }
    let mut o = [0u64; 3];
    for (i, h) in v.iter().enumerate() {
        o[i] = u64::from_str_radix(h, 16).map_err(|e| format!("PARSE hex {h}: {e}"))?;
    }
    Ok(o)
}

// value of `key=` in `line`, up to a space or the closing ']'
fn kv<'a>(line: &'a str, key: &str) -> Result<&'a str, String> {
    let pat = format!(" {key}=");
    let at = line.find(&pat).ok_or_else(|| format!("PARSE no {key} in {line}"))? + pat.len();
    let rest = &line[at..];
    let end = if rest.starts_with('[') { rest.find(']').ok_or("PARSE unclosed list")? + 1 } else { rest.find(' ').unwrap_or(rest.len()) };
    Ok(&rest[..end])
}

fn enc(l: &Limbs) -> Vec<u8> {
    l.iter().flat_map(|x| x.to_le_bytes()).collect()
}

fn pow(g: E, e: usize) -> E {
    (0..e).fold(E::one(), |a, _| a * g)
}

fn eq_at(p: &[E], i: usize) -> E {
    p.iter().enumerate().fold(E::one(), |a, (b, z)| a * if (i >> b) & 1 == 1 { *z } else { E::one() - *z })
}

struct Group {
    class: String,
    name: String,
    g: Limbs,
    exc: Vec<usize>,
    nterms: usize,
    terms: Vec<(Vec<Limbs>, Limbs)>,
    w: Vec<Limbs>,
}

#[derive(Debug, PartialEq)]
pub struct Counts {
    groups: usize,
    terms: usize,
    weights: usize,
    degwit: usize,
}

// Err starts with the failed check: BODY_SHA256, COUNT, PARSE, EXCEPTIONAL,
// NTERMS, WEIGHT, ORDER or EXPANSION
fn read_kat(text: &str) -> Result<Counts, String> {
    let seal = text.find("\nBODY_SHA256 ").ok_or("PARSE no BODY_SHA256")? + 1;
    let seal_end = seal + text[seal..].find('\n').ok_or("PARSE seal line")?;
    let want = text[seal..seal_end].split(' ').nth(1).ok_or("PARSE seal")?;
    let got: String = Sha256::digest(text[seal_end + 1..].as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    if got != want {
        return Err(format!("BODY_SHA256 {got} != {want}"));
    }
    let mut ne_nc: Vec<(String, usize, usize)> = vec![];
    let (mut gs, mut degwit, mut count_line): (Vec<Group>, usize, Option<&str>) = (vec![], 0, None);
    for l in text.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        match l.split(' ').next().unwrap_or("") {
            "CLASS" => ne_nc.push((
                l.split(' ').nth(1).ok_or("PARSE class")?.to_string(),
                kv(l, "ne")?.parse().map_err(|_| "PARSE ne")?,
                kv(l, "ncells")?.parse().map_err(|_| "PARSE ncells")?,
            )),
            "G" => {
                let ex = kv(l, "exceptional_bits")?;
                gs.push(Group {
                    class: kv(l, "class")?.into(),
                    name: kv(l, "name")?.into(),
                    g: hex3(kv(l, "g")?)?,
                    exc: if ex == "-" { vec![] } else { ex.split(',').map(|x| x.parse().map_err(|_| "PARSE exc".to_string())).collect::<Result<_, _>>()? },
                    nterms: kv(l, "nterms")?.parse().map_err(|_| "PARSE nterms")?,
                    terms: vec![],
                    w: vec![],
                });
            }
            "TERM" => {
                let g = gs.last_mut().ok_or("PARSE TERM before G")?;
                if kv(l, "class")? != g.class || kv(l, "name")? != g.name {
                    return Err("PARSE TERM of another group".into());
                }
                let pt = kv(l, "point")?.trim_matches(|c| c == '[' || c == ']');
                g.terms.push((pt.split(';').map(hex3).collect::<Result<_, _>>()?, hex3(kv(l, "coef")?)?));
            }
            "W" => {
                let g = gs.last_mut().ok_or("PARSE W before G")?;
                if kv(l, "i")?.parse::<usize>().map_err(|_| "PARSE i")? != g.w.len() {
                    return Err("PARSE W index".into());
                }
                g.w.push(hex3(kv(l, "w")?)?);
            }
            "DEGWIT" | "T3CELL" => degwit += 1, // both kinds are in degwit_lines
            "COUNT" => count_line = Some(l),
            _ => {}
        }
    }
    let counts = Counts { groups: gs.len(), terms: gs.iter().map(|g| g.terms.len()).sum(), weights: gs.iter().map(|g| g.w.len()).sum(), degwit };
    let cl = count_line.ok_or("COUNT line missing")?;
    for (k, v) in [("groups", counts.groups), ("terms", counts.terms), ("weights", counts.weights), ("degwit_lines", counts.degwit)] {
        if kv(cl, k)?.parse::<usize>().map_err(|_| "PARSE COUNT")? != v {
            return Err(format!("COUNT {k} is {} in the file, {v} read", kv(cl, k)?));
        }
    }
    let x = Goldilocks3::new(Goldilocks::from(0u64), Goldilocks::from(1u64), Goldilocks::from(0u64));
    for g in &gs {
        let (_, ne, nc) = ne_nc.iter().find(|c| c.0 == g.class).ok_or("PARSE class unknown")?.clone();
        let ge = to_e(g.g);
        let exc: Vec<usize> = (0..ne).filter(|&i| (E::one() + pow(ge, 1 << i)).is_zero()).collect();
        if exc != g.exc {
            return Err(format!("EXCEPTIONAL {} {}: file {:?}, read {:?}", g.class, g.name, g.exc, exc));
        }
        if g.terms.len() != g.nterms || g.nterms != 1usize << exc.len() {
            return Err(format!("NTERMS {} {}: {} terms, nterms {}, 2^{}", g.class, g.name, g.terms.len(), g.nterms, exc.len()));
        }
        if g.w.len() != nc {
            return Err(format!("WEIGHT {} {}: {} cells, want {nc}", g.class, g.name, g.w.len()));
        }
        for (i, w) in g.w.iter().enumerate() {
            let (e, t) = (i & ((1 << ne) - 1), i >> ne);
            if to_e(*w) != pow(ge, e) * pow(x, t) {
                return Err(format!("WEIGHT {} {} cell {i}", g.class, g.name));
            }
        }
        let keys: Vec<Vec<u8>> = g.terms.iter().map(|(p, c)| p.iter().flat_map(enc).chain(enc(c)).collect()).collect();
        if g.terms.iter().any(|(p, _)| p.len() != ne + 2) || keys.windows(2).any(|k| k[0] >= k[1]) {
            return Err(format!("ORDER {} {}", g.class, g.name));
        }
        for i in 0..nc {
            let s = g.terms.iter().fold(E::zero(), |a, (p, c)| a + to_e(*c) * eq_at(&p.iter().map(|z| to_e(*z)).collect::<Vec<_>>(), i));
            if s != to_e(g.w[i]) {
                return Err(format!("EXPANSION {} {} cell {i}", g.class, g.name));
            }
        }
    }
    Ok(counts)
}

// new seal for a mutated body, so the mutant reaches the checks
fn reseal(text: &str) -> String {
    let seal = text.find("\nBODY_SHA256 ").unwrap() + 1;
    let seal_end = seal + text[seal..].find('\n').unwrap();
    let h: String = Sha256::digest(text[seal_end + 1..].as_bytes()).iter().map(|b| format!("{b:02x}")).collect();
    format!("{}BODY_SHA256 {}{}", &text[..seal], h, &text[seal_end..])
}

// first hex digit after `at` + 1 mod 16
fn flip_first_digit(line: &str, at: &str) -> String {
    let i = line.find(at).expect("site") + at.len();
    let d = line[i..].chars().next().unwrap().to_digit(16).expect("hex");
    format!("{}{:x}{}", &line[..i], (d + 1) % 16, &line[i + 1..])
}

fn replace_once(text: &str, from: &str, to: &str) -> String {
    assert_eq!(text.matches(from).count(), 1, "mutant site {from:?} occurs once");
    text.replacen(from, to, 1)
}

#[test]
fn cc25_independent_reader_accepts_the_kat_and_each_mutant_dies_by_its_own_check() {
    let text = std::fs::read_to_string(kat_path()).expect("KAT file must exist (R-295)");
    let c = read_kat(&text).expect("the KAT reads clean");
    assert!(c.groups > 0 && c.terms > 0 && c.weights > 0 && c.degwit > 0, "{c:?}");
    let counted = format!("{c:?}");
    // mutant sites: the first line of each kind
    let line = |p: &str| text.lines().find(|l| l.starts_with(p)).expect("line kind exists").to_string();
    let w0 = line("W class=d3 name=g_spec i=0 w=");
    let term_g_m1: Vec<&str> = text.lines().filter(|l| l.starts_with("TERM class=d3 name=g_m1 ")).collect();
    assert_eq!(term_g_m1.len(), 2, "g_m1 is an exceptional group with 2 terms");
    let g_spec = line("G class=d3 name=g_spec ");
    let g_p48 = line("G class=d3 name=g_p48 ");
    let count = line("COUNT ");
    let t0 = line("TERM class=d3 name=g_spec k=0 ");
    let muts: Vec<(&str, &str, String, String)> = vec![
        ("weight limb flipped", "WEIGHT", w0.clone(), w0.replacen("w=(0000000000000001", "w=(0000000000000002", 1)),
        ("term coefficient changed", "EXPANSION", t0.clone(), flip_first_digit(&t0, "coef=(")),
        ("terms of g_m1 swapped", "ORDER", format!("{}\n{}", term_g_m1[0], term_g_m1[1]), format!("{}\n{}", term_g_m1[1], term_g_m1[0])),
        ("g of g_spec moved", "WEIGHT", g_spec.clone(), g_spec.replacen("g=(0000000000000003", "g=(0000000000000004", 1)),
        ("exceptional bit dropped", "EXCEPTIONAL", g_p48.clone(), g_p48.replacen("exceptional_bits=1", "exceptional_bits=-", 1)),
        ("weights count off by one", "COUNT", count.clone(), count.replacen("weights=672", "weights=671", 1)),
    ];
    let mut killed = 0usize;
    for (what, tag, from, to) in &muts {
        assert!(from != to, "{what}: the mutant changes the text");
        let m = replace_once(&text, from, to);
        // unsealed: the seal kills it
        let e = read_kat(&m).expect_err(what);
        assert!(e.starts_with("BODY_SHA256"), "{what} unsealed: {e}");
        // resealed: its own check kills it
        let e = read_kat(&reseal(&m)).expect_err(what);
        assert!(e.starts_with(tag), "{what} resealed: want {tag}, got {e}");
        // (the resealed honest text is accepted: see the assert after the loop)
        killed += 1;
    }
    assert_eq!(read_kat(&reseal(&text)), Ok(c), "control: resealing the honest text keeps it accepted");
    assert_eq!(killed, 6);
    eprintln!("ZKCLOSE_CC25 counted by the reader {counted} (degwit = DEGWIT + T3CELL lines) mutants_killed={killed} (each twice: sealed and resealed)");
}
