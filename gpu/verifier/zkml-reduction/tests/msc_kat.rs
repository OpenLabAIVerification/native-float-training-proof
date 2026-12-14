//! KAT reader for the host masked sum-check (`skel::msc_prove::MaskedSc`) against the
//! separate-author MREF2 msc KAT (`mref2_ref.py`, written from the d0 text). Lane MSCKAT.
//!
//! Run: `MSC_KAT_DIR=<MREF2/kat> cargo test --test msc_kat -- --nocapture`.
//! The READY files (`READY_MREF2_v7.txt`, `READY_MREF2_d4r2.txt`) are read from
//! `MSC_READY_DIR` (default: the parent of `MSC_KAT_DIR`).
//! A missing dir or file, a sha256 mismatch against the READY file or 0 classes read is a FAIL.
//!
//! The instance (tables, seed, toy Fiat-Shamir) is rebuilt here from the reference text. The code
//! under test is `degree_table_groups`, `mask_counter`, `mask_value_in`, `eff_from_words_d`,
//! `eff_from_block_d`, `block_cells`, `cell_in_block`, `MaskedSc::{new_d, mu_t_d, round_d, form_b,
//! fold}`. FINALS, CLOSING and the forgery lines are not read (no masked-finals reference yet).
//! Output of this test is a DEV check, never 'zero knowledge'.

use ark_ff::{One, Zero};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use zkml_reduction::fasr_next::field::{canon, ChallengeField, B};
use zkml_reduction::goldilocks::Goldilocks3 as C;
use zkml_reduction::skel::msc_prove::{
    block_cells, cell_in_block, degree_table_groups, eff_from_block_d, eff_from_words_d, mask_counter, mask_value_in,
    MaskGroup, MaskedSc,
};

const P: u64 = 0xFFFF_FFFF_0000_0001;
const MASK_BASE: u64 = 8_912_896;
const SPACE: u32 = 0;
const INST: u32 = 5;
const V1_FILE: &str = "mref2_kat_msc_v1.txt";
const V2_FILE: &str = "mref2_kat_msc_v2.txt";
const V1_CLASSES: [&str; 7] =
    ["weight_msc", "weight_msc_raised", "plain_full", "requant_d3", "exp_e3_d4", "port_d3", "ft_level_dt4"];
const V2_EXTRA: &str = "hadamard_d3";

// ------------------------------------------------------------------ BLAKE2b (toy transcript scaffolding)

fn blake2b(msg: &[u8], nn: usize) -> Vec<u8> {
    const IV: [u64; 8] = [
        0x6a09e667f3bcc908, 0xbb67ae8584caa73b, 0x3c6ef372fe94f82b, 0xa54ff53a5f1d36f1, 0x510e527fade682d1,
        0x9b05688c2b3e6c1f, 0x1f83d9abfb41bd6b, 0x5be0cd19137e2179,
    ];
    const SIGMA: [[usize; 16]; 10] = [
        [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15],
        [14, 10, 4, 8, 9, 15, 13, 6, 1, 12, 0, 2, 11, 7, 5, 3],
        [11, 8, 12, 0, 5, 2, 15, 13, 10, 14, 3, 6, 7, 1, 9, 4],
        [7, 9, 3, 1, 13, 12, 11, 14, 2, 6, 5, 10, 4, 0, 15, 8],
        [9, 0, 5, 7, 2, 4, 10, 15, 14, 1, 11, 12, 6, 8, 3, 13],
        [2, 12, 6, 10, 0, 11, 8, 3, 4, 13, 7, 5, 15, 14, 1, 9],
        [12, 5, 1, 15, 14, 13, 4, 10, 0, 7, 6, 3, 9, 2, 8, 11],
        [13, 11, 7, 14, 12, 1, 3, 9, 5, 0, 15, 4, 8, 6, 2, 10],
        [6, 15, 14, 9, 11, 3, 0, 8, 12, 2, 13, 7, 1, 4, 10, 5],
        [10, 2, 8, 4, 7, 6, 1, 5, 15, 11, 9, 14, 3, 12, 13, 0],
    ];
    assert!((1..=64).contains(&nn));
    let mut h = IV;
    h[0] ^= 0x0101_0000 ^ nn as u64;
    let nblk = msg.len().div_ceil(128).max(1);
    for bi in 0..nblk {
        let lo = bi * 128;
        let hi = (lo + 128).min(msg.len());
        let mut blk = [0u8; 128];
        blk[..hi - lo].copy_from_slice(&msg[lo..hi]);
        let mut m = [0u64; 16];
        for (i, ch) in blk.chunks_exact(8).enumerate() {
            m[i] = u64::from_le_bytes(ch.try_into().unwrap());
        }
        let mut v = [0u64; 16];
        v[..8].copy_from_slice(&h);
        v[8..].copy_from_slice(&IV);
        v[12] ^= hi as u64;
        if bi == nblk - 1 {
            v[14] = !v[14];
        }
        for r in 0..12 {
            let s = &SIGMA[r % 10];
            let mix = |v: &mut [u64; 16], a: usize, b: usize, c: usize, d: usize, x: u64, y: u64| {
                v[a] = v[a].wrapping_add(v[b]).wrapping_add(x);
                v[d] = (v[d] ^ v[a]).rotate_right(32);
                v[c] = v[c].wrapping_add(v[d]);
                v[b] = (v[b] ^ v[c]).rotate_right(24);
                v[a] = v[a].wrapping_add(v[b]).wrapping_add(y);
                v[d] = (v[d] ^ v[a]).rotate_right(16);
                v[c] = v[c].wrapping_add(v[d]);
                v[b] = (v[b] ^ v[c]).rotate_right(63);
            };
            mix(&mut v, 0, 4, 8, 12, m[s[0]], m[s[1]]);
            mix(&mut v, 1, 5, 9, 13, m[s[2]], m[s[3]]);
            mix(&mut v, 2, 6, 10, 14, m[s[4]], m[s[5]]);
            mix(&mut v, 3, 7, 11, 15, m[s[6]], m[s[7]]);
            mix(&mut v, 0, 5, 10, 15, m[s[8]], m[s[9]]);
            mix(&mut v, 1, 6, 11, 12, m[s[10]], m[s[11]]);
            mix(&mut v, 2, 7, 8, 13, m[s[12]], m[s[13]]);
            mix(&mut v, 3, 4, 9, 14, m[s[14]], m[s[15]]);
        }
        for i in 0..8 {
            h[i] ^= v[i] ^ v[i + 8];
        }
    }
    h.iter().flat_map(|w| w.to_le_bytes()).take(nn).collect()
}

fn hex(b: &[u8]) -> String {
    b.iter().map(|x| format!("{x:02x}")).collect()
}

fn sha256_hex(b: &[u8]) -> String {
    hex(Sha256::digest(b).as_slice())
}

// ------------------------------------------------------------------ field helpers

fn ext(c0: u64, c1: u64, c2: u64) -> C {
    C::from_coords(&[B::from(c0), B::from(c1), B::from(c2)]).expect("3 coordinates")
}

fn small(x: u64) -> C {
    ext(x, 0, 0)
}

fn ehex(e: C) -> String {
    let c = e.coords();
    format!("({:016x},{:016x},{:016x})", canon(c[0]), canon(c[1]), canon(c[2]))
}

fn ebytes(e: C) -> [u8; 24] {
    let mut o = [0u8; 24];
    e.write_le(&mut o);
    o
}

/// `sum table[x] eq(pt, x)`, variable 0 = bit 0 (folds the first point coordinate first).
fn mle(table: &[u64], pt: &[C]) -> C {
    let mut cur: Vec<C> = table.iter().map(|&t| small(t)).collect();
    for &z in pt {
        let one_z = C::one() - z;
        cur = (0..cur.len() / 2).map(|i| cur[2 * i] * one_z + cur[2 * i + 1] * z).collect();
    }
    assert_eq!(cur.len(), 1, "point length does not match the table");
    cur[0]
}

fn tab(s: u64, n: usize) -> Vec<u64> {
    (0..n as u64).map(|i| (s * 2_654_435_761 + i * 7919 + 13) % 1_000_003).collect()
}

// ------------------------------------------------------------------ toy transcript of the reference

struct Toy {
    frames: Vec<u8>,
    events: Vec<String>,
}

impl Toy {
    fn new() -> Self {
        Toy { frames: Vec::new(), events: Vec::new() }
    }
    fn absorb(&mut self, tag: &str, payload: &[u8]) {
        self.frames.push(0xA5);
        self.frames.push(tag.len() as u8);
        self.frames.extend_from_slice(tag.as_bytes());
        self.frames.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        self.frames.extend_from_slice(payload);
        self.events.push(format!("a5:{tag}"));
    }
    fn absorb_e(&mut self, tag: &str, vals: &[C]) {
        let p: Vec<u8> = vals.iter().flat_map(|&v| ebytes(v)).collect();
        self.absorb(tag, &p);
    }
    fn squeeze(&mut self, tag: &str) -> C {
        self.frames.push(0x5A);
        self.frames.push(tag.len() as u8);
        self.frames.extend_from_slice(tag.as_bytes());
        self.frames.extend_from_slice(&0u64.to_le_bytes());
        self.events.push(format!("5a:{tag}"));
        let mut m = b"mref2.toy.fs".to_vec();
        m.extend_from_slice(&self.frames);
        let d = blake2b(&m, 24);
        let w = |i: usize| u64::from_le_bytes(d[8 * i..8 * i + 8].try_into().unwrap()) % P;
        ext(w(0), w(1), w(2))
    }
}

// ------------------------------------------------------------------ KAT text

#[derive(Clone, PartialEq, Debug)]
struct Kat {
    name: String,
    k: usize,
    m: usize,
    dprime: Vec<usize>,
    form_b: bool,
    root6: String,
    mu: String,
    mu_t: String,
    events: String,
    rounds: Vec<(usize, usize, String)>,
}

fn kv<'a>(l: &'a str, key: &str) -> &'a str {
    l.split_whitespace()
        .find_map(|t| t.strip_prefix(key).and_then(|r| r.strip_prefix('=')))
        .unwrap_or_else(|| panic!("KAT line without {key}=: {l}"))
}

/// Reads the classes of a KAT body (no `#` lines). FINALS, CLOSING, VERIFY, FMSC and UMSC4 lines
/// are skipped on purpose.
fn parse_classes(body: &[String]) -> Vec<Kat> {
    let mut out: Vec<Kat> = Vec::new();
    for l in body {
        let mut it = l.split_whitespace();
        match it.next() {
            Some("CLASS") => out.push(Kat {
                name: it.next().expect("class name").to_string(),
                k: kv(l, "k").parse().unwrap(),
                m: kv(l, "m").parse().unwrap(),
                dprime: kv(l, "dprime").split(',').map(|x| x.parse().unwrap()).collect(),
                form_b: match kv(l, "form") {
                    "B" => true,
                    "Full" => false,
                    f => panic!("unknown form {f}"),
                },
                root6: String::new(),
                mu: String::new(),
                mu_t: String::new(),
                events: String::new(),
                rounds: Vec::new(),
            }),
            Some("ROOT6") => out.last_mut().expect("class").root6 = it.next().unwrap().to_string(),
            Some("MU") => out.last_mut().expect("class").mu = it.next().unwrap().to_string(),
            Some("MU_T") => out.last_mut().expect("class").mu_t = it.next().unwrap().to_string(),
            Some("EVENTS") => out.last_mut().expect("class").events = it.next().unwrap().to_string(),
            Some("ROUND") => {
                let j: usize = it.next().unwrap().parse().unwrap();
                let n: usize = kv(l, "n").parse().unwrap();
                let h = l.split_whitespace().last().unwrap().to_string();
                out.last_mut().expect("class").rounds.push((j, n, h));
            }
            _ => {}
        }
    }
    out
}

fn kat_dir() -> std::path::PathBuf {
    match std::env::var("MSC_KAT_DIR") {
        Ok(d) if !d.is_empty() => std::path::PathBuf::from(d),
        _ => panic!("MSC_KAT_DIR is not set: FAIL (no skip, R-295)"),
    }
}

fn ready_dir() -> std::path::PathBuf {
    match std::env::var("MSC_READY_DIR") {
        Ok(d) if !d.is_empty() => std::path::PathBuf::from(d),
        _ => kat_dir().join(".."),
    }
}

fn read_file(p: &std::path::Path) -> String {
    std::fs::read_to_string(p).unwrap_or_else(|e| panic!("cannot read {}: {e}: FAIL", p.display()))
}

/// READY files whose pins a later READY file replaced (r1 pinned an older msc v1 file sha).
const READY_SUPERSEDED: [&str; 1] = ["READY_MREF2_r1.txt"];

/// Every `file [sha256] <64 hex>` pin on a line of `text` that names `fname` (trailing `,;:.)` cut).
fn pins_in(text: &str, fname: &str) -> Vec<String> {
    let mut out = Vec::new();
    for l in text.lines().filter(|l| l.contains(fname)) {
        let toks: Vec<&str> = l.split_whitespace().collect();
        for i in (0..toks.len()).filter(|&i| toks[i] == "file") {
            let mut j = i + 1;
            if toks.get(j) == Some(&"sha256") {
                j += 1;
            }
            if let Some(t) = toks.get(j).map(|t| t.trim_end_matches([',', ';', ':', '.', ')'])) {
                if t.len() == 64 && t.chars().all(|c| c.is_ascii_hexdigit()) {
                    out.push(t.to_string());
                }
            }
        }
    }
    out
}

/// The 1 sha256 of `fname` over the READY texts (name, text): none is a FAIL, 2 different are a FAIL.
fn pin_of(texts: &[(String, String)], fname: &str, must_have: &str) -> Result<String, String> {
    let mut all: Vec<(String, String)> = Vec::new();
    for (n, t) in texts {
        for p in pins_in(t, fname) {
            all.push((n.clone(), p));
        }
    }
    if all.is_empty() {
        return Err(format!("READY files have no file sha256 line for {fname}: FAIL"));
    }
    if !all.iter().any(|(n, _)| n == must_have) {
        return Err(format!("{must_have} has no file sha256 line for {fname}: FAIL"));
    }
    if all.iter().any(|(_, p)| *p != all[0].1) {
        return Err(format!("READY lines give different shas for {fname}: {all:?}: FAIL"));
    }
    Ok(all[0].1.clone())
}

fn ready_sha(ready_file: &str, fname: &str) -> String {
    let dir = ready_dir();
    let rd = std::fs::read_dir(&dir).unwrap_or_else(|e| panic!("cannot list {}: {e}: FAIL", dir.display()));
    let mut names: Vec<String> = rd
        .filter_map(|e| e.ok().map(|e| e.file_name().to_string_lossy().into_owned()))
        .filter(|n| n.starts_with("READY_MREF2_") && n.ends_with(".txt") && !READY_SUPERSEDED.contains(&n.as_str()))
        .collect();
    names.sort();
    let texts: Vec<(String, String)> = names.iter().map(|n| (n.clone(), read_file(&dir.join(n)))).collect();
    pin_of(&texts, fname, ready_file).unwrap_or_else(|e| panic!("{e}"))
}

struct KatFile {
    sha: String,
    body: Vec<String>,
}

/// Reads a KAT, checks the file sha256 against the READY file, the COUNT and BODY_SHA256 headers.
fn load_kat(fname: &str, ready_file: &str) -> KatFile {
    let path = kat_dir().join(fname);
    let raw = std::fs::read(&path).unwrap_or_else(|e| panic!("cannot read {}: {e}: FAIL", path.display()));
    let sha = sha256_hex(&raw);
    let want = ready_sha(ready_file, fname);
    assert_eq!(sha, want, "{fname}: file sha256 differs from {ready_file}: FAIL");
    let txt = String::from_utf8(raw).expect("utf8 KAT");
    let body: Vec<String> = txt.lines().filter(|l| !l.is_empty() && !l.starts_with('#')).map(String::from).collect();
    let hdr = |k: &str| {
        txt.lines().find_map(|l| l.strip_prefix(k)).unwrap_or_else(|| panic!("{fname}: no header {k}")).trim().to_string()
    };
    assert_eq!(hdr("# COUNT ").parse::<usize>().unwrap(), body.len(), "{fname}: COUNT header");
    let mut b = String::new();
    for l in &body {
        b.push_str(l);
        b.push('\n');
    }
    assert_eq!(hdr("# BODY_SHA256 "), sha256_hex(b.as_bytes()), "{fname}: BODY_SHA256 header");
    KatFile { sha, body }
}

// ------------------------------------------------------------------ the class check

/// (round degree d, masked groups) of a class: the reference `classes()` literals.
fn rule(name: &str) -> (usize, Vec<MaskGroup>) {
    match name {
        "weight_msc" | "plain_full" => (2, vec![]),
        "weight_msc_raised" => (2, vec![MaskGroup::Atom]),
        "requant_d3" => (3, vec![MaskGroup::Atom]),
        "exp_e3_d4" => (4, vec![MaskGroup::Atom]),
        "port_d3" => (3, vec![]),
        "ft_level_dt4" => (2, vec![MaskGroup::FtLevel]),
        "hadamard_d3" => (3, vec![MaskGroup::Atom, MaskGroup::Atom]),
        n => panic!("class {n} has no rule in this reader: FAIL"),
    }
}

#[derive(Default)]
struct Res {
    rounds: usize,
    equal: usize,
    checks: usize,
    fails: Vec<String>,
}

impl Res {
    fn chk(&mut self, ok: bool, what: impl FnOnce() -> String) {
        self.checks += 1;
        if !ok {
            self.fails.push(what());
        }
    }
}

#[derive(Clone, Copy, Default)]
struct Ctl {
    eps_plus_one: bool,
    /// Round hashes are not compared, only the message lengths (v2 hadamard_d3 pins).
    lens_only: bool,
}

fn label(counter: u64) -> [u8; 32] {
    let mut l = [0u8; 32];
    l[..15].copy_from_slice(b"fasr.sc.mask.v1");
    l[16..20].copy_from_slice(&SPACE.to_le_bytes());
    l[20..24].copy_from_slice(&INST.to_le_bytes());
    l[24..].copy_from_slice(&counter.to_le_bytes());
    l
}

fn word(seed: &[u8; 32], counter: u64) -> u64 {
    let h = blake3::keyed_hash(seed, &label(counter));
    let mut r: u128 = 0;
    for i in (0..4).rev() {
        let limb = u64::from_le_bytes(h.as_bytes()[8 * i..8 * i + 8].try_into().unwrap()) as u128;
        r = ((r << 64) + limb) % P as u128;
    }
    r as u64
}

fn check_class(c: &Kat, ctl: Ctl) -> Res {
    let mut r = Res::default();
    let k = c.k;
    let (d, groups) = rule(&c.name);
    // degree table
    let degs = match degree_table_groups(d, k, &groups) {
        Ok(v) => v,
        Err(e) => {
            r.fails.push(format!("{}: degree_table_groups refused: {e}", c.name));
            return r;
        }
    };
    r.chk(degs == c.dprime, || format!("{}: degree table {:?} != KAT dprime {:?}", c.name, degs, c.dprime));
    let degs = c.dprime.clone();
    // D7 counters (own enumeration), mask words (own keyed hash), effective coefficients
    let seed: [u8; 32] = core::array::from_fn(|i| i as u8);
    let mut next = 0u64;
    let mut words: Vec<Vec<[u64; 3]>> = Vec::new();
    for (j, &dj) in degs.iter().enumerate() {
        let mut wj = Vec::new();
        for e in 0..=dj {
            let mut w3 = [0u64; 3];
            for (t, w) in w3.iter_mut().enumerate() {
                let want = next;
                next += 1;
                r.chk(mask_counter(&degs, j, e, t) == Ok(want), || format!("{}: D7 counter ({j},{e},{t}) != {want}", c.name));
                *w = word(&seed, want);
                r.chk(mask_value_in(&seed, SPACE, INST, want) == *w, || format!("{}: mask_value_in at counter {want}", c.name));
            }
            wj.push(w3);
        }
        words.push(wj);
    }
    r.chk(next == 3 * degs.iter().map(|&d| d as u64 + 1).sum::<u64>(), || format!("{}: counter total", c.name));
    let effs: Vec<Vec<C>> =
        words.iter().map(|wj| wj.iter().map(|w| ext(w[0], w[1], w[2])).collect()).collect();
    for (j, wj) in words.iter().enumerate() {
        let flat: Vec<u64> = wj.iter().flatten().copied().collect();
        r.chk(eff_from_words_d::<C>(degs[j], &flat).as_ref() == Ok(&effs[j]), || format!("{}: eff_from_words_d round {j}", c.name));
    }
    // D13 layout: block cells, ROOT6 over the placed cells, effective coefficients back from cells
    let mut cells: BTreeMap<u64, u64> = BTreeMap::new();
    let mut off = MASK_BASE;
    for (j, &dj) in degs.iter().enumerate() {
        let want_n = if dj <= 3 { 16 } else { 32 };
        let n = block_cells(dj);
        r.chk(n == Ok(want_n), || format!("{}: block_cells({dj}) = {n:?}, D13 wants {want_n}", c.name));
        let n = want_n;
        let mut blk = vec![B::from(0u64); n];
        for (e, w3) in words[j].iter().enumerate() {
            for (t, &w) in w3.iter().enumerate() {
                match cell_in_block(dj, e, t) {
                    Ok(p) if p < n => {
                        blk[p] = B::from(w);
                        if w != 0 {
                            cells.insert(off + p as u64, w);
                        }
                    }
                    other => r.fails.push(format!("{}: cell_in_block({dj},{e},{t}) = {other:?}", c.name)),
                }
            }
        }
        r.chk(eff_from_block_d::<C>(dj, &blk).as_ref() == Ok(&effs[j]), || format!("{}: eff_from_block_d round {j}", c.name));
        off += n as u64;
    }
    let mut rm = b"mref2.toy.root".to_vec();
    for (i, v) in &cells {
        rm.extend_from_slice(&i.to_le_bytes());
        rm.extend_from_slice(&v.to_le_bytes());
    }
    let root = blake2b(&rm, 32);
    r.chk(hex(&root) == c.root6, || format!("{}: ROOT6 {} != KAT {}", c.name, hex(&root), c.root6));
    // public tables, MU
    let n = 1usize << k;
    let mut tabs = vec![tab(1, n)];
    tabs.extend((0..c.m - 1).map(|i| tab(2 + i as u64, n)));
    let mut mu = C::zero();
    for b in 0..n {
        mu += tabs.iter().fold(C::one(), |a, t| a * small(t[b]));
    }
    r.chk(ehex(mu) == c.mu, || format!("{}: MU {} != KAT {}", c.name, ehex(mu), c.mu));
    // MU_T and the events up to the first challenge
    let mu_t = MaskedSc::<C>::mu_t_d(&effs);
    r.chk(ehex(mu_t) == c.mu_t, || format!("{}: MU_T {} != KAT {}", c.name, ehex(mu_t), c.mu_t));
    let mut tr = Toy::new();
    tr.absorb("msc/root6", &root);
    tr.absorb_e("msc/mu_t", &[mu_t]);
    let mut eps = tr.squeeze("msc/eps");
    if ctl.eps_plus_one {
        eps += C::one();
    }
    // rounds
    let mut sc = match MaskedSc::<C>::new_d(&degs, effs.clone(), eps) {
        Ok(s) => s,
        Err(e) => {
            r.fails.push(format!("{}: MaskedSc::new_d refused: {e}", c.name));
            return r;
        }
    };
    r.chk(c.rounds.len() == k, || format!("{}: {} ROUND lines for k = {k}", c.name, c.rounds.len()));
    let mut gs: Vec<C> = Vec::new();
    for j in 0..k {
        let nsuf = k - 1 - j;
        let gv: Vec<C> = (0..=degs[j] as u64)
            .map(|x| {
                let mut acc = C::zero();
                for b in 0..(1usize << nsuf) {
                    let mut pt = gs.clone();
                    pt.push(small(x));
                    pt.extend((0..nsuf).map(|i| small(((b >> i) & 1) as u64)));
                    acc += tabs.iter().fold(C::one(), |a, t| a * mle(t, &pt));
                }
                acc
            })
            .collect();
        let msg = match sc.round_d(&gv).and_then(|h| if c.form_b { MaskedSc::<C>::form_b(&h) } else { Ok(h) }) {
            Ok(m) => m,
            Err(e) => {
                r.fails.push(format!("{}: round {j} refused: {e}", c.name));
                return r;
            }
        };
        r.rounds += 1;
        let bytes: Vec<u8> = msg.iter().flat_map(|&v| ebytes(v)).collect();
        let hh = sha256_hex(&bytes);
        let (kj, kn, kh) = c.rounds.get(j).cloned().unwrap_or((usize::MAX, 0, String::new()));
        let ok = kj == j && kn == msg.len() && (ctl.lens_only || kh == hh);
        if ok {
            r.equal += 1;
        } else {
            r.fails.push(format!("{}: ROUND {j} n={} hash {hh} != KAT n={kn} hash {kh}", c.name, msg.len()));
        }
        tr.absorb_e("sc/round", &msg);
        let g = tr.squeeze("sc/round");
        gs.push(g);
        sc.fold(g);
    }
    let ev = tr.events.join(",");
    r.chk(ev == c.events, || format!("{}: EVENTS {ev} != KAT {}", c.name, c.events));
    r
}

fn run_all(tamper: &dyn Fn(&mut Vec<Kat>), ctl: Ctl, print: bool) -> (usize, usize, usize, Vec<String>) {
    let v1 = load_kat(V1_FILE, "READY_MREF2_v7.txt");
    let v2 = load_kat(V2_FILE, "READY_MREF2_d4r2.txt");
    let mut k1 = parse_classes(&v1.body);
    let k2 = parse_classes(&v2.body);
    let n1: Vec<&str> = k1.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(n1, V1_CLASSES, "v1 class list: FAIL");
    assert_eq!(k2.len(), 8, "v2 class count: FAIL");
    assert_eq!(k2[7].name, V2_EXTRA, "v2 extra class: FAIL");
    let mut fails = Vec::new();
    let (mut classes, mut rounds, mut equal) = (0usize, 0usize, 0usize);
    if print {
        println!("MSC_KAT files v1 sha256={} v2 sha256={}", v1.sha, v2.sha);
    }
    // v2 keeps the 7 v1 classes unchanged (compared on the fields read here, not on FINALS)
    for (a, b) in k1.iter().zip(k2.iter()) {
        if a != b {
            fails.push(format!("v2 class {} differs from v1 on the read fields", a.name));
        }
    }
    tamper(&mut k1);
    for c in &k1 {
        let r = check_class(c, ctl);
        if print {
            println!("MSC_KAT class={} rounds={} equal={} checks={} fails={}", c.name, r.rounds, r.equal, r.checks, r.fails.len());
        }
        classes += 1;
        rounds += r.rounds;
        equal += r.equal;
        fails.extend(r.fails);
    }
    // v2 pin: degree table, round lengths, D7 counters, D13 layout (ROOT6), MU, MU_T, event order
    let had = &k2[7];
    let r = check_class(had, Ctl { lens_only: true, ..ctl });
    if print {
        println!(
            "MSC_KAT class={} (v2, lengths only) rounds={} equal={} checks={} fails={}",
            had.name,
            r.rounds,
            r.equal,
            r.checks,
            r.fails.len()
        );
    }
    classes += 1;
    rounds += r.rounds;
    equal += r.equal;
    fails.extend(r.fails);
    if print {
        println!("MSC_KAT_TOTAL classes={classes} rounds={rounds} equal={equal}");
    }
    (classes, rounds, equal, fails)
}

// ------------------------------------------------------------------ tests

#[test]
fn blake2b_fixture() {
    // RFC 7693 appendix A: BLAKE2b-512("abc"); the toy transcript depends on this scaffolding.
    assert_eq!(
        hex(&blake2b(b"abc", 64)),
        "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d17d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923"
    );
    assert_ne!(hex(&blake2b(b"abd", 64)), hex(&blake2b(b"abc", 64)));
}

#[test]
fn msc_kat_all() {
    let (classes, rounds, equal, fails) = run_all(&|_| {}, Ctl::default(), true);
    assert!(classes > 0 && rounds > 0, "0 classes or 0 rounds read: FAIL");
    println!("MSC_KAT_RESULT {}", if fails.is_empty() { "PASS" } else { "FAIL" });
    for f in &fails {
        println!("MSC_KAT_FAIL {f}");
    }
    assert_eq!(classes, 8, "expected 7 v1 classes + hadamard_d3");
    assert_eq!(rounds, 23, "expected 20 v1 rounds + 3 hadamard rounds");
    assert!(fails.is_empty(), "{} KAT mismatches (first: {})", fails.len(), fails[0]);
    assert_eq!(equal, rounds);
}

fn must_fail(tag: &str, tamper: &dyn Fn(&mut Vec<Kat>), ctl: Ctl, min_fails: usize) {
    let (_, rounds, equal, fails) = run_all(tamper, ctl, false);
    println!("MSC_KAT_CONTROL {tag} fails={} equal={equal}/{rounds}", fails.len());
    assert!(fails.len() >= min_fails, "control {tag}: expected >= {min_fails} failures, got {}", fails.len());
}

fn flip(s: &mut String) {
    let b = s.as_bytes()[0];
    let nb = if b == b'0' { '1' } else { '0' };
    s.replace_range(0..1, &nb.to_string());
}

#[test]
fn control_flipped_round_hash_fails() {
    must_fail("round_hash_byte", &|k| flip(&mut k[0].rounds[1].2), Ctl::default(), 1);
}

#[test]
fn control_flipped_mu_t_fails() {
    must_fail("mu_t", &|k| k[3].mu_t = k[3].mu_t.replacen('(', "(f", 1), Ctl::default(), 1);
}

#[test]
fn control_swapped_events_fail() {
    must_fail(
        "events_order",
        &|k| {
            let e = k[2].events.replacen("a5:msc/mu_t,5a:msc/eps", "5a:msc/eps,a5:msc/mu_t", 1);
            assert_ne!(e, k[2].events, "control did not change the events");
            k[2].events = e;
        },
        Ctl::default(),
        1,
    );
}

#[test]
fn control_wrong_epsilon_fails() {
    // the code path gets eps + 1: every round hash must differ
    let (classes, rounds, equal, fails) = run_all(&|_| {}, Ctl { eps_plus_one: true, ..Ctl::default() }, false);
    println!("MSC_KAT_CONTROL eps_plus_one fails={} equal={equal}/{rounds} classes={classes}", fails.len());
    assert!(fails.len() >= 7, "expected a failure per v1 class, got {}", fails.len());
    assert!(equal <= 3, "only the lengths-only hadamard rounds may stay equal, got {equal}");
}

#[test]
fn ready_pin_parser_controls() {
    let h = "7906fd370573e7e560d45e4efe1f302a33782508c8a09f9cd07c89b16a4ea41e";
    let g = "e260467e8b9f3160c2c73bc915da8af216342bd5c81522f27dd830fbe29e7a12";
    let t = |n: &str, s: String| (n.to_string(), s);
    let f = "mref2_kat_msc_v2.txt";
    let line = format!("KAT: kat/{f} UNCHANGED: file sha256 {h}, BODY_SHA256 {g} (134 lines)");
    // the d4r2 form (comma after the sha) and the v7 form (no sha256 word)
    assert_eq!(pin_of(&[t("a", line.clone())], f, "a"), Ok(h.to_string()));
    assert_eq!(pin_of(&[t("a", format!("  msc   {f}   file {h}  body 6b9175fe"))], f, "a"), Ok(h.to_string()));
    // 2 lines with the same sha are accepted, 2 different shas are refused
    assert_eq!(pin_of(&[t("a", line.clone()), t("b", format!("{f} file {h}"))], f, "a"), Ok(h.to_string()));
    assert!(pin_of(&[t("a", line.clone()), t("b", format!("{f} file {g}"))], f, "a").is_err());
    // no line, a line for another file, or the required READY file without a line: refused
    assert!(pin_of(&[t("a", "nothing here".into())], f, "a").is_err());
    assert!(pin_of(&[t("a", format!("mref2_kat_msc_v1.txt file {g}"))], f, "a").is_err());
    assert!(pin_of(&[t("b", line)], f, "a").is_err());
}
